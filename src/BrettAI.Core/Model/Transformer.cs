using BrettAI.Core.Config;
using BrettAI.Core.Diagnostics;
using BrettAI.Core.Primitives;
using BrettAI.Core.Weights;

namespace BrettAI.Core.Model;

/// <summary>
/// The transformer itself: turns one token (at one position) into a score for every possible next token.
///
/// CONCEPT: the whole model is this function, called once per token:
///
///     token id ──► embedding ──► [ layer 0 ] ──► [ layer 1 ] ──► ... ──► final norm ──► classifier ──► logits
///                                    │
///                     each layer:    x = x + Attention(RmsNorm(x))      (look at earlier tokens)
///                                    x = x + FeedForward(RmsNorm(x))    (think about this token on its own)
///
/// "x" is the hidden state, a vector of Dim floats. Each layer reads it and ADDS a correction to it (the
/// "residual connection"), rather than replacing it. The only memory between calls is the KV cache.
///
/// REFERENCE: llama2.c run.c forward(). The order of operations and of floating-point additions follows run.c
/// exactly, so that greedy decoding produces the same tokens.
/// </summary>
public sealed class Transformer
{
    private readonly ModelConfig config;
    private readonly TransformerWeights weights;
    private readonly RunState state;
    private readonly KvCache kvCache;

    public Transformer(ModelConfig config, TransformerWeights weights)
    {
        this.config = config;
        this.weights = weights;
        state = new RunState(config);
        kvCache = new KvCache(config);
    }

    public ModelConfig Config => config;

    /// <summary>Optional: receives intermediate activations (for --trace layer stats and --dump-activations).</summary>
    public IActivationObserver? Observer { get; set; }

    /// <summary>
    /// Runs the model on one token at one position and returns the logits for the NEXT token.
    ///
    /// Positions must be fed in order 0, 1, 2, ...: position `pos` reads the keys/values that earlier calls
    /// stored in the KV cache for positions 0..pos-1.
    /// </summary>
    /// <returns>logits: [VocabSize]. The array is reused by the next call, so copy it if you need to keep it.</returns>
    public float[] Forward(int token, int pos)
    {
        if (pos < 0 || pos >= config.MaxSeqLen)
        {
            throw new ArgumentOutOfRangeException(nameof(pos), $"Position {pos} is outside the context window (0..{config.MaxSeqLen - 1}).");
        }

        // 1. Look up the token's vector. This is the starting hidden state.
        CopyEmbedding(token, state.X);
        Observe("embedding", -1, pos, state.X);

        // 2. Run every layer. Each one refines x a little.
        for (int layer = 0; layer < config.NLayers; layer++)
        {
            AttentionBlock(layer, pos);
            FeedForwardBlock(layer, pos);
        }

        // 3. Normalize the final hidden state, then score every vocabulary token against it.
        // REFERENCE: run.c normalizes x in place: rmsnorm(x, x, w->rms_final_weight, dim).
        TensorMath.RmsNorm(state.X, state.X, weights.FinalNorm, config.NormEpsilon);
        Observe("final_norm", -1, pos, state.X);

        ComputeLogits(state.X, state.Logits);
        Observe("logits", -1, pos, state.Logits);
        return state.Logits;
    }

    /// <summary>
    /// Embedding lookup.
    /// CONCEPT: a token id is just a row number. The model learned one vector per token during training;
    /// "embedding" the token means copying that row. Similar tokens end up with similar vectors.
    /// </summary>
    /// <param name="x">[Dim] receives the token's embedding</param>
    private void CopyEmbedding(int token, float[] x)
    {
        // tokenEmbedding: [VocabSize, Dim]; row `token` starts at token * Dim
        Array.Copy(weights.TokenEmbedding, (long)token * config.Dim, x, 0, config.Dim);
    }

    /// <summary>
    /// The attention sub-block: x = x + Wo · Attention(RoPE(Wq·n), RoPE(Wk·n), Wv·n), where n = RmsNorm(x).
    ///
    /// CONCEPT: attention is how a token gathers information from the tokens before it. The current token
    /// asks a question (query), every earlier token advertises what it contains (key) and what it would
    /// hand over (value). Query-key similarity decides how much of each value to take.
    /// </summary>
    private void AttentionBlock(int layer, int pos)
    {
        LayerWeights w = weights.Layers[layer];

        // xb: [Dim] = the normalized hidden state, input to the q/k/v projections
        TensorMath.RmsNorm(state.Xb, state.X, w.AttentionNorm, config.NormEpsilon);
        Observe("attn_norm", layer, pos, state.Xb);

        // The new token's key and value are written straight into the KV cache at this position.
        // k: [KvDim], v: [KvDim]
        Span<float> k = kvCache.Key(layer, pos);
        Span<float> v = kvCache.Value(layer, pos);
        ComputeQkv(w, state.Xb, state.Q, k, v);

        ApplyRopeToQueryAndKey(state.Q, k, pos);
        Observe("q_rope", layer, pos, state.Q);
        Observe("k_rope", layer, pos, k);

        // attentionOutput: [QDim] = each query head's weighted mix of values, heads concatenated
        Attention(layer, pos, state.Q, state.AttentionOutput);
        Observe("attn_heads", layer, pos, state.AttentionOutput);

        // Mix the heads back into a Dim-sized vector, then add it to the residual stream.
        // xb2: [Dim]
        TensorMath.MatVec(state.Xb2, state.AttentionOutput, w.Wo, config.QDim, config.Dim);
        AddResidual(state.X, state.Xb2);
        Observe("x_after_attn", layer, pos, state.X);
    }

    /// <summary>
    /// Projects the normalized hidden state into a query, a key and a value.
    /// CONCEPT: three different learned "views" of the same token: what it's looking for (q), how it can be
    /// found (k), and what it contributes when found (v).
    /// </summary>
    /// <param name="xb">[Dim] normalized hidden state</param>
    /// <param name="q">[QDim] output: query, all heads</param>
    /// <param name="k">[KvDim] output: key, all KV heads (lives in the KV cache)</param>
    /// <param name="v">[KvDim] output: value, all KV heads (lives in the KV cache)</param>
    private void ComputeQkv(LayerWeights w, float[] xb, float[] q, Span<float> k, Span<float> v)
    {
        TensorMath.MatVec(q, xb, w.Wq, config.Dim, config.QDim);
        TensorMath.MatVec(k, xb, w.Wk, config.Dim, config.KvDim);
        TensorMath.MatVec(v, xb, w.Wv, config.Dim, config.KvDim);
    }

    /// <summary>
    /// Rotates every query head and every key head by the position-dependent RoPE angles.
    /// Values are NOT rotated: position only needs to influence *which* tokens get attention, not what is
    /// copied from them.
    /// REFERENCE: run.c forward() rotates q for all of dim and k only where i &lt; kv_dim, which is the
    /// same as rotating each query head and each KV head separately, as done here.
    /// </summary>
    /// <param name="q">[QDim] query, all heads</param>
    /// <param name="k">[KvDim] key, all KV heads</param>
    private void ApplyRopeToQueryAndKey(float[] q, Span<float> k, int pos)
    {
        int headDim = config.HeadDim;
        for (int h = 0; h < config.NHeads; h++)
        {
            Rope.ApplyRopeInterleaved(q.AsSpan(h * headDim, headDim), pos, config.RopeTheta);
        }
        for (int h = 0; h < config.NKvHeads; h++)
        {
            Rope.ApplyRopeInterleaved(k.Slice(h * headDim, headDim), pos, config.RopeTheta);
        }
    }

    /// <summary>
    /// Multi-head causal self-attention for the current position.
    ///
    /// For each query head h:
    ///   1. score[t] = (q_h · k_t) / sqrt(headDim)   for every position t = 0..pos   (only the past: "causal")
    ///   2. weights  = softmax(score)                  (how much to look at each position; sums to 1)
    ///   3. out_h    = sum over t of weights[t] * v_t   (blend of the values)
    ///
    /// Dividing by sqrt(headDim) keeps the dot products from growing with the vector size, which would make
    /// softmax too "peaky".
    ///
    /// With grouped-query attention (NKvHeads &lt; NHeads), several query heads read the same KV head:
    /// query head h uses KV head h / KvMul. For the TinyStories models KvMul is 1.
    /// REFERENCE: run.c forward(), "multihead attention. iterate over all heads".
    /// </summary>
    /// <param name="q">[QDim] the current token's query, all heads</param>
    /// <param name="output">[QDim] receives each head's blended values, heads concatenated</param>
    private void Attention(int layer, int pos, float[] q, float[] output)
    {
        int headDim = config.HeadDim;
        float scale = MathF.Sqrt(headDim);

        for (int h = 0; h < config.NHeads; h++)
        {
            // qHead: [headDim] = this head's part of the query
            ReadOnlySpan<float> qHead = q.AsSpan(h * headDim, headDim);
            int kvHead = h / config.KvMul;

            // scores: [pos + 1] = attention score against every position so far, including this one
            Span<float> scores = state.AttentionScores.AsSpan(0, pos + 1);
            for (int t = 0; t <= pos; t++)
            {
                ReadOnlySpan<float> kHead = kvCache.KeyHead(layer, t, kvHead, headDim);
                float score = 0.0f;
                for (int i = 0; i < headDim; i++)
                {
                    score += qHead[i] * kHead[i];
                }
                // REFERENCE: run.c divides (score /= sqrtf(head_size)) rather than multiplying by 1/sqrt.
                score /= scale;
                scores[t] = score;
            }

            // scores -> attention weights (probabilities over positions 0..pos)
            TensorMath.Softmax(scores);

            // outHead: [headDim] = weighted sum of the value vectors
            Span<float> outHead = output.AsSpan(h * headDim, headDim);
            outHead.Clear();
            for (int t = 0; t <= pos; t++)
            {
                ReadOnlySpan<float> vHead = kvCache.ValueHead(layer, t, kvHead, headDim);
                float a = scores[t];
                for (int i = 0; i < headDim; i++)
                {
                    outHead[i] += a * vHead[i];
                }
            }
        }
    }

    /// <summary>
    /// The feed-forward sub-block: x = x + SwiGLU(RmsNorm(x)).
    /// CONCEPT: attention moves information *between* tokens; the feed-forward network then processes each
    /// token on its own. It's where much of the model's "knowledge" is stored.
    /// </summary>
    private void FeedForwardBlock(int layer, int pos)
    {
        LayerWeights w = weights.Layers[layer];

        // xb: [Dim] = normalized hidden state, input to the feed-forward network
        TensorMath.RmsNorm(state.Xb, state.X, w.FeedForwardNorm, config.NormEpsilon);

        // xb: [Dim] = feed-forward output (run.c reuses xb for it)
        SwiGluFeedForward(w, state.Xb, state.Xb);
        Observe("ffn_out", layer, pos, state.Xb);

        AddResidual(state.X, state.Xb);
        Observe("x_after_ffn", layer, pos, state.X);
    }

    /// <summary>
    /// SwiGLU feed-forward network: output = W2 · ( silu(W1·x) ⊙ (W3·x) ).
    ///
    /// CONCEPT: expand the vector to HiddenDim (several times wider), apply a non-linearity, shrink it back.
    /// The "gated" part: W1·x goes through SiLU and acts as a gate that scales W3·x element by element, so the
    /// network can decide per feature how much signal to let through.
    /// REFERENCE: run.c forward(): "self.w2(F.silu(self.w1(x)) * self.w3(x))".
    /// </summary>
    /// <param name="input">[Dim]</param>
    /// <param name="output">[Dim] (may be the same array as input: input is fully read before output is written)</param>
    private void SwiGluFeedForward(LayerWeights w, float[] input, float[] output)
    {
        // hb: [HiddenDim] = gate branch, hb2: [HiddenDim] = up branch
        TensorMath.MatVec(state.Hb, input, w.W1, config.Dim, config.HiddenDim);
        TensorMath.MatVec(state.Hb2, input, w.W3, config.Dim, config.HiddenDim);

        for (int i = 0; i < config.HiddenDim; i++)
        {
            state.Hb[i] = TensorMath.Silu(state.Hb[i]) * state.Hb2[i];
        }

        // back down to Dim
        TensorMath.MatVec(output, state.Hb, w.W2, config.HiddenDim, config.Dim);
    }

    /// <summary>
    /// Residual connection: x = x + blockOutput.
    /// CONCEPT: each block only adds a correction to the hidden state instead of replacing it. This keeps
    /// information flowing through very deep stacks of layers, and is what made deep transformers trainable.
    /// </summary>
    private static void AddResidual(float[] x, float[] blockOutput)
    {
        TensorMath.AddInPlace(x, blockOutput);
    }

    /// <summary>
    /// The classifier ("LM head"): one dot product per vocabulary token between its classifier row and the
    /// final hidden state. The result is a raw score, a logit, for every token.
    /// </summary>
    /// <param name="x">[Dim] final normalized hidden state</param>
    /// <param name="logits">[VocabSize] output</param>
    private void ComputeLogits(float[] x, float[] logits)
    {
        TensorMath.MatVec(logits, x, weights.Classifier, config.Dim, config.VocabSize);
    }

    private void Observe(string name, int layer, int pos, ReadOnlySpan<float> values)
    {
        Observer?.Observe(name, layer, pos, values);
    }
}
