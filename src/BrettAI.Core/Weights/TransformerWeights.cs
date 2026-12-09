using BrettAI.Core.Config;

namespace BrettAI.Core.Weights;

/// <summary>
/// The weights of one transformer layer.
///
/// CONCEPT: every layer has the same shape: a normalization + attention sub-block and a
/// normalization + feed-forward sub-block. Only the numbers differ between layers.
///
/// Matrix storage convention (same as llama2.c and PyTorch's nn.Linear): a weight with shape
/// [outDim, inDim] is stored row by row, so row r (the weights producing output r) starts at
/// index r * inDim. See TensorMath.MatVec.
/// </summary>
public sealed class LayerWeights
{
    // attentionNorm: [Dim] = RMSNorm scale applied before attention
    public required float[] AttentionNorm { get; init; }

    // wq: [QDim, Dim] = projects the normalized hidden state to queries (all heads)
    public required float[] Wq { get; init; }

    // wk: [KvDim, Dim] = projects the normalized hidden state to keys (all KV heads)
    public required float[] Wk { get; init; }

    // wv: [KvDim, Dim] = projects the normalized hidden state to values (all KV heads)
    public required float[] Wv { get; init; }

    // wo: [Dim, QDim] = mixes the concatenated attention heads back into the hidden state
    public required float[] Wo { get; init; }

    // QWEN3 DIFFERENCE: QK-norm weights. Null for Llama-2 / llama2.c models.
    // qNorm: [HeadDim] = RMSNorm scale applied to each query head (the same weights for every head)
    public float[]? QNorm { get; init; }

    // kNorm: [HeadDim] = RMSNorm scale applied to each key head
    public float[]? KNorm { get; init; }

    // feedForwardNorm: [Dim] = RMSNorm scale applied before the feed-forward block
    public required float[] FeedForwardNorm { get; init; }

    // w1: [HiddenDim, Dim] = the "gate" projection of SwiGLU (goes through SiLU)
    public required float[] W1 { get; init; }

    // w2: [Dim, HiddenDim] = the "down" projection back to Dim
    public required float[] W2 { get; init; }

    // w3: [HiddenDim, Dim] = the "up" projection of SwiGLU (multiplied with the gate)
    public required float[] W3 { get; init; }
}

/// <summary>
/// All the learned numbers of the model. Plain data: arrays with shape comments.
/// </summary>
public sealed class TransformerWeights
{
    // tokenEmbedding: [VocabSize, Dim] = row t is the vector that represents token t
    public required float[] TokenEmbedding { get; init; }

    // layers: [NLayers]
    public required LayerWeights[] Layers { get; init; }

    // finalNorm: [Dim] = RMSNorm scale applied after the last layer
    public required float[] FinalNorm { get; init; }

    // classifier: [VocabSize, Dim] = turns the final hidden state into one score (logit) per token.
    // When the model has "tied" / "shared" embeddings, this is the very same array object as
    // TokenEmbedding: the same table is used to go from token -> vector and from vector -> token scores.
    public required float[] Classifier { get; init; }

    /// <summary>
    /// Lists every tensor with a readable name and its shape, for `brettai inspect`.
    /// Names follow llama2.c / Meta's Llama naming. A shared classifier is listed once, as the embedding.
    /// </summary>
    public IReadOnlyList<TensorInfo> ListTensors(ModelConfig config)
    {
        var list = new List<TensorInfo>();
        list.Add(new TensorInfo("tok_embeddings.weight", [config.VocabSize, config.Dim], TokenEmbedding.Length, "F32", TokenEmbedding.Length * 4L));
        for (int l = 0; l < Layers.Length; l++)
        {
            LayerWeights layer = Layers[l];
            string p = $"layers.{l}.";
            list.Add(new TensorInfo(p + "attention_norm.weight", [config.Dim], layer.AttentionNorm.Length, "F32", layer.AttentionNorm.Length * 4L));
            list.Add(new TensorInfo(p + "attention.wq.weight", [config.QDim, config.Dim], layer.Wq.Length, "F32", layer.Wq.Length * 4L));
            list.Add(new TensorInfo(p + "attention.wk.weight", [config.KvDim, config.Dim], layer.Wk.Length, "F32", layer.Wk.Length * 4L));
            list.Add(new TensorInfo(p + "attention.wv.weight", [config.KvDim, config.Dim], layer.Wv.Length, "F32", layer.Wv.Length * 4L));
            list.Add(new TensorInfo(p + "attention.wo.weight", [config.Dim, config.QDim], layer.Wo.Length, "F32", layer.Wo.Length * 4L));
            list.Add(new TensorInfo(p + "ffn_norm.weight", [config.Dim], layer.FeedForwardNorm.Length, "F32", layer.FeedForwardNorm.Length * 4L));
            list.Add(new TensorInfo(p + "feed_forward.w1.weight", [config.HiddenDim, config.Dim], layer.W1.Length, "F32", layer.W1.Length * 4L));
            list.Add(new TensorInfo(p + "feed_forward.w2.weight", [config.Dim, config.HiddenDim], layer.W2.Length, "F32", layer.W2.Length * 4L));
            list.Add(new TensorInfo(p + "feed_forward.w3.weight", [config.HiddenDim, config.Dim], layer.W3.Length, "F32", layer.W3.Length * 4L));
        }
        list.Add(new TensorInfo("norm.weight", [config.Dim], FinalNorm.Length, "F32", FinalNorm.Length * 4L));
        if (!ReferenceEquals(Classifier, TokenEmbedding))
        {
            list.Add(new TensorInfo("output.weight", [config.VocabSize, config.Dim], Classifier.Length, "F32", Classifier.Length * 4L));
        }
        return list;
    }
}

/// <summary>
/// A tensor's name and shape, for display. ElementCount is the actual array length (checked against the shape).
/// StoredBytes is the size in the model file (e.g. 2 bytes per element for bf16).
/// </summary>
public sealed record TensorInfo(string Name, int[] Shape, long ElementCount, string StoredDType, long StoredBytes)
{
    public long ShapeElementCount
    {
        get
        {
            long n = 1;
            for (int i = 0; i < Shape.Length; i++) { n *= Shape[i]; }
            return n;
        }
    }
}
