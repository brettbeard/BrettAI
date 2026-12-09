using BrettAI.Core.Config;

namespace BrettAI.Core.Model;

/// <summary>
/// Scratch buffers for one forward pass ("the current wave of activations").
///
/// CONCEPT: a forward pass processes ONE token. All intermediate vectors for that token live here and are
/// overwritten by the next token. Allocating them once up front keeps Forward() free of allocations and
/// lets you inspect every intermediate value in the debugger.
///
/// REFERENCE: llama2.c run.c struct RunState (x, xb, xb2, hb, hb2, q, att, logits).
/// </summary>
public sealed class RunState
{
    public RunState(ModelConfig config)
    {
        X = new float[config.Dim];
        Xb = new float[config.Dim];
        Xb2 = new float[config.Dim];
        AttentionOutput = new float[config.QDim];
        Q = new float[config.QDim];
        K = new float[config.KvDim];
        V = new float[config.KvDim];
        AttentionScores = new float[config.MaxSeqLen];
        Hb = new float[config.HiddenDim];
        Hb2 = new float[config.HiddenDim];
        Logits = new float[config.VocabSize];
    }

    // x: [Dim] = the hidden state ("residual stream") of the current token. Each layer adds its contribution to it.
    public float[] X { get; }

    // xb: [Dim] = normalized copy of x, the input to attention or the feed-forward block; also reused for the FFN output
    public float[] Xb { get; }

    // xb2: [Dim] = attention block output after the wo projection, before it's added back into x
    public float[] Xb2 { get; }

    // attentionOutput: [QDim] = the weighted sum of values for every query head, concatenated
    // (run.c reuses xb for this because QDim == Dim there; a separate buffer keeps it clear and handles QDim != Dim)
    public float[] AttentionOutput { get; }

    // q: [QDim] = the query vector for the current token, all heads concatenated
    public float[] Q { get; }

    // k: [KvDim] = the key vector for the current token, all KV heads (copied into the KV cache once ready)
    public float[] K { get; }

    // v: [KvDim] = the value vector for the current token, all KV heads (copied into the KV cache)
    public float[] V { get; }

    // attentionScores: [MaxSeqLen] = for the head being processed: score of the current token against
    // each earlier position, then (after softmax) how much attention it pays to each position.
    // run.c keeps one row per head because it can run heads in parallel; we do heads one at a time.
    public float[] AttentionScores { get; }

    // hb: [HiddenDim] = feed-forward gate branch, silu(w1·x), then gate * up
    public float[] Hb { get; }

    // hb2: [HiddenDim] = feed-forward up branch, w3·x
    public float[] Hb2 { get; }

    // logits: [VocabSize] = one score per vocabulary token; higher means "more likely to come next"
    public float[] Logits { get; }
}
