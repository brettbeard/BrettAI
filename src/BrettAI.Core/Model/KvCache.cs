using BrettAI.Core.Config;

namespace BrettAI.Core.Model;

/// <summary>
/// The KV cache: every key and value vector the model has computed so far, for every layer.
///
/// CONCEPT: to produce token number N, attention needs the keys and values of ALL tokens 0..N. Those
/// don't change once computed (a token's key at layer L depends only on that token and the ones before it).
/// Without a cache we would re-run the whole forward pass over the entire sequence for every new token,
/// which is quadratic work. With the cache, each step computes keys/values for ONE new token, stores them
/// here, and reads the older ones back. This is the single most important optimization in LLM inference,
/// and it's also why generation is a token-by-token loop.
///
/// Memory: NLayers * MaxSeqLen * KvDim floats, twice (keys and values).
/// REFERENCE: llama2.c run.c RunState key_cache / value_cache: (layer, seq_len, kv_dim).
/// </summary>
public sealed class KvCache
{
    private readonly int kvDim;

    // keys[layer]: [MaxSeqLen, KvDim] = the key vector (all KV heads) of every position seen so far
    private readonly float[][] keys;

    // values[layer]: [MaxSeqLen, KvDim] = the value vector (all KV heads) of every position seen so far
    private readonly float[][] values;

    public KvCache(ModelConfig config)
    {
        kvDim = config.KvDim;
        MaxSeqLen = config.MaxSeqLen;
        keys = new float[config.NLayers][];
        values = new float[config.NLayers][];
        for (int l = 0; l < config.NLayers; l++)
        {
            keys[l] = new float[config.MaxSeqLen * kvDim];
            values[l] = new float[config.MaxSeqLen * kvDim];
        }
    }

    public int MaxSeqLen { get; }

    /// <summary>[KvDim] the stored key vector for this layer and position (all KV heads).</summary>
    public Span<float> Key(int layer, int pos) => keys[layer].AsSpan(pos * kvDim, kvDim);

    /// <summary>[KvDim] the stored value vector for this layer and position (all KV heads).</summary>
    public Span<float> Value(int layer, int pos) => values[layer].AsSpan(pos * kvDim, kvDim);

    /// <summary>[headDim] one KV head's slice of the stored key.</summary>
    public ReadOnlySpan<float> KeyHead(int layer, int pos, int kvHead, int headDim) =>
        keys[layer].AsSpan(pos * kvDim + kvHead * headDim, headDim);

    /// <summary>[headDim] one KV head's slice of the stored value.</summary>
    public ReadOnlySpan<float> ValueHead(int layer, int pos, int kvHead, int headDim) =>
        values[layer].AsSpan(pos * kvDim + kvHead * headDim, headDim);
}
