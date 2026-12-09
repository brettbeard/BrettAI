using BrettAI.Core.Config;

namespace BrettAI.Core.Weights;

/// <summary>The result of reading a llama2.c checkpoint.</summary>
public sealed record Llama2cCheckpoint(ModelConfig Config, TransformerWeights Weights, long FileSizeBytes, long SkippedLegacyRopeBytes);

/// <summary>
/// Reads Andrej Karpathy's llama2.c checkpoint format (stories15M.bin, stories42M.bin, stories110M.bin).
///
/// CONCEPT: the file is about as simple as a model file can be:
///
///   offset 0    : 7 x int32 header  [dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, seq_len]
///   offset 28   : fp32 weights, back to back, in a fixed order (no names, no padding):
///                   token_embedding_table   [vocab_size, dim]
///                   rms_att_weight          [n_layers, dim]
///                   wq                      [n_layers, dim, dim]           (as [n_layers][out=n_heads*head_size][in=dim])
///                   wk                      [n_layers, kv_dim, dim]
///                   wv                      [n_layers, kv_dim, dim]
///                   wo                      [n_layers, dim, dim]
///                   rms_ffn_weight          [n_layers, dim]
///                   w1                      [n_layers, hidden_dim, dim]
///                   w2                      [n_layers, dim, hidden_dim]
///                   w3                      [n_layers, hidden_dim, dim]
///                   rms_final_weight        [dim]
///                   freq_cis_real           [seq_len, head_size/2]   legacy, skipped (RoPE is computed on the fly)
///                   freq_cis_imag           [seq_len, head_size/2]   legacy, skipped
///                   wcls                    [vocab_size, dim]        ONLY if the classifier is not shared
///
/// Note the order: each weight type is stored for ALL layers before the next type starts. So we read
/// "wq for layer 0, wq for layer 1, ...", then "wk for layer 0, ...". We split them per layer for readability.
///
/// REFERENCE: llama2.c run.c, read_checkpoint() and memory_map_weights().
/// </summary>
public static class Llama2cCheckpointReader
{
    public static Llama2cCheckpoint Read(string path)
    {
        using FileStream stream = File.OpenRead(path);
        // BinaryReader reads little-endian, which is what llama2.c's export.py writes (and what x86/ARM PCs use).
        using var reader = new BinaryReader(stream);

        // ---- 1. Header: 7 int32 values ----
        int dim = reader.ReadInt32();
        int hiddenDim = reader.ReadInt32();
        int nLayers = reader.ReadInt32();
        int nHeads = reader.ReadInt32();
        int nKvHeads = reader.ReadInt32();
        int vocabSizeField = reader.ReadInt32();
        int seqLen = reader.ReadInt32();

        // REFERENCE: run.c read_checkpoint(): "negative vocab size is hacky way of signaling unshared weights".
        // Positive: the classifier reuses the token embedding table. Negative: a separate wcls follows at the end.
        bool sharedClassifier = vocabSizeField > 0;
        int vocabSize = Math.Abs(vocabSizeField);

        var config = new ModelConfig
        {
            Dim = dim,
            HiddenDim = hiddenDim,
            NLayers = nLayers,
            NHeads = nHeads,
            NKvHeads = nKvHeads,
            // REFERENCE: run.c memory_map_weights(): head_size = dim / n_heads (not stored in the file).
            HeadDim = dim / nHeads,
            VocabSize = vocabSize,
            MaxSeqLen = seqLen,
            // REFERENCE: run.c forward() hard-codes powf(10000.0f, ...) for RoPE.
            RopeTheta = 10000.0f,
            // REFERENCE: run.c rmsnorm() hard-codes ss += 1e-5f.
            NormEpsilon = 1e-5f,
            SharedClassifier = sharedClassifier,
            // REFERENCE: run.c forward() rotates adjacent pairs (vec[i], vec[i+1]).
            RopeStyle = RopeStyle.Interleaved,
            UseQkNorm = false,
            Architecture = "llama2.c",
        };

        // ---- 2. Weights, in file order ----
        float[] tokenEmbedding = ReadFloats(reader, (long)vocabSize * dim);

        float[][] attentionNorm = ReadPerLayer(reader, nLayers, dim);
        float[][] wq = ReadPerLayer(reader, nLayers, config.QDim * dim);
        float[][] wk = ReadPerLayer(reader, nLayers, config.KvDim * dim);
        float[][] wv = ReadPerLayer(reader, nLayers, config.KvDim * dim);
        float[][] wo = ReadPerLayer(reader, nLayers, dim * config.QDim);
        float[][] feedForwardNorm = ReadPerLayer(reader, nLayers, dim);
        float[][] w1 = ReadPerLayer(reader, nLayers, hiddenDim * dim);
        float[][] w2 = ReadPerLayer(reader, nLayers, dim * hiddenDim);
        float[][] w3 = ReadPerLayer(reader, nLayers, hiddenDim * dim);

        float[] finalNorm = ReadFloats(reader, dim);

        // REFERENCE: run.c memory_map_weights(): "skip what used to be freq_cis_real / freq_cis_imag (for RoPE)".
        // Old exports stored precomputed RoPE sines/cosines here. run.c ignores them and computes RoPE itself.
        long legacyRopeFloats = 2L * seqLen * (config.HeadDim / 2);
        long skippedBytes = legacyRopeFloats * sizeof(float);
        stream.Seek(skippedBytes, SeekOrigin.Current);

        float[] classifier = sharedClassifier
            ? tokenEmbedding                                   // same array object: "tied" weights
            : ReadFloats(reader, (long)vocabSize * dim);

        // ---- 3. Sanity check: we must have consumed exactly the whole file ----
        // A mismatch means the header was misread or the format assumption is wrong. Fail loudly instead of
        // running with garbage weights.
        if (stream.Position != stream.Length)
        {
            throw new InvalidDataException(
                $"Checkpoint '{path}': read {stream.Position} bytes but the file has {stream.Length}. " +
                "The header doesn't match the weight layout.");
        }

        var layers = new LayerWeights[nLayers];
        for (int l = 0; l < nLayers; l++)
        {
            layers[l] = new LayerWeights
            {
                AttentionNorm = attentionNorm[l],
                Wq = wq[l],
                Wk = wk[l],
                Wv = wv[l],
                Wo = wo[l],
                FeedForwardNorm = feedForwardNorm[l],
                W1 = w1[l],
                W2 = w2[l],
                W3 = w3[l],
            };
        }

        var weights = new TransformerWeights
        {
            TokenEmbedding = tokenEmbedding,
            Layers = layers,
            FinalNorm = finalNorm,
            Classifier = classifier,
        };
        return new Llama2cCheckpoint(config, weights, stream.Length, skippedBytes);
    }

    /// <summary>Reads one weight type for every layer: nLayers consecutive blocks of floatsPerLayer floats.</summary>
    private static float[][] ReadPerLayer(BinaryReader reader, int nLayers, int floatsPerLayer)
    {
        var result = new float[nLayers][];
        for (int l = 0; l < nLayers; l++)
        {
            result[l] = ReadFloats(reader, floatsPerLayer);
        }
        return result;
    }

    /// <summary>Reads count little-endian fp32 values.</summary>
    private static float[] ReadFloats(BinaryReader reader, long count)
    {
        var values = new float[count];
        // Read the raw bytes in one go and copy them into the float array. Buffer.BlockCopy copies bytes as-is,
        // so this is the same as calling reader.ReadSingle() count times, just much faster for 100M+ values.
        byte[] bytes = reader.ReadBytes(checked((int)(count * sizeof(float))));
        if (bytes.Length != count * sizeof(float))
        {
            throw new EndOfStreamException("Checkpoint file ended in the middle of a weight tensor.");
        }
        Buffer.BlockCopy(bytes, 0, values, 0, bytes.Length);
        return values;
    }
}
