using BrettAI.Core.Weights;

namespace BrettAI.Tests;

/// <summary>Writes tiny hand-made checkpoints so the reader can be tested without downloading a model.</summary>
public class Llama2cCheckpointReaderTests
{
    // dim 4, hidden 6, 2 layers, 2 heads, 2 kv heads, vocab 5, seq_len 3 -> head_size 2
    private const int Dim = 4, Hidden = 6, Layers = 2, Heads = 2, KvHeads = 2, Vocab = 5, SeqLen = 3;

    [Fact]
    public void SharedClassifier_UsesTheEmbeddingArray()
    {
        string path = WriteCheckpoint(sharedClassifier: true);
        try
        {
            Llama2cCheckpoint checkpoint = Llama2cCheckpointReader.Read(path);
            Assert.True(checkpoint.Config.SharedClassifier);
            Assert.Same(checkpoint.Weights.TokenEmbedding, checkpoint.Weights.Classifier);
            AssertLayout(checkpoint);
        }
        finally { File.Delete(path); }
    }

    [Fact]
    public void NegativeVocabSize_MeansSeparateClassifier()
    {
        string path = WriteCheckpoint(sharedClassifier: false);
        try
        {
            Llama2cCheckpoint checkpoint = Llama2cCheckpointReader.Read(path);
            Assert.False(checkpoint.Config.SharedClassifier);
            Assert.Equal(Vocab, checkpoint.Config.VocabSize);
            Assert.NotSame(checkpoint.Weights.TokenEmbedding, checkpoint.Weights.Classifier);
            Assert.Equal(-1f, checkpoint.Weights.Classifier[0]); // the marker value written for wcls
            AssertLayout(checkpoint);
        }
        finally { File.Delete(path); }
    }

    [Fact]
    public void TruncatedFile_Throws()
    {
        string path = WriteCheckpoint(sharedClassifier: true, extraBytes: 4);
        try
        {
            Assert.Throws<InvalidDataException>(() => Llama2cCheckpointReader.Read(path));
        }
        finally { File.Delete(path); }
    }

    private static void AssertLayout(Llama2cCheckpoint checkpoint)
    {
        Assert.Equal(Dim / Heads, checkpoint.Config.HeadDim);
        Assert.Equal(10000f, checkpoint.Config.RopeTheta);
        Assert.Equal(1e-5f, checkpoint.Config.NormEpsilon);

        // Each weight type was filled with (typeNumber * 100 + layer), so a mix-up of order or layer shows up.
        Assert.Equal(1f, checkpoint.Weights.TokenEmbedding[0]);
        for (int l = 0; l < Layers; l++)
        {
            LayerWeights layer = checkpoint.Weights.Layers[l];
            Assert.Equal(200 + l, layer.AttentionNorm[0]);
            Assert.Equal(300 + l, layer.Wq[0]);
            Assert.Equal(400 + l, layer.Wk[0]);
            Assert.Equal(500 + l, layer.Wv[0]);
            Assert.Equal(600 + l, layer.Wo[0]);
            Assert.Equal(700 + l, layer.FeedForwardNorm[0]);
            Assert.Equal(800 + l, layer.W1[0]);
            Assert.Equal(900 + l, layer.W2[0]);
            Assert.Equal(1000 + l, layer.W3[0]);
        }
        Assert.Equal(1100f, checkpoint.Weights.FinalNorm[0]);
    }

    private static string WriteCheckpoint(bool sharedClassifier, int extraBytes = 0)
    {
        string path = Path.GetTempFileName();
        using var writer = new BinaryWriter(File.Create(path));
        int[] header = [Dim, Hidden, Layers, Heads, KvHeads, sharedClassifier ? Vocab : -Vocab, SeqLen];
        foreach (int value in header) writer.Write(value);

        void Block(float value, int count) { for (int i = 0; i < count; i++) writer.Write(value); }
        void PerLayer(int type, int count) { for (int l = 0; l < Layers; l++) Block(type * 100 + l, count); }

        int headSize = Dim / Heads, kvDim = KvHeads * headSize;
        Block(1f, Vocab * Dim);                // token embedding
        PerLayer(2, Dim);                      // rms_att_weight
        PerLayer(3, Dim * Dim);                // wq
        PerLayer(4, kvDim * Dim);              // wk
        PerLayer(5, kvDim * Dim);              // wv
        PerLayer(6, Dim * Dim);                // wo
        PerLayer(7, Dim);                      // rms_ffn_weight
        PerLayer(8, Hidden * Dim);             // w1
        PerLayer(9, Dim * Hidden);             // w2
        PerLayer(10, Hidden * Dim);            // w3
        Block(1100f, Dim);                     // rms_final_weight
        Block(0f, SeqLen * headSize / 2 * 2);  // legacy freq_cis_real + freq_cis_imag
        if (!sharedClassifier) Block(-1f, Vocab * Dim);
        for (int i = 0; i < extraBytes; i++) writer.Write((byte)0);
        return path;
    }
}
