namespace BrettAI.Core.Config;

/// <summary>
/// The hyperparameters of a transformer: its "blueprint".
///
/// CONCEPT: the weights are just big arrays of numbers. The config says how to slice them up:
/// how wide each token's vector is (Dim), how many layers to run, how many attention heads,
/// and so on. Every value here is read from the model files by a loader; nothing is hard-coded.
///
/// REFERENCE: llama2.c run.c, struct Config (dim, hidden_dim, n_layers, n_heads, n_kv_heads,
/// vocab_size, seq_len). HeadDim, RopeTheta and NormEpsilon are not in llama2.c's header (it
/// computes or hard-codes them), so the llama2.c reader fills them in with run.c's values.
/// </summary>
public sealed record ModelConfig
{
    /// <summary>Width of the hidden state: every token is represented by a vector of this many floats. ("hidden_size" in Hugging Face.)</summary>
    public required int Dim { get; init; }

    /// <summary>Width of the feed-forward network's inner layer, usually several times Dim. ("intermediate_size".)</summary>
    public required int HiddenDim { get; init; }

    /// <summary>Number of transformer layers (blocks) stacked on top of each other.</summary>
    public required int NLayers { get; init; }

    /// <summary>Number of attention heads for queries.</summary>
    public required int NHeads { get; init; }

    /// <summary>
    /// Number of heads for keys and values. Equal to NHeads in classic multi-head attention.
    /// When smaller, several query heads share one key/value head (grouped-query attention, GQA).
    /// </summary>
    public required int NKvHeads { get; init; }

    /// <summary>Width of one attention head.</summary>
    public required int HeadDim { get; init; }

    /// <summary>Number of distinct tokens the model knows (rows in the embedding table, outputs of the classifier).</summary>
    public required int VocabSize { get; init; }

    /// <summary>Maximum number of positions we allocate room for in the KV cache.</summary>
    public required int MaxSeqLen { get; init; }

    /// <summary>Base of the RoPE rotation frequencies (10000 in the original RoPE paper and Llama-2).</summary>
    public required float RopeTheta { get; init; }

    /// <summary>Small number added inside RMSNorm's square root so we never divide by zero.</summary>
    public required float NormEpsilon { get; init; }

    /// <summary>True when the output classifier reuses the token embedding table ("tied embeddings").</summary>
    public required bool SharedClassifier { get; init; }

    // ---- Architecture switches: the real differences between Llama-2 (llama2.c) and Qwen3. ----

    /// <summary>
    /// Which elements of a head RoPE rotates together.
    /// QWEN3 DIFFERENCE: llama2.c pairs neighbours (0,1),(2,3)...; Hugging Face Qwen3 pairs i with i + headDim/2.
    /// </summary>
    public required RopeStyle RopeStyle { get; init; }

    /// <summary>
    /// QWEN3 DIFFERENCE: Qwen3 applies an RMSNorm to every query head and every key head (separate learned
    /// weights for q and k, shared across heads) right after the projections and before RoPE. Llama-2 doesn't.
    /// </summary>
    public required bool UseQkNorm { get; init; }

    /// <summary>A short name for display, e.g. "llama2.c" or "qwen3".</summary>
    public required string Architecture { get; init; }

    // ---- Derived sizes. Computed, never stored, so they can't disagree with the values above. ----

    /// <summary>Size of all query heads concatenated: NHeads * HeadDim.</summary>
    public int QDim => NHeads * HeadDim;

    /// <summary>Size of all key (or value) heads concatenated: NKvHeads * HeadDim.</summary>
    public int KvDim => NKvHeads * HeadDim;

    /// <summary>
    /// How many query heads share each key/value head. 1 for classic multi-head attention.
    /// REFERENCE: run.c forward(): kv_mul = n_heads / n_kv_heads.
    /// </summary>
    public int KvMul => NHeads / NKvHeads;
}

/// <summary>How RoPE groups a head's elements into 2-D pairs. See Rope.cs.</summary>
public enum RopeStyle
{
    /// <summary>Adjacent pairs: (0,1), (2,3), (4,5), ... As in Meta's original Llama code and llama2.c.</summary>
    Interleaved,

    /// <summary>First half with second half: (0, d/2), (1, d/2+1), ... As in Hugging Face's rotate_half(), used by Qwen3.</summary>
    HalfSplit,
}
