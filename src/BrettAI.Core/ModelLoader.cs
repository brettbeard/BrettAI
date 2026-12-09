using BrettAI.Core.Config;
using BrettAI.Core.Tokenization;
using BrettAI.Core.Weights;

namespace BrettAI.Core;

/// <summary>Everything needed to run a model: its config, weights, tokenizer and stop tokens.</summary>
public sealed record LoadedModel(
    string Format,
    ModelConfig Config,
    TransformerWeights Weights,
    ITokenizer Tokenizer,
    IReadOnlySet<int> StopTokenIds,
    IReadOnlyList<TensorInfo> Tensors,
    IReadOnlyList<string> Notes,
    long FileSizeBytes,
    SamplingDefaults? RecommendedSampling = null);

/// <summary>
/// Picks the right reader for a model path.
///   * a .bin file  -> llama2.c checkpoint (TinyStories); tokenizer.bin from the same folder unless given
///   * a folder     -> Hugging Face Qwen3 (config.json + model.safetensors + tokenizer.json)
/// </summary>
public static class ModelLoader
{
    /// <summary>Default KV-cache size for Hugging Face models (see Qwen3ModelLoader.Load).</summary>
    public const int DefaultContextLength = 2048;

    /// <param name="contextLength">Qwen3 only: positions to allocate; 0 = DefaultContextLength. llama2.c files fix it in their header.</param>
    public static LoadedModel Load(string modelPath, string? tokenizerPath = null, int contextLength = 0)
    {
        if (File.Exists(modelPath) && modelPath.EndsWith(".bin", StringComparison.OrdinalIgnoreCase))
        {
            return LoadLlama2c(modelPath, tokenizerPath);
        }
        if (Directory.Exists(modelPath) && File.Exists(Path.Combine(modelPath, "config.json")))
        {
            return LoadQwen3(modelPath, tokenizerPath, contextLength > 0 ? contextLength : DefaultContextLength);
        }
        throw new ArgumentException(
            $"Don't know how to load '{modelPath}'. Expected a llama2.c .bin file or a Hugging Face model folder with config.json.");
    }

    private static LoadedModel LoadLlama2c(string modelPath, string? tokenizerPath)
    {
        Llama2cCheckpoint checkpoint = Llama2cCheckpointReader.Read(modelPath);

        // REFERENCE: run.c's default tokenizer path is "tokenizer.bin"; we look next to the model file.
        tokenizerPath ??= Path.Combine(Path.GetDirectoryName(Path.GetFullPath(modelPath)) ?? ".", "tokenizer.bin");
        Llama2cTokenizer tokenizer = Llama2cTokenizer.Load(tokenizerPath);
        if (tokenizer.VocabSize != checkpoint.Config.VocabSize)
        {
            throw new InvalidDataException(
                $"Tokenizer has {tokenizer.VocabSize} tokens but the model expects {checkpoint.Config.VocabSize}.");
        }

        // REFERENCE: run.c generate() stops when BOS (=1) is sampled: TinyStories separates stories with BOS.
        var stopTokens = new HashSet<int> { Llama2cTokenizer.BosId };
        return new LoadedModel(
            "llama2.c checkpoint (fp32)",
            checkpoint.Config,
            checkpoint.Weights,
            tokenizer,
            stopTokens,
            checkpoint.Weights.ListTensors(checkpoint.Config),
            [],
            checkpoint.FileSizeBytes);
    }

    private static LoadedModel LoadQwen3(string modelDirectory, string? tokenizerPath, int contextLength)
    {
        Qwen3Model model = Qwen3ModelLoader.Load(modelDirectory, contextLength);
        tokenizerPath ??= Path.Combine(modelDirectory, "tokenizer.json");
        ByteLevelBpeTokenizer tokenizer = ByteLevelBpeTokenizer.Load(tokenizerPath, model.Config.VocabSize);

        return new LoadedModel(
            "Hugging Face safetensors (weights converted to fp32 at load time)",
            model.Config,
            model.Weights,
            tokenizer,
            model.EosTokenIds,
            model.Tensors,
            model.Notes,
            model.FileSizeBytes,
            model.RecommendedSampling);
    }

    /// <summary>Loads only the tokenizer for a model path (fast: no weights). Used by `brettai tokenize`.</summary>
    public static ITokenizer LoadTokenizer(string modelPath, string? tokenizerPath = null)
    {
        if (Directory.Exists(modelPath))
        {
            ModelConfig config = Qwen3ModelLoader.ReadConfig(Path.Combine(modelPath, "config.json"), DefaultContextLength);
            return ByteLevelBpeTokenizer.Load(tokenizerPath ?? Path.Combine(modelPath, "tokenizer.json"), config.VocabSize);
        }
        tokenizerPath ??= Path.Combine(Path.GetDirectoryName(Path.GetFullPath(modelPath)) ?? ".", "tokenizer.bin");
        return Llama2cTokenizer.Load(tokenizerPath);
    }
}
