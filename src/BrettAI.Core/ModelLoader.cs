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
    long FileSizeBytes);

/// <summary>
/// Picks the right reader for a model path.
///   * a .bin file  -> llama2.c checkpoint (TinyStories), tokenizer.bin from the same folder unless given
/// </summary>
public static class ModelLoader
{
    public static LoadedModel Load(string modelPath, string? tokenizerPath = null)
    {
        if (File.Exists(modelPath) && modelPath.EndsWith(".bin", StringComparison.OrdinalIgnoreCase))
        {
            return LoadLlama2c(modelPath, tokenizerPath);
        }
        throw new ArgumentException($"Don't know how to load '{modelPath}'. Expected a llama2.c .bin file.");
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
            checkpoint.FileSizeBytes);
    }
}
