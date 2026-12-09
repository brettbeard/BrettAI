using System.Text.Json;
using BrettAI.Core;
using BrettAI.Core.Generation;
using BrettAI.Core.Model;
using BrettAI.Core.Sampling;

namespace BrettAI.Tests;

/// <summary>
/// End-to-end: BrettAI must produce exactly the same token ids as llama2.c's run.c.
/// The golden files are created by tools/llama2c/make_golden.ps1 (see docs/VERIFYING.md).
/// Skipped automatically when the models aren't downloaded.
/// </summary>
public class Llama2cGoldenTests
{
    [RequiresModelFilesFact("stories15M.bin", "tokenizer.bin")]
    public void Stories15M_Greedy_MatchesLlama2c() => AssertMatchesGolden("llama2c/stories15M_greedy.json");

    [RequiresModelFilesFact("stories15M.bin", "tokenizer.bin")]
    public void Stories15M_GreedyEmptyPrompt_MatchesLlama2c() => AssertMatchesGolden("llama2c/stories15M_greedy_empty.json");

    [RequiresModelFilesFact("stories15M.bin", "tokenizer.bin")]
    public void Stories15M_TopPSampling_Seed42_MatchesLlama2c() => AssertMatchesGolden("llama2c/stories15M_topp_seed42.json");

    [RequiresModelFilesFact("stories15M.bin", "tokenizer.bin")]
    public void Stories15M_PlainSampling_Seed7_MatchesLlama2c() => AssertMatchesGolden("llama2c/stories15M_mult_seed7.json");

    [RequiresModelFilesFact("stories42M.bin", "tokenizer.bin")]
    public void Stories42M_Greedy_MatchesLlama2c() => AssertMatchesGolden("llama2c/stories42M_greedy.json");

    [RequiresModelFilesFact("stories110M.bin", "tokenizer.bin")]
    public void Stories110M_Greedy_MatchesLlama2c() => AssertMatchesGolden("llama2c/stories110M_greedy.json");

    private static void AssertMatchesGolden(string goldenFile)
    {
        JsonElement golden = TestPaths.ReadJson(TestPaths.GoldenFile(goldenFile));
        string modelPath = Path.Combine(TestPaths.RepoRoot, golden.GetProperty("model").GetString()!);
        string prompt = golden.GetProperty("prompt").GetString()!;
        int steps = golden.GetProperty("steps").GetInt32();
        float temperature = golden.GetProperty("temperature").GetSingle();
        float topP = golden.GetProperty("topp").GetSingle();
        ulong seed = golden.GetProperty("seed").GetUInt64();
        int[] expectedTokens = TestPaths.ReadIntArray(golden.GetProperty("tokens"));

        LoadedModel model = ModelLoader.Load(modelPath, TestPaths.Model("tokenizer.bin"));
        var generator = new Generator(
            new Transformer(model.Config, model.Weights),
            model.Tokenizer,
            new Sampler(model.Config.VocabSize, temperature, topP, seed));

        GenerationResult result = generator.Generate(prompt, new GenerationOptions { Steps = steps, StopTokenIds = model.StopTokenIds });

        Assert.Equal(TestPaths.ReadIntArray(golden.GetProperty("prompt_tokens")), result.PromptTokens);
        int[] actual = result.Tokens.ToArray();
        int firstDifference = FirstDifference(expectedTokens, actual);
        Assert.True(firstDifference == -1,
            $"{goldenFile}: token sequences differ at index {firstDifference} " +
            $"(expected {Describe(expectedTokens, firstDifference)}, got {Describe(actual, firstDifference)}; " +
            $"lengths {expectedTokens.Length} vs {actual.Length}).");
    }

    private static int FirstDifference(int[] a, int[] b)
    {
        int n = Math.Min(a.Length, b.Length);
        for (int i = 0; i < n; i++)
        {
            if (a[i] != b[i]) return i;
        }
        return a.Length == b.Length ? -1 : n;
    }

    private static string Describe(int[] tokens, int index) => index >= 0 && index < tokens.Length ? tokens[index].ToString() : "end";
}
