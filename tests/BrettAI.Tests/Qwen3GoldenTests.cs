using System.Text.Json;
using BrettAI.Core;
using BrettAI.Core.Generation;
using BrettAI.Core.Model;
using BrettAI.Core.Primitives;
using BrettAI.Core.Tokenization;
using Xunit.Abstractions;

namespace BrettAI.Tests;

/// <summary>
/// Qwen3-0.6B vs Hugging Face transformers (fp32, eager attention). Golden files: tests/golden/qwen3/*.json,
/// written by `tools/reference_qwen3.py generate`. For each prompt:
///   * the input token ids must be identical,
///   * the logits of the first generation steps must agree within LogitTolerance,
///   * the greedy continuation must be identical for at least MinMatchingTokens tokens (all 60 are checked and
///     the first divergence, if any, is reported).
///
/// WHY A TOLERANCE: both engines compute in fp32 from the same bf16 weights (the conversion is exact), but they
/// add numbers in a different order. PyTorch's matrix multiply splits each dot product into blocks and uses SIMD
/// lanes and fused multiply-add; BrettAI adds left to right. Float addition isn't associative, so each dot
/// product can differ in the last bits (~1e-7 relative), and 28 layers accumulate that into small logit
/// differences. A real bug (wrong RoPE pairing, a missing norm) gives differences of 1 or more, not 1e-3.
/// </summary>
public class Qwen3GoldenTests(ITestOutputHelper output)
{
    private const float LogitTolerance = 2e-3f;
    private const int MinMatchingTokens = 50;

    private static readonly Lazy<LoadedModel> Model = new(() => ModelLoader.Load(TestPaths.Model("Qwen3-0.6B"), contextLength: 256));

    [RequiresModelFilesFact("Qwen3-0.6B/model.safetensors")]
    public void RawPrompt_MatchesTransformers() => AssertMatchesGolden("qwen3/raw_once_upon.json");

    [RequiresModelFilesFact("Qwen3-0.6B/model.safetensors")]
    public void ChatNoThink_MatchesTransformers() => AssertMatchesGolden("qwen3/chat_nothink.json");

    [RequiresModelFilesFact("Qwen3-0.6B/model.safetensors")]
    public void ChatThinking_MatchesTransformers() => AssertMatchesGolden("qwen3/chat_think.json");

    [RequiresModelFilesFact("Qwen3-0.6B/model.safetensors")]
    public void ChatSystemPromptWithEmoji_MatchesTransformers() => AssertMatchesGolden("qwen3/chat_system_nothink.json");

    private void AssertMatchesGolden(string goldenFile)
    {
        // Parallel MatVec doesn't change results (each row is summed in the same order), it only makes this faster.
        TensorMath.ThreadCount = Environment.ProcessorCount;

        JsonElement golden = TestPaths.ReadJson(TestPaths.GoldenFile(goldenFile));
        LoadedModel model = Model.Value;
        var tokenizer = (ByteLevelBpeTokenizer)model.Tokenizer;

        // 1. Prompt text: our chat template must render the same string, and our tokenizer the same ids.
        string promptText = golden.GetProperty("prompt_text").GetString()!;
        if (golden.GetProperty("chat").GetBoolean())
        {
            var messages = new List<ChatMessage>();
            if (golden.GetProperty("system").ValueKind == JsonValueKind.String)
            {
                messages.Add(new ChatMessage("system", golden.GetProperty("system").GetString()!));
            }
            messages.Add(new ChatMessage("user", golden.GetProperty("user_prompt").GetString()!));
            bool thinking = !golden.GetProperty("no_think").GetBoolean();
            Assert.Equal(promptText, ChatTemplate.Render(messages, addGenerationPrompt: true, enableThinking: thinking));
        }
        int[] inputIds = tokenizer.Encode(promptText);
        Assert.Equal(TestPaths.ReadIntArray(golden.GetProperty("input_ids")), inputIds);

        // 2. Greedy generation, keeping copies of the first few logits vectors.
        int[] expectedGenerated = TestPaths.ReadIntArray(golden.GetProperty("generated_ids"));
        JsonElement expectedLogits = golden.GetProperty("logits");
        int logitSteps = expectedLogits.GetArrayLength();

        var transformer = new Transformer(model.Config, model.Weights);
        float[] logits = [];
        for (int pos = 0; pos < inputIds.Length; pos++)
        {
            logits = transformer.Forward(inputIds[pos], pos);   // prefill
        }

        var generated = new List<int>();
        var savedLogits = new List<float[]>();
        int position = inputIds.Length;
        while (generated.Count < expectedGenerated.Length)
        {
            if (savedLogits.Count < logitSteps)
            {
                savedLogits.Add((float[])logits.Clone());
            }
            int next = TensorMath.ArgMax(logits);
            generated.Add(next);
            if (model.StopTokenIds.Contains(next))
            {
                break; // Hugging Face's output also ends with the stop token
            }
            logits = transformer.Forward(next, position);
            position++;
        }

        // 3. Logits within tolerance.
        float worst = 0;
        for (int step = 0; step < Math.Min(logitSteps, savedLogits.Count); step++)
        {
            JsonElement entry = expectedLogits[step];
            worst = Math.Max(worst, MaxDifference(savedLogits[step], entry.GetProperty("top_ids"), entry.GetProperty("top_logits")));
            worst = Math.Max(worst, MaxDifference(savedLogits[step], entry.GetProperty("sample_ids"), entry.GetProperty("sample_logits")));
        }
        output.WriteLine($"{goldenFile}: max |logit difference| over {savedLogits.Count} steps = {worst:E2}");
        Assert.True(worst <= LogitTolerance, $"{goldenFile}: logits differ by up to {worst:E2} (tolerance {LogitTolerance:E0}).");

        // 4. Greedy tokens identical.
        int matching = 0;
        while (matching < Math.Min(expectedGenerated.Length, generated.Count) && expectedGenerated[matching] == generated[matching])
        {
            matching++;
        }
        output.WriteLine($"{goldenFile}: {matching} of {expectedGenerated.Length} generated tokens identical");
        output.WriteLine("BrettAI: " + tokenizer.Decode(generated));
        Assert.True(matching >= Math.Min(MinMatchingTokens, expectedGenerated.Length),
            $"{goldenFile}: only the first {matching} generated tokens match (need {MinMatchingTokens}).\n" +
            $"expected: {tokenizer.Decode(expectedGenerated)}\nactual:   {tokenizer.Decode(generated)}");
        if (matching == expectedGenerated.Length)
        {
            Assert.Equal(golden.GetProperty("generated_text").GetString(), tokenizer.Decode(generated));
        }
    }

    private static float MaxDifference(float[] actual, JsonElement ids, JsonElement values)
    {
        float worst = 0;
        for (int i = 0; i < ids.GetArrayLength(); i++)
        {
            float diff = MathF.Abs(actual[ids[i].GetInt32()] - values[i].GetSingle());
            worst = Math.Max(worst, diff);
        }
        return worst;
    }
}
