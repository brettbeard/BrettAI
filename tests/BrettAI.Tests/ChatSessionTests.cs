using System.Text.Json;
using BrettAI.Core;
using BrettAI.Core.Generation;
using BrettAI.Core.Model;
using BrettAI.Core.Primitives;
using BrettAI.Core.Sampling;
using BrettAI.Core.Tokenization;

namespace BrettAI.Tests;

public class ChatSessionTests
{
    private static readonly Lazy<LoadedModel> Model = new(() => ModelLoader.Load(TestPaths.Model("Qwen3-0.6B"), contextLength: 256));

    [Fact]
    public void LongestCommonPrefix_CountsLeadingMatches()
    {
        Assert.Equal(0, ChatSession.LongestCommonPrefix([], [1, 2]));
        Assert.Equal(2, ChatSession.LongestCommonPrefix([1, 2, 3], [1, 2, 4, 5]));
        Assert.Equal(3, ChatSession.LongestCommonPrefix([1, 2, 3], [1, 2, 3, 4]));
        Assert.Equal(0, ChatSession.LongestCommonPrefix([9, 2], [1, 2]));
    }

    /// <summary>
    /// Two turns through ChatSession (the second reuses the KV cache from the first) must produce exactly what
    /// Hugging Face produces when it reads the whole two-turn conversation from scratch.
    /// Golden file: tools/reference_qwen3.py generate --name chat_multiturn --chat --no-think --history ...
    /// </summary>
    [RequiresModelFilesFact("Qwen3-0.6B/model.safetensors")]
    public void SecondTurn_WithKvCacheReuse_MatchesTransformersReadingTheWholeConversation()
    {
        JsonElement golden = TestPaths.ReadJson(TestPaths.GoldenFile("qwen3/chat_multiturn.json"));
        JsonElement firstUser = golden.GetProperty("history")[0];
        JsonElement firstAnswer = golden.GetProperty("history")[1];
        ChatSession session = NewGreedySession(Model.Value.Config, enableThinking: false);

        // Turn 1: our own greedy answer is what the golden history contains.
        ChatTurnResult first = session.Reply(firstUser.GetProperty("content").GetString()!, null, 0, CancellationToken.None);
        Assert.Equal(ChatStopReason.StopToken, first.StopReason);
        Assert.Equal(firstAnswer.GetProperty("content").GetString(), first.AnswerText);
        Assert.Equal(0, first.ReusedTokens);

        // Turn 2: same prompt tokens as HF, a reused prefix, and the same greedy answer.
        string question = golden.GetProperty("user_prompt").GetString()!;
        Assert.Equal(golden.GetProperty("prompt_text").GetString(), session.RenderPrompt(question));
        ChatTurnResult second = session.Reply(question, null, 0, CancellationToken.None);

        Assert.Equal(golden.GetProperty("input_ids").GetArrayLength(), second.PromptTokens);
        Assert.True(second.ReusedTokens > 0, "expected part of the first turn to be reused from the KV cache");
        int[] expected = TestPaths.ReadIntArray(golden.GetProperty("generated_ids"));
        Assert.Equal(expected[..^1], second.GeneratedTokenIds);          // HF's list ends with <|im_end|>
        Assert.Equal(4, session.History.Count);
    }

    [RequiresModelFilesFact("Qwen3-0.6B/model.safetensors")]
    public void Cancel_StopsTheAnswer_AndKeepsTheConversationUsable()
    {
        ChatSession session = NewGreedySession(Model.Value.Config, enableThinking: false);
        using var cancellation = new CancellationTokenSource();

        // Cancel as soon as the first token arrives, like Ctrl+C during streaming.
        ChatTurnResult cancelled = session.Reply("Count from 1 to 20.", (_, _) => cancellation.Cancel(), 0, cancellation.Token);
        Assert.Equal(ChatStopReason.Cancelled, cancelled.StopReason);
        Assert.Single(cancelled.GeneratedTokenIds);
        Assert.Equal(2, session.History.Count);

        ChatTurnResult next = session.Reply("Now count from 1 to 20, please.", null, 5, CancellationToken.None);
        Assert.Equal(ChatStopReason.MaxTokens, next.StopReason);
        Assert.Equal(5, next.GeneratedTokenIds.Count);
    }

    [RequiresModelFilesFact("Qwen3-0.6B/model.safetensors")]
    public void SmallContext_StopsWhenFull_ThenRefusesTheNextTurn()
    {
        // Same weights, but a KV cache of only 30 positions. The prompt alone is 23 tokens.
        ChatSession session = NewGreedySession(Model.Value.Config with { MaxSeqLen = 30 }, enableThinking: false);

        ChatTurnResult result = session.Reply("Tell me a long story about a dragon.", null, 0, CancellationToken.None);
        Assert.Equal(ChatStopReason.ContextFull, result.StopReason);
        Assert.Equal(30, session.CachedTokenCount);

        Assert.Throws<ContextFullException>(() => session.Reply("Go on.", null, 0, CancellationToken.None));

        session.Clear();
        Assert.Equal(0, session.CachedTokenCount);
        Assert.Empty(session.History);
    }

    [RequiresModelFilesFact("Qwen3-0.6B/model.safetensors")]
    public void CancelWhileThinking_StoresAnEmptyAnswer()
    {
        ChatSession session = NewGreedySession(Model.Value.Config, enableThinking: true);
        ChatTurnResult result = session.Reply("What is 12 times 7?", null, 3, CancellationToken.None);  // stops inside <think>
        Assert.Equal(ChatStopReason.MaxTokens, result.StopReason);
        Assert.Equal("", session.History[1].Content);
    }

    private static ChatSession NewGreedySession(BrettAI.Core.Config.ModelConfig config, bool enableThinking)
    {
        TensorMath.ThreadCount = Environment.ProcessorCount;
        LoadedModel model = Model.Value;
        var transformer = new Transformer(config, model.Weights);
        var sampler = new Sampler(config.VocabSize, temperature: 0f, topP: 0.9f, seed: 1);
        return new ChatSession(transformer, (ByteLevelBpeTokenizer)model.Tokenizer, sampler, model.StopTokenIds, null, enableThinking);
    }
}
