using System.Diagnostics;
using BrettAI.Core.Model;
using BrettAI.Core.Sampling;
using BrettAI.Core.Tokenization;

namespace BrettAI.Core.Generation;

/// <summary>Why an answer ended.</summary>
public enum ChatStopReason
{
    /// <summary>The model wrote &lt;|im_end|&gt; (or another stop token): a normal, finished answer.</summary>
    StopToken,
    /// <summary>The user pressed Ctrl+C.</summary>
    Cancelled,
    /// <summary>The per-answer token limit (--max-tokens) was reached.</summary>
    MaxTokens,
    /// <summary>The KV cache is full: the conversation no longer fits in the context window.</summary>
    ContextFull,
}

/// <summary>Numbers about one answer, for the stats line and the tests.</summary>
/// <param name="PromptTokens">length of the whole rendered conversation, in tokens</param>
/// <param name="ReusedTokens">how many of those were already in the KV cache and were NOT recomputed</param>
/// <param name="PrefilledTokens">how many prompt tokens were run through the model this turn</param>
/// <param name="GeneratedTokenIds">the answer's tokens (without the stop token)</param>
public sealed record ChatTurnResult(
    ChatStopReason StopReason,
    string AnswerText,
    int PromptTokens,
    int ReusedTokens,
    int PrefilledTokens,
    IReadOnlyList<int> GeneratedTokenIds,
    TimeSpan PrefillTime,
    TimeSpan GenerationTime)
{
    public double PrefillTokensPerSecond => PrefillTime.TotalSeconds > 0 ? PrefilledTokens / PrefillTime.TotalSeconds : 0;
    public double GenerationTokensPerSecond => GenerationTime.TotalSeconds > 0 ? GeneratedTokenIds.Count / GenerationTime.TotalSeconds : 0;
}

/// <summary>Thrown when the conversation (before the new answer) no longer fits in the context window.</summary>
public sealed class ContextFullException(int needed, int available)
    : Exception($"The conversation is {needed} tokens long, but the context window holds {available}. Use /clear to start over, or a larger --context.");

/// <summary>
/// A multi-turn conversation with a chat model.
///
/// CONCEPT: THE MODEL IS STATELESS. Transformer.Forward has no memory of earlier conversations: it only sees
/// the tokens it is given. A chat model "remembers" what was said only because, for every new question, the
/// ENTIRE conversation so far (system message, every question, every earlier answer) is rendered into one text
/// with ChatTemplate and fed in again. The model then continues that text with the next answer. Delete the
/// history and the model has never met you; edit an earlier answer and the model believes it said that.
///
/// KV-CACHE REUSE (an optimization that doesn't change any result): feeding the whole conversation in again
/// costs time, ~12 tokens/s here. But turn N's text starts with turn N-1's text, and the keys and values
/// computed for a position depend only on the tokens up to that position. So the KV cache entries for that
/// shared beginning (the prefix) are still exactly right. Each turn we:
///
///     1. render the whole conversation and tokenize it                      (the full, stateless prompt)
///     2. compare it with the tokens whose keys/values are already cached    (LongestCommonPrefix)
///     3. run Forward only for the tokens after the first difference         (prefill the new part)
///     4. generate the answer
///
/// The first difference is usually at the start of the previous answer: the template re-sends earlier answers
/// WITHOUT their &lt;think&gt; block (see ChatTemplate), and re-tokenizing the answer text can choose different
/// (equivalent) tokens than the model produced. Prefix matching handles both automatically: whatever differs is
/// simply recomputed. Positions after the prefix are overwritten as the new tokens are processed; attention at
/// position p only reads positions 0..p, so stale entries beyond that are never looked at.
///
/// REFERENCE: llama.cpp's server does the same "common prefix" reuse of its KV cache between requests.
/// </summary>
public sealed class ChatSession
{
    private readonly Transformer transformer;
    private readonly ByteLevelBpeTokenizer tokenizer;
    private readonly Sampler sampler;
    private readonly IReadOnlySet<int> stopTokenIds;
    private readonly string? systemMessage;
    private readonly bool enableThinking;

    // history: the conversation so far, oldest first (without the system message)
    private readonly List<ChatMessage> history = [];

    // cachedTokens[p] = the token whose keys and values are in the KV cache at position p
    private readonly List<int> cachedTokens = [];

    public ChatSession(
        Transformer transformer,
        ByteLevelBpeTokenizer tokenizer,
        Sampler sampler,
        IReadOnlySet<int> stopTokenIds,
        string? systemMessage,
        bool enableThinking)
    {
        this.transformer = transformer;
        this.tokenizer = tokenizer;
        this.sampler = sampler;
        this.stopTokenIds = stopTokenIds;
        this.systemMessage = systemMessage;
        this.enableThinking = enableThinking;
    }

    public ByteLevelBpeTokenizer Tokenizer => tokenizer;

    /// <summary>The conversation so far (user and assistant messages, oldest first).</summary>
    public IReadOnlyList<ChatMessage> History => history;

    /// <summary>How many positions of the KV cache hold valid keys/values for the current conversation.</summary>
    public int CachedTokenCount => cachedTokens.Count;

    /// <summary>The context window size (KV cache positions).</summary>
    public int ContextLength => transformer.Config.MaxSeqLen;

    /// <summary>
    /// Forgets the conversation. The model itself needs no reset (it has no state); we only forget which tokens
    /// are in the KV cache, so the next turn recomputes from position 0.
    /// </summary>
    public void Clear()
    {
        history.Clear();
        cachedTokens.Clear();
    }

    /// <summary>The exact text the model will see for the next answer, given a new user message.</summary>
    public string RenderPrompt(string userMessage)
    {
        return ChatTemplate.Render(BuildMessages(userMessage), addGenerationPrompt: true, enableThinking);
    }

    /// <summary>
    /// Adds the user's message, lets the model answer, adds the answer to the history.
    /// </summary>
    /// <param name="onToken">called for each generated token (id and UTF-8 bytes), for streaming output</param>
    /// <param name="maxTokens">answer length limit; 0 = until a stop token or the context window is full</param>
    /// <param name="cancellation">Ctrl+C: stops the answer after the current token</param>
    public ChatTurnResult Reply(string userMessage, Action<int, byte[]>? onToken, int maxTokens, CancellationToken cancellation)
    {
        // 1. The full conversation, rendered and tokenized from scratch (the stateless view).
        int[] promptTokens = tokenizer.Encode(RenderPrompt(userMessage));
        if (promptTokens.Length >= ContextLength)
        {
            throw new ContextFullException(promptTokens.Length, ContextLength);
        }

        // 2-3. Reuse the cached prefix, prefill the rest. The last logits are the prediction for the first answer token.
        var prefillClock = Stopwatch.StartNew();
        int reused = ReusablePrefixLength(promptTokens);
        cachedTokens.RemoveRange(reused, cachedTokens.Count - reused);
        float[] logits = [];
        for (int pos = reused; pos < promptTokens.Length; pos++)
        {
            logits = Feed(promptTokens[pos]);
        }
        prefillClock.Stop();

        // 4. Generate.
        var generationClock = Stopwatch.StartNew();
        var answerTokens = new List<int>();
        var thinking = new ThinkingTracker(tokenizer.GetAddedTokenId(ChatTemplate.ThinkStart), tokenizer.GetAddedTokenId(ChatTemplate.ThinkEnd));
        ChatStopReason reason = GenerateAnswer(logits, answerTokens, thinking, onToken, maxTokens, cancellation);
        generationClock.Stop();

        string answerText = AnswerTextForHistory(answerTokens, thinking, reason);
        history.Add(new ChatMessage("user", userMessage));
        history.Add(new ChatMessage("assistant", answerText));

        return new ChatTurnResult(reason, answerText, promptTokens.Length, reused, promptTokens.Length - reused,
            answerTokens, prefillClock.Elapsed, generationClock.Elapsed);
    }

    /// <summary>
    /// The sample → stop? → feed loop for one answer. Same logic as Generator, but it starts from logits that the
    /// prefill already produced and it ends at the answer's stop token rather than a step count.
    /// </summary>
    /// <param name="logits">[VocabSize] the prediction for the answer's first token</param>
    private ChatStopReason GenerateAnswer(
        float[] logits,
        List<int> answerTokens,
        ThinkingTracker thinking,
        Action<int, byte[]>? onToken,
        int maxTokens,
        CancellationToken cancellation)
    {
        int previous = cachedTokens[^1];
        while (true)
        {
            if (cancellation.IsCancellationRequested)
            {
                return ChatStopReason.Cancelled;
            }
            int next = sampler.SampleNextToken(logits);
            if (stopTokenIds.Contains(next))
            {
                // The stop token isn't fed back in: the next turn's template supplies "<|im_end|>\n" itself.
                return ChatStopReason.StopToken;
            }

            answerTokens.Add(next);
            thinking.Next(next);
            onToken?.Invoke(next, tokenizer.DecodeToken(previous, next));
            previous = next;

            if (maxTokens > 0 && answerTokens.Count >= maxTokens)
            {
                return ChatStopReason.MaxTokens;
            }
            if (cachedTokens.Count >= ContextLength)
            {
                return ChatStopReason.ContextFull;
            }
            logits = Feed(next);
        }
    }

    /// <summary>Runs one token through the model at the next free position and records it as cached.</summary>
    /// <returns>[VocabSize] logits: the prediction for the token after it</returns>
    private float[] Feed(int token)
    {
        float[] logits = transformer.Forward(token, cachedTokens.Count);
        cachedTokens.Add(token);
        return logits;
    }

    /// <summary>
    /// How many leading prompt tokens can keep their cached keys/values. At least one token must still be fed in,
    /// because we need the logits after the LAST prompt token, and those aren't stored.
    /// </summary>
    private int ReusablePrefixLength(int[] promptTokens)
    {
        int common = LongestCommonPrefix(cachedTokens, promptTokens);
        return Math.Min(common, promptTokens.Length - 1);
    }

    /// <summary>Number of leading elements that are equal in both sequences.</summary>
    public static int LongestCommonPrefix(IReadOnlyList<int> a, IReadOnlyList<int> b)
    {
        int n = Math.Min(a.Count, b.Count);
        int i = 0;
        while (i < n && a[i] == b[i])
        {
            i++;
        }
        return i;
    }

    /// <summary>
    /// The text stored in the history for this answer. Normally the full decoded answer (ChatTemplate strips any
    /// thinking when re-sending it). If the answer was cut off while still thinking, there is no answer yet, so an
    /// empty one is stored: an unfinished &lt;think&gt; block would confuse the model on the next turn.
    /// </summary>
    private string AnswerTextForHistory(List<int> answerTokens, ThinkingTracker thinking, ChatStopReason reason)
    {
        if (reason != ChatStopReason.StopToken && thinking.IsThinking)
        {
            return "";
        }
        return tokenizer.Decode(answerTokens);
    }

    private List<ChatMessage> BuildMessages(string userMessage)
    {
        var messages = new List<ChatMessage>();
        if (systemMessage is not null)
        {
            messages.Add(new ChatMessage("system", systemMessage));
        }
        messages.AddRange(history);
        messages.Add(new ChatMessage("user", userMessage));
        return messages;
    }
}
