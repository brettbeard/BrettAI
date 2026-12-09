namespace BrettAI.Core.Generation;

/// <summary>
/// Follows a stream of generated tokens and knows whether the model is currently "thinking".
///
/// CONCEPT: Qwen3 writes its reasoning between the special tokens &lt;think&gt; and &lt;/think&gt;, then the answer.
/// To the model these are ordinary tokens; the UI decides to show the reasoning differently (dimmed).
/// We track by token ID rather than by text, so a story that literally contains the word "&lt;think&gt;" can't fool it.
/// </summary>
public sealed class ThinkingTracker
{
    private readonly int thinkStartId;
    private readonly int thinkEndId;

    public ThinkingTracker(int thinkStartId, int thinkEndId)
    {
        this.thinkStartId = thinkStartId;
        this.thinkEndId = thinkEndId;
    }

    public bool IsThinking { get; private set; }

    /// <summary>What a token means for the display.</summary>
    public enum TokenKind { Text, ThinkStart, ThinkEnd }

    /// <summary>Updates the state for the next generated token and says what kind of token it was.</summary>
    public TokenKind Next(int token)
    {
        if (token == thinkStartId)
        {
            IsThinking = true;
            return TokenKind.ThinkStart;
        }
        if (token == thinkEndId)
        {
            IsThinking = false;
            return TokenKind.ThinkEnd;
        }
        return TokenKind.Text;
    }
}
