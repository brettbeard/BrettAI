using System.Text;

namespace BrettAI.Core.Generation;

/// <summary>One message in a conversation.</summary>
/// <param name="Role">"system", "user" or "assistant"</param>
public sealed record ChatMessage(string Role, string Content);

/// <summary>
/// Builds the prompt text for Qwen3's chat format ("ChatML").
///
/// CONCEPT: a chat model is still just a next-token predictor. "Chatting" means formatting the conversation as
/// one long text with special marker tokens, in exactly the layout used during fine-tuning, and letting the
/// model continue it. For Qwen3 a single question becomes this exact string (\n is a newline):
///
///     &lt;|im_start|&gt;system\nYou are a helpful assistant.&lt;|im_end|&gt;\n      (only if there is a system message)
///     &lt;|im_start|&gt;user\nWhat is the capital of France?&lt;|im_end|&gt;\n
///     &lt;|im_start|&gt;assistant\n                                             ← the model writes from here
///
/// &lt;|im_start|&gt; and &lt;|im_end|&gt; ("instant message start/end") are single special tokens. The model ends its
/// answer by producing &lt;|im_end|&gt;, which is how we know to stop.
///
/// THINKING: Qwen3 is trained to first reason inside &lt;think&gt;...&lt;/think&gt; and then answer. To turn that off,
/// the official template (enable_thinking=False) pre-fills an EMPTY think block, so the model believes it has
/// already finished thinking and goes straight to the answer:
///
///     &lt;|im_start|&gt;assistant\n&lt;think&gt;\n\n&lt;/think&gt;\n\n                       ← --no-think
///
/// REFERENCE: the "chat_template" Jinja template in Qwen3-0.6B's tokenizer_config.json (the tools/function-call
/// parts are not implemented). tests/golden/qwen3/tokenize.json holds strings rendered by transformers'
/// apply_chat_template, and the tests check that this class produces them character for character.
/// </summary>
public static class ChatTemplate
{
    public const string ImStart = "<|im_start|>";
    public const string ImEnd = "<|im_end|>";
    public const string ThinkStart = "<think>";
    public const string ThinkEnd = "</think>";

    /// <param name="messages">the conversation so far; the last one is normally the user's new question</param>
    /// <param name="addGenerationPrompt">append "&lt;|im_start|&gt;assistant\n" so the model answers next</param>
    /// <param name="enableThinking">false = pre-fill an empty think block (Qwen's documented way to disable thinking)</param>
    public static string Render(IReadOnlyList<ChatMessage> messages, bool addGenerationPrompt, bool enableThinking)
    {
        var text = new StringBuilder();
        for (int i = 0; i < messages.Count; i++)
        {
            ChatMessage message = messages[i];
            switch (message.Role)
            {
                case "system":
                case "user":
                    text.Append(ImStart).Append(message.Role).Append('\n').Append(message.Content).Append(ImEnd).Append('\n');
                    break;

                case "assistant":
                    // Earlier assistant answers are re-sent WITHOUT their thinking: the template keeps only the text
                    // after </think>. (The template would keep it for assistant turns after the last user message,
                    // which only happens in tool-calling flows; not implemented here.)
                    text.Append(ImStart).Append("assistant\n").Append(StripThinking(message.Content)).Append(ImEnd).Append('\n');
                    break;

                default:
                    throw new ArgumentException($"Unsupported chat role '{message.Role}'.");
            }
        }

        if (addGenerationPrompt)
        {
            text.Append(ImStart).Append("assistant\n");
            if (!enableThinking)
            {
                text.Append(ThinkStart).Append("\n\n").Append(ThinkEnd).Append("\n\n");
            }
        }
        return text.ToString();
    }

    /// <summary>
    /// "&lt;think&gt;\nreasoning\n&lt;/think&gt;\n\nAnswer" -> "Answer".
    /// REFERENCE: chat template: content.split('&lt;/think&gt;')[-1].lstrip('\n').
    /// </summary>
    public static string StripThinking(string content)
    {
        int end = content.LastIndexOf(ThinkEnd, StringComparison.Ordinal);
        if (end < 0)
        {
            return content;
        }
        return content[(end + ThinkEnd.Length)..].TrimStart('\n');
    }
}
