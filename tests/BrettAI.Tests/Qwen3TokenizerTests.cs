using System.Text.Json;
using BrettAI.Core.Generation;
using BrettAI.Core.Tokenization;

namespace BrettAI.Tests;

/// <summary>
/// Qwen3 byte-level BPE vs Hugging Face. Golden data: tests/golden/qwen3/tokenize.json, written by
/// `tools/reference_qwen3.py tokenize`.
/// </summary>
public class Qwen3TokenizerTests
{
    private static readonly Lazy<ByteLevelBpeTokenizer> Tokenizer =
        new(() => ByteLevelBpeTokenizer.Load(Path.Combine(TestPaths.Model("Qwen3-0.6B"), "tokenizer.json"), 151936));

    private static JsonElement Golden => TestPaths.ReadJson(TestPaths.GoldenFile("qwen3/tokenize.json"));

    [RequiresModelFilesFact("Qwen3-0.6B/tokenizer.json")]
    public void Encode_MatchesHuggingFace_ForAllGoldenStrings()
    {
        var failures = new List<string>();
        foreach (JsonElement c in Golden.GetProperty("cases").EnumerateArray())
        {
            string text = c.GetProperty("text").GetString()!;
            int[] expected = TestPaths.ReadIntArray(c.GetProperty("ids"));
            int[] actual = Tokenizer.Value.Encode(text);
            if (!expected.SequenceEqual(actual))
            {
                failures.Add($"{JsonSerializer.Serialize(text)}\n  expected [{string.Join(", ", expected)}]\n  actual   [{string.Join(", ", actual)}]");
            }
        }
        Assert.True(failures.Count == 0, string.Join("\n", failures));
    }

    [RequiresModelFilesFact("Qwen3-0.6B/tokenizer.json")]
    public void Decode_MatchesHuggingFace()
    {
        // Hugging Face's decode() output, including the NFC-normalized form of the combining-accent case.
        foreach (JsonElement c in Golden.GetProperty("cases").EnumerateArray())
        {
            int[] ids = TestPaths.ReadIntArray(c.GetProperty("ids"));
            Assert.Equal(c.GetProperty("decoded").GetString(), Tokenizer.Value.Decode(ids));
        }
    }

    [RequiresModelFilesFact("Qwen3-0.6B/tokenizer.json")]
    public void Encode_ThenDecode_RoundTrips_NonAsciiAndEmoji()
    {
        string[] texts =
        [
            "Hello, world!",
            "café naïve façade",
            "日本語のテキスト",
            "emoji 😀 test 🦙 family 👨‍👩‍👧‍👦",
            "tabs\tand\nnewlines\r\n",
            "<|im_start|>user\nHi<|im_end|>",
        ];
        foreach (string text in texts)
        {
            Assert.Equal(text, Tokenizer.Value.Decode(Tokenizer.Value.Encode(text)));
        }
    }

    [RequiresModelFilesFact("Qwen3-0.6B/tokenizer.json")]
    public void SpecialTokens_AreSingleTokens()
    {
        ByteLevelBpeTokenizer t = Tokenizer.Value;
        Assert.Equal([t.GetAddedTokenId("<|im_start|>")], t.Encode("<|im_start|>"));
        Assert.Equal(151644, t.GetAddedTokenId("<|im_start|>"));
        Assert.Equal(151645, t.GetAddedTokenId("<|im_end|>"));
        Assert.Equal(151643, t.GetAddedTokenId("<|endoftext|>"));
        Assert.Equal(151667, t.GetAddedTokenId("<think>"));
        Assert.Equal(151668, t.GetAddedTokenId("</think>"));
    }

    [RequiresModelFilesFact("Qwen3-0.6B/tokenizer.json")]
    public void Emoji_SplitAcrossTokens_DecodesThroughStreamDecoder()
    {
        // 🦙 is 4 UTF-8 bytes; the tokenizer may spread them over several tokens. Each token alone is not valid
        // UTF-8, but streaming the bytes through Utf8StreamDecoder must produce the emoji exactly once.
        int[] ids = Tokenizer.Value.Encode("🦙");
        var decoder = new Utf8StreamDecoder();
        string text = "";
        foreach (int id in ids)
        {
            text += decoder.Append(Tokenizer.Value.DecodeToken(-1, id));
        }
        text += decoder.Flush();
        Assert.Equal("🦙", text);
    }

    [Fact]
    public void ByteToUnicode_IsABijectionAndMapsSpaceToGWithDot()
    {
        Assert.Equal(256, ByteToUnicode.CharToByte.Count);
        Assert.Equal('Ġ', ByteToUnicode.ByteToChar[' ']);   // U+0120
        Assert.Equal('Ċ', ByteToUnicode.ByteToChar['\n']);  // U+010A
        Assert.Equal('a', ByteToUnicode.ByteToChar['a']);   // printable ASCII maps to itself
    }

    [RequiresModelFilesFact("Qwen3-0.6B/tokenizer.json")]
    public void ChatTemplate_MatchesHuggingFaceApplyChatTemplate()
    {
        foreach (JsonElement c in Golden.GetProperty("chat").EnumerateArray())
        {
            var messages = new List<ChatMessage>();
            foreach (JsonElement m in c.GetProperty("messages").EnumerateArray())
            {
                messages.Add(new ChatMessage(m.GetProperty("role").GetString()!, m.GetProperty("content").GetString()!));
            }
            bool thinking = c.GetProperty("enable_thinking").GetBoolean();

            string rendered = ChatTemplate.Render(messages, addGenerationPrompt: true, enableThinking: thinking);
            Assert.Equal(c.GetProperty("rendered").GetString(), rendered);
            Assert.Equal(TestPaths.ReadIntArray(c.GetProperty("ids")), Tokenizer.Value.Encode(rendered));
        }
    }

    [Fact]
    public void ChatTemplate_StripsThinkingFromEarlierAssistantTurns()
    {
        Assert.Equal("Paris.", ChatTemplate.StripThinking("<think>\nhmm\n</think>\n\nParis."));
        Assert.Equal("No thinking here", ChatTemplate.StripThinking("No thinking here"));
    }
}
