using System.Text;
using System.Text.Json;
using BrettAI.Core.Tokenization;

namespace BrettAI.Tests;

public class Llama2cTokenizerTests
{
    private static readonly Lazy<Llama2cTokenizer> Tokenizer = new(() => Llama2cTokenizer.Load(TestPaths.Model("tokenizer.bin")));

    [RequiresModelFilesFact("tokenizer.bin")]
    public void Encode_MatchesLlama2c_ForAllGoldenPrompts()
    {
        // tests/golden/llama2c/encode.json: run.c encode(text, bos=1, eos=0) for ASCII, whitespace, newlines,
        // digits, accented text, Japanese and emoji (which falls back to byte tokens).
        JsonElement golden = TestPaths.ReadJson(TestPaths.GoldenFile("llama2c/encode.json"));
        foreach (JsonElement entry in golden.EnumerateArray())
        {
            string prompt = entry.GetProperty("prompt").GetString()!;
            int[] expected = TestPaths.ReadIntArray(entry.GetProperty("tokens"));
            int[] actual = Tokenizer.Value.Encode(prompt);
            Assert.True(expected.SequenceEqual(actual),
                $"Prompt {JsonSerializer.Serialize(prompt)}: expected [{string.Join(", ", expected)}], got [{string.Join(", ", actual)}]");
        }
    }

    [RequiresModelFilesFact("tokenizer.bin")]
    public void Vocabulary_Has32000Pieces()
    {
        Assert.Equal(32000, Tokenizer.Value.VocabSize);
    }

    [RequiresModelFilesFact("tokenizer.bin")]
    public void Encode_ThenDecode_RoundTrips()
    {
        string[] texts =
        [
            "Once upon a time",
            "Hello, world!",
            "  two leading spaces",
            "Line one\nLine two",
            "café naïve façade",
            "日本語のテキスト",
            "emoji 😀 test 🦙",
        ];
        foreach (string text in texts)
        {
            Assert.Equal(text, DecodeAll(Tokenizer.Value.Encode(text)));
        }
    }

    [RequiresModelFilesFact("tokenizer.bin")]
    public void ByteFallback_EmojiBecomesFourByteTokens()
    {
        // 😀 is U+1F600 = UTF-8 F0 9F 98 80, not in the vocabulary -> tokens 0xF0+3, 0x9F+3, 0x98+3, 0x80+3
        int[] ids = Tokenizer.Value.Encode("😀");
        Assert.Equal([1, 29871, 243, 162, 155, 131], ids);
        Assert.Equal("<0xF0>", Tokenizer.Value.DescribeToken(243));
    }

    [RequiresModelFilesFact("tokenizer.bin")]
    public void Decode_StripsLeadingSpaceAfterBos()
    {
        int once = Tokenizer.Value.Encode("Once")[1]; // " Once" (dummy prefix merged in)
        Assert.Equal(" Once", Tokenizer.Value.DescribeToken(once));
        Assert.Equal("Once", Encoding.UTF8.GetString(Tokenizer.Value.DecodeToken(Llama2cTokenizer.BosId, once)));
        Assert.Equal(" Once", Encoding.UTF8.GetString(Tokenizer.Value.DecodeToken(500, once)));
    }

    private static string DecodeAll(int[] ids)
    {
        var decoder = new Utf8StreamDecoder();
        var text = new StringBuilder();
        for (int i = 1; i < ids.Length; i++)
        {
            text.Append(decoder.Append(Tokenizer.Value.DecodeToken(ids[i - 1], ids[i])));
        }
        text.Append(decoder.Flush());
        return text.ToString();
    }
}

public class Utf8StreamDecoderTests
{
    [Fact]
    public void HoldsBackIncompleteCharacters()
    {
        // 😀 = F0 9F 98 80, delivered one byte at a time (as byte tokens would)
        var decoder = new Utf8StreamDecoder();
        Assert.Equal("a", decoder.Append([(byte)'a', 0xF0]));
        Assert.Equal("", decoder.Append([0x9F]));
        Assert.Equal("", decoder.Append([0x98]));
        Assert.Equal("😀", decoder.Append([0x80]));
        Assert.Equal("", decoder.Flush());
    }
}
