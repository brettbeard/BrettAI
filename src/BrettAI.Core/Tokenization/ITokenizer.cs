namespace BrettAI.Core.Tokenization;

/// <summary>
/// Converts between text and token ids.
///
/// CONCEPT: the model never sees characters. It sees integers ("token ids"), each standing for a piece of
/// text from a fixed vocabulary: a whole common word, part of a word, a single character, or a single byte.
/// Encoding splits text into such pieces; decoding glues the pieces back together.
/// </summary>
public interface ITokenizer
{
    int VocabSize { get; }

    /// <summary>
    /// True if Encode() puts a start-of-sequence token (BOS) first. llama2.c: yes (id 1). Qwen3: no.
    /// When there is no BOS, the first prompt token is real text that should be shown.
    /// </summary>
    bool AddsBos { get; }

    /// <summary>Text -> token ids, including any start-of-sequence token the model expects.</summary>
    int[] Encode(string text);

    /// <summary>
    /// The raw bytes to output when `token` follows `previousToken`. Bytes, not a string, because a single
    /// token can be part of a multi-byte UTF-8 character. Use Utf8StreamDecoder to turn the bytes into text.
    /// </summary>
    byte[] DecodeToken(int previousToken, int token);

    /// <summary>
    /// Whether decoded bytes should be shown. Default: always. llama2.c's tokenizer hides single raw bytes that
    /// are control characters (see Llama2cTokenizer.IsSafeToPrint).
    /// </summary>
    bool IsSafeToPrint(byte[] bytes) => true;

    /// <summary>A human-readable form of the token's piece, for `brettai tokenize` and --trace.</summary>
    string DescribeToken(int token);
}
