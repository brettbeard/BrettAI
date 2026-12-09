using System.Text;

namespace BrettAI.Core.Tokenization;

/// <summary>
/// Turns a stream of byte chunks (one chunk per token) into text, holding back incomplete characters.
///
/// CONCEPT: in UTF-8 one character can take 1 to 4 bytes (é is 2 bytes, most emoji are 4). With byte-level
/// tokens, an emoji can arrive as several tokens, each carrying a byte or two. If we converted each token's
/// bytes to a string on its own, we'd print garbage (�) for the halves. This class buffers the bytes of an
/// unfinished character and only returns text once the character is complete.
///
/// The BCL's System.Text.Decoder does exactly this bookkeeping; we wrap it to name the concept.
/// </summary>
public sealed class Utf8StreamDecoder
{
    private readonly Decoder decoder = new UTF8Encoding(encoderShouldEmitUTF8Identifier: false, throwOnInvalidBytes: false).GetDecoder();

    /// <summary>Adds bytes; returns whatever complete characters are now available (possibly "").</summary>
    public string Append(byte[] bytes)
    {
        char[] chars = new char[decoder.GetCharCount(bytes, 0, bytes.Length, flush: false)];
        int count = decoder.GetChars(bytes, 0, bytes.Length, chars, 0, flush: false);
        return new string(chars, 0, count);
    }

    /// <summary>Returns any bytes still buffered (an unfinished character becomes U+FFFD) and resets.</summary>
    public string Flush()
    {
        byte[] none = [];
        char[] chars = new char[decoder.GetCharCount(none, 0, 0, flush: true)];
        int count = decoder.GetChars(none, 0, 0, chars, 0, flush: true);
        return new string(chars, 0, count);
    }
}
