namespace BrettAI.Core.Tokenization;

/// <summary>
/// The GPT-2 "byte-to-unicode" table used by byte-level BPE tokenizers (GPT-2, Llama-3, Qwen, ...).
///
/// CONCEPT: byte-level BPE works on raw UTF-8 BYTES, so it can encode any text at all, with no "unknown"
/// token. But the vocabulary and merge rules are stored as text strings in tokenizer.json, and some bytes are
/// awkward in text: 0x20 (space) would be invisible, 0x0A (newline) would break lines, 0x00-0x1F are
/// control characters. So every byte 0..255 is mapped to a *printable* Unicode character:
///
///   * bytes that are already printable and unambiguous ('!'..'~', '¡'..'¬', '®'..'ÿ') map to themselves;
///   * the remaining 68 bytes map to U+0100, U+0101, ... in order.
///
/// That's why vocab entries look odd: "Ġ" (U+0120) is the stand-in for a space byte (0x20), so the token
/// " hello" is stored as "Ġhello", and "Ċ" (U+010A) stands for a newline (0x0A).
///
/// Encoding maps bytes -> these characters before BPE; decoding maps them back to bytes.
/// REFERENCE: GPT-2's encoder.py bytes_to_unicode(); Hugging Face tokenizers, byte_level.rs bytes_char().
/// </summary>
public static class ByteToUnicode
{
    /// <summary>byteToChar[b] = the printable character that stands for byte b.</summary>
    public static readonly char[] ByteToChar = BuildTable();

    /// <summary>The reverse mapping, for decoding.</summary>
    public static readonly Dictionary<char, byte> CharToByte = BuildReverse(ByteToChar);

    private static char[] BuildTable()
    {
        var table = new char[256];
        var isPrintable = new bool[256];

        // 1. Bytes that are fine as characters keep their own code point.
        for (int b = '!'; b <= '~'; b++) isPrintable[b] = true;          // 0x21..0x7E  printable ASCII except space
        for (int b = 0xA1; b <= 0xAC; b++) isPrintable[b] = true;        // '¡'..'¬'
        for (int b = 0xAE; b <= 0xFF; b++) isPrintable[b] = true;        // '®'..'ÿ'   (0xAD, soft hyphen, is invisible)

        // 2. Everything else gets the next unused code point from 256 upwards, in byte order.
        int next = 256;
        for (int b = 0; b < 256; b++)
        {
            if (isPrintable[b])
            {
                table[b] = (char)b;
            }
            else
            {
                table[b] = (char)next;
                next++;
            }
        }
        return table;
    }

    private static Dictionary<char, byte> BuildReverse(char[] table)
    {
        var reverse = new Dictionary<char, byte>(256);
        for (int b = 0; b < 256; b++)
        {
            reverse[table[b]] = (byte)b;
        }
        return reverse;
    }
}
