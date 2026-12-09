namespace BrettAI.Core.Weights;

/// <summary>
/// bf16 ("brain floating point", from Google Brain) to fp32 conversion.
///
/// CONCEPT: a normal float (fp32) has 32 bits:
///
///     fp32:  [sign 1][exponent 8][mantissa 23]
///     bf16:  [sign 1][exponent 8][mantissa  7]
///
/// bf16 is simply the TOP 16 bits of an fp32. It keeps fp32's full exponent, so it covers the same range of
/// magnitudes (about 1e-38 to 3e38), but with only ~3 significant decimal digits instead of ~7. Neural network
/// weights tolerate that loss of precision well, and storing them in half the space halves the download and the
/// memory traffic. (The other 16-bit format, fp16, has a 5-bit exponent: more precision but a much smaller range,
/// which is why bf16 became popular for training.)
///
/// Converting bf16 -> fp32 is therefore exact and trivial: put the 16 bits in the top half of a 32-bit integer,
/// fill the bottom half with zeros, and reinterpret those bits as a float.
///
///     bf16 bits 0x3F80                -> fp32 bits 0x3F800000 = 1.0f
///     bf16 bits 0xC040                -> fp32 bits 0xC0400000 = -3.0f
/// </summary>
public static class BFloat16
{
    /// <summary>Converts one bf16 value (given as its raw 16 bits) to a float.</summary>
    public static float ToFloat(ushort bits)
    {
        int fp32Bits = bits << 16;
        return BitConverter.Int32BitsToSingle(fp32Bits);
    }

    /// <summary>
    /// Converts a buffer of little-endian bf16 values to floats.
    /// </summary>
    /// <param name="bytes">[2 * count] raw bytes; each value is 2 bytes, low byte first</param>
    /// <param name="destination">[count] receives the floats</param>
    public static void ToFloats(ReadOnlySpan<byte> bytes, Span<float> destination)
    {
        int count = bytes.Length / 2;
        for (int i = 0; i < count; i++)
        {
            ushort bits = (ushort)(bytes[2 * i] | (bytes[2 * i + 1] << 8));
            destination[i] = ToFloat(bits);
        }
    }
}
