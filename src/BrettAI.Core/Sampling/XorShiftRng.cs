namespace BrettAI.Core.Sampling;

/// <summary>
/// A tiny pseudo-random number generator: xorshift64* .
///
/// CONCEPT: sampling needs random numbers, but for testing we want *reproducible* randomness: the same
/// seed must give the same sequence every time. Using llama2.c's exact generator (rather than System.Random)
/// means `--seed 42` in BrettAI produces the same sampled story as `run -s 42` in llama2.c.
///
/// REFERENCE: llama2.c run.c random_u32() and random_f32():
///     *state ^= *state >> 12;  *state ^= *state << 25;  *state ^= *state >> 27;
///     return (*state * 0x2545F4914F6CDD1Dull) >> 32;
///     random_f32 = (random_u32 >> 8) / 16777216.0f
/// C's `unsigned long long` arithmetic wraps around on overflow; C#'s ulong does the same (outside a
/// `checked` block), so the port is direct.
/// </summary>
public sealed class XorShiftRng
{
    private ulong state;

    public XorShiftRng(ulong seed)
    {
        // Note: a seed of 0 would make xorshift output 0 forever. run.c avoids that by replacing seed <= 0 with
        // the current time in main(); our CLI does the same.
        state = seed;
    }

    /// <summary>Next random 32-bit unsigned integer.</summary>
    public uint NextUInt32()
    {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        return (uint)((state * 0x2545F4914F6CDD1DUL) >> 32);
    }

    /// <summary>
    /// Next random float in [0, 1). Uses the top 24 bits, because a float has a 24-bit significand:
    /// every value k / 2^24 is exactly representable.
    /// </summary>
    public float NextFloat()
    {
        return (NextUInt32() >> 8) / 16777216.0f;
    }
}
