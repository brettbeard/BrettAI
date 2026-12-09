namespace BrettAI.Core.Primitives;

/// <summary>
/// RoPE: Rotary Position Embedding.
///
/// CONCEPT: attention compares a query with keys using dot products. On its own, a dot product doesn't know
/// *where* the two tokens are in the sentence; "dog bites man" and "man bites dog" would look the same.
/// RoPE fixes that by rotating each query and key vector by an angle that grows with the token's position.
///
/// How: split a head's vector into pairs of numbers and treat each pair as a point (x, y) in 2-D. Rotate pair
/// number j by the angle  pos * freq_j , where  freq_j = 1 / theta^(2j / headDim).  Early pairs spin fast
/// (fine position detail), later pairs spin slowly (coarse, long-range position).
///
/// Why rotation works: when you take the dot product of a query rotated by angle a and a key rotated by
/// angle b, the result depends only on (a - b), the *distance* between the two positions. So attention
/// scores become sensitive to relative position, which is what language needs.
///
/// Rotating a 2-D point (v0, v1) by angle θ:
///     v0' = v0·cos θ − v1·sin θ
///     v1' = v0·sin θ + v1·cos θ
/// </summary>
public static class Rope
{
    /// <summary>
    /// Applies RoPE to one attention head, pairing ADJACENT elements: (0,1), (2,3), (4,5), ...
    ///
    /// REFERENCE: llama2.c run.c forward(), the "RoPE relative positional encoding" loop:
    ///     head_dim = i % head_size;  freq = 1.0f / powf(10000.0f, head_dim / (float)head_size);
    ///     val = pos * freq;  fcr = cosf(val);  fci = sinf(val);
    /// Here `i` steps by 2, so head_dim takes the values 0, 2, 4, ...: that is the "2j" in the formula above.
    /// All arithmetic is in float (not double), the same as run.c, so the rounding matches.
    /// </summary>
    /// <param name="head">[headDim] one head of a query or key vector, rotated in place</param>
    /// <param name="pos">position of the token in the sequence (0-based)</param>
    /// <param name="theta">RoPE base, e.g. 10000</param>
    public static void ApplyRopeInterleaved(Span<float> head, int pos, float theta)
    {
        int headDim = head.Length;
        for (int i = 0; i < headDim; i += 2)
        {
            float frequency = 1.0f / MathF.Pow(theta, i / (float)headDim);
            float angle = pos * frequency;
            float cos = MathF.Cos(angle);
            float sin = MathF.Sin(angle);

            float v0 = head[i];
            float v1 = head[i + 1];
            head[i] = v0 * cos - v1 * sin;
            head[i + 1] = v0 * sin + v1 * cos;
        }
    }
}
