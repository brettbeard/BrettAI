using BrettAI.Core.Config;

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
    /// <summary>Applies RoPE to one head using the model's pairing convention.</summary>
    /// <param name="head">[headDim] one head of a query or key vector, rotated in place</param>
    public static void ApplyRope(Span<float> head, int pos, float theta, RopeStyle style)
    {
        switch (style)
        {
            case RopeStyle.Interleaved:
                ApplyRopeInterleaved(head, pos, theta);
                break;
            case RopeStyle.HalfSplit:
                ApplyRopeHalfSplit(head, pos, theta);
                break;
            default:
                throw new ArgumentOutOfRangeException(nameof(style));
        }
    }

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

    /// <summary>
    /// Applies RoPE to one attention head, pairing element j with element j + headDim/2:
    /// (0, 64), (1, 65), ..., (63, 127) for a 128-wide head.
    ///
    /// QWEN3 DIFFERENCE: same rotation math as ApplyRopeInterleaved, only the pairing differs. Both are valid
    /// RoPE; what matters is using the convention the model was TRAINED with. Hugging Face checkpoints (Qwen3,
    /// and Llama converted to HF format) use this one. (Converting Meta's Llama weights to HF format permutes the
    /// rows of Wq and Wk so that HF's half-split pairing gives the same result as Meta's adjacent pairing.)
    ///
    /// Pair j uses frequency 1 / theta^(2j / headDim), j = 0 .. headDim/2 - 1, exactly as in the interleaved form.
    ///
    /// REFERENCE: transformers models/qwen3/modeling_qwen3.py:
    ///     inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))
    ///     emb = torch.cat((freqs, freqs), dim=-1)        # the same angle for element j and element j + d/2
    ///     rotate_half(x) = cat(-x[d/2:], x[:d/2])
    ///     q_embed = q * cos + rotate_half(q) * sin
    /// Written out for one pair (a = x[j], b = x[j + d/2]):
    ///     a' = a·cos − b·sin
    ///     b' = b·cos + a·sin
    /// </summary>
    /// <param name="head">[headDim] one head of a query or key vector, rotated in place</param>
    public static void ApplyRopeHalfSplit(Span<float> head, int pos, float theta)
    {
        int headDim = head.Length;
        int half = headDim / 2;
        for (int j = 0; j < half; j++)
        {
            float frequency = 1.0f / MathF.Pow(theta, (2 * j) / (float)headDim);
            float angle = pos * frequency;
            float cos = MathF.Cos(angle);
            float sin = MathF.Sin(angle);

            float a = head[j];
            float b = head[j + half];
            head[j] = a * cos - b * sin;
            head[j + half] = b * cos + a * sin;
        }
    }
}
