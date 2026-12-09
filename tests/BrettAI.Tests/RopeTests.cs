using BrettAI.Core.Config;
using BrettAI.Core.Primitives;

namespace BrettAI.Tests;

public class RopeTests
{
    private const float Tolerance = 1e-6f;

    [Fact]
    public void Position0_IsIdentity()
    {
        // angle = 0 * freq = 0 for every pair: cos 0 = 1, sin 0 = 0
        float[] v = [1f, 2f, 3f, 4f];
        Rope.ApplyRopeInterleaved(v, pos: 0, theta: 10000f);
        Assert.Equal([1f, 2f, 3f, 4f], v);
    }

    [Fact]
    public void FourElements_Position1_MatchesHandCalculation()
    {
        // headDim 4 -> two pairs: (v0, v1) and (v2, v3)
        //   pair 0: freq = 1 / 10000^(0/4) = 1     -> angle 1 rad
        //   pair 1: freq = 1 / 10000^(2/4) = 0.01  -> angle 0.01 rad
        // Rotating (1, 0) by angle a gives (cos a, sin a).
        float[] v = [1f, 0f, 1f, 0f];
        Rope.ApplyRopeInterleaved(v, pos: 1, theta: 10000f);
        Assert.Equal(0.5403023f, v[0], Tolerance);    // cos 1
        Assert.Equal(0.84147098f, v[1], Tolerance);   // sin 1
        Assert.Equal(0.99995f, v[2], Tolerance);      // cos 0.01
        Assert.Equal(0.00999983f, v[3], Tolerance);   // sin 0.01
    }

    [Fact]
    public void Rotation_PreservesLength()
    {
        float[] v = [0.3f, -1.2f, 2.5f, 0.7f];
        float before = Length(v);
        Rope.ApplyRopeInterleaved(v, pos: 17, theta: 10000f);
        Assert.Equal(before, Length(v), 1e-5f);
    }

    [Fact]
    public void DotProduct_DependsOnlyOnRelativePosition()
    {
        // The reason RoPE exists: q at position m and k at position n give the same score as
        // q at m+s and k at n+s. Here: (5, 3) vs (2, 0), both 2 apart.
        float[] q = [0.5f, -0.2f, 0.9f, 0.4f];
        float[] k = [-0.3f, 0.8f, 0.1f, 0.6f];

        float scoreA = Dot(Rotated(q, 5), Rotated(k, 3));
        float scoreB = Dot(Rotated(q, 2), Rotated(k, 0));
        Assert.Equal(scoreA, scoreB, 1e-5f);
    }

    private static float[] Rotated(float[] v, int pos)
    {
        float[] copy = (float[])v.Clone();
        Rope.ApplyRopeInterleaved(copy, pos, 10000f);
        return copy;
    }

    private static float Dot(float[] a, float[] b)
    {
        float sum = 0;
        for (int i = 0; i < a.Length; i++) sum += a[i] * b[i];
        return sum;
    }

    private static float Length(float[] v) => MathF.Sqrt(Dot(v, v));

    [Fact]
    public void HalfSplit_FourElements_Position1_MatchesHandCalculation()
    {
        // Half-split pairs element j with j + 2 for a 4-wide head: (v0, v2) and (v1, v3).
        //   pair 0 (v0, v2): freq = 1 / 10000^(0/4) = 1     -> angle 1 rad
        //   pair 1 (v1, v3): freq = 1 / 10000^(2/4) = 0.01  -> angle 0.01 rad
        // Same numbers as the interleaved test, just in different slots.
        float[] v = [1f, 1f, 0f, 0f];
        Rope.ApplyRopeHalfSplit(v, pos: 1, theta: 10000f);
        Assert.Equal(0.5403023f, v[0], Tolerance);    // cos 1
        Assert.Equal(0.99995f, v[1], Tolerance);      // cos 0.01
        Assert.Equal(0.84147098f, v[2], Tolerance);   // sin 1
        Assert.Equal(0.00999983f, v[3], Tolerance);   // sin 0.01
    }

    [Fact]
    public void HalfSplit_EqualsInterleaved_AfterReorderingElements()
    {
        // The two conventions are the same rotation applied to differently arranged pairs. Arranging a vector
        // as [a0, a1, b0, b1] for half-split and [a0, b0, a1, b1] for interleaved must give matching results.
        float[] halfSplit = [0.3f, -1.1f, 0.8f, 2.0f];       // pairs (0.3, 0.8) and (-1.1, 2.0)
        float[] interleaved = [0.3f, 0.8f, -1.1f, 2.0f];     // the same pairs, side by side
        Rope.ApplyRope(halfSplit, pos: 7, theta: 1_000_000f, RopeStyle.HalfSplit);
        Rope.ApplyRope(interleaved, pos: 7, theta: 1_000_000f, RopeStyle.Interleaved);
        Assert.Equal(interleaved[0], halfSplit[0], Tolerance);
        Assert.Equal(interleaved[1], halfSplit[2], Tolerance);
        Assert.Equal(interleaved[2], halfSplit[1], Tolerance);
        Assert.Equal(interleaved[3], halfSplit[3], Tolerance);
    }

    [Fact]
    public void HalfSplit_DotProduct_DependsOnlyOnRelativePosition()
    {
        float[] q = [0.5f, -0.2f, 0.9f, 0.4f];
        float[] k = [-0.3f, 0.8f, 0.1f, 0.6f];
        float scoreA = Dot(RotatedHalfSplit(q, 9), RotatedHalfSplit(k, 4));
        float scoreB = Dot(RotatedHalfSplit(q, 5), RotatedHalfSplit(k, 0));
        Assert.Equal(scoreA, scoreB, 1e-5f);
    }

    private static float[] RotatedHalfSplit(float[] v, int pos)
    {
        float[] copy = (float[])v.Clone();
        Rope.ApplyRopeHalfSplit(copy, pos, 1_000_000f);
        return copy;
    }
}
