using BrettAI.Core.Primitives;

namespace BrettAI.Tests;

/// <summary>Math primitives on tiny examples you can check with a calculator.</summary>
public class TensorMathTests
{
    private const float Tolerance = 1e-6f;

    [Fact]
    public void Softmax_SmallInputs_MatchesHandCalculation()
    {
        // exp(1), exp(2), exp(3) = 2.71828, 7.38906, 20.08554; sum = 30.19288
        float[] x = [1f, 2f, 3f];
        TensorMath.Softmax(x);
        Assert.Equal(0.09003057f, x[0], Tolerance);
        Assert.Equal(0.24472847f, x[1], Tolerance);
        Assert.Equal(0.66524096f, x[2], Tolerance);
    }

    [Fact]
    public void Softmax_LargeInputs_IsNumericallyStable()
    {
        // exp(1000) overflows a float. Subtracting the max first makes this identical to softmax([1, 2, 3]).
        float[] x = [1000f, 1001f, 1002f];
        TensorMath.Softmax(x);
        Assert.All(x, v => Assert.True(float.IsFinite(v)));
        Assert.Equal(0.09003057f, x[0], Tolerance);
        Assert.Equal(0.24472847f, x[1], Tolerance);
        Assert.Equal(0.66524096f, x[2], Tolerance);
    }

    [Fact]
    public void Softmax_VeryNegativeInputs_DoesNotDivideByZero()
    {
        float[] x = [-1000f, -1000f];
        TensorMath.Softmax(x);
        Assert.Equal(0.5f, x[0], Tolerance);
        Assert.Equal(0.5f, x[1], Tolerance);
    }

    [Fact]
    public void Softmax_SumsToOne()
    {
        float[] x = [0.3f, -1.2f, 4.0f, 2.2f, 0f];
        TensorMath.Softmax(x);
        float sum = 0;
        foreach (float v in x) sum += v;
        Assert.Equal(1.0f, sum, 1e-6f);
    }

    [Fact]
    public void RmsNorm_UnitWeights_MatchesHandCalculation()
    {
        // mean of squares = (1 + 4 + 9 + 16) / 4 = 7.5, rms = sqrt(7.5) = 2.7386128
        float[] x = [1f, 2f, 3f, 4f];
        float[] weight = [1f, 1f, 1f, 1f];
        float[] output = new float[4];
        TensorMath.RmsNorm(output, x, weight, epsilon: 0f);
        Assert.Equal(1f / 2.7386128f, output[0], Tolerance);
        Assert.Equal(2f / 2.7386128f, output[1], Tolerance);
        Assert.Equal(3f / 2.7386128f, output[2], Tolerance);
        Assert.Equal(4f / 2.7386128f, output[3], Tolerance);
    }

    [Fact]
    public void RmsNorm_AppliesWeightAndEpsilon()
    {
        // all-zero input: without epsilon this would be 0/0. With epsilon the output is just 0.
        float[] zeros = [0f, 0f];
        float[] output = new float[2];
        TensorMath.RmsNorm(output, zeros, [1f, 1f], epsilon: 1e-5f);
        Assert.Equal([0f, 0f], output);

        // [3, 4]: mean square = 12.5, rms = 3.5355339; weight [2, 0.5]
        TensorMath.RmsNorm(output, [3f, 4f], [2f, 0.5f], epsilon: 0f);
        Assert.Equal(2f * 3f / 3.5355339f, output[0], Tolerance);
        Assert.Equal(0.5f * 4f / 3.5355339f, output[1], Tolerance);
    }

    [Fact]
    public void RmsNorm_InPlace_Works()
    {
        float[] x = [3f, 4f];
        TensorMath.RmsNorm(x, x, [1f, 1f], epsilon: 0f);
        Assert.Equal(3f / 3.5355339f, x[0], Tolerance);
        Assert.Equal(4f / 3.5355339f, x[1], Tolerance);
    }

    [Fact]
    public void MatVec_2x3_MatchesHandCalculation()
    {
        // W = [[1, 2, 3],
        //      [4, 5, 6]]   stored row-major
        // x = [1, 0, -1]
        // W·x = [1 - 3, 4 - 6] = [-2, -2]
        float[] w = [1f, 2f, 3f, 4f, 5f, 6f];
        float[] x = [1f, 0f, -1f];
        float[] output = new float[2];
        TensorMath.MatVec(output, x, w, inDim: 3, outDim: 2);
        Assert.Equal([-2f, -2f], output);

        // x = [1, 1, 1] -> row sums [6, 15]
        TensorMath.MatVec(output, [1f, 1f, 1f], w, inDim: 3, outDim: 2);
        Assert.Equal([6f, 15f], output);
    }

    [Fact]
    public void Silu_MatchesDefinition()
    {
        Assert.Equal(0f, TensorMath.Silu(0f));
        Assert.Equal(0.7310586f, TensorMath.Silu(1f), Tolerance);       // 1 * sigmoid(1)
        Assert.Equal(-0.26894142f, TensorMath.Silu(-1f), Tolerance);    // -1 * sigmoid(-1)
        Assert.Equal(20f, TensorMath.Silu(20f), 1e-5f);                 // large x: silu(x) ≈ x
    }

    [Fact]
    public void ArgMax_ReturnsFirstIndexOfMaximum()
    {
        Assert.Equal(2, TensorMath.ArgMax([0.1f, 0.5f, 0.9f, 0.2f]));
        Assert.Equal(1, TensorMath.ArgMax([0.1f, 0.9f, 0.9f])); // tie: first one wins, like run.c
        Assert.Equal(0, TensorMath.ArgMax([-5f]));
    }

    [Fact]
    public void MatVec_GivesIdenticalResultsWithAnyThreadCount()
    {
        // Threads split the ROWS; each row is still summed left to right, so results are bit-identical.
        var random = new Random(1);
        const int inDim = 257, outDim = 300;
        float[] w = new float[inDim * outDim];
        float[] x = new float[inDim];
        for (int i = 0; i < w.Length; i++) w[i] = (float)(random.NextDouble() - 0.5);
        for (int i = 0; i < x.Length; i++) x[i] = (float)(random.NextDouble() - 0.5);

        int saved = TensorMath.ThreadCount;
        try
        {
            float[] single = new float[outDim];
            float[] multi = new float[outDim];
            TensorMath.ThreadCount = 1;
            TensorMath.MatVec(single, x, w, inDim, outDim);
            TensorMath.ThreadCount = 8;
            TensorMath.MatVec(multi, x, w, inDim, outDim);
            Assert.Equal(single, multi);
        }
        finally
        {
            TensorMath.ThreadCount = saved;
        }
    }
}
