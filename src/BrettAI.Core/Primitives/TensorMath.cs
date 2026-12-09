namespace BrettAI.Core.Primitives;

/// <summary>
/// The handful of math operations a transformer needs. Plain loops, no tricks.
///
/// About Span&lt;float&gt;: the methods take spans instead of float[] so they can work on a *slice* of an array
/// (for example one attention head inside the query vector, or one position inside the KV cache) without
/// copying and without passing (array, offset) pairs around. A span is just "a window onto an array";
/// indexing it is the same as indexing the array.
/// </summary>
public static class TensorMath
{
    /// <summary>
    /// How many threads MatVec may use (brettai --threads). Default 1: everything runs on the calling thread,
    /// which is the easiest to step through in the debugger.
    ///
    /// This is the project's ONE speed concession (decision D4 in docs/PLAN.md). It doesn't change any result:
    /// each output row is still computed by the same plain loop in the same order, only different rows run on
    /// different threads at the same time.
    /// </summary>
    public static int ThreadCount { get; set; } = 1;

    /// <summary>
    /// Matrix-vector multiply: output = W · x.
    ///
    /// CONCEPT: this is where almost all of a transformer's compute goes. Every "projection" (queries, keys,
    /// values, attention output, feed-forward, final classifier) is one of these. Each output value is a
    /// weighted sum of all inputs: output[r] = sum over c of W[r, c] * x[c].
    ///
    /// Storage: W has shape [outDim, inDim], row-major, so W[r, c] lives at w[r * inDim + c].
    /// REFERENCE: llama2.c run.c matmul(): "W (d,n) @ x (n,) -> xout (d,)". Same loop order and the same
    /// left-to-right summation, which matters for matching run.c's floating-point rounding exactly.
    /// (run.c parallelizes the same outer loop with OpenMP's "#pragma omp parallel for" when built with -fopenmp.)
    /// </summary>
    /// <param name="output">[outDim] result</param>
    /// <param name="x">[inDim] input vector</param>
    /// <param name="w">[outDim * inDim] weight matrix, row-major</param>
    public static void MatVec(float[] output, float[] x, float[] w, int inDim, int outDim)
    {
        if (ThreadCount <= 1)
        {
            for (int r = 0; r < outDim; r++)
            {
                output[r] = DotRow(w, r, x, inDim);
            }
        }
        else
        {
            var options = new ParallelOptions { MaxDegreeOfParallelism = ThreadCount };
            Parallel.For(0, outDim, options, r =>
            {
                output[r] = DotRow(w, r, x, inDim);
            });
        }
    }

    /// <summary>One output of MatVec: the dot product of row r of W with x.</summary>
    private static float DotRow(float[] w, int r, float[] x, int inDim)
    {
        float sum = 0.0f;
        int rowStart = r * inDim;
        for (int c = 0; c < inDim; c++)
        {
            sum += w[rowStart + c] * x[c];
        }
        return sum;
    }

    /// <summary>
    /// RMSNorm (root-mean-square normalization): output[i] = weight[i] * x[i] / sqrt(mean(x²) + epsilon).
    ///
    /// CONCEPT: as the hidden state flows through dozens of layers, its values can drift to very large or very
    /// small magnitudes. RMSNorm rescales the vector so its "typical size" (root mean square) is 1, then
    /// multiplies each element by a learned scale (weight). This keeps every layer's input in a range the
    /// layer was trained on. Unlike LayerNorm, it does not subtract the mean; it only rescales.
    ///
    /// output may be the same span as x (in-place), as run.c does for the final norm.
    /// REFERENCE: llama2.c run.c rmsnorm(). Epsilon is added to the mean before the square root, and the
    /// multiplication order is weight * (scale * x), as in run.c.
    /// </summary>
    /// <param name="output">[size]</param>
    /// <param name="x">[size] the vector to normalize</param>
    /// <param name="weight">[size] learned per-element scale</param>
    public static void RmsNorm(Span<float> output, ReadOnlySpan<float> x, ReadOnlySpan<float> weight, float epsilon)
    {
        int size = x.Length;

        // 1. mean of the squares
        float sumOfSquares = 0.0f;
        for (int i = 0; i < size; i++)
        {
            sumOfSquares += x[i] * x[i];
        }
        float meanSquare = sumOfSquares / size;

        // 2. 1 / root-mean-square (epsilon prevents division by zero for an all-zero vector)
        float inverseRms = 1.0f / MathF.Sqrt(meanSquare + epsilon);

        // 3. normalize and apply the learned scale
        for (int i = 0; i < size; i++)
        {
            output[i] = weight[i] * (inverseRms * x[i]);
        }
    }

    /// <summary>
    /// Softmax, in place: x[i] = exp(x[i]) / sum of exp(x[j]).
    ///
    /// CONCEPT: turns arbitrary scores ("logits") into probabilities: all positive, summing to 1, and the
    /// biggest score gets the biggest probability. Used twice in a transformer: on attention scores
    /// (how much should this token look at each earlier token?) and on the final logits (how likely is
    /// each vocabulary token to come next?).
    ///
    /// Numerical stability: exp(1000) overflows a float to infinity. Because softmax(x) == softmax(x - c)
    /// for any constant c, we subtract the maximum first, so the largest exponent is exp(0) = 1.
    /// REFERENCE: llama2.c run.c softmax().
    /// </summary>
    /// <param name="x">[size] scores in, probabilities out</param>
    public static void Softmax(Span<float> x)
    {
        int size = x.Length;

        // 1. find the max, for numerical stability
        float max = x[0];
        for (int i = 1; i < size; i++)
        {
            if (x[i] > max)
            {
                max = x[i];
            }
        }

        // 2. exponentiate (shifted) and sum
        float sum = 0.0f;
        for (int i = 0; i < size; i++)
        {
            x[i] = MathF.Exp(x[i] - max);
            sum += x[i];
        }

        // 3. normalize so they sum to 1
        for (int i = 0; i < size; i++)
        {
            x[i] /= sum;
        }
    }

    /// <summary>
    /// SiLU ("sigmoid linear unit", also called swish): silu(x) = x * sigmoid(x) = x / (1 + exp(-x)).
    ///
    /// CONCEPT: the non-linearity in the feed-forward block. Without some non-linear function, stacking
    /// layers of matrix multiplies would collapse into a single matrix multiply. SiLU is smooth, close to 0
    /// for negative inputs and close to x for large positive inputs.
    /// REFERENCE: llama2.c run.c forward(): val *= (1.0f / (1.0f + expf(-val))).
    /// </summary>
    public static float Silu(float x)
    {
        return x * (1.0f / (1.0f + MathF.Exp(-x)));
    }

    /// <summary>
    /// Index of the largest value. Ties go to the lowest index.
    /// REFERENCE: llama2.c run.c sample_argmax() (strict '&gt;' comparison, so the first maximum wins).
    /// </summary>
    public static int ArgMax(ReadOnlySpan<float> values)
    {
        int bestIndex = 0;
        float bestValue = values[0];
        for (int i = 1; i < values.Length; i++)
        {
            if (values[i] > bestValue)
            {
                bestIndex = i;
                bestValue = values[i];
            }
        }
        return bestIndex;
    }

    /// <summary>x[i] += delta[i]. Used for residual connections.</summary>
    public static void AddInPlace(Span<float> x, ReadOnlySpan<float> delta)
    {
        for (int i = 0; i < x.Length; i++)
        {
            x[i] += delta[i];
        }
    }
}
