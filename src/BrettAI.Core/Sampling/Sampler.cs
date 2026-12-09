using BrettAI.Core.Primitives;

namespace BrettAI.Core.Sampling;

/// <summary>
/// Picks the next token from the model's logits.
///
/// CONCEPT: the model doesn't output a token; it outputs a score for EVERY token. Choosing one is a separate
/// decision with knobs:
///   * temperature 0 ("greedy"): always take the highest-scoring token. Deterministic, can get repetitive.
///   * temperature T &gt; 0: divide the logits by T, softmax into probabilities, then draw at random.
///     T &lt; 1 sharpens the distribution (safer), T &gt; 1 flattens it (more surprising).
///   * top-p ("nucleus") p: before drawing, throw away the unlikely tail: keep the smallest set of most-likely
///     tokens whose probabilities add up to more than p. Prevents rare nonsense tokens from ever being picked.
///
/// REFERENCE: llama2.c run.c sample(), sample_argmax(), sample_mult(), sample_topp().
/// </summary>
public sealed class Sampler
{
    private readonly XorShiftRng rng;

    // candidates: [VocabSize] = scratch space for top-p sorting (run.c: probindex)
    private readonly ProbabilityIndex[] candidates;

    public Sampler(int vocabSize, float temperature, float topP, ulong seed)
    {
        Temperature = temperature;
        TopP = topP;
        rng = new XorShiftRng(seed);
        candidates = new ProbabilityIndex[vocabSize];
    }

    public float Temperature { get; }
    public float TopP { get; }

    /// <summary>
    /// Chooses the next token. NOTE: like run.c, this modifies `logits` in place (temperature scaling and
    /// softmax turn them into probabilities). Copy them first if you still need the raw logits.
    /// </summary>
    /// <param name="logits">[VocabSize] raw scores from the model</param>
    public int SampleNextToken(float[] logits)
    {
        // Greedy: no randomness at all.
        if (Temperature == 0.0f)
        {
            return TensorMath.ArgMax(logits);
        }

        // 1. Temperature: logits / T. (Done as a division, as in run.c, for identical rounding.)
        for (int i = 0; i < logits.Length; i++)
        {
            logits[i] /= Temperature;
        }

        // 2. Softmax: logits -> probabilities
        TensorMath.Softmax(logits);
        float[] probabilities = logits;

        // 3. Flip a coin in [0, 1). REFERENCE: run.c draws the coin BEFORE choosing the sampling method,
        // so the random sequence is consumed identically either way.
        float coin = rng.NextFloat();

        if (TopP <= 0 || TopP >= 1)
        {
            return SampleFromDistribution(probabilities, coin);
        }
        return SampleTopP(probabilities, TopP, coin);
    }

    /// <summary>
    /// Draws an index according to the probabilities by walking the cumulative distribution:
    /// with probabilities [0.5, 0.3, 0.2], a coin below 0.5 picks 0, below 0.8 picks 1, otherwise 2.
    /// REFERENCE: run.c sample_mult().
    /// </summary>
    /// <param name="probabilities">[n], summing to 1</param>
    /// <param name="coin">uniform random number in [0, 1)</param>
    public static int SampleFromDistribution(ReadOnlySpan<float> probabilities, float coin)
    {
        float cumulative = 0.0f;
        for (int i = 0; i < probabilities.Length; i++)
        {
            cumulative += probabilities[i];
            if (coin < cumulative)
            {
                return i;
            }
        }
        return probabilities.Length - 1; // in case rounding made the total slightly less than 1
    }

    /// <summary>
    /// Top-p (nucleus) sampling.
    ///   1. Sort tokens by probability, most likely first.
    ///   2. Keep the shortest prefix whose cumulative probability exceeds topP.
    ///   3. Draw from that prefix, as if its probabilities were rescaled to sum to 1.
    ///
    /// Optimization copied from run.c (kept because it changes which elements get sorted, and we want identical
    /// results): a token with probability below (1 - topP) / (n - 1) can never be in the nucleus, so it is
    /// dropped before sorting.
    ///
    /// REFERENCE: run.c sample_topp(). One unavoidable difference: run.c uses C's qsort, which doesn't define
    /// the order of tokens with exactly equal probability. We break ties by token id so the result is at
    /// least deterministic. Exact ties among the top candidates are very rare in practice.
    /// </summary>
    public int SampleTopP(float[] probabilities, float topP, float coin)
    {
        int n = probabilities.Length;

        // 1. collect candidates that could possibly be in the nucleus
        float cutoff = (1.0f - topP) / (n - 1);
        int count = 0;
        for (int i = 0; i < n; i++)
        {
            if (probabilities[i] >= cutoff)
            {
                candidates[count] = new ProbabilityIndex(probabilities[i], i);
                count++;
            }
        }

        // sort them, most probable first
        Array.Sort(candidates, 0, count, ProbabilityIndex.MostLikelyFirst);

        // 2. find where the cumulative probability first exceeds topP
        float cumulative = 0.0f;
        int lastIndex = count - 1; // if rounding keeps us from exceeding topP, use all candidates
        for (int i = 0; i < count; i++)
        {
            cumulative += candidates[i].Probability;
            if (cumulative > topP)
            {
                lastIndex = i;
                break;
            }
        }

        // 3. draw within the nucleus: scale the coin by the nucleus' total instead of renormalizing every probability
        float r = coin * cumulative;
        float cdf = 0.0f;
        for (int i = 0; i <= lastIndex; i++)
        {
            cdf += candidates[i].Probability;
            if (r < cdf)
            {
                return candidates[i].Index;
            }
        }
        return candidates[lastIndex].Index; // rounding safety net
    }

    /// <summary>A token id with its probability. REFERENCE: run.c struct ProbIndex.</summary>
    public readonly record struct ProbabilityIndex(float Probability, int Index)
    {
        public static readonly IComparer<ProbabilityIndex> MostLikelyFirst = Comparer<ProbabilityIndex>.Create((a, b) =>
        {
            if (a.Probability > b.Probability) return -1;
            if (a.Probability < b.Probability) return 1;
            return a.Index.CompareTo(b.Index);
        });
    }
}
