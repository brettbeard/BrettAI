using BrettAI.Core.Primitives;

namespace BrettAI.Core.Diagnostics;

/// <summary>One candidate for the next token, with the probability the model gave it.</summary>
public sealed record TokenCandidate(int TokenId, float Probability);

/// <summary>
/// Shows what the model was "thinking" at each step: its most likely next tokens (--trace).
///
/// The probabilities are the model's raw distribution (softmax of the logits at temperature 1), regardless
/// of the sampling temperature, so you see the model's own opinion rather than the sampler's adjustment.
/// </summary>
public static class TokenTrace
{
    /// <param name="logits">[VocabSize] raw logits (not modified)</param>
    public static IReadOnlyList<TokenCandidate> TopCandidates(ReadOnlySpan<float> logits, int k)
    {
        // probabilities: [VocabSize] = softmax of a copy of the logits
        float[] probabilities = logits.ToArray();
        TensorMath.Softmax(probabilities);

        // Simple selection of the k largest: k passes over the array. k is tiny (5), so this is fine and obvious.
        var result = new List<TokenCandidate>(k);
        var taken = new HashSet<int>();
        for (int round = 0; round < k && round < probabilities.Length; round++)
        {
            int best = -1;
            for (int i = 0; i < probabilities.Length; i++)
            {
                if (taken.Contains(i))
                {
                    continue;
                }
                if (best == -1 || probabilities[i] > probabilities[best])
                {
                    best = i;
                }
            }
            taken.Add(best);
            result.Add(new TokenCandidate(best, probabilities[best]));
        }
        return result;
    }
}
