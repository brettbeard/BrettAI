namespace BrettAI.Core.Diagnostics;

/// <summary>Summary statistics of one vector.</summary>
public sealed record VectorStats(int Layer, float Mean, float StdDev, float Min, float Max)
{
    public static VectorStats Compute(int layer, ReadOnlySpan<float> values)
    {
        double sum = 0;
        float min = float.PositiveInfinity;
        float max = float.NegativeInfinity;
        for (int i = 0; i < values.Length; i++)
        {
            sum += values[i];
            if (values[i] < min) min = values[i];
            if (values[i] > max) max = values[i];
        }
        double mean = sum / values.Length;

        double sumSquaredDiff = 0;
        for (int i = 0; i < values.Length; i++)
        {
            double d = values[i] - mean;
            sumSquaredDiff += d * d;
        }
        double std = Math.Sqrt(sumSquaredDiff / values.Length);
        return new VectorStats(layer, (float)mean, (float)std, min, max);
    }
}

/// <summary>
/// Records statistics of the hidden state x after every layer (--trace-layers).
///
/// CONCEPT: watching the residual stream's size change layer by layer shows the forward pass at work:
/// typically the spread grows as each layer adds its contribution, and a few dimensions get very large values.
/// </summary>
public sealed class LayerStatsObserver : IActivationObserver
{
    private readonly List<VectorStats> current = new();

    /// <summary>Stats for the most recent forward pass: the embedding (layer -1) then each layer's output.</summary>
    public IReadOnlyList<VectorStats> Latest => current;

    public void Observe(string name, int layer, int pos, ReadOnlySpan<float> values)
    {
        if (name == "embedding")
        {
            current.Clear();
            current.Add(VectorStats.Compute(-1, values));
        }
        else if (name == "x_after_ffn")
        {
            current.Add(VectorStats.Compute(layer, values));
        }
    }
}

/// <summary>Sends each observation to several observers.</summary>
public sealed class CompositeObserver(params IActivationObserver[] observers) : IActivationObserver
{
    public void Observe(string name, int layer, int pos, ReadOnlySpan<float> values)
    {
        foreach (IActivationObserver observer in observers)
        {
            observer.Observe(name, layer, pos, values);
        }
    }
}
