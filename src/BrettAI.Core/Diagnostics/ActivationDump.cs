using System.Globalization;
using System.Text;

namespace BrettAI.Core.Diagnostics;

/// <summary>
/// Writes intermediate activations to a text file, for comparison against a reference engine
/// (--dump-activations). Used with tools/compare_activations.py.
///
/// Line format, shared with tools/llama2c/brettai_ref.c:
///     name TAB layer TAB pos TAB count TAB v0 v1 v2 ...
/// Values use 9 significant digits ("G9"), enough to reproduce a float exactly.
/// </summary>
public sealed class ActivationDump : IActivationObserver, IDisposable
{
    private readonly StreamWriter writer;
    private readonly int maxPositions;

    /// <param name="maxPositions">only positions 0..maxPositions-1 are written, to keep files small</param>
    public ActivationDump(string path, int maxPositions)
    {
        writer = new StreamWriter(path, append: false, new UTF8Encoding(false));
        writer.NewLine = "\n";
        this.maxPositions = maxPositions;
    }

    public void Observe(string name, int layer, int pos, ReadOnlySpan<float> values)
    {
        if (pos >= maxPositions)
        {
            return;
        }
        var line = new StringBuilder();
        line.Append(name).Append('\t').Append(layer).Append('\t').Append(pos).Append('\t').Append(values.Length).Append('\t');
        for (int i = 0; i < values.Length; i++)
        {
            if (i > 0)
            {
                line.Append(' ');
            }
            line.Append(values[i].ToString("G9", CultureInfo.InvariantCulture));
        }
        writer.WriteLine(line.ToString());
    }

    public void Dispose()
    {
        writer.Dispose();
    }
}
