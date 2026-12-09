using System.Globalization;

namespace BrettAI.Cli;

/// <summary>
/// A deliberately small command-line parser: `brettai &lt;command&gt; [positional...] [--option value] [--flag]`.
///
/// Options listed as flags take no value; every other "--name" consumes the next argument as its value.
/// Unknown options are an error, so typos don't silently fall back to defaults.
/// </summary>
public sealed class CommandLineArgs
{
    private readonly Dictionary<string, string> options = new(StringComparer.Ordinal);
    private readonly HashSet<string> flags = new(StringComparer.Ordinal);

    private CommandLineArgs(string command, List<string> positional)
    {
        Command = command;
        Positional = positional;
    }

    public string Command { get; }
    public IReadOnlyList<string> Positional { get; }

    /// <param name="valueOptions">option names (without --) that take a value</param>
    /// <param name="flagOptions">option names (without --) that are on/off switches</param>
    public static CommandLineArgs Parse(string[] args, IReadOnlyCollection<string> valueOptions, IReadOnlyCollection<string> flagOptions)
    {
        if (args.Length == 0)
        {
            throw new UsageException("No command given.");
        }

        var parsed = new CommandLineArgs(args[0], new List<string>());
        var positional = (List<string>)parsed.Positional;

        for (int i = 1; i < args.Length; i++)
        {
            string arg = args[i];
            if (!arg.StartsWith("--", StringComparison.Ordinal))
            {
                positional.Add(arg);
                continue;
            }

            string name = arg[2..];
            if (flagOptions.Contains(name))
            {
                parsed.flags.Add(name);
            }
            else if (valueOptions.Contains(name))
            {
                if (i + 1 >= args.Length)
                {
                    throw new UsageException($"Option --{name} needs a value.");
                }
                parsed.options[name] = args[i + 1];
                i++;
            }
            else
            {
                throw new UsageException($"Unknown option --{name} for '{parsed.Command}'.");
            }
        }
        return parsed;
    }

    public bool HasFlag(string name) => flags.Contains(name);

    public string? GetString(string name) => options.TryGetValue(name, out string? value) ? value : null;

    public string GetRequiredString(string name) =>
        GetString(name) ?? throw new UsageException($"Missing required option --{name}.");

    public int GetInt(string name, int defaultValue)
    {
        string? text = GetString(name);
        if (text is null)
        {
            return defaultValue;
        }
        if (!int.TryParse(text, NumberStyles.Integer, CultureInfo.InvariantCulture, out int value))
        {
            throw new UsageException($"--{name} expects an integer, got '{text}'.");
        }
        return value;
    }

    public ulong GetULong(string name, ulong defaultValue)
    {
        string? text = GetString(name);
        if (text is null)
        {
            return defaultValue;
        }
        if (!ulong.TryParse(text, NumberStyles.Integer, CultureInfo.InvariantCulture, out ulong value))
        {
            throw new UsageException($"--{name} expects a non-negative integer, got '{text}'.");
        }
        return value;
    }

    public float GetFloat(string name, float defaultValue)
    {
        string? text = GetString(name);
        if (text is null)
        {
            return defaultValue;
        }
        if (!float.TryParse(text, NumberStyles.Float, CultureInfo.InvariantCulture, out float value))
        {
            throw new UsageException($"--{name} expects a number, got '{text}'.");
        }
        return value;
    }
}

/// <summary>Thrown for bad command-line input; Program prints the message plus usage.</summary>
public sealed class UsageException(string message) : Exception(message);
