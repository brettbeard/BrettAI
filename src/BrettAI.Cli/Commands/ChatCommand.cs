using System.Globalization;
using BrettAI.Core;
using BrettAI.Core.Generation;
using BrettAI.Core.Model;
using BrettAI.Core.Primitives;
using BrettAI.Core.Sampling;
using BrettAI.Core.Tokenization;
using BrettAI.Core.Weights;

namespace BrettAI.Cli.Commands;

/// <summary>
/// `brettai chat`: an interactive conversation with a chat model (Qwen3).
///
/// The model is stateless; ChatSession re-sends the whole conversation each turn (see its doc comment).
/// This class is only the console UI: read a line, handle /commands, stream the answer, print stats.
/// </summary>
public static class ChatCommand
{
    private static readonly string[] ValueOptions =
        ["model", "tokenizer", "system", "temperature", "top-p", "seed", "context", "threads", "max-tokens"];
    private static readonly string[] FlagOptions = ["no-think"];

    private const string AnsiDim = "\u001b[2m";
    private const string AnsiBold = "\u001b[1m";
    private const string AnsiReset = "\u001b[0m";

    // Set while an answer is being generated; Ctrl+C cancels it. Null while waiting for input.
    private static volatile CancellationTokenSource? currentAnswer;

    public static int Run(string[] args)
    {
        CommandLineArgs cli = CommandLineArgs.Parse(args, ValueOptions, FlagOptions);
        TensorMath.ThreadCount = Math.Max(1, cli.GetInt("threads", 1));
        int maxTokens = Math.Max(0, cli.GetInt("max-tokens", 0));
        bool enableThinking = !cli.HasFlag("no-think");
        string? system = cli.GetString("system");

        Console.Error.WriteLine("Loading model...");
        LoadedModel model = ModelLoader.Load(cli.GetRequiredString("model"), cli.GetString("tokenizer"), cli.GetInt("context", 0));
        if (model.Tokenizer is not ByteLevelBpeTokenizer tokenizer)
        {
            throw new UsageException("chat needs a chat model (Qwen3). TinyStories is a plain text model: use `generate`.");
        }

        // Sampling: the model's recommended settings unless overridden on the command line.
        SamplingDefaults recommended = model.RecommendedSampling ?? new SamplingDefaults(1.0f, 0.9f);
        float temperature = Math.Max(0.0f, cli.GetFloat("temperature", recommended.Temperature));
        float topP = cli.GetFloat("top-p", recommended.TopP);
        ulong seed = cli.GetULong("seed", 0);
        if (seed == 0)
        {
            seed = (ulong)DateTimeOffset.UtcNow.ToUnixTimeSeconds();
        }

        var transformer = new Transformer(model.Config, model.Weights);
        var sampler = new Sampler(model.Config.VocabSize, temperature, topP, seed);
        var session = new ChatSession(transformer, tokenizer, sampler, model.StopTokenIds, system, enableThinking);

        PrintBanner(session, temperature, topP, seed, enableThinking, system);

        // Ctrl+C while answering: stop the answer, keep the program. Ctrl+C at the prompt: normal exit.
        Console.CancelKeyPress += (_, e) =>
        {
            CancellationTokenSource? answer = currentAnswer;
            if (answer is not null)
            {
                e.Cancel = true;
                answer.Cancel();
            }
        };

        while (true)
        {
            Console.Write(Style(AnsiBold, "> "));
            string? line = Console.ReadLine();
            if (line is null)
            {
                break; // end of input (Ctrl+Z / Ctrl+D, or a piped file ran out)
            }
            line = line.Trim();
            if (line.Length == 0)
            {
                continue;
            }
            if (line.StartsWith('/'))
            {
                if (!HandleCommand(line, session))
                {
                    break;
                }
                continue;
            }
            Answer(session, line, maxTokens);
        }
        return 0;
    }

    /// <summary>Handles a /command. Returns false to exit.</summary>
    private static bool HandleCommand(string line, ChatSession session)
    {
        switch (line.ToLowerInvariant())
        {
            case "/exit":
            case "/quit":
                return false;

            case "/clear":
                session.Clear();
                Console.WriteLine(Style(AnsiDim, "[conversation cleared: the model has forgotten everything]"));
                return true;

            case "/help":
                PrintCommands();
                return true;

            default:
                Console.WriteLine(Style(AnsiDim, $"[unknown command {line}; try /help]"));
                return true;
        }
    }

    /// <summary>Runs one turn: stream the answer, then print what happened.</summary>
    private static void Answer(ChatSession session, string userMessage, int maxTokens)
    {
        var output = new ConsoleTextWriter();
        ByteLevelBpeTokenizer tokenizer = session.Tokenizer;
        var thinking = new ThinkingTracker(tokenizer.GetAddedTokenId(ChatTemplate.ThinkStart), tokenizer.GetAddedTokenId(ChatTemplate.ThinkEnd));

        ChatTurnResult result;
        using (var cancellation = new CancellationTokenSource())
        {
            currentAnswer = cancellation;
            try
            {
                result = session.Reply(userMessage, (token, bytes) => output.Write(bytes, thinking.Next(token)), maxTokens, cancellation.Token);
            }
            catch (ContextFullException ex)
            {
                Console.WriteLine(Style(AnsiDim, $"[{ex.Message}]"));
                return;
            }
            finally
            {
                currentAnswer = null;
            }
        }
        output.Finish();
        PrintTurnStats(result, session);
    }

    private static void PrintTurnStats(ChatTurnResult r, ChatSession session)
    {
        string ending = r.StopReason switch
        {
            ChatStopReason.Cancelled => "stopped by Ctrl+C. ",
            ChatStopReason.MaxTokens => "stopped at --max-tokens. ",
            ChatStopReason.ContextFull => "context window full: use /clear. ",
            _ => "",
        };
        Console.WriteLine(Style(AnsiDim, string.Create(CultureInfo.InvariantCulture,
            $"[{ending}{r.GeneratedTokenIds.Count} tokens at {r.GenerationTokensPerSecond:F1} tok/s | " +
            $"prompt {r.PromptTokens} tokens: {r.ReusedTokens} reused from the KV cache, {r.PrefilledTokens} computed in {r.PrefillTime.TotalSeconds:F1}s | " +
            $"context {session.CachedTokenCount}/{session.ContextLength}]")));
        Console.WriteLine();
    }

    private static void PrintBanner(ChatSession session, float temperature, float topP, ulong seed, bool thinking, string? system)
    {
        Console.WriteLine(Style(AnsiBold, "BrettAI chat") + Style(AnsiDim, string.Create(CultureInfo.InvariantCulture,
            $"  (context {session.ContextLength} tokens, temperature {temperature}, top-p {topP}, seed {seed}, threads {TensorMath.ThreadCount})")));
        Console.WriteLine(Style(AnsiDim, thinking
            ? "Thinking is ON: the model reasons first (shown dimmed), then answers. --no-think turns it off."
            : "Thinking is OFF (--no-think)."));
        if (system is not null)
        {
            Console.WriteLine(Style(AnsiDim, $"System message: {system}"));
        }
        PrintCommands();
    }

    private static void PrintCommands()
    {
        Console.WriteLine(Style(AnsiDim, "Commands: /clear (forget the conversation), /exit. Ctrl+C stops an answer; at the prompt it quits."));
        Console.WriteLine();
    }

    /// <summary>ANSI styling on a terminal; plain text when output is redirected.</summary>
    private static string Style(string ansi, string text) =>
        Console.IsOutputRedirected ? text : ansi + text + AnsiReset;
}
