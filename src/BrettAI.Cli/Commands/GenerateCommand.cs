using System.Globalization;
using BrettAI.Core;
using BrettAI.Core.Diagnostics;
using BrettAI.Core.Generation;
using BrettAI.Core.Model;
using BrettAI.Core.Primitives;
using BrettAI.Core.Sampling;
using BrettAI.Core.Tokenization;

namespace BrettAI.Cli.Commands;

/// <summary>`brettai generate`: load a model, run the generation loop, stream the text.</summary>
public static class GenerateCommand
{
    private static readonly string[] ValueOptions =
        ["model", "tokenizer", "prompt", "system", "steps", "temperature", "top-p", "seed", "context", "threads", "dump-activations", "dump-positions"];
    private static readonly string[] FlagOptions = ["trace", "trace-layers", "chat", "no-think"];

    public static int Run(string[] args)
    {
        CommandLineArgs cli = CommandLineArgs.Parse(args, ValueOptions, FlagOptions);
        string modelPath = cli.GetRequiredString("model");
        string userPrompt = cli.GetString("prompt") ?? "";

        // Defaults and validation follow run.c main().
        int steps = Math.Max(0, cli.GetInt("steps", 256));
        float temperature = Math.Max(0.0f, cli.GetFloat("temperature", 1.0f));
        float topP = cli.GetFloat("top-p", 0.9f);
        if (topP < 0.0f || topP > 1.0f)
        {
            topP = 0.9f;
        }
        ulong seed = cli.GetULong("seed", 0);
        if (seed == 0)
        {
            seed = (ulong)DateTimeOffset.UtcNow.ToUnixTimeSeconds(); // REFERENCE: run.c: rng_seed = time(NULL)
        }
        bool trace = cli.HasFlag("trace");
        bool traceLayers = cli.HasFlag("trace-layers");
        TensorMath.ThreadCount = Math.Max(1, cli.GetInt("threads", 1));

        LoadedModel model = ModelLoader.Load(modelPath, cli.GetString("tokenizer"), cli.GetInt("context", 0));
        ITokenizer tokenizer = model.Tokenizer;

        // The text actually sent to the model: either the raw prompt, or the prompt wrapped in the chat template.
        string prompt = userPrompt;
        bool chat = cli.HasFlag("chat");
        bool noThink = cli.HasFlag("no-think");
        if (chat)
        {
            if (tokenizer is not ByteLevelBpeTokenizer)
            {
                throw new UsageException("--chat needs a chat model (Qwen3); TinyStories is a plain text model.");
            }
            var messages = new List<ChatMessage>();
            string? system = cli.GetString("system");
            if (system is not null)
            {
                messages.Add(new ChatMessage("system", system));
            }
            messages.Add(new ChatMessage("user", userPrompt));
            prompt = ChatTemplate.Render(messages, addGenerationPrompt: true, enableThinking: !noThink);
        }
        else if (noThink)
        {
            throw new UsageException("--no-think only applies with --chat.");
        }

        var transformer = new Transformer(model.Config, model.Weights);
        var sampler = new Sampler(model.Config.VocabSize, temperature, topP, seed);
        var generator = new Generator(transformer, tokenizer, sampler);

        // Optional observers: layer statistics and activation dumps.
        var observers = new List<IActivationObserver>();
        LayerStatsObserver? layerStats = null;
        if (traceLayers)
        {
            layerStats = new LayerStatsObserver();
            observers.Add(layerStats);
        }
        ActivationDump? dump = null;
        string? dumpPath = cli.GetString("dump-activations");
        if (dumpPath is not null)
        {
            dump = new ActivationDump(dumpPath, cli.GetInt("dump-positions", 4));
            observers.Add(dump);
        }
        if (observers.Count > 0)
        {
            transformer.Observer = new CompositeObserver(observers.ToArray());
        }

        var options = new GenerationOptions
        {
            Steps = steps,
            StopTokenIds = model.StopTokenIds,
            TraceTopK = trace ? 5 : 0,
        };

        // Thinking display (Qwen3): text between <think> and </think> is shown dimmed.
        ThinkingTracker? thinking = tokenizer is ByteLevelBpeTokenizer bpe
            ? new ThinkingTracker(bpe.GetAddedTokenId(ChatTemplate.ThinkStart), bpe.GetAddedTokenId(ChatTemplate.ThinkEnd))
            : null;
        var output = new ConsoleTextWriter();

        if (chat && !trace)
        {
            Console.Error.WriteLine($"[prompt sent to the model: {Quote(prompt)}]");
        }

        GenerationResult result;
        using (dump)
        {
            result = generator.Generate(prompt, options, step =>
            {
                if (trace)
                {
                    PrintTraceLine(step, tokenizer, layerStats);
                    return;
                }
                if (step.IsPromptToken && chat)
                {
                    return; // the chat template is shown once above, not echoed token by token
                }
                if (!tokenizer.IsSafeToPrint(step.Bytes))
                {
                    return;
                }
                ThinkingTracker.TokenKind kind = thinking?.Next(step.NextToken) ?? ThinkingTracker.TokenKind.Text;
                output.Write(step.Bytes, kind);
            });
        }
        output.Finish();

        int generated = result.Tokens.Count - result.PromptTokens.Length;
        Console.Error.WriteLine(string.Create(CultureInfo.InvariantCulture,
            $"[{result.PromptTokens.Length} prompt tokens, {Math.Max(0, generated)} generated, {result.PositionsProcessed} positions in {result.Elapsed.TotalSeconds:F2}s: {result.TokensPerSecond:F2} tokens/s; threads: {TensorMath.ThreadCount}]"));
        return 0;
    }

    private static void PrintTraceLine(GenerationStep step, ITokenizer tokenizer, LayerStatsObserver? layerStats)
    {
        string piece = Quote(tokenizer.DescribeToken(step.NextToken));
        if (step.IsPromptToken)
        {
            Console.WriteLine($"pos {step.Position,4}  prompt  {piece} ({step.NextToken})");
        }
        else
        {
            Console.WriteLine($"pos {step.Position,4}  chose   {piece} ({step.NextToken})");
            if (step.TopCandidates is not null)
            {
                foreach (TokenCandidate candidate in step.TopCandidates)
                {
                    string marker = candidate.TokenId == step.NextToken ? "*" : " ";
                    Console.WriteLine(string.Create(CultureInfo.InvariantCulture,
                        $"          {marker} {candidate.Probability,7:P2}  {Quote(tokenizer.DescribeToken(candidate.TokenId))} ({candidate.TokenId})"));
                }
            }
        }

        if (layerStats is not null)
        {
            foreach (VectorStats s in layerStats.Latest)
            {
                string label = s.Layer < 0 ? "embed" : $"L{s.Layer,2}";
                Console.WriteLine(string.Create(CultureInfo.InvariantCulture,
                    $"            {label,-5}  mean {s.Mean,9:F4}  std {s.StdDev,9:F4}  min {s.Min,9:F3}  max {s.Max,9:F3}"));
            }
        }
    }

    /// <summary>Shows a token piece with visible quotes and escaped newlines/tabs.</summary>
    public static string Quote(string piece)
    {
        return "\"" + piece.Replace("\n", "\\n").Replace("\r", "\\r").Replace("\t", "\\t") + "\"";
    }
}
