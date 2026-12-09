using System.Text;
using BrettAI.Cli;
using BrettAI.Cli.Commands;

// Entry point: dispatch to one command class per sub-command.
Console.OutputEncoding = new UTF8Encoding(false);

try
{
    if (args.Length == 0 || args[0] is "-h" or "--help" or "help")
    {
        PrintUsage();
        return args.Length == 0 ? 1 : 0;
    }

    return args[0] switch
    {
        "generate" => GenerateCommand.Run(args),
        "chat" => ChatCommand.Run(args),
        "tokenize" => TokenizeCommand.Run(args),
        "inspect" => InspectCommand.Run(args),
        _ => throw new UsageException($"Unknown command '{args[0]}'."),
    };
}
catch (UsageException ex)
{
    Console.Error.WriteLine($"error: {ex.Message}");
    Console.Error.WriteLine();
    PrintUsage();
    return 2;
}
catch (Exception ex) when (ex is IOException or InvalidDataException or ArgumentException)
{
    Console.Error.WriteLine($"error: {ex.Message}");
    return 1;
}

static void PrintUsage()
{
    Console.Error.WriteLine("""
        BrettAI: an educational LLM inference engine.

        Usage:
          brettai generate --model <file> [--tokenizer <file>] [--prompt <text>] [--steps N]
                           [--temperature T] [--top-p P] [--seed S]
                           [--trace] [--trace-layers] [--dump-activations <file>] [--dump-positions N]
                           [--chat [--no-think] [--system <text>]] [--context N] [--threads N]
          brettai chat --model <Qwen3 folder> [--system <text>] [--no-think] [--temperature T] [--top-p P]
                       [--seed S] [--max-tokens N] [--context N] [--threads N]
          brettai tokenize "<text>" --model <file> | --tokenizer <file>
          brettai inspect <model>

        generate options (defaults follow llama2.c's run.c):
          --steps N           total positions including the prompt; 0 = whole context window (default 256)
          --temperature T     0 = greedy (always the most likely token); default 1.0
          --top-p P           nucleus sampling threshold in (0,1); 1 = off; default 0.9
          --seed S            random seed; default: current time
          --trace             show the top 5 candidate tokens and probabilities at every step
          --trace-layers      with --trace: also show mean/std/min/max of the hidden state after each layer
          --dump-activations  write intermediate vectors to a file (see docs/VERIFYING.md)
          --dump-positions N  how many positions to dump (default 4)
          --chat              wrap the prompt in the model's chat template (Qwen3)
          --no-think          with --chat: skip Qwen3's thinking step
          --system <text>     with --chat: a system message (role, tone, rules)

        chat options:
          --temperature/--top-p   default: the model's generation_config.json (Qwen3: 0.6 / 0.95)
          --max-tokens N          limit each answer to N tokens; default 0 = no limit
          In the chat: /clear forgets the conversation, /exit quits. Ctrl+C stops the current answer.

        common options:
          --context N         KV cache size in tokens (Qwen3; default 2048)
          --threads N         threads for matrix multiplies; same results, faster (default 1)

        Examples:
          brettai generate --model models/stories15M.bin --prompt "Once upon a time" --steps 200 --temperature 0
          brettai chat --model models/Qwen3-0.6B --threads 8
        """);
}
