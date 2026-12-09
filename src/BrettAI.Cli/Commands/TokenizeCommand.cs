using BrettAI.Core;
using BrettAI.Core.Tokenization;

namespace BrettAI.Cli.Commands;

/// <summary>`brettai tokenize "text"`: shows how text becomes token ids.</summary>
public static class TokenizeCommand
{
    private static readonly string[] ValueOptions = ["model", "tokenizer"];

    public static int Run(string[] args)
    {
        CommandLineArgs cli = CommandLineArgs.Parse(args, ValueOptions, []);
        if (cli.Positional.Count != 1)
        {
            throw new UsageException("tokenize expects exactly one text argument (quote it).");
        }
        string text = cli.Positional[0];

        ITokenizer tokenizer = LoadTokenizer(cli);
        int[] ids = tokenizer.Encode(text);

        Console.WriteLine($"{ids.Length} tokens: [{string.Join(", ", ids)}]");
        Console.WriteLine();
        Console.WriteLine("  index      id  piece");
        for (int i = 0; i < ids.Length; i++)
        {
            Console.WriteLine($"  {i,5}  {ids[i],6}  {GenerateCommand.Quote(tokenizer.DescribeToken(ids[i]))}");
        }
        return 0;
    }

    private static ITokenizer LoadTokenizer(CommandLineArgs cli)
    {
        string? tokenizerPath = cli.GetString("tokenizer");
        string? modelPath = cli.GetString("model");
        if (modelPath is not null)
        {
            return ModelLoader.LoadTokenizer(modelPath, tokenizerPath);
        }
        if (tokenizerPath is not null && tokenizerPath.EndsWith(".bin", StringComparison.OrdinalIgnoreCase))
        {
            return Llama2cTokenizer.Load(tokenizerPath);
        }
        throw new UsageException("tokenize needs --model <file or folder> or --tokenizer <tokenizer.bin>.");
    }
}
