using System.Globalization;
using BrettAI.Core;
using BrettAI.Core.Config;
using BrettAI.Core.Weights;

namespace BrettAI.Cli.Commands;

/// <summary>`brettai inspect &lt;model&gt;`: prints the config and every tensor, so you can see what a model is made of.</summary>
public static class InspectCommand
{
    public static int Run(string[] args)
    {
        CommandLineArgs cli = CommandLineArgs.Parse(args, ["tokenizer"], []);
        if (cli.Positional.Count != 1)
        {
            throw new UsageException("inspect expects a model path.");
        }

        LoadedModel model = ModelLoader.Load(cli.Positional[0], cli.GetString("tokenizer"));
        ModelConfig c = model.Config;

        Console.WriteLine($"Model:   {cli.Positional[0]}");
        Console.WriteLine($"Format:  {model.Format}");
        Console.WriteLine($"Arch:    {c.Architecture}");
        Console.WriteLine($"File:    {model.FileSizeBytes / (1024.0 * 1024.0):F1} MB");
        Console.WriteLine();
        Console.WriteLine("Config");
        PrintConfigRow("Dim", c.Dim, "width of the hidden state (hidden_size)");
        PrintConfigRow("HiddenDim", c.HiddenDim, "feed-forward inner width (intermediate_size)");
        PrintConfigRow("NLayers", c.NLayers, "transformer layers");
        PrintConfigRow("NHeads", c.NHeads, "query heads");
        PrintConfigRow("NKvHeads", c.NKvHeads, "key/value heads" + (c.NKvHeads < c.NHeads ? $" (GQA: {c.KvMul} query heads share each)" : ""));
        PrintConfigRow("HeadDim", c.HeadDim, "width of one head");
        PrintConfigRow("VocabSize", c.VocabSize, "tokens in the vocabulary");
        PrintConfigRow("MaxSeqLen", c.MaxSeqLen, "context window (positions)");
        PrintConfigRow("RopeTheta", c.RopeTheta, "RoPE frequency base");
        PrintConfigRow("NormEpsilon", c.NormEpsilon, "RMSNorm epsilon");
        PrintConfigRow("SharedClassifier", c.SharedClassifier, "output layer reuses the embedding table");
        PrintConfigRow("RopeStyle", c.RopeStyle, c.RopeStyle == RopeStyle.Interleaved ? "RoPE pairs adjacent elements" : "RoPE pairs first half with second half");
        PrintConfigRow("UseQkNorm", c.UseQkNorm, "RMSNorm on each query/key head");
        Console.WriteLine();

        Console.WriteLine($"{"Tensor",-50} {"Shape",-16} {"DType",-6} {"Size (MB)",10}");
        Console.WriteLine(new string('-', 85));
        long totalParameters = 0;
        long totalStoredBytes = 0;
        foreach (TensorInfo tensor in model.Tensors)
        {
            string shape = "[" + string.Join(", ", tensor.Shape) + "]";
            double megabytes = tensor.StoredBytes / (1024.0 * 1024.0);
            Console.WriteLine(string.Create(CultureInfo.InvariantCulture,
                $"{tensor.Name,-50} {shape,-16} {tensor.StoredDType,-6} {megabytes,10:F2}"));
            if (tensor.ElementCount != tensor.ShapeElementCount)
            {
                Console.WriteLine($"    WARNING: array has {tensor.ElementCount} elements, shape says {tensor.ShapeElementCount}");
            }
            totalParameters += tensor.ElementCount;
            totalStoredBytes += tensor.StoredBytes;
        }
        Console.WriteLine(new string('-', 85));
        Console.WriteLine(string.Create(CultureInfo.InvariantCulture,
            $"{model.Tensors.Count} tensors, {totalParameters:N0} parameters ({totalParameters / 1e6:F1} M): {totalStoredBytes / (1024.0 * 1024.0):F1} MB in the file, {totalParameters * 4 / (1024.0 * 1024.0):F1} MB as fp32 in memory"));
        if (c.SharedClassifier)
        {
            Console.WriteLine("(the classifier shares the embedding table, so it is counted once)");
        }
        foreach (string note in model.Notes)
        {
            Console.WriteLine("Note: " + note);
        }
        return 0;
    }

    private static void PrintConfigRow(string name, object value, string meaning)
    {
        string text = Convert.ToString(value, CultureInfo.InvariantCulture) ?? "";
        Console.WriteLine($"  {name,-17} {text,-10} {meaning}");
    }
}
