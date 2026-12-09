using System.Text.Json;

namespace BrettAI.Tests;

/// <summary>Locates repository folders (models/, tests/golden/) from wherever the test assembly runs.</summary>
public static class TestPaths
{
    public static string RepoRoot { get; } = FindRepoRoot();

    public static string Models => Path.Combine(RepoRoot, "models");
    public static string Golden => Path.Combine(RepoRoot, "tests", "golden");

    public static string Model(string fileName) => Path.Combine(Models, fileName);
    public static string GoldenFile(string relativePath) => Path.Combine(Golden, relativePath);

    public static JsonElement ReadJson(string path) => JsonDocument.Parse(File.ReadAllText(path)).RootElement;

    public static int[] ReadIntArray(JsonElement element)
    {
        var result = new int[element.GetArrayLength()];
        int i = 0;
        foreach (JsonElement item in element.EnumerateArray())
        {
            result[i++] = item.GetInt32();
        }
        return result;
    }

    private static string FindRepoRoot()
    {
        string? dir = AppContext.BaseDirectory;
        while (dir is not null)
        {
            if (File.Exists(Path.Combine(dir, "BrettAI.slnx")))
            {
                return dir;
            }
            dir = Path.GetDirectoryName(dir);
        }
        throw new InvalidOperationException("Could not find the repository root (BrettAI.slnx).");
    }
}

/// <summary>
/// A [Fact] that is skipped automatically when the model files it needs aren't downloaded, so `dotnet test`
/// passes on a fresh clone. Paths are relative to the models/ folder.
/// </summary>
public sealed class RequiresModelFilesFactAttribute : FactAttribute
{
    public RequiresModelFilesFactAttribute(params string[] modelFiles)
    {
        foreach (string file in modelFiles)
        {
            if (!File.Exists(TestPaths.Model(file)) && !Directory.Exists(TestPaths.Model(file)))
            {
                Skip = $"Model file models/{file} not found (see README for downloads).";
                return;
            }
        }
    }
}
