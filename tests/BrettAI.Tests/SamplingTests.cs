using System.Text.Json;
using BrettAI.Core.Sampling;

namespace BrettAI.Tests;

public class SamplingTests
{
    [Fact]
    public void XorShiftRng_MatchesLlama2cSequence()
    {
        // tests/golden/llama2c/rng.json was produced by run.c's random_u32 / random_f32 with seed 42
        // (tools/llama2c/brettai_ref.exe rng 42 10).
        JsonElement golden = TestPaths.ReadJson(TestPaths.GoldenFile("llama2c/rng.json"));
        ulong seed = golden.GetProperty("seed").GetUInt64();

        var rng = new XorShiftRng(seed);
        foreach (JsonElement expected in golden.GetProperty("u32").EnumerateArray())
        {
            Assert.Equal(expected.GetUInt32(), rng.NextUInt32());
        }

        rng = new XorShiftRng(seed);
        foreach (JsonElement expected in golden.GetProperty("f32").EnumerateArray())
        {
            Assert.Equal(expected.GetSingle(), rng.NextFloat());
        }
    }

    [Fact]
    public void XorShiftRng_FirstValuesForSeed42()
    {
        // The same check with the numbers written out, so you can see them.
        var rng = new XorShiftRng(42);
        Assert.Equal(1456360119u, rng.NextUInt32());
        Assert.Equal(3359763283u, rng.NextUInt32());
        Assert.Equal(3393612768u, rng.NextUInt32());
    }

    [Fact]
    public void Greedy_PicksArgMax_AndLeavesLogitsUnchanged()
    {
        var sampler = new Sampler(vocabSize: 4, temperature: 0f, topP: 0.9f, seed: 1);
        float[] logits = [1.0f, 3.0f, 2.0f, -1.0f];
        Assert.Equal(1, sampler.SampleNextToken(logits));
        Assert.Equal([1.0f, 3.0f, 2.0f, -1.0f], logits);
    }

    [Fact]
    public void SampleFromDistribution_WalksTheCumulativeDistribution()
    {
        float[] p = [0.5f, 0.3f, 0.2f];        // cumulative: 0.5, 0.8, 1.0
        Assert.Equal(0, Sampler.SampleFromDistribution(p, 0.00f));
        Assert.Equal(0, Sampler.SampleFromDistribution(p, 0.49f));
        Assert.Equal(1, Sampler.SampleFromDistribution(p, 0.50f));
        Assert.Equal(1, Sampler.SampleFromDistribution(p, 0.79f));
        Assert.Equal(2, Sampler.SampleFromDistribution(p, 0.81f));
        Assert.Equal(2, Sampler.SampleFromDistribution(p, 0.9999f));
    }

    [Fact]
    public void TopP_OnlyKeepsTheNucleus()
    {
        // Sorted: 0.5 (id 2), 0.3 (id 0), 0.15 (id 3), 0.05 (id 1).
        // With p = 0.7 the cumulative sum passes 0.7 at the 2nd token (0.5 + 0.3 = 0.8),
        // so only ids 2 and 0 can ever be chosen. The coin is scaled by 0.8:
        //   coin * 0.8 < 0.5  -> id 2,  otherwise -> id 0.
        var sampler = new Sampler(vocabSize: 4, temperature: 1f, topP: 0.7f, seed: 1);
        float[] p = [0.3f, 0.05f, 0.5f, 0.15f];
        Assert.Equal(2, sampler.SampleTopP(p, 0.7f, coin: 0.0f));
        Assert.Equal(2, sampler.SampleTopP(p, 0.7f, coin: 0.6f));   // 0.48 < 0.5
        Assert.Equal(0, sampler.SampleTopP(p, 0.7f, coin: 0.7f));   // 0.56 >= 0.5
        Assert.Equal(0, sampler.SampleTopP(p, 0.7f, coin: 0.999f));
    }

    [Fact]
    public void FixedSeed_GivesReproducibleSamples()
    {
        float[] baseLogits = [0.1f, 1.5f, 0.3f, 2.0f, -0.5f, 1.0f];

        int[] Run()
        {
            var sampler = new Sampler(vocabSize: baseLogits.Length, temperature: 0.8f, topP: 0.9f, seed: 1234);
            var picks = new int[20];
            for (int i = 0; i < picks.Length; i++)
            {
                picks[i] = sampler.SampleNextToken((float[])baseLogits.Clone());
            }
            return picks;
        }

        Assert.Equal(Run(), Run());
    }

    [Fact]
    public void Temperature_SamplingMatchesManualComputation()
    {
        // With top-p off (1.0), one sample = softmax(logits / T), then walk the CDF with the rng's first float.
        float[] logits = [1.0f, 2.0f, 0.5f];
        const float temperature = 0.5f;
        const ulong seed = 42;

        float coin = new XorShiftRng(seed).NextFloat();       // 0.339085221 (see rng.json)
        float[] probabilities = [1.0f / temperature, 2.0f / temperature, 0.5f / temperature];
        BrettAI.Core.Primitives.TensorMath.Softmax(probabilities);
        int expected = Sampler.SampleFromDistribution(probabilities, coin);

        var sampler = new Sampler(vocabSize: 3, temperature, topP: 1.0f, seed);
        Assert.Equal(expected, sampler.SampleNextToken(logits));
    }
}
