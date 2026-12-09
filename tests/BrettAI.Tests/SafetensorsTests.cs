using System.Text;
using BrettAI.Core.Weights;

namespace BrettAI.Tests;

public class BFloat16Tests
{
    [Fact]
    public void KnownBitPatterns_ConvertExactly()
    {
        // bf16 is the top 16 bits of an fp32: append 16 zero bits and reinterpret.
        Assert.Equal(1.0f, BFloat16.ToFloat(0x3F80));     // fp32 0x3F800000
        Assert.Equal(-3.0f, BFloat16.ToFloat(0xC040));    // fp32 0xC0400000
        Assert.Equal(0.0f, BFloat16.ToFloat(0x0000));
        Assert.Equal(0.5f, BFloat16.ToFloat(0x3F00));
        Assert.Equal(float.PositiveInfinity, BFloat16.ToFloat(0x7F80));
        // 3.140625 is the bf16 closest to pi: only ~3 significant digits survive
        Assert.Equal(3.140625f, BFloat16.ToFloat(0x4049));
    }

    [Fact]
    public void ToFloats_ReadsLittleEndianPairs()
    {
        byte[] bytes = [0x80, 0x3F, 0x40, 0xC0];          // 0x3F80, 0xC040 stored low byte first
        float[] values = new float[2];
        BFloat16.ToFloats(bytes, values);
        Assert.Equal([1.0f, -3.0f], values);
    }
}

public class SafetensorsReaderTests
{
    [Fact]
    public void ReadsHandMadeFile()
    {
        // Two tensors: "a" = bf16 [2, 2], "b" = f32 [3].
        string header = """{"__metadata__":{"format":"pt"},"a":{"dtype":"BF16","shape":[2,2],"data_offsets":[0,8]},"b":{"dtype":"F32","shape":[3],"data_offsets":[8,20]}}""";
        byte[] headerBytes = Encoding.UTF8.GetBytes(header);
        string path = Path.GetTempFileName();
        try
        {
            using (var writer = new BinaryWriter(File.Create(path)))
            {
                writer.Write((ulong)headerBytes.Length);
                writer.Write(headerBytes);
                foreach (ushort bf16 in new ushort[] { 0x3F80, 0x4000, 0xC040, 0x3F00 }) writer.Write(bf16); // 1, 2, -3, 0.5
                foreach (float f in new[] { 1.5f, -2.25f, 1e-3f }) writer.Write(f);
            }

            using SafetensorsReader reader = SafetensorsReader.Open(path);
            Assert.Equal(2, reader.Tensors.Count);
            Assert.Equal([2, 2], reader.Get("a").Shape);
            Assert.Equal("BF16", reader.Get("a").DType);
            Assert.Equal([1f, 2f, -3f, 0.5f], reader.ReadAsFloat32("a"));
            Assert.Equal([1.5f, -2.25f, 1e-3f], reader.ReadAsFloat32("b"));
            Assert.Throws<KeyNotFoundException>(() => reader.Get("missing"));
        }
        finally
        {
            File.Delete(path);
        }
    }
}
