using System.Text;
using System.Text.Json;

namespace BrettAI.Core.Weights;

/// <summary>One tensor's entry in a safetensors header.</summary>
/// <param name="Name">e.g. "model.layers.0.self_attn.q_proj.weight"</param>
/// <param name="DType">storage type, e.g. "BF16", "F32", "F16"</param>
/// <param name="Shape">e.g. [2048, 1024] = 2048 rows (outputs) of 1024 columns (inputs)</param>
/// <param name="DataStart">byte offset of the first byte, relative to the start of the data section</param>
/// <param name="DataEnd">byte offset just past the last byte</param>
public sealed record SafetensorsTensor(string Name, string DType, int[] Shape, long DataStart, long DataEnd)
{
    public long ElementCount
    {
        get
        {
            long n = 1;
            for (int i = 0; i < Shape.Length; i++) { n *= Shape[i]; }
            return n;
        }
    }

    public long ByteCount => DataEnd - DataStart;
}

/// <summary>
/// Reads Hugging Face's safetensors format.
///
/// CONCEPT: safetensors is a deliberately simple container for named tensors:
///
///     [8 bytes]   N = header length, unsigned 64-bit little-endian integer
///     [N bytes]   JSON header:
///                   { "__metadata__": {...},
///                     "model.norm.weight": { "dtype": "BF16", "shape": [1024], "data_offsets": [start, end] },
///                     ... one entry per tensor ... }
///     [rest]      raw tensor bytes, back to back. data_offsets are relative to the start of this section.
///
/// Unlike llama2.c's format, every tensor has a name, a shape and a dtype, so the file describes itself.
/// Unlike pickle-based PyTorch .bin files, it contains no code, so loading it is safe.
///
/// Tensors are stored row-major (C order), little-endian: the same layout BrettAI uses for float[].
/// REFERENCE: https://github.com/huggingface/safetensors (format description in the README).
/// </summary>
public sealed class SafetensorsReader : IDisposable
{
    private readonly FileStream stream;
    private readonly long dataSectionStart;
    private readonly Dictionary<string, SafetensorsTensor> tensors;

    private SafetensorsReader(FileStream stream, long dataSectionStart, Dictionary<string, SafetensorsTensor> tensors)
    {
        this.stream = stream;
        this.dataSectionStart = dataSectionStart;
        this.tensors = tensors;
    }

    /// <summary>All tensors, in file order.</summary>
    public IReadOnlyList<SafetensorsTensor> Tensors =>
        tensors.Values.OrderBy(t => t.DataStart).ToList();

    public long FileSizeBytes => stream.Length;

    public static SafetensorsReader Open(string path)
    {
        FileStream stream = File.OpenRead(path);
        try
        {
            // 1. Header length: 8 bytes, little-endian unsigned integer.
            var lengthBytes = new byte[8];
            stream.ReadExactly(lengthBytes);
            ulong headerLength = BitConverter.ToUInt64(lengthBytes);

            // 2. The JSON header.
            var headerBytes = new byte[checked((int)headerLength)];
            stream.ReadExactly(headerBytes);
            using JsonDocument header = JsonDocument.Parse(Encoding.UTF8.GetString(headerBytes));

            var tensors = new Dictionary<string, SafetensorsTensor>(StringComparer.Ordinal);
            foreach (JsonProperty property in header.RootElement.EnumerateObject())
            {
                if (property.Name == "__metadata__")
                {
                    continue; // free-form string map, e.g. {"format": "pt"}; not needed
                }
                JsonElement entry = property.Value;
                string dtype = entry.GetProperty("dtype").GetString()!;
                int[] shape = entry.GetProperty("shape").EnumerateArray().Select(e => e.GetInt32()).ToArray();
                JsonElement offsets = entry.GetProperty("data_offsets");
                long start = offsets[0].GetInt64();
                long end = offsets[1].GetInt64();
                tensors[property.Name] = new SafetensorsTensor(property.Name, dtype, shape, start, end);
            }

            // 3. Data starts right after the header.
            long dataSectionStart = 8 + (long)headerLength;
            return new SafetensorsReader(stream, dataSectionStart, tensors);
        }
        catch
        {
            stream.Dispose();
            throw;
        }
    }

    public bool Contains(string name) => tensors.ContainsKey(name);

    public SafetensorsTensor Get(string name) =>
        tensors.TryGetValue(name, out SafetensorsTensor? t) ? t : throw new KeyNotFoundException($"Tensor '{name}' is not in the safetensors file.");

    /// <summary>Reads a tensor's raw bytes as stored in the file.</summary>
    public byte[] ReadRawBytes(string name)
    {
        SafetensorsTensor tensor = Get(name);
        var bytes = new byte[checked((int)tensor.ByteCount)];
        stream.Seek(dataSectionStart + tensor.DataStart, SeekOrigin.Begin);
        stream.ReadExactly(bytes);
        return bytes;
    }

    /// <summary>
    /// Reads a tensor and converts it to fp32, whatever its stored dtype.
    /// All of BrettAI's math is fp32, so this is the only conversion point.
    /// </summary>
    /// <returns>[ElementCount] floats, row-major</returns>
    public float[] ReadAsFloat32(string name)
    {
        SafetensorsTensor tensor = Get(name);
        byte[] bytes = ReadRawBytes(name);
        var values = new float[tensor.ElementCount];
        switch (tensor.DType)
        {
            case "BF16":
                ExpectByteCount(tensor, bytesPerElement: 2);
                BFloat16.ToFloats(bytes, values);
                break;
            case "F32":
                ExpectByteCount(tensor, bytesPerElement: 4);
                Buffer.BlockCopy(bytes, 0, values, 0, bytes.Length);
                break;
            case "F16":
                ExpectByteCount(tensor, bytesPerElement: 2);
                for (int i = 0; i < values.Length; i++)
                {
                    ushort bits = (ushort)(bytes[2 * i] | (bytes[2 * i + 1] << 8));
                    values[i] = (float)BitConverter.UInt16BitsToHalf(bits);
                }
                break;
            default:
                throw new NotSupportedException($"Tensor '{name}' has dtype {tensor.DType}; BrettAI supports BF16, F16 and F32.");
        }
        return values;
    }

    private static void ExpectByteCount(SafetensorsTensor tensor, int bytesPerElement)
    {
        if (tensor.ByteCount != tensor.ElementCount * bytesPerElement)
        {
            throw new InvalidDataException(
                $"Tensor '{tensor.Name}': shape [{string.Join(", ", tensor.Shape)}] needs {tensor.ElementCount * bytesPerElement} bytes but the header says {tensor.ByteCount}.");
        }
    }

    public void Dispose()
    {
        stream.Dispose();
    }
}
