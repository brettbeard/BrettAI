using System.Text.Json;
using BrettAI.Core.Config;

namespace BrettAI.Core.Weights;

/// <summary>The result of loading a Hugging Face Qwen3 model folder.</summary>
public sealed record Qwen3Model(
    ModelConfig Config,
    TransformerWeights Weights,
    IReadOnlyList<TensorInfo> Tensors,
    IReadOnlyList<string> Notes,
    long FileSizeBytes,
    IReadOnlySet<int> EosTokenIds,
    SamplingDefaults? RecommendedSampling);

/// <summary>Sampling settings the model's authors recommend (generation_config.json).</summary>
public sealed record SamplingDefaults(float Temperature, float TopP);

/// <summary>
/// Loads a Hugging Face Qwen3 model folder: config.json (hyperparameters) + model.safetensors (weights).
///
/// CONCEPT: Hugging Face splits a model into a JSON config and a weights file whose tensors have descriptive
/// names. This class reads the numbers from config.json (never from memory or constants) and maps each tensor
/// name onto BrettAI's TransformerWeights:
///
///     model.embed_tokens.weight                         -> TokenEmbedding   [VocabSize, Dim]
///     model.layers.{i}.input_layernorm.weight           -> AttentionNorm    [Dim]
///     model.layers.{i}.self_attn.q_proj.weight          -> Wq               [QDim, Dim]
///     model.layers.{i}.self_attn.k_proj.weight          -> Wk               [KvDim, Dim]
///     model.layers.{i}.self_attn.v_proj.weight          -> Wv               [KvDim, Dim]
///     model.layers.{i}.self_attn.o_proj.weight          -> Wo               [Dim, QDim]
///     model.layers.{i}.self_attn.q_norm.weight          -> QNorm            [HeadDim]      (QWEN3 DIFFERENCE)
///     model.layers.{i}.self_attn.k_norm.weight          -> KNorm            [HeadDim]      (QWEN3 DIFFERENCE)
///     model.layers.{i}.post_attention_layernorm.weight  -> FeedForwardNorm  [Dim]
///     model.layers.{i}.mlp.gate_proj.weight             -> W1 (gate)        [HiddenDim, Dim]
///     model.layers.{i}.mlp.down_proj.weight             -> W2 (down)        [Dim, HiddenDim]
///     model.layers.{i}.mlp.up_proj.weight               -> W3 (up)          [HiddenDim, Dim]
///     model.norm.weight                                 -> FinalNorm        [Dim]
///     lm_head.weight                                    -> Classifier, unless tie_word_embeddings is true
///
/// PyTorch's nn.Linear stores its weight as [out_features, in_features], row-major: exactly the layout
/// TensorMath.MatVec expects, so no transposing is needed.
///
/// Every tensor in the file must be used. An unexpected tensor (a bias, say) throws, because silently ignoring
/// it would produce a model that runs but computes the wrong thing.
///
/// REFERENCE: transformers models/qwen3/modeling_qwen3.py (module names) and configuration_qwen3.py.
/// </summary>
public static class Qwen3ModelLoader
{
    /// <param name="modelDirectory">folder containing config.json and model.safetensors</param>
    /// <param name="contextLength">
    /// how many positions to allocate in the KV cache. The model supports up to max_position_embeddings (40,960
    /// for Qwen3-0.6B), but a full-size fp32 KV cache would take several GB, so we allocate only what we use.
    /// </param>
    public static Qwen3Model Load(string modelDirectory, int contextLength)
    {
        ModelConfig config = ReadConfig(Path.Combine(modelDirectory, "config.json"), contextLength);
        IReadOnlySet<int> eosTokenIds = ReadEosTokenIds(modelDirectory);
        SamplingDefaults? sampling = ReadSamplingDefaults(modelDirectory);

        string weightsPath = Path.Combine(modelDirectory, "model.safetensors");
        using SafetensorsReader file = SafetensorsReader.Open(weightsPath);

        var used = new HashSet<string>(StringComparer.Ordinal);
        var notes = new List<string>();

        // Reads a tensor, checks its shape against the config, converts bf16 -> fp32, and marks it as used.
        float[] Load(string name, params int[] expectedShape)
        {
            SafetensorsTensor tensor = file.Get(name);
            if (!tensor.Shape.SequenceEqual(expectedShape))
            {
                throw new InvalidDataException(
                    $"Tensor '{name}' has shape [{string.Join(", ", tensor.Shape)}], but config.json implies [{string.Join(", ", expectedShape)}].");
            }
            used.Add(name);
            return file.ReadAsFloat32(name);
        }

        float[] tokenEmbedding = Load("model.embed_tokens.weight", config.VocabSize, config.Dim);

        var layers = new LayerWeights[config.NLayers];
        for (int l = 0; l < config.NLayers; l++)
        {
            string p = $"model.layers.{l}.";
            layers[l] = new LayerWeights
            {
                AttentionNorm = Load(p + "input_layernorm.weight", config.Dim),
                Wq = Load(p + "self_attn.q_proj.weight", config.QDim, config.Dim),
                Wk = Load(p + "self_attn.k_proj.weight", config.KvDim, config.Dim),
                Wv = Load(p + "self_attn.v_proj.weight", config.KvDim, config.Dim),
                Wo = Load(p + "self_attn.o_proj.weight", config.Dim, config.QDim),
                QNorm = Load(p + "self_attn.q_norm.weight", config.HeadDim),
                KNorm = Load(p + "self_attn.k_norm.weight", config.HeadDim),
                FeedForwardNorm = Load(p + "post_attention_layernorm.weight", config.Dim),
                // Hugging Face names -> llama2.c names: gate = w1, down = w2, up = w3.
                // REFERENCE: modeling_qwen3.py Qwen3MLP: down_proj(act_fn(gate_proj(x)) * up_proj(x)).
                W1 = Load(p + "mlp.gate_proj.weight", config.HiddenDim, config.Dim),
                W2 = Load(p + "mlp.down_proj.weight", config.Dim, config.HiddenDim),
                W3 = Load(p + "mlp.up_proj.weight", config.HiddenDim, config.Dim),
            };
        }

        float[] finalNorm = Load("model.norm.weight", config.Dim);

        float[] classifier;
        if (config.SharedClassifier)
        {
            // Tied embeddings: the classifier IS the embedding table (same array object, so no extra 622 MB).
            // The Qwen3-0.6B file nevertheless contains an lm_head.weight. Hugging Face ignores it for tied models
            // (Qwen3ForCausalLM._tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}), and in this
            // file it is byte-for-byte identical to embed_tokens, so we skip it too.
            classifier = tokenEmbedding;
            if (file.Contains("lm_head.weight"))
            {
                used.Add("lm_head.weight");
                notes.Add("lm_head.weight is in the file but not loaded: tie_word_embeddings is true, so the classifier reuses model.embed_tokens.weight.");
            }
        }
        else
        {
            classifier = Load("lm_head.weight", config.VocabSize, config.Dim);
        }

        // Every tensor in the file must have been mapped.
        var unused = new List<string>();
        foreach (SafetensorsTensor tensor in file.Tensors)
        {
            if (!used.Contains(tensor.Name))
            {
                unused.Add(tensor.Name);
            }
        }
        if (unused.Count > 0)
        {
            throw new InvalidDataException(
                $"model.safetensors contains tensors BrettAI doesn't know how to use: {string.Join(", ", unused.Take(10))}. " +
                "Refusing to run a model with ignored weights.");
        }

        var tensors = new List<TensorInfo>();
        foreach (SafetensorsTensor t in file.Tensors)
        {
            if (config.SharedClassifier && t.Name == "lm_head.weight")
            {
                continue; // not loaded; see the note
            }
            tensors.Add(new TensorInfo(t.Name, t.Shape, t.ElementCount, t.DType, t.ByteCount));
        }

        var weights = new TransformerWeights
        {
            TokenEmbedding = tokenEmbedding,
            Layers = layers,
            FinalNorm = finalNorm,
            Classifier = classifier,
        };
        return new Qwen3Model(config, weights, tensors, notes, file.FileSizeBytes, eosTokenIds, sampling);
    }

    /// <summary>
    /// Reads config.json into a ModelConfig. Every number comes from the file; settings we don't implement
    /// (biases, RoPE scaling, sliding-window attention) are checked and rejected rather than ignored.
    /// </summary>
    public static ModelConfig ReadConfig(string configPath, int contextLength)
    {
        using JsonDocument doc = JsonDocument.Parse(File.ReadAllText(configPath));
        JsonElement c = doc.RootElement;

        string modelType = c.GetProperty("model_type").GetString() ?? "";
        if (modelType != "qwen3")
        {
            throw new NotSupportedException($"config.json model_type is '{modelType}'; this loader handles 'qwen3'.");
        }
        Require(c, "hidden_act", "silu");
        RequireFalseOrMissing(c, "attention_bias");        // Qwen3: no q/k/v/o biases (Qwen2 had q/k/v biases)
        RequireFalseOrMissing(c, "use_sliding_window");    // all layers use full attention
        RequireNullOrMissing(c, "rope_scaling");           // plain RoPE, no YaRN / linear scaling

        int dim = c.GetProperty("hidden_size").GetInt32();
        int nHeads = c.GetProperty("num_attention_heads").GetInt32();

        // QWEN3 DIFFERENCE: head_dim is given explicitly and is NOT hidden_size / num_attention_heads
        // (Qwen3-0.6B: 128, while 1024 / 16 = 64). So the query vector (16 x 128 = 2048) is wider than the hidden state.
        int headDim = c.TryGetProperty("head_dim", out JsonElement hd) ? hd.GetInt32() : dim / nHeads;

        int maxPositions = c.GetProperty("max_position_embeddings").GetInt32();
        if (contextLength <= 0 || contextLength > maxPositions)
        {
            contextLength = maxPositions;
        }

        return new ModelConfig
        {
            Dim = dim,
            HiddenDim = c.GetProperty("intermediate_size").GetInt32(),
            NLayers = c.GetProperty("num_hidden_layers").GetInt32(),
            NHeads = nHeads,
            NKvHeads = c.GetProperty("num_key_value_heads").GetInt32(),
            HeadDim = headDim,
            VocabSize = c.GetProperty("vocab_size").GetInt32(),
            MaxSeqLen = contextLength,
            RopeTheta = ReadRopeTheta(c),
            NormEpsilon = c.GetProperty("rms_norm_eps").GetSingle(),
            SharedClassifier = c.TryGetProperty("tie_word_embeddings", out JsonElement tie) && tie.GetBoolean(),
            // REFERENCE: modeling_qwen3.py rotate_half() pairs the first and second half of each head.
            RopeStyle = RopeStyle.HalfSplit,
            // REFERENCE: modeling_qwen3.py Qwen3Attention has q_norm and k_norm.
            UseQkNorm = true,
            Architecture = "qwen3",
        };
    }

    /// <summary>
    /// rope_theta is a top-level field in Qwen3's config.json; newer transformers versions also write it inside
    /// "rope_parameters". Accept either.
    /// </summary>
    private static float ReadRopeTheta(JsonElement c)
    {
        if (c.TryGetProperty("rope_theta", out JsonElement theta))
        {
            return theta.GetSingle();
        }
        if (c.TryGetProperty("rope_parameters", out JsonElement rope) && rope.TryGetProperty("rope_theta", out theta))
        {
            return theta.GetSingle();
        }
        throw new InvalidDataException("config.json has no rope_theta.");
    }

    /// <summary>
    /// Stop tokens. generation_config.json lists all of them (Qwen3: &lt;|im_end|&gt; and &lt;|endoftext|&gt;);
    /// config.json only has one. REFERENCE: transformers GenerationMixin stops on any id in eos_token_id.
    /// </summary>
    private static IReadOnlySet<int> ReadEosTokenIds(string modelDirectory)
    {
        var ids = new HashSet<int>();
        foreach (string file in new[] { "generation_config.json", "config.json" })
        {
            string path = Path.Combine(modelDirectory, file);
            if (!File.Exists(path))
            {
                continue;
            }
            using JsonDocument doc = JsonDocument.Parse(File.ReadAllText(path));
            if (!doc.RootElement.TryGetProperty("eos_token_id", out JsonElement eos))
            {
                continue;
            }
            if (eos.ValueKind == JsonValueKind.Array)
            {
                foreach (JsonElement id in eos.EnumerateArray()) ids.Add(id.GetInt32());
            }
            else
            {
                ids.Add(eos.GetInt32());
            }
        }
        return ids;
    }

    /// <summary>
    /// The authors' recommended temperature and top-p, used as `brettai chat` defaults. Qwen3's file has
    /// temperature 0.6, top_p 0.95 (and top_k 20, which BrettAI's sampler doesn't implement; top-p already cuts
    /// off the long tail). Qwen's model card warns against greedy decoding in thinking mode: it tends to repeat
    /// itself forever. Returns null if the file or either value is missing.
    /// </summary>
    private static SamplingDefaults? ReadSamplingDefaults(string modelDirectory)
    {
        string path = Path.Combine(modelDirectory, "generation_config.json");
        if (!File.Exists(path))
        {
            return null;
        }
        using JsonDocument doc = JsonDocument.Parse(File.ReadAllText(path));
        JsonElement root = doc.RootElement;
        if (root.TryGetProperty("temperature", out JsonElement temperature) && root.TryGetProperty("top_p", out JsonElement topP))
        {
            return new SamplingDefaults(temperature.GetSingle(), topP.GetSingle());
        }
        return null;
    }

    private static void Require(JsonElement c, string name, string expected)
    {
        string? actual = c.TryGetProperty(name, out JsonElement v) ? v.GetString() : null;
        if (actual != expected)
        {
            throw new NotSupportedException($"config.json {name} is '{actual}'; BrettAI implements '{expected}'.");
        }
    }

    private static void RequireFalseOrMissing(JsonElement c, string name)
    {
        if (c.TryGetProperty(name, out JsonElement v) && v.ValueKind == JsonValueKind.True)
        {
            throw new NotSupportedException($"config.json {name} is true; BrettAI doesn't implement it.");
        }
    }

    private static void RequireNullOrMissing(JsonElement c, string name)
    {
        if (c.TryGetProperty(name, out JsonElement v) && v.ValueKind != JsonValueKind.Null)
        {
            throw new NotSupportedException($"config.json {name} is set; BrettAI doesn't implement it.");
        }
    }
}
