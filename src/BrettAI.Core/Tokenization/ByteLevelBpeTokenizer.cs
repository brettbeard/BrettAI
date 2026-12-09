using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;

namespace BrettAI.Core.Tokenization;

/// <summary>
/// A byte-level BPE tokenizer read from a Hugging Face tokenizer.json (used here for Qwen3).
///
/// CONCEPT: encoding happens in five stages. Each is a method below:
///
///   "Hi <|im_end|> 👋"
///     │ 1. SplitOnAddedTokens    special tokens like &lt;|im_end|&gt; are cut out first and map straight to their ids
///     ▼    "Hi ", [151645], " 👋"
///     │ 2. Normalize             Unicode NFC: "e" + combining accent -> "é", so equal-looking text encodes equally
///     │ 3. PreTokenize           a regex splits text into word-like chunks; BPE never merges across chunks
///     ▼    "Hi", " "  |  " 👋"
///     │ 4. ToByteLevel           UTF-8 bytes, each mapped to a printable stand-in char (see ByteToUnicode)
///     ▼    "Hi", "Ġ"  |  "ĠðŁĳĭ"
///     │ 5. ApplyMerges           start from single chars; repeatedly merge the adjacent pair with the best
///     ▼                          (lowest) merge rank; look up the final pieces in the vocabulary
///    [13048, 220, 151645, 61804, 233]   (illustrative)
///
/// Compared with the llama2.c tokenizer: merges are chosen by RANK (the order they were learned in training)
/// instead of a score, text is split by a regex first, there is no "dummy prefix" space, and everything is bytes,
/// so no byte-fallback is needed.
///
/// REFERENCE: Hugging Face `tokenizers` (Rust): normalizers/unicode.rs (NFC), pre_tokenizers/split.rs
/// (Split, behavior "Isolated"), pre_tokenizers/byte_level.rs, models/bpe/word.rs (merge_all), and
/// tokenizer/added_vocabulary.rs (added tokens are split out before normalization).
/// </summary>
public sealed class ByteLevelBpeTokenizer : ITokenizer
{
    // vocab: byte-level piece text (e.g. "Ġhello") -> token id
    private readonly Dictionary<string, int> vocab;

    // idToPiece: token id -> byte-level piece text, for decoding. Includes added tokens (stored as plain text).
    private readonly Dictionary<int, string> idToPiece;

    // mergeRanks: (left, right) -> rank. Rank 0 is the first merge learned in training and has the highest priority.
    private readonly Dictionary<(string Left, string Right), int> mergeRanks;

    // addedTokens: special / added tokens, matched verbatim in the input before anything else. Longest first.
    private readonly List<(string Content, int Id)> addedTokens;
    private readonly HashSet<int> addedTokenIds;

    // preTokenizer: the Split regex from tokenizer.json
    private readonly Regex preTokenizer;
    private readonly bool useNfc;

    private ByteLevelBpeTokenizer(
        Dictionary<string, int> vocab,
        Dictionary<(string, string), int> mergeRanks,
        List<(string, int)> addedTokens,
        Regex preTokenizer,
        bool useNfc,
        int vocabSize)
    {
        this.vocab = vocab;
        this.mergeRanks = mergeRanks;
        this.addedTokens = addedTokens;
        this.preTokenizer = preTokenizer;
        this.useNfc = useNfc;
        VocabSize = vocabSize;

        idToPiece = new Dictionary<int, string>(vocab.Count + addedTokens.Count);
        foreach (KeyValuePair<string, int> entry in vocab)
        {
            idToPiece[entry.Value] = entry.Key;
        }
        addedTokenIds = new HashSet<int>();
        foreach ((string content, int id) in addedTokens)
        {
            idToPiece[id] = content;
            addedTokenIds.Add(id);
        }
    }

    /// <summary>
    /// Number of rows in the model's embedding table. Can be larger than the number of real tokens: Qwen3 pads
    /// its vocabulary to 151,936 for efficiency, but only ids 0..151,668 have pieces.
    /// </summary>
    public int VocabSize { get; }

    public bool AddsBos => false;

    /// <summary>Number of tokens that actually have text (regular vocabulary + added tokens).</summary>
    public int DefinedTokenCount => idToPiece.Count;

    /// <summary>Looks up an added/special token's id by its text, e.g. "&lt;|im_end|&gt;".</summary>
    public int GetAddedTokenId(string content)
    {
        foreach ((string text, int id) in addedTokens)
        {
            if (text == content)
            {
                return id;
            }
        }
        throw new KeyNotFoundException($"'{content}' is not an added token.");
    }

    public bool IsAddedToken(int id) => addedTokenIds.Contains(id);

    /// <param name="modelVocabSize">rows in the model's embedding table (from config.json)</param>
    public static ByteLevelBpeTokenizer Load(string tokenizerJsonPath, int modelVocabSize)
    {
        using JsonDocument doc = JsonDocument.Parse(File.ReadAllText(tokenizerJsonPath));
        JsonElement root = doc.RootElement;

        JsonElement model = root.GetProperty("model");
        if (model.GetProperty("type").GetString() != "BPE")
        {
            throw new InvalidDataException("tokenizer.json: only BPE models are supported.");
        }

        // vocab: { "!": 0, "\"": 1, ... }
        var vocab = new Dictionary<string, int>(StringComparer.Ordinal);
        foreach (JsonProperty entry in model.GetProperty("vocab").EnumerateObject())
        {
            vocab[entry.Name] = entry.Value.GetInt32();
        }

        // merges: [["Ġ", "Ġ"], ["i", "n"], ...]  (older files use "Ġ Ġ" strings; both are accepted)
        // The position in the list is the rank.
        var mergeRanks = new Dictionary<(string, string), int>();
        int rank = 0;
        foreach (JsonElement merge in model.GetProperty("merges").EnumerateArray())
        {
            string left, right;
            if (merge.ValueKind == JsonValueKind.Array)
            {
                left = merge[0].GetString()!;
                right = merge[1].GetString()!;
            }
            else
            {
                string[] parts = merge.GetString()!.Split(' ');
                left = parts[0];
                right = parts[1];
            }
            mergeRanks.TryAdd((left, right), rank);
            rank++;
        }

        // added_tokens: [{ "id": 151643, "content": "<|endoftext|>", "special": true, ... }, ...]
        var addedTokens = new List<(string, int)>();
        foreach (JsonElement token in root.GetProperty("added_tokens").EnumerateArray())
        {
            addedTokens.Add((token.GetProperty("content").GetString()!, token.GetProperty("id").GetInt32()));
        }
        // Longest first, so that if one added token were a prefix of another, the longer one wins.
        addedTokens.Sort((a, b) => b.Item1.Length.CompareTo(a.Item1.Length));

        bool useNfc = ReadNormalizer(root);
        Regex preTokenizer = ReadPreTokenizerRegex(root);

        return new ByteLevelBpeTokenizer(vocab, mergeRanks, addedTokens, preTokenizer, useNfc, modelVocabSize);
    }

    // ---------------------------------------------------------------------------------------------------------
    // Encoding
    // ---------------------------------------------------------------------------------------------------------

    /// <summary>
    /// Text -> token ids. No BOS is added: Qwen's tokenizer_config.json has "add_bos_token": false, and the
    /// chat template marks the start of each message with &lt;|im_start|&gt; instead.
    /// </summary>
    public int[] Encode(string text)
    {
        var ids = new List<int>();
        foreach (TextSegment segment in SplitOnAddedTokens(text))
        {
            if (segment.AddedTokenId is int addedId)
            {
                ids.Add(addedId);
                continue;
            }

            string normalized = Normalize(segment.Text);
            foreach (string chunk in PreTokenize(normalized))
            {
                string byteLevel = ToByteLevel(chunk);
                foreach (string piece in ApplyMerges(byteLevel))
                {
                    ids.Add(LookupPiece(piece));
                }
            }
        }
        return ids.ToArray();
    }

    /// <summary>A piece of input text: either plain text, or one added token.</summary>
    private readonly record struct TextSegment(string Text, int? AddedTokenId);

    /// <summary>
    /// Stage 1: cut special/added tokens out of the text. "&lt;|im_start|&gt;user\nHi" ->
    /// [&lt;|im_start|&gt;], "user\nHi". These are matched literally, before any other processing, so the BPE
    /// never sees them and can't split them into pieces like "&lt;", "|", "im", ...
    ///
    /// REFERENCE: tokenizers added_vocabulary.rs. Qwen's added tokens all have normalized=false,
    /// lstrip=false, rstrip=false, single_word=false, so a plain literal match is exactly right.
    /// </summary>
    private List<TextSegment> SplitOnAddedTokens(string text)
    {
        var segments = new List<TextSegment>();
        int segmentStart = 0;
        int i = 0;
        while (i < text.Length)
        {
            int matchedId = -1;
            int matchedLength = 0;
            foreach ((string content, int id) in addedTokens)
            {
                if (i + content.Length <= text.Length && string.CompareOrdinal(text, i, content, 0, content.Length) == 0)
                {
                    matchedId = id;
                    matchedLength = content.Length;
                    break; // list is sorted longest first
                }
            }

            if (matchedId == -1)
            {
                i++;
                continue;
            }

            if (i > segmentStart)
            {
                segments.Add(new TextSegment(text[segmentStart..i], null));
            }
            segments.Add(new TextSegment("", matchedId));
            i += matchedLength;
            segmentStart = i;
        }
        if (segmentStart < text.Length)
        {
            segments.Add(new TextSegment(text[segmentStart..], null));
        }
        return segments;
    }

    /// <summary>
    /// Stage 2: Unicode normalization (NFC = canonical composition). "é" can be written as one code point
    /// (U+00E9) or as "e" + a combining accent (U+0065 U+0301). NFC turns both into U+00E9, so they tokenize the same.
    /// REFERENCE: tokenizer.json "normalizer": {"type": "NFC"}.
    /// </summary>
    private string Normalize(string text)
    {
        return useNfc ? text.Normalize(NormalizationForm.FormC) : text;
    }

    /// <summary>
    /// Stage 3: split text into chunks with the regex from tokenizer.json. For Qwen it is:
    ///
    ///   (?i:'s|'t|'re|'ve|'m|'ll|'d)   English contractions: "'s", "'ll", ...
    ///   |[^\r\n\p{L}\p{N}]?\p{L}+      a word, with at most one leading non-letter (usually the space before it)
    ///   |\p{N}                         ONE digit at a time ("2024" -> "2","0","2","4")
    ///   | ?[^\s\p{L}\p{N}]+[\r\n]*     punctuation/symbols, optionally with a leading space and trailing newlines
    ///   |\s*[\r\n]+                    newlines (with any whitespace before them)
    ///   |\s+(?!\S)                     whitespace not followed by a non-space (keeps the last space for the next word)
    ///   |\s+                           any other whitespace
    ///
    /// BPE then works inside each chunk only, so a token can never span e.g. a word and the punctuation after it.
    /// Behavior "Isolated" means each match becomes its own chunk; text between matches (there is none with this
    /// regex, since it can match every character) would also be kept as a chunk.
    ///
    /// .NET NOTE: .NET's regex works on UTF-16 code units. Characters outside the Basic Multilingual Plane (emoji,
    /// rare CJK) are two "surrogate" chars, which .NET classifies as neither \p{L} nor \p{N}. For emoji that gives
    /// the same split as Rust (an emoji is a symbol either way). For the few non-BMP *letters* it could differ.
    /// </summary>
    private IEnumerable<string> PreTokenize(string text)
    {
        int position = 0;
        foreach (Match match in preTokenizer.Matches(text))
        {
            if (match.Index > position)
            {
                yield return text[position..match.Index];
            }
            if (match.Length > 0)
            {
                yield return match.Value;
            }
            position = match.Index + match.Length;
        }
        if (position < text.Length)
        {
            yield return text[position..];
        }
    }

    /// <summary>
    /// Stage 4: chunk -> UTF-8 bytes -> one stand-in character per byte. " 👋" -> bytes 20 F0 9F 91 8B ->
    /// "ĠðŁĳĭ". After this step every chunk is made only of the 256 characters the vocabulary is built from.
    /// REFERENCE: tokenizer.json pre_tokenizer step 2: {"type": "ByteLevel", "use_regex": false}.
    /// </summary>
    private static string ToByteLevel(string chunk)
    {
        byte[] bytes = Encoding.UTF8.GetBytes(chunk);
        var chars = new char[bytes.Length];
        for (int i = 0; i < bytes.Length; i++)
        {
            chars[i] = ByteToUnicode.ByteToChar[bytes[i]];
        }
        return new string(chars);
    }

    /// <summary>
    /// Stage 5: BPE. Start with one symbol per character. Repeatedly find the adjacent pair with the LOWEST merge
    /// rank (the one learned earliest in training) and merge it into one symbol. Stop when no adjacent pair has a
    /// merge rule. Ties (the same pair appearing twice) go to the leftmost occurrence.
    ///
    /// Example with "Ġlower": Ġ l o w e r -> (merge "l o") Ġ lo w e r -> (merge "lo w") Ġ low e r -> ...
    ///
    /// REFERENCE: tokenizers models/bpe/word.rs merge_all(): a priority queue ordered by (rank, position) that
    /// merges one pair at a time. This loop gives the same result, just more slowly and more readably.
    /// </summary>
    private List<string> ApplyMerges(string byteLevelChunk)
    {
        // symbols: the chunk's current pieces, initially one per character
        var symbols = new List<string>(byteLevelChunk.Length);
        foreach (char c in byteLevelChunk)
        {
            symbols.Add(c.ToString());
        }

        while (symbols.Count > 1)
        {
            int bestRank = int.MaxValue;
            int bestIndex = -1;
            for (int i = 0; i < symbols.Count - 1; i++)
            {
                if (mergeRanks.TryGetValue((symbols[i], symbols[i + 1]), out int rank) && rank < bestRank)
                {
                    bestRank = rank;
                    bestIndex = i;
                }
            }

            if (bestIndex == -1)
            {
                break; // no more merges apply
            }

            symbols[bestIndex] = symbols[bestIndex] + symbols[bestIndex + 1];
            symbols.RemoveAt(bestIndex + 1);
        }
        return symbols;
    }

    private int LookupPiece(string piece)
    {
        if (vocab.TryGetValue(piece, out int id))
        {
            return id;
        }
        // Can't happen with a complete byte-level vocabulary: all 256 single-byte pieces are in it.
        throw new InvalidDataException($"Piece '{piece}' is not in the vocabulary.");
    }

    // ---------------------------------------------------------------------------------------------------------
    // Decoding
    // ---------------------------------------------------------------------------------------------------------

    /// <summary>
    /// Token -> raw bytes. Regular tokens: map each stand-in char back to its byte ("Ġhi" -> 20 68 69).
    /// Added tokens (&lt;|im_end|&gt;, &lt;think&gt;, ...) are stored as plain text, so they are just UTF-8 encoded.
    /// The previous token doesn't matter for this tokenizer (there's no dummy-prefix rule).
    /// REFERENCE: tokenizer.json "decoder": {"type": "ByteLevel"}.
    /// </summary>
    public byte[] DecodeToken(int previousToken, int token)
    {
        if (!idToPiece.TryGetValue(token, out string? piece))
        {
            return []; // padding rows of the embedding table have no text
        }
        if (addedTokenIds.Contains(token))
        {
            return Encoding.UTF8.GetBytes(piece);
        }
        var bytes = new byte[piece.Length];
        for (int i = 0; i < piece.Length; i++)
        {
            bytes[i] = ByteToUnicode.CharToByte[piece[i]];
        }
        return bytes;
    }

    /// <summary>Decodes a whole sequence to text (bytes are joined before UTF-8 decoding, so split characters are fine).</summary>
    public string Decode(IEnumerable<int> tokens)
    {
        var bytes = new List<byte>();
        foreach (int token in tokens)
        {
            bytes.AddRange(DecodeToken(-1, token));
        }
        return Encoding.UTF8.GetString(bytes.ToArray());
    }

    /// <summary>
    /// Readable form of one token: its text, or its bytes as &lt;0xNN&gt; if it is only part of a UTF-8 character.
    /// </summary>
    public string DescribeToken(int token)
    {
        byte[] bytes = DecodeToken(-1, token);
        try
        {
            return new UTF8Encoding(false, throwOnInvalidBytes: true).GetString(bytes);
        }
        catch (DecoderFallbackException)
        {
            var text = new StringBuilder();
            foreach (byte b in bytes)
            {
                text.Append($"<0x{b:X2}>");
            }
            return text.ToString();
        }
    }

    // ---------------------------------------------------------------------------------------------------------
    // Reading tokenizer.json settings
    // ---------------------------------------------------------------------------------------------------------

    private static bool ReadNormalizer(JsonElement root)
    {
        JsonElement normalizer = root.GetProperty("normalizer");
        if (normalizer.ValueKind == JsonValueKind.Null)
        {
            return false;
        }
        string? type = normalizer.GetProperty("type").GetString();
        return type switch
        {
            "NFC" => true,
            _ => throw new NotSupportedException($"tokenizer.json normalizer '{type}' is not supported (only NFC)."),
        };
    }

    /// <summary>
    /// Expects: Sequence[ Split(regex, behavior Isolated), ByteLevel(use_regex false) ], as in Qwen's tokenizer.json.
    /// Anything else throws, rather than silently tokenizing differently from the reference.
    /// </summary>
    private static Regex ReadPreTokenizerRegex(JsonElement root)
    {
        JsonElement pre = root.GetProperty("pre_tokenizer");
        if (pre.GetProperty("type").GetString() != "Sequence")
        {
            throw new NotSupportedException("tokenizer.json: expected a Sequence pre-tokenizer.");
        }
        JsonElement steps = pre.GetProperty("pretokenizers");
        JsonElement split = steps[0];
        JsonElement byteLevel = steps[1];
        if (split.GetProperty("type").GetString() != "Split"
            || split.GetProperty("behavior").GetString() != "Isolated"
            || split.GetProperty("invert").GetBoolean()
            || byteLevel.GetProperty("type").GetString() != "ByteLevel"
            || byteLevel.GetProperty("use_regex").GetBoolean()
            || byteLevel.GetProperty("add_prefix_space").GetBoolean())
        {
            throw new NotSupportedException("tokenizer.json: unsupported pre-tokenizer configuration.");
        }
        string pattern = split.GetProperty("pattern").GetProperty("Regex").GetString()!;
        // CultureInvariant: the (?i:...) contraction group must not depend on the PC's language settings.
        return new Regex(pattern, RegexOptions.CultureInvariant);
    }
}
