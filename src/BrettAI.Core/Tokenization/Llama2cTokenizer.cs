using System.Globalization;
using System.Text;

namespace BrettAI.Core.Tokenization;

/// <summary>
/// The Llama-2 tokenizer as implemented in llama2.c: a SentencePiece-style BPE driven by merge *scores*.
///
/// CONCEPT (BPE, byte-pair encoding): start by splitting the text into the smallest pieces (single
/// characters), then repeatedly glue together the adjacent pair whose combination is "best", until no pair
/// can be glued anymore. Common words end up as one token, rare words as several pieces.
///
/// In this flavour, "best" means: the merged piece exists in the vocabulary and has the highest score.
/// The scores come from training (roughly: how frequent the piece was).
///
/// Special rules, all copied from run.c:
///   * BOS (id 1, "beginning of sequence") is prepended.
///   * A space is prepended to the text ("dummy prefix"), so "Hello" encodes like " Hello" mid-sentence would.
///   * Characters not in the vocabulary fall back to one token per UTF-8 byte: ids 3..258 are the pieces
///     "&lt;0x00&gt;".."&lt;0xFF&gt;" (ids 0, 1, 2 are &lt;unk&gt;, &lt;s&gt;, &lt;/s&gt;).
///
/// File format (tokenizer.bin):  int32 max_token_length, then for each token:
///   float32 score, int32 byte length, that many UTF-8 bytes (the piece's text).
///
/// REFERENCE: llama2.c run.c build_tokenizer(), encode(), decode(), safe_printf().
/// </summary>
public sealed class Llama2cTokenizer : ITokenizer
{
    /// <summary>REFERENCE: run.c encode(): "add optional BOS (=1) token". Also the stop signal in generate().</summary>
    public const int BosId = 1;

    /// <summary>REFERENCE: run.c encode(): "add optional EOS (=2) token".</summary>
    public const int EosId = 2;

    /// <summary>REFERENCE: run.c encode(): byte fallback adds 3 because ids 0..2 are &lt;unk&gt;, &lt;s&gt;, &lt;/s&gt;.</summary>
    private const int ByteTokenOffset = 3;

    // pieces: [VocabSize] = the raw bytes of each token's text, e.g. " the" or "<0x0A>"
    private readonly byte[][] pieces;

    // scores: [VocabSize] = merge priority; when several merges are possible, the highest score wins
    private readonly float[] scores;

    // pieceToId: text of a piece -> its id (run.c builds a sorted array and binary-searches it; a dictionary is clearer)
    private readonly Dictionary<string, int> pieceToId;

    private Llama2cTokenizer(byte[][] pieces, float[] scores)
    {
        this.pieces = pieces;
        this.scores = scores;
        pieceToId = new Dictionary<string, int>(pieces.Length, StringComparer.Ordinal);
        for (int id = 0; id < pieces.Length; id++)
        {
            string text = Encoding.UTF8.GetString(pieces[id]);
            // If a piece appeared twice, run.c's binary search could return either; keep the first and move on.
            pieceToId.TryAdd(text, id);
        }
    }

    public int VocabSize => pieces.Length;

    public bool AddsBos => true;

    public static Llama2cTokenizer Load(string path)
    {
        using FileStream stream = File.OpenRead(path);
        using var reader = new BinaryReader(stream);

        // max_token_length is only used by run.c to size a buffer; we don't need it, but must read past it.
        int maxTokenLength = reader.ReadInt32();
        _ = maxTokenLength;

        // NOTE: run.c reads exactly vocab_size entries, taking vocab_size from the MODEL file ("i should have
        // written the vocab_size into the tokenizer file... sigh"). We read until the end of the file instead,
        // which gives the same result and lets `brettai tokenize` work without a model. Callers can check
        // VocabSize against the model's.
        var pieceList = new List<byte[]>();
        var scoreList = new List<float>();
        while (stream.Position < stream.Length)
        {
            float score = reader.ReadSingle();
            int length = reader.ReadInt32();
            byte[] bytes = reader.ReadBytes(length);
            scoreList.Add(score);
            pieceList.Add(bytes);
        }
        return new Llama2cTokenizer(pieceList.ToArray(), scoreList.ToArray());
    }

    /// <summary>
    /// Text -> token ids: BOS, dummy prefix, one token per character (or per byte), then score-based merges.
    /// REFERENCE: run.c encode(tokenizer, text, bos=1, eos=0, ...), as called from generate().
    /// </summary>
    public int[] Encode(string text)
    {
        var tokens = new List<int>();

        // 1. BOS
        tokens.Add(BosId);

        // 2. Dummy prefix: a leading space token, but only for non-empty text.
        // REFERENCE: run.c "add_dummy_prefix is true by default ... but only if text != \"\"".
        if (text.Length > 0)
        {
            tokens.Add(LookupPiece(" "));
        }

        // 3. One token per character, or one token per UTF-8 byte if the character isn't in the vocabulary.
        // run.c walks the UTF-8 bytes and groups them into code points by hand; EnumerateRunes() gives us
        // the same code points directly (a Rune is one Unicode code point).
        foreach (Rune character in text.EnumerateRunes())
        {
            string characterText = character.ToString();
            if (pieceToId.TryGetValue(characterText, out int id))
            {
                tokens.Add(id);
            }
            else
            {
                // byte fallback: e.g. an emoji not in the vocabulary becomes 4 byte tokens
                byte[] utf8 = Encoding.UTF8.GetBytes(characterText);
                for (int i = 0; i < utf8.Length; i++)
                {
                    tokens.Add(utf8[i] + ByteTokenOffset);
                }
            }
        }

        // 4. Merge: repeatedly replace the best-scoring adjacent pair with its merged token.
        MergePairsByScore(tokens);

        return tokens.ToArray();
    }

    /// <summary>
    /// BPE merge loop. Each round scans all adjacent pairs, finds the one whose concatenated text is in the
    /// vocabulary with the highest score, and merges it. Stops when no adjacent pair forms a known piece.
    /// REFERENCE: run.c encode(), "merge the best consecutive pair each iteration, according the scores in
    /// vocab_scores". Ties keep the leftmost pair (strict '&gt;' comparison), as in run.c.
    /// </summary>
    private void MergePairsByScore(List<int> tokens)
    {
        while (true)
        {
            float bestScore = -1e10f;
            int bestId = -1;
            int bestIndex = -1;

            for (int i = 0; i < tokens.Count - 1; i++)
            {
                // run.c concatenates the two pieces' raw text (sprintf "%s%s"), even for byte pieces like "<0xE2>".
                string merged = PieceText(tokens[i]) + PieceText(tokens[i + 1]);
                if (pieceToId.TryGetValue(merged, out int id) && scores[id] > bestScore)
                {
                    bestScore = scores[id];
                    bestId = id;
                    bestIndex = i;
                }
            }

            if (bestIndex == -1)
            {
                break; // nothing left to merge
            }

            tokens[bestIndex] = bestId;
            tokens.RemoveAt(bestIndex + 1);
        }
    }

    /// <summary>
    /// The bytes to print for `token` when it follows `previousToken`.
    /// REFERENCE: run.c decode():
    ///   * after BOS, a leading space is stripped (it was the dummy prefix; SentencePiece does the same).
    ///   * byte tokens "&lt;0xHH&gt;" decode to the single raw byte HH.
    /// </summary>
    public byte[] DecodeToken(int previousToken, int token)
    {
        byte[] piece = pieces[token];
        if (previousToken == BosId && piece.Length > 0 && piece[0] == (byte)' ')
        {
            piece = piece[1..];
        }
        if (TryParseByteToken(piece, out byte rawByte))
        {
            return [rawByte];
        }
        return piece;
    }

    /// <summary>
    /// REFERENCE: run.c safe_printf(): a piece that is a single byte is only printed if it's a printable
    /// ASCII character or whitespace, because raw byte tokens can be control codes (backspace, bell, ...).
    /// Multi-byte pieces are always printed.
    /// </summary>
    public bool IsSafeToPrint(byte[] piece)
    {
        if (piece.Length == 0)
        {
            return false;
        }
        if (piece.Length == 1)
        {
            byte b = piece[0];
            bool isPrintable = b >= 0x20 && b <= 0x7E;                    // C isprint() in the "C" locale
            bool isSpace = b == ' ' || (b >= 0x09 && b <= 0x0D);          // C isspace(): \t \n \v \f \r and space
            return isPrintable || isSpace;
        }
        return true;
    }

    public string DescribeToken(int token)
    {
        return Encoding.UTF8.GetString(pieces[token]);
    }

    public float Score(int token) => scores[token];

    private string PieceText(int token) => Encoding.UTF8.GetString(pieces[token]);

    private int LookupPiece(string text)
    {
        if (!pieceToId.TryGetValue(text, out int id))
        {
            throw new InvalidDataException($"Tokenizer has no piece '{text}'.");
        }
        return id;
    }

    /// <summary>Recognizes the byte-token form "&lt;0xHH&gt;". REFERENCE: run.c decode(): sscanf(piece, "&lt;0x%02hhX&gt;", ...).</summary>
    private static bool TryParseByteToken(byte[] piece, out byte value)
    {
        value = 0;
        if (piece.Length != 6 || piece[0] != '<' || piece[1] != '0' || piece[2] != 'x' || piece[5] != '>')
        {
            return false;
        }
        string hex = Encoding.ASCII.GetString(piece, 3, 2);
        return byte.TryParse(hex, NumberStyles.HexNumber, CultureInfo.InvariantCulture, out value);
    }
}
