using System.Diagnostics;
using BrettAI.Core.Diagnostics;
using BrettAI.Core.Model;
using BrettAI.Core.Sampling;
using BrettAI.Core.Tokenization;

namespace BrettAI.Core.Generation;

/// <summary>Settings for one generation run.</summary>
public sealed record GenerationOptions
{
    /// <summary>
    /// Total number of positions to run, INCLUDING the prompt tokens (llama2.c's meaning of -n / steps).
    /// 0 or anything larger than the context window means "up to the context window".
    /// </summary>
    public int Steps { get; init; } = 256;

    /// <summary>Generation stops when one of these is sampled. llama2.c stops on BOS (id 1).</summary>
    public required IReadOnlySet<int> StopTokenIds { get; init; }

    /// <summary>If &gt; 0, each generated step reports this many top candidates with probabilities (--trace).</summary>
    public int TraceTopK { get; init; }
}

/// <summary>What happened at one step of the loop; passed to the caller as it happens (for streaming output).</summary>
public sealed record GenerationStep(
    int Position,
    int InputToken,
    int NextToken,
    bool IsPromptToken,
    byte[] Bytes,
    IReadOnlyList<TokenCandidate>? TopCandidates);

/// <summary>Summary of a finished run.</summary>
public sealed record GenerationResult(
    int[] PromptTokens,
    IReadOnlyList<int> Tokens,
    int PositionsProcessed,
    double TokensPerSecond,
    TimeSpan Elapsed);

/// <summary>
/// The generation loop: feed tokens through the transformer one position at a time, sample, repeat.
///
/// CONCEPT: an LLM only ever predicts ONE next token. Text comes out of a loop:
///
///     tokens = Encode(prompt)
///     for pos = 0, 1, 2, ...:
///         logits = Forward(tokens[pos], pos)       (the model's guess for position pos + 1)
///         if pos + 1 is still inside the prompt:  next = the prompt's own token   ("prefill": just filling the KV cache)
///         else:                                   next = Sample(logits)           (actually generating)
///         if next is a stop token: stop
///         output Decode(next); append next to tokens
///
/// REFERENCE: llama2.c run.c generate(). Same control flow, same stop rule, same tok/s formula.
/// </summary>
public sealed class Generator
{
    private readonly Transformer transformer;
    private readonly ITokenizer tokenizer;
    private readonly Sampler sampler;

    public Generator(Transformer transformer, ITokenizer tokenizer, Sampler sampler)
    {
        this.transformer = transformer;
        this.tokenizer = tokenizer;
        this.sampler = sampler;
    }

    public GenerationResult Generate(string prompt, GenerationOptions options, Action<GenerationStep>? onStep = null)
    {
        int maxSeqLen = transformer.Config.MaxSeqLen;
        int steps = options.Steps;
        // REFERENCE: run.c main(): "if (steps == 0 || steps > seq_len) steps = seq_len".
        if (steps <= 0 || steps > maxSeqLen)
        {
            steps = maxSeqLen;
        }

        int[] promptTokens = tokenizer.Encode(prompt);
        if (promptTokens.Length < 1)
        {
            throw new InvalidOperationException("Expected at least one prompt token.");
        }

        // tokens: every token fed into the model, plus the last one sampled
        var tokens = new List<int> { promptTokens[0] };

        // Without a BOS, the first prompt token is real text (e.g. "Once"); report it so callers can print it.
        // (With llama2.c's BOS this never happens: BOS itself has nothing to print.)
        if (!tokenizer.AddsBos)
        {
            onStep?.Invoke(new GenerationStep(-1, -1, promptTokens[0], true, tokenizer.DecodeToken(-1, promptTokens[0]), null));
        }

        var stopwatch = new Stopwatch();
        int token = promptTokens[0];
        int pos = 0;
        while (pos < steps)
        {
            // logits: [VocabSize] = the model's scores for what comes after `token`
            float[] logits = transformer.Forward(token, pos);

            bool isPromptToken = pos < promptTokens.Length - 1;
            IReadOnlyList<TokenCandidate>? candidates = null;
            int next;
            if (isPromptToken)
            {
                // Still reading the prompt: ignore the prediction and force the prompt's next token.
                next = promptTokens[pos + 1];
            }
            else
            {
                if (options.TraceTopK > 0)
                {
                    // Must happen before sampling: the sampler overwrites the logits with probabilities.
                    candidates = TokenTrace.TopCandidates(logits, options.TraceTopK);
                }
                next = sampler.SampleNextToken(logits);
            }
            pos++;

            // REFERENCE: run.c: "data-dependent terminating condition: the BOS (=1) token delimits sequences".
            // Only SAMPLED tokens can stop generation. run.c checks every token, which is equivalent there because
            // BOS never appears inside a prompt, but a chat prompt contains <|im_end|> after each message.
            if (!isPromptToken && options.StopTokenIds.Contains(next))
            {
                break;
            }

            byte[] bytes = tokenizer.DecodeToken(token, next);
            onStep?.Invoke(new GenerationStep(pos - 1, token, next, isPromptToken, bytes, candidates));
            tokens.Add(next);
            token = next;

            // REFERENCE: run.c starts the timer after the first iteration, "because the first iteration can be slower".
            if (!stopwatch.IsRunning)
            {
                stopwatch.Start();
            }
        }
        stopwatch.Stop();

        // REFERENCE: run.c: tok/s = (pos - 1) / elapsed, "pos-1 because the timer starts after first iteration".
        double tokensPerSecond = pos > 1 && stopwatch.Elapsed.TotalSeconds > 0
            ? (pos - 1) / stopwatch.Elapsed.TotalSeconds
            : 0;
        return new GenerationResult(promptTokens, tokens, pos, tokensPerSecond, stopwatch.Elapsed);
    }
}
