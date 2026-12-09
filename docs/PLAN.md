# BrettAI: Plan (Milestone 0)

This is the plan for building BrettAI, a from-scratch, CPU-only, fp32 LLM inference engine in C#,
written to be *read*. It covers the solution layout, the main classes and how they fit together,
the order of work, and how each step is verified. **Open questions for you are collected at the end.**

---

## 1. Guiding principles (how they turn into code)

| Priority | What it means in practice |
|---|---|
| Correctness | Every milestone ends with a comparison against a reference: llama2.c `run.c` for M1, Hugging Face `transformers` for M2. Debug tools stay in the repo. |
| Readability | One concept per method, named after the concept (`RmsNorm`, `ApplyRope`, ...). `float[]` and `for` loops only. No LINQ in math code. |
| Teaching value | A "concept comment" at the top of every major method; a shape comment on every tensor array; a `// REFERENCE:` comment wherever we copy a convention, citing the file and function it comes from. |
| Speed doesn't matter | No SIMD, no tensor libraries, no unsafe code, no clever caching beyond the KV cache (which is part of the lesson). |

Comment conventions used across the code:

```csharp
// q: [nHeads * headDim] = the query vector for the current token, all heads concatenated
// REFERENCE: llama2.c run.c, rmsnorm(): epsilon is 1e-5f.
// QWEN3 DIFFERENCE: Qwen3 RMS-normalizes each head of q and k before RoPE (QK-norm).
```

The `// QWEN3 DIFFERENCE:` tag marks every place where the two architectures differ, so
`grep "QWEN3 DIFFERENCE"` gives the complete list.

---

## 2. Solution layout

```
brett-ai/
├─ BrettAI.slnx                       (or .sln, whichever `dotnet new sln` produces on .NET 10)
├─ README.md
├─ .gitignore                         models/, *.bin, *.safetensors, bin/, obj/ ...
├─ docs/
│  ├─ PLAN.md                         this file
│  ├─ HOW-IT-WORKS.md                 one token's journey through the engine (written in M1, extended in M2)
│  ├─ GLOSSARY.md                     plain-English terms -> where they live in the code
│  ├─ QWEN3-VS-LLAMA2.md              the architecture differences, checked against reference source (M2)
│  └─ VERIFYING.md                    how to run llama2.c and the Python reference; how to compare layers
├─ models/                            (git-ignored) stories15M.bin, tokenizer.bin, Qwen3-0.6B/...
├─ src/
│  ├─ BrettAI.Core/                   class library: everything that is "the engine"
│  └─ BrettAI.Cli/                    console app: `brettai generate | chat | tokenize | inspect`
├─ tests/
│  ├─ BrettAI.Tests/                  xUnit: math primitives, tokenizers, golden tests
│  └─ golden/                         small saved reference outputs (JSON), committed
└─ tools/
   ├─ llama2c/                        how to fetch + build run.c, a tiny patch to dump activations
   ├─ reference_qwen3.py              transformers reference: token IDs, logits, greedy text, layer dumps
   └─ compare_activations.py          diffs BrettAI's layer dump against the reference's, prints first divergence
```

### Inside `BrettAI.Core`

```
BrettAI.Core/
├─ Config/
│  └─ ModelConfig.cs                  Dim, HiddenDim, NLayers, NHeads, NKvHeads, HeadDim, VocabSize,
│                                     MaxSeqLen, RopeTheta, NormEpsilon, RopeStyle, UseQkNorm, ...
├─ Weights/
│  ├─ TransformerWeights.cs           all weights as float[] with shape comments; LayerWeights per layer
│  ├─ Llama2cCheckpointReader.cs      reads stories*.bin (7-int header + raw fp32, shared-classifier rule)
│  ├─ SafetensorsReader.cs            reads the JSON header + raw tensor bytes; lists tensors for `inspect`
│  ├─ BFloat16.cs                     bf16 -> fp32 conversion, with the "what is bf16" explanation
│  └─ Qwen3ModelLoader.cs             config.json -> ModelConfig; safetensors names -> TransformerWeights
├─ Math/
│  └─ TensorMath.cs                   MatVec, RmsNorm, Softmax, Silu, AddInPlace, ArgMax
├─ Model/
│  ├─ Transformer.cs                  Forward(token, pos) -> logits. Reads like a recipe.
│  ├─ Rope.cs                         ApplyRope with two pairing conventions (see §4)
│  ├─ KvCache.cs                      [layer][pos][kvHead*headDim] keys and values
│  └─ RunState.cs                     scratch buffers reused every step (x, xb, q, att, hb, logits ...)
├─ Tokenization/
│  ├─ ITokenizer.cs                   Encode(text) -> int[], DecodeToken(prev, id) -> bytes/text
│  ├─ Llama2cTokenizer.cs             tokenizer.bin; score-based BPE merges; byte fallback <0xXX>
│  ├─ ByteLevelBpeTokenizer.cs        Qwen: byte<->unicode map, regex pre-tokenize, merges by rank
│  ├─ ByteToUnicode.cs                the GPT-2 byte-to-unicode table, explained
│  ├─ SpecialTokens.cs                <|im_start|>, <|im_end|>, <|endoftext|>, <think>, ...
│  └─ Utf8StreamDecoder.cs            holds partial UTF-8 bytes until a full character arrives
├─ Sampling/
│  ├─ Sampler.cs                      greedy / temperature / top-p, SampleNextToken
│  └─ XorShiftRng.cs                  exact port of run.c's random_u32/random_f32 (so seeded runs match too)
├─ Generation/
│  ├─ Generator.cs                    the token loop: prompt prefill, sample, stop tokens, timing
│  ├─ GenerationOptions.cs            steps, temperature, topP, seed, trace, stop token ids
│  ├─ ChatTemplate.cs                 ChatML prompt building, enable/disable thinking
│  └─ ThinkingSplitter.cs             tags streamed text as "thinking" or "answer"
└─ Diagnostics/
   ├─ TokenTrace.cs                   top-5 candidates + probabilities per step
   ├─ LayerStats.cs                   mean / std / min / max of the hidden state per layer
   └─ ActivationDump.cs               writes named float[] snapshots to disk for compare_activations.py
```

---

## 3. Main classes and how they relate

```
                 ┌──────────────┐  reads   ┌─────────────────────────┐
  model files ──►│ *Reader /    │────────► │ ModelConfig             │
                 │ *Loader      │────────► │ TransformerWeights      │
                 └──────────────┘          │   LayerWeights[NLayers] │
                                           └───────────┬─────────────┘
                                                       │ owned by
  text ──► ITokenizer.Encode ──► int[] ──►  ┌──────────▼──────────┐
                                            │ Transformer         │  uses TensorMath, Rope
                                            │  Forward(tok, pos)  │  owns RunState, KvCache
                                            └──────────┬──────────┘
                                                       │ float[] logits [VocabSize]
                                            ┌──────────▼──────────┐
                                            │ Sampler             │  XorShiftRng
                                            │  SampleNextToken    │
                                            └──────────┬──────────┘
                                                       │ int next
  text ◄── Utf8StreamDecoder ◄── ITokenizer.Decode ◄───┘
                     ▲
              Generator drives the loop (prefill, sample, stop, timing, trace)
              ChatTemplate builds the prompt string for Qwen chat
```

Key design points:

- **`ModelConfig` is the single source of truth** for sizes. It is created by a reader from the
  model files and is never filled from constants. It includes *architecture switches* that capture the
  real differences between Llama-2 and Qwen3 (see §4) instead of making two separate engines.
- **`TransformerWeights` is plain data**: arrays plus shape comments. The tied-embedding rule
  (llama2.c "shared classifier", Qwen3 `tie_word_embeddings`) is just two fields that point at the
  same `float[]`, with a comment.
- **`Transformer.Forward` is the recipe**, roughly:

  ```csharp
  public float[] Forward(int token, int pos)
  {
      CopyEmbedding(token, state.X);                 // x: [Dim]
      for (int layer = 0; layer < config.NLayers; layer++)
      {
          AttentionBlock(layer, pos);                // norm -> q,k,v -> (QK-norm) -> RoPE -> cache -> attend -> wo -> residual
          FeedForwardBlock(layer);                   // norm -> SwiGLU -> residual
      }
      RmsNorm(state.X, weights.FinalNorm, ...);
      MatVec(state.Logits, state.X, weights.Classifier, ...);   // logits: [VocabSize]
      return state.Logits;
  }
  ```
  with `AttentionBlock` itself broken into `ComputeQkv`, `ApplyQkNorm`, `ApplyRope`, `StoreInKvCache`,
  `Attention`, `OutputProjection`, `AddResidual`.
- **Tokenizers sit behind `ITokenizer`** so the CLI and `Generator` don't care which model is loaded.
- **Decoding goes through `Utf8StreamDecoder`**: in byte-level BPE a single token can be half of
  an emoji, so we buffer bytes and only print complete UTF-8 characters.
- **Sampling ports run.c's RNG exactly.** That's how we can match llama2.c even with
  `--temperature 0.8 --seed 42`, not only greedy.

---

## 4. Architecture differences we expect (to confirm against the reference source in M2)

Everything here gets checked against `transformers/models/qwen3/modeling_qwen3.py` and Qwen3-0.6B's
`config.json` during M2. The numbers are *not* hard-coded; this table just tells us what to look for.

| Aspect | Llama-2 / llama2.c | Qwen3 (to verify) | How BrettAI handles it |
|---|---|---|---|
| Weights file | custom `.bin`: 7 int32 header + fp32 | `config.json` + `model.safetensors` (likely bf16) | two loaders, one `TransformerWeights` |
| Head dim | `dim / n_heads` | explicit `head_dim` in config, may differ from `hidden / heads` | `ModelConfig.HeadDim` always explicit |
| KV heads | `n_kv_heads` (= n_heads in stories models) | fewer than query heads (GQA) | `kvMul = NHeads / NKvHeads` already in run.c's loop |
| QK-norm | none | RMSNorm per head on q and k, before RoPE | `UseQkNorm` switch + `QNorm`/`KNorm` weights |
| RoPE pairing | adjacent pairs `(i, i+1)` (run.c) | first half with second half (`rotate_half`) | `RopeStyle.Interleaved` vs `RopeStyle.HalfSplit` |
| RoPE theta | 10000 | from config (`rope_theta`) | `ModelConfig.RopeTheta` |
| Norm epsilon | 1e-5 (run.c constant) | from config (`rms_norm_eps`) | `ModelConfig.NormEpsilon` |
| Biases on q/k/v | none | none expected (Qwen2 had them, Qwen3 should not); confirm from the tensor list | fail loudly on unexpected tensors |
| Classifier | shared if header `vocab_size > 0` | `tie_word_embeddings` | `Classifier` field may alias `TokenEmbedding` |
| Vocabulary | 32,000, SentencePiece-style scores | ~150k, byte-level BPE with merges | two `ITokenizer`s |
| Stop condition | BOS (id 1) in run.c's loop | `<|im_end|>` / `<|endoftext|>` | `GenerationOptions.StopTokenIds` |

**Recommended approach:** one `Transformer` class with these switches, rather than a
`Llama2Transformer` and a `Qwen3Transformer`. The shared ~90% stays in one place and the differences
are a handful of `if (config.UseQkNorm)` / `switch (config.RopeStyle)` branches tagged
`// QWEN3 DIFFERENCE:`. (This is open question 2 below.)

---

## 5. Order of work and verification

Each milestone ends with: summary, how it was verified, git commit, stop for your review.

### Milestone 1: TinyStories (Llama-2), port of llama2.c `run.c`

Order (each step is small and tested before moving on):

1. **Scaffold**: `dotnet new` solution with three projects targeting `net10.0`, nullable on,
   warnings as errors. `brettai --help` runs. README with model download commands.
2. **Math primitives** in `TensorMath` + `Rope`: `MatVec`, `RmsNorm`, `Softmax`, `Silu`, `ArgMax`, `ApplyRope`.
   *Verify:* xUnit tests on hand-computed examples: softmax of `[1,2,3]`, softmax of `[1000,1001,1002]`
   (stability: must not produce NaN/Inf), RMSNorm of a 4-vector, RoPE on a 4-element vector at pos 0
   (identity) and pos 1 (hand-rotated), 2x3 matrix times 3-vector.
3. **Checkpoint reader**: header, weight layout in run.c's exact order (`memory_map_weights`),
   skip the legacy `freq_cis_real/imag` block, the negative-vocab-size = unshared-classifier rule.
   *Verify:* `brettai inspect stories15M.bin` prints config and a tensor table; total parameter count
   matches the expected ~15M; file size equals header + sum of tensor sizes exactly (the reader asserts this).
4. **llama2.c tokenizer**: read `tokenizer.bin` (max token length, then per token: score, length, bytes);
   encode = BOS, dummy-prefix space, per-UTF-8-character lookup with `<0xXX>` byte fallback (+3 offset),
   then repeatedly merge the adjacent pair with the highest score. Decode, including the
   "strip leading space after BOS" rule and raw-byte tokens.
   *Verify:* round-trip tests; `brettai tokenize` output equals the token IDs run.c prints
   (we save run.c's output into `tests/golden/`).
5. **Forward pass**: `Transformer.Forward` with the KV cache.
   *Verify:* greedy generation matches llama2.c token for token (below). If not, layer dumps (below).
6. **Sampler** + `XorShiftRng` port: greedy, temperature, top-p (with run.c's cutoff trick and sorting).
   *Verify:* unit tests with fixed seed; and a seeded run at temperature 0.8 matching run.c.
7. **Generator + CLI** `generate`, `tokenize`, `inspect`, `--trace` (top-5 + optional layer stats), tok/s.
8. **Docs**: `HOW-IT-WORKS.md` and `GLOSSARY.md` for the Llama-2 path.

**How llama2.c is run for comparison** (documented in `docs/VERIFYING.md`): on this machine there's no
native C compiler but WSL is available, so:

```bash
# in WSL
git clone https://github.com/karpathy/llama2.c && cd llama2.c
gcc -O3 -o run run.c -lm
./run /mnt/c/code/stuff/brett/brett-ai/models/stories15M.bin -z tokenizer.bin -t 0 -n 200 -i "Once upon a time"
```

(llama2.c also ships `win.c` + `build_msvc.bat` for MSVC if you ever install Visual Studio C++ tools.)

**Golden tests:** `tests/golden/llama2c_stories15M_greedy.json` holds the prompt, the token IDs, and the
generated text from run.c. The test runs BrettAI and compares token IDs exactly. It's skipped
automatically (xUnit `Skip` via a custom `[RequiresModelFact]` attribute) when the model file isn't there.

**Layer-by-layer debugging if tokens diverge:** `tools/llama2c/dump.patch` adds an optional
`#ifdef BRETTAI_DUMP` block to `run.c`'s `forward()` that writes a few numbers per layer (first 8 values
plus sum of x after attention and after FFN). BrettAI's `--dump-activations` writes the same format, and
`tools/compare_activations.py` prints the first point where they differ beyond tolerance.

### Milestone 2: Qwen3-0.6B

1. **`SafetensorsReader`**: 8-byte header length, JSON header (name -> dtype, shape, byte offsets),
   raw bytes. `BFloat16` conversion (bf16 is the top 16 bits of an fp32, so conversion is a shift; exact).
   *Verify:* `brettai inspect models/Qwen3-0.6B` lists every tensor; counts match the safetensors header.
2. **`Qwen3ModelLoader`**: `config.json` -> `ModelConfig`; map HF tensor names
   (`model.layers.{i}.self_attn.q_proj.weight`, `...q_norm.weight`, `model.norm.weight`, ...) to
   `LayerWeights`. Throw on any tensor that isn't mapped, so nothing gets silently ignored.
3. **Read the reference source** (`modeling_qwen3.py`, and the Qwen3 `tokenizer.json` / chat template),
   write `docs/QWEN3-VS-LLAMA2.md`, then add the switches from §4 to the forward pass.
4. **`ByteLevelBpeTokenizer`**: NFC normalization if `tokenizer.json` specifies it, special-token
   splitting first, the pre-tokenizer regex taken from `tokenizer.json` (not typed in by hand),
   byte-to-unicode mapping, merges applied by rank, decoding back through the reverse map to UTF-8.
   *Verify:* token IDs match `reference_qwen3.py` exactly for a set of prompts (ASCII, punctuation,
   numbers, multiple spaces, newlines, accented text, CJK, emoji); round-trip tests.
5. **ChatML + thinking**: `ChatTemplate` builds the exact string (shown in a comment). `--no-think` uses
   the documented mechanism (expected: the chat template's `enable_thinking=False` path, which pre-fills an
   empty `<think>\n\n</think>\n\n` block; to confirm from the template in `tokenizer_config.json`).
   Thinking text printed dimmed (ANSI) with a `[thinking]` label fallback.
6. **`tools/reference_qwen3.py`**: loads the model in **fp32** (`torch_dtype=torch.float32`) to dump
   (a) token IDs, (b) logits for the first N positions, (c) greedy text, and optionally (d) per-layer
   hidden states via `output_hidden_states=True`. Output as JSON into `tests/golden/`.
   *Verify:* token IDs exact; logits within tolerance (expected max abs diff around 1e-4 to 1e-3, because
   fp32 addition isn't associative and PyTorch sums in a different order and may use fused kernels;
   argmax must agree); greedy text identical for at least the first ~50 tokens.

Practical numbers to keep in mind for M2 (to confirm from `config.json`): about 0.6B parameters ->
~2.4 GB of fp32 weights in RAM. The KV cache is allocated for a **configurable context length**
(default e.g. 2048), not the model's maximum, which would cost several GB. Expect very roughly
~1 token/s single-threaded, and prefill is token by token too (see open question 4).

### Milestone 3: Chat CLI

- `brettai chat --model <dir>`: streaming output, `/clear`, `/exit`, Ctrl+C cancels the current answer
  (via `Console.CancelKeyPress` + `CancellationToken`, without exiting the app).
- **History strategy (recommended): keep the KV cache across turns.** Each new turn only feeds the
  *new* tokens (`<|im_end|>\n<|im_start|>user\n...<|im_end|>\n<|im_start|>assistant\n`) at the next
  positions. A comment explains that the model is stateless and the KV cache is just a saved record of
  everything it has already "read". The alternative (re-encode and re-feed the full history every turn)
  gets a comment and is what `/clear` and "context full" fall back to.
  One subtlety to handle: Qwen3's template drops `<think>` content from earlier assistant turns, so
  the KV cache approach and the template approach produce different contexts. We'll document it and
  pick one deliberately.

---

## 6. Testing strategy summary

| Test kind | Examples | Needs model files? |
|---|---|---|
| Math unit tests | softmax (incl. large inputs), RMSNorm, RoPE 4-vector both styles, MatVec, SiLU, ArgMax | no |
| Sampling tests | greedy = argmax; top-p with fixed seed picks the expected token; RNG matches run.c's sequence | no |
| bf16 / safetensors | known bit patterns -> floats; tiny hand-made safetensors file written in the test | no |
| Tokenizer round-trips | Llama2c: ASCII + non-ASCII. Qwen: ASCII, CJK, emoji, whitespace runs | tokenizer file yes (skipped if missing) |
| Golden tests | token IDs / greedy output vs `tests/golden/*.json` from run.c and `reference_qwen3.py` | yes (skipped if missing) |

---

## 7. Dependencies

- `BrettAI.Core`: BCL only (`System.Text.Json` for config/safetensors headers, `System.Text.RegularExpressions`
  for the Qwen pre-tokenizer: both are in the BCL).
- `BrettAI.Cli`: optionally `System.CommandLine` (open question 1).
- `BrettAI.Tests`: xUnit (+ the standard test SDK / runner packages `dotnet new xunit` brings in).
- Python (tooling only, not part of the build): `torch` (CPU build), `transformers`, `safetensors`.
  You have Python 3.12 installed; `tools/requirements.txt` + venv instructions go in `docs/VERIFYING.md`.

---

## 8. Open questions for you

1. **CLI parsing:** use `System.CommandLine` (now stable, adds one package), or a small hand-written
   parser (~80 lines, zero dependencies, arguably more readable for this project)?
   *My recommendation: hand-written*, since it keeps the dependency list at "BCL + xUnit" and the CLI is small.
2. **One `Transformer` with architecture switches** (recommended, see §4) vs. two separate transformer
   classes that duplicate the shared code but read more linearly per model?
3. **Where models live:** a git-ignored `models/` folder in the repo (recommended, makes the golden tests
   find them by default), with `--model` accepting any path.
4. **Qwen3 speed:** naive single-threaded fp32 means a ChatML prompt of ~40 tokens takes tens of seconds
   to prefill before the first answer token. Accept that, or allow **one** clearly marked concession:
   `Parallel.For` over the output rows in `MatVec` (the math inside stays a plain loop; behind a
   `--threads` option, default 1 so the debugger experience is unchanged)?
5. **Golden data:** OK to commit the small JSON reference outputs (token IDs, a few logits rows,
   generated text) under `tests/golden/`? They're a few KB to a few hundred KB, not model weights.
6. **Downloading models:** shall I download `stories15M.bin`, `tokenizer.bin`, and later Qwen3-0.6B into
   `models/` myself during the milestones (from Hugging Face / GitHub), and install WSL `gcc` and a
   Python venv for the reference tools, or would you rather do those steps yourself?
