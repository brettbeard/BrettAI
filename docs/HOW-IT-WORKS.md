# How it works: one token's journey through BrettAI

This walkthrough follows the prompt **"Once upon a time"** through the engine until the model produces the
next token, **","**. Every step links to the C# method that implements it. The numbers are those of
`stories15M.bin`: Dim 288, 6 layers, 6 heads of 48, feed-forward width 768, 32,000 tokens.

```
 "Once upon a time"
        │  1. Tokenize                       Llama2cTokenizer.Encode
        ▼
 [1, 9038, 2501, 263, 931]                   (BOS, " Once", " upon", " a", " time")
        │  2. Generation loop: one token per Forward() call    Generator.Generate
        ▼
 ┌──────────────── Transformer.Forward(token, pos) ────────────────┐
 │  3. Embedding         token id ──► x: [288]                      │
 │  4. × 6 layers:                                                   │
 │       x = x + Attention(RmsNorm(x))     uses + fills the KV cache │
 │       x = x + SwiGLU(RmsNorm(x))                                  │
 │  5. Final RmsNorm                                                 │
 │  6. Classifier        x: [288] ──► logits: [32000]                │
 └───────────────────────────────────────────────────────────────────┘
        │  7. Sample          Sampler.SampleNextToken     (softmax, temperature, top-p)
        ▼
 next token 29892 = ","
        │  8. Decode          Llama2cTokenizer.DecodeToken + Utf8StreamDecoder
        ▼
 "Once upon a time,"  ...and the loop continues with "," as the input.
```

---

## 1. Text → token IDs

**Code:** [`Llama2cTokenizer.Encode`](../src/BrettAI.Core/Tokenization/Llama2cTokenizer.cs)

The model only understands integers. The tokenizer has a vocabulary of 32,000 text pieces (from single bytes
to whole words like `" time"`), each with a score. Encoding:

1. Start with **BOS** (id 1, "beginning of sequence").
2. Add a leading space (the "dummy prefix") so the first word looks like it does mid-sentence: `" Once"`.
3. Split into single characters: `" ", "O", "n", "c", "e", " ", "u", ...`. A character missing from the
   vocabulary (like most emoji) becomes one token per UTF-8 byte (`<0xF0>`, `<0x9F>`, ...).
4. **BPE merges** ([`MergePairsByScore`](../src/BrettAI.Core/Tokenization/Llama2cTokenizer.cs)): repeatedly find the
   adjacent pair whose concatenation is in the vocabulary with the highest score, and merge it.
   `"O"+"n"` → `"On"`, ..., until `" Once"` is one token.

Result: `[1, 9038, 2501, 263, 931]`. Try it: `brettai tokenize "Once upon a time" --tokenizer models/tokenizer.bin`.

## 2. The generation loop

**Code:** [`Generator.Generate`](../src/BrettAI.Core/Generation/Generator.cs)

The transformer processes **one token per call** and predicts the token that follows it:

```
pos 0: Forward(1 = BOS,     0) → prediction ignored, the prompt says " Once" comes next
pos 1: Forward(9038 " Once", 1) → ignored, the prompt says " upon"
pos 2: Forward(2501 " upon", 2) → ignored, the prompt says " a"
pos 3: Forward(263  " a",    3) → ignored, the prompt says " time"
pos 4: Forward(931  " time", 4) → SAMPLE: ","   ← first generated token
pos 5: Forward(29892 ",",    5) → SAMPLE: " there"
...
```

The prompt positions ("prefill") look wasted, but they aren't: each `Forward` call stores the token's keys and
values in the **KV cache** (step 4b), which every later position reads. Generation stops after `--steps`
positions or when the model produces BOS, which TinyStories uses to separate stories.

The rest of this page follows position 4: `Forward(931, 4)`.

## 3. Embedding: token ID → vector

**Code:** [`Transformer.CopyEmbedding`](../src/BrettAI.Core/Model/Transformer.cs)

```
tokenEmbedding: [32000, 288]       row 931 ──copy──►  x: [288]   = " time" as numbers
```

Each token has a learned vector. That's all an "embedding" is: a row lookup. From here on, **`x` is the
hidden state** (also called the residual stream). Everything the model knows about the current position lives
in those 288 numbers.

## 4. The layers

**Code:** [`Transformer.Forward`](../src/BrettAI.Core/Model/Transformer.cs) loops over
[`AttentionBlock`](../src/BrettAI.Core/Model/Transformer.cs) and
[`FeedForwardBlock`](../src/BrettAI.Core/Model/Transformer.cs), 6 times, each with its own weights.

```
            x ─────────────────────────────┐                 x ──────────────────────────┐
            │                              │                 │                           │
        RmsNorm                            │             RmsNorm                         │
            │                              │                 │                           │
   Attention (reads KV cache)              │           SwiGLU feed-forward               │
            │                              │                 │                           │
            └──────────►  (+) ◄────────────┘                 └───────►  (+) ◄────────────┘
                           │  residual                                   │  residual
                           ▼                                             ▼
                     x_after_attn  ─────────────────────────────►  x_after_ffn  ──► next layer
```

### 4a. RMSNorm

**Code:** [`TensorMath.RmsNorm`](../src/BrettAI.Core/Primitives/TensorMath.cs)

`xb[i] = weight[i] * x[i] / sqrt(mean(x²) + 1e-5)`. Rescales `x` to a standard size before each block,
then applies a learned per-element scale. `x` itself is not changed: the block works on the normalized copy `xb`.

### 4b. Attention

**Code:** [`AttentionBlock`](../src/BrettAI.Core/Model/Transformer.cs) →
[`ComputeQkv`](../src/BrettAI.Core/Model/Transformer.cs) →
[`ApplyRopeToQueryAndKey`](../src/BrettAI.Core/Model/Transformer.cs) →
[`Attention`](../src/BrettAI.Core/Model/Transformer.cs)

1. **Project** the normalized vector three ways with [`TensorMath.MatVec`](../src/BrettAI.Core/Primitives/TensorMath.cs):
   `q = Wq·xb` (what is this token looking for?), `k = Wk·xb` (how can it be found?), `v = Wv·xb` (what does it
   offer?). Each is `[288]` = 6 heads × 48.
2. **RoPE** ([`Rope.ApplyRopeInterleaved`](../src/BrettAI.Core/Primitives/Rope.cs)): rotate pairs of numbers in
   `q` and `k` by angles proportional to the position (4). This is how the model knows word order.
3. **Store** `k` and `v` in the [KV cache](../src/BrettAI.Core/Model/KvCache.cs) at position 4. Positions 0–3 are
   already there from the earlier calls.
4. **For each head**, compare the query with all 5 cached keys:

   ```
   scores[t] = q_head · k_head[t] / sqrt(48)        t = 0..4      ("BOS", " Once", " upon", " a", " time")
   weights   = softmax(scores)                       5 numbers that sum to 1, e.g. (illustrative) [0.6, 0.05, 0.1, 0.1, 0.15]
   out_head  = Σ weights[t] · v_head[t]
   ```

   Only positions ≤ 4 exist yet, so the model can't look at the future ("causal" attention).
5. **Mix the heads**: `Wo · [out_head0, ..., out_head5]` → `[288]`, then **add** it to `x` (residual).

### 4c. Feed-forward (SwiGLU)

**Code:** [`FeedForwardBlock`](../src/BrettAI.Core/Model/Transformer.cs) →
[`SwiGluFeedForward`](../src/BrettAI.Core/Model/Transformer.cs)

```
xb ─► W1 ─► [768] ─► SiLU ─┐
                           ⊙ (multiply element-wise) ─► W2 ─► [288] ─► add to x
xb ─► W3 ─► [768] ─────────┘
```

Attention mixed information *between* positions; the feed-forward network now transforms this position's vector
on its own, expanding to 768, applying the gated non-linearity, and shrinking back to 288.

Run with `--trace --trace-layers` to watch `x` evolve: its standard deviation grows from about 0.02 at the
embedding to about 0.5 after layer 5 as each block adds its contribution.

## 5. Final RMSNorm

**Code:** end of [`Transformer.Forward`](../src/BrettAI.Core/Model/Transformer.cs). One last normalization of `x`.

## 6. Classifier → logits

**Code:** [`Transformer.ComputeLogits`](../src/BrettAI.Core/Model/Transformer.cs)

```
classifier: [32000, 288]  ·  x: [288]  =  logits: [32000]
```

One dot product per vocabulary token: how well does the final hidden state match that token? TinyStories models
use **shared** weights: the classifier *is* the embedding table
([`Llama2cCheckpointReader`](../src/BrettAI.Core/Weights/Llama2cCheckpointReader.cs), `vocab_size > 0` rule).
This is by far the biggest single matrix multiply: 32,000 × 288 ≈ 9.2 million multiply-adds.

## 7. Sampling: logits → one token

**Code:** [`Sampler.SampleNextToken`](../src/BrettAI.Core/Sampling/Sampler.cs)

- **Greedy** (`--temperature 0`): [`ArgMax`](../src/BrettAI.Core/Primitives/TensorMath.cs), the highest logit.
- **Otherwise:** divide logits by the temperature, [`Softmax`](../src/BrettAI.Core/Primitives/TensorMath.cs) into
  probabilities, draw a random number from [`XorShiftRng`](../src/BrettAI.Core/Sampling/XorShiftRng.cs), and pick
  from the full distribution ([`SampleFromDistribution`](../src/BrettAI.Core/Sampling/Sampler.cs)) or only from the
  top-p nucleus ([`SampleTopP`](../src/BrettAI.Core/Sampling/Sampler.cs)).

For position 4, `--trace` shows the model's distribution:

```
pos    4  chose   "," (29892)
          * 96.59 %  "," (29892)
             3.29 %  " there" (727)
             0.09 %  " in" (297)
```

## 8. Decode: token → text

**Code:** [`Llama2cTokenizer.DecodeToken`](../src/BrettAI.Core/Tokenization/Llama2cTokenizer.cs),
[`Utf8StreamDecoder`](../src/BrettAI.Core/Tokenization/Utf8StreamDecoder.cs)

Token 29892 is the piece `","`. Byte tokens like `<0xF0>` become the raw byte; the stream decoder holds back
partial UTF-8 characters until they're complete. The CLI prints the text and feeds `,` back in as the input for
position 5.

---

## The same journey in Qwen3-0.6B

`brettai generate --model models/Qwen3-0.6B ...` runs the **same** `Transformer.Forward`; `ModelConfig` switches
turn on the differences. [QWEN3-VS-LLAMA2.md](QWEN3-VS-LLAMA2.md) has the full table with sources. Step by step:

1. **Tokenize** with [`ByteLevelBpeTokenizer`](../src/BrettAI.Core/Tokenization/ByteLevelBpeTokenizer.cs):
   special tokens are cut out first, then NFC normalization, a regex split into chunks, bytes →
   printable characters (`" upon"` → `"Ġupon"`), and merges by rank. `"Once upon a time"` → `[12522, 5193, 264, 882]`.
   There is no BOS. With `--chat`, [`ChatTemplate`](../src/BrettAI.Core/Generation/ChatTemplate.cs) first wraps
   the question in `<|im_start|>user\n…<|im_end|>\n<|im_start|>assistant\n`.
2. **Load**: weights come from `model.safetensors` in **bf16** and are widened to fp32 once at load time
   ([`BFloat16`](../src/BrettAI.Core/Weights/BFloat16.cs)). Every hyperparameter comes from `config.json`
   ([`Qwen3ModelLoader`](../src/BrettAI.Core/Weights/Qwen3ModelLoader.cs)).
3. **Embedding**: `x: [1024]`, from a `[151936, 1024]` table.
4. **28 layers**, each like TinyStories' with three changes in attention:
   - `q = Wq·xb` is `[2048]` = **16 heads × 128**, but `k` and `v` are only `[1024]` = **8 heads × 128**.
     Each pair of query heads shares one key/value head (**GQA**): `kvHead = h / 2` in `Attention`.
   - **QK-norm**: before RoPE, each 128-wide head of `q` and `k` gets its own RMSNorm
     ([`ApplyQkNorm`](../src/BrettAI.Core/Model/Transformer.cs)).
   - **RoPE** pairs element `j` with `j + 64` ([`Rope.ApplyRopeHalfSplit`](../src/BrettAI.Core/Primitives/Rope.cs))
     instead of neighbours, with theta = 1,000,000 instead of 10,000.

   The feed-forward is the same SwiGLU, 3072 wide. RMSNorm epsilon is 1e-6.
5. **Final RMSNorm**, then the **classifier** reuses the embedding table (tied) → `logits: [151936]`.
6. **Sample, decode, stop**: generation stops when the model writes `<|im_end|>` (id 151645). In thinking
   mode, the text between `<think>` and `</think>` is printed dimmed
   ([`ThinkingTracker`](../src/BrettAI.Core/Generation/ThinkingTracker.cs)).

## Chatting: the model has no memory

`brettai chat` feels like talking to something that remembers. It doesn't: `Transformer.Forward` only knows the
tokens it is given. [`ChatSession`](../src/BrettAI.Core/Generation/ChatSession.cs) creates the memory by sending
the **entire** conversation again for every question:

```
turn 1 text:  <|im_start|>user\nWhat is 6 times 7?<|im_end|>\n<|im_start|>assistant\n
turn 2 text:  <|im_start|>user\nWhat is 6 times 7?<|im_end|>\n<|im_start|>assistant\n6 × 7 = 42.<|im_end|>\n
              <|im_start|>user\nAnd divided by 2?<|im_end|>\n<|im_start|>assistant\n
```

The model can answer "And divided by 2?" only because "42" is right there in the text. `/clear` empties the
history, and the model has never met you.

**Why it isn't slow.** Turn 2's text *starts with* turn 1's text, and the keys and values for a position depend
only on the tokens up to that position. So the KV cache entries for that shared start are still correct.
`ChatSession.Reply` tokenizes the full conversation, finds how many leading tokens match what is already cached
(`LongestCommonPrefix`), and runs `Forward` only for the rest. The stats line after each answer shows it:

```
[254 tokens at 16.9 tok/s | prompt 49 tokens: 24 reused from the KV cache, 25 computed in 1.2s | context 303/2048]
```

The match usually ends at the start of the previous answer. The template re-sends earlier answers *without*
their `<think>…</think>` reasoning, so that part of the text is different and gets recomputed. This is only an
optimization: `ChatSessionTests` checks that a second turn with reuse produces exactly the tokens Hugging Face
produces when it reads the whole conversation from scratch.

When the conversation reaches the context window (`--context`, default 2048 tokens), the answer stops and the chat
asks you to `/clear`.

## What each step costs

`brettai inspect models/stories15M.bin` lists all 15.2 M parameters. Every generated token touches every one of
them once (one multiply-add each), which is why generation speed is roughly "parameters per token":

| Model | Parameters | BrettAI (Release, 1 thread) |
|---|---|---|
| stories15M | 15 M | ~80 tokens/s |
| stories110M | 110 M | ~10 tokens/s |
| Qwen3-0.6B | 596 M | ~2 tokens/s (~12–15 with `--threads 16`) |

Attention's cost grows with position (it reads all earlier keys and values), but for these small context windows
the matrix multiplies dominate.
