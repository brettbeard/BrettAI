# Glossary

Plain-English definitions, each with where it lives in the code. See also
[QWEN3-VS-LLAMA2.md](QWEN3-VS-LLAMA2.md) for how the two supported models differ.

**Activation.** Any intermediate vector computed during the forward pass (as opposed to weights, which are fixed).
Dumped by `--dump-activations` → [`ActivationDump`](../src/BrettAI.Core/Diagnostics/ActivationDump.cs).

**Added (special) tokens.** Tokens like `<|im_start|>` or `<think>` that are matched as whole strings *before*
BPE runs, so they always become one token id. → `SplitOnAddedTokens` in
[`ByteLevelBpeTokenizer`](../src/BrettAI.Core/Tokenization/ByteLevelBpeTokenizer.cs)

**Attention.** The step where a token gathers information from earlier tokens: its query is compared with every
earlier key, the scores are softmaxed into weights, and the values are blended with those weights.
→ [`Transformer.Attention`](../src/BrettAI.Core/Model/Transformer.cs)

**bf16 (bfloat16)**. A 16-bit float format: the top half of an fp32 (same exponent range, fewer
precision bits). Common for storing weights; BrettAI converts to fp32 at load time.
→ [`BFloat16`](../src/BrettAI.Core/Weights/BFloat16.cs)

**BOS / EOS.** Special "beginning / end of sequence" tokens (ids 1 and 2 in Llama-2's vocabulary). BrettAI prepends
BOS to the prompt, and TinyStories generation stops when BOS is produced.
→ [`Llama2cTokenizer.BosId`](../src/BrettAI.Core/Tokenization/Llama2cTokenizer.cs)

**BPE (byte-pair encoding).** The tokenization method: start from characters (or bytes) and repeatedly merge
adjacent pairs into larger vocabulary pieces. Llama-2's variant picks the merge with the highest score.
→ [`Llama2cTokenizer.MergePairsByScore`](../src/BrettAI.Core/Tokenization/Llama2cTokenizer.cs)

**Byte fallback.** When a character isn't in the vocabulary, encode each of its UTF-8 bytes as a byte token
(`<0xF0>` etc.), so any text can be represented. → [`Llama2cTokenizer.Encode`](../src/BrettAI.Core/Tokenization/Llama2cTokenizer.cs)

**Byte-level BPE.** BPE that works on UTF-8 *bytes* instead of characters, so any text (emoji, any script) can be
encoded without an "unknown" token. Each byte is shown as a printable character via the GPT-2 byte-to-unicode
table (space → `Ġ`, newline → `Ċ`). Merges are applied lowest *rank* first. Used by Qwen3.
→ [`ByteLevelBpeTokenizer`](../src/BrettAI.Core/Tokenization/ByteLevelBpeTokenizer.cs),
[`ByteToUnicode`](../src/BrettAI.Core/Tokenization/ByteToUnicode.cs)

**Causal.** Each position can only attend to itself and earlier positions, never later ones. In BrettAI this is
automatic: later positions don't exist yet when a token is processed. → the `t <= pos` loops in
[`Transformer.Attention`](../src/BrettAI.Core/Model/Transformer.cs)

**Chat template (ChatML).** The exact text layout a chat model was fine-tuned on: each message is
`<|im_start|>role\ncontent<|im_end|>\n`, and the prompt ends with `<|im_start|>assistant\n` so the model writes the
answer. → [`ChatTemplate`](../src/BrettAI.Core/Generation/ChatTemplate.cs)

**Checkpoint.** A file containing a model's weights (and here, its config header).
→ [`Llama2cCheckpointReader`](../src/BrettAI.Core/Weights/Llama2cCheckpointReader.cs)

**Classifier (LM head).** The final matrix that turns the hidden state into one logit per vocabulary token.
→ [`Transformer.ComputeLogits`](../src/BrettAI.Core/Model/Transformer.cs)

**Context window.** The maximum number of positions the model can handle (`MaxSeqLen`, 256 for stories15M; for
Qwen3 whatever `--context` allocates, default 2048, model limit 40,960). In a chat, the whole conversation must fit.
→ [`ModelConfig.MaxSeqLen`](../src/BrettAI.Core/Config/ModelConfig.cs)

**Dim (hidden size).** The width of the hidden state vector. → [`ModelConfig.Dim`](../src/BrettAI.Core/Config/ModelConfig.cs)

**Embedding.** The learned vector for each token; looking it up is the first step of the forward pass.
→ [`Transformer.CopyEmbedding`](../src/BrettAI.Core/Model/Transformer.cs)

**Feed-forward network (FFN, MLP).** The per-token sub-block in each layer: expand, non-linearity, shrink.
→ [`Transformer.SwiGluFeedForward`](../src/BrettAI.Core/Model/Transformer.cs)

**Forward pass.** Running the model once: one token in, logits for the next token out.
→ [`Transformer.Forward`](../src/BrettAI.Core/Model/Transformer.cs)

**fp32.** Standard 32-bit `float`. All of BrettAI's math is fp32.

**GQA (grouped-query attention).** Fewer key/value heads than query heads; several query heads share one KV head.
Shrinks the KV cache. TinyStories doesn't use it (NKvHeads = NHeads), Qwen3 does (8 KV heads for 16 query heads).
→ `KvMul` in [`ModelConfig`](../src/BrettAI.Core/Config/ModelConfig.cs), `h / KvMul` in [`Transformer.Attention`](../src/BrettAI.Core/Model/Transformer.cs)

**Greedy decoding.** Always pick the highest-scoring token (`--temperature 0`). Deterministic.
→ [`TensorMath.ArgMax`](../src/BrettAI.Core/Primitives/TensorMath.cs)

**Head (attention head).** Attention is split into independent parallel "heads" (6 of width 48 in stories15M), each
free to attend to different things. Their outputs are concatenated and mixed by `Wo`.
→ the `h` loop in [`Transformer.Attention`](../src/BrettAI.Core/Model/Transformer.cs)

**Hidden state (residual stream).** The vector `x` that flows through the layers; each block adds to it.
→ [`RunState.X`](../src/BrettAI.Core/Model/RunState.cs)

**Key, query, value (k, q, v).** Three projections of each token for attention: the query asks, keys are matched
against it, values are what gets copied. → [`Transformer.ComputeQkv`](../src/BrettAI.Core/Model/Transformer.cs)

**KV cache.** Stored keys and values of all previous positions, so each new token only computes its own.
→ [`KvCache`](../src/BrettAI.Core/Model/KvCache.cs)

**Layer (block).** One attention sub-block plus one feed-forward sub-block; models stack many identical layers.
→ [`LayerWeights`](../src/BrettAI.Core/Weights/TransformerWeights.cs)

**Logits.** The raw, unnormalized scores for every vocabulary token. Softmax turns them into probabilities.
→ [`RunState.Logits`](../src/BrettAI.Core/Model/RunState.cs)

**MatVec (matrix-vector multiply).** Each output is a weighted sum of all inputs. Nearly all compute is here.
→ [`TensorMath.MatVec`](../src/BrettAI.Core/Primitives/TensorMath.cs)

**Prefix reuse (prompt caching).** Keeping the KV cache entries for the part of a new prompt that is identical to
what was already processed, and computing only the rest. → `ChatSession.Reply` in
[`ChatSession`](../src/BrettAI.Core/Generation/ChatSession.cs)

**Prefill.** Running the prompt tokens through the model to fill the KV cache before generating.
→ `isPromptToken` in [`Generator.Generate`](../src/BrettAI.Core/Generation/Generator.cs)

**Pre-tokenization.** Splitting text into chunks (words, single digits, punctuation runs, whitespace) with a regex
before BPE, so merges never cross a chunk boundary. → `PreTokenize` in
[`ByteLevelBpeTokenizer`](../src/BrettAI.Core/Tokenization/ByteLevelBpeTokenizer.cs)

**QK-norm.** RMSNorm applied to each query head and each key head before RoPE, which keeps attention scores in a
sane range. Qwen3 has it, Llama-2 doesn't. → [`Transformer.ApplyQkNorm`](../src/BrettAI.Core/Model/Transformer.cs)

**Residual connection.** Adding a block's output to its input (`x = x + block(x)`) instead of replacing it.
→ [`Transformer.AddResidual`](../src/BrettAI.Core/Model/Transformer.cs)

**RMSNorm.** Rescale a vector to unit root-mean-square, then multiply by learned weights. Applied before each
block and at the end. → [`TensorMath.RmsNorm`](../src/BrettAI.Core/Primitives/TensorMath.cs)

**RoPE (rotary position embedding).** Encode position by rotating pairs of numbers in q and k by
position-dependent angles; dot products then depend on relative position.
→ [`Rope`](../src/BrettAI.Core/Primitives/Rope.cs)

**safetensors.** Hugging Face's weight file format: an 8-byte header length, a JSON header (name → dtype, shape,
byte range), then the raw tensor bytes. → [`SafetensorsReader`](../src/BrettAI.Core/Weights/SafetensorsReader.cs)

**Sampling.** Choosing the next token from the probabilities (greedy, temperature, top-p).
→ [`Sampler`](../src/BrettAI.Core/Sampling/Sampler.cs)

**Seed.** The starting value of the random number generator; same seed → same samples.
→ [`XorShiftRng`](../src/BrettAI.Core/Sampling/XorShiftRng.cs)

**SiLU (swish).** `x · sigmoid(x)`, the non-linearity used in SwiGLU. → [`TensorMath.Silu`](../src/BrettAI.Core/Primitives/TensorMath.cs)

**Softmax.** Turns scores into probabilities (positive, summing to 1); subtracts the max first for stability.
→ [`TensorMath.Softmax`](../src/BrettAI.Core/Primitives/TensorMath.cs)

**Stateless.** The model keeps no memory between calls: a chat "remembers" only because the whole conversation is
sent again every turn. → doc comment of [`ChatSession`](../src/BrettAI.Core/Generation/ChatSession.cs)

**Stop token.** A token that ends generation when the model produces it: BOS for TinyStories, `<|im_end|>` or
`<|endoftext|>` for Qwen3. → `GenerationOptions.StopTokenIds` in [`Generator`](../src/BrettAI.Core/Generation/Generator.cs)

**SwiGLU.** The gated feed-forward variant: `W2 · (silu(W1·x) ⊙ W3·x)`.
→ [`Transformer.SwiGluFeedForward`](../src/BrettAI.Core/Model/Transformer.cs)

**Temperature.** Divides the logits before softmax: below 1 sharpens the distribution, above 1 flattens it.
→ [`Sampler.SampleNextToken`](../src/BrettAI.Core/Sampling/Sampler.cs)

**Thinking (reasoning) mode.** Qwen3 first writes its reasoning between `<think>` and `</think>`, then the answer.
`--no-think` pre-fills an empty think block so the model skips straight to the answer; BrettAI shows thinking
text dimmed. → [`ChatTemplate`](../src/BrettAI.Core/Generation/ChatTemplate.cs),
[`ThinkingTracker`](../src/BrettAI.Core/Generation/ThinkingTracker.cs)

**Tied / shared embeddings.** The classifier reuses the embedding table instead of having its own matrix.
→ `Classifier` in [`TransformerWeights`](../src/BrettAI.Core/Weights/TransformerWeights.cs)

**Token.** A piece of text from the model's vocabulary, identified by an integer id.
→ [`ITokenizer`](../src/BrettAI.Core/Tokenization/ITokenizer.cs)

**Top-p (nucleus) sampling.** Sample only from the smallest set of most-likely tokens whose probabilities sum past p.
→ [`Sampler.SampleTopP`](../src/BrettAI.Core/Sampling/Sampler.cs)

**Vocabulary.** The fixed list of all tokens the model knows (32,000 for Llama-2 / TinyStories; 151,669 for Qwen3, in an embedding table padded to 151,936 rows).
→ [`Llama2cTokenizer`](../src/BrettAI.Core/Tokenization/Llama2cTokenizer.cs)
