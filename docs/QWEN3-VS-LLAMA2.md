# Qwen3 vs. Llama-2 (TinyStories): what's different

Both models are decoder-only transformers with the same skeleton: embedding → N × (RMSNorm → attention →
residual → RMSNorm → SwiGLU → residual) → RMSNorm → classifier. BrettAI runs both with **one** `Transformer`
class; the differences are a few switches in `ModelConfig`, each tagged `// QWEN3 DIFFERENCE:` in the code
(`grep -rn "QWEN3 DIFFERENCE" src/` lists them all).

Every row below was checked against the reference sources, not taken from memory:

- **llama2.c:** `run.c` (commit `350e04f`).
- **Qwen3:** `models/Qwen3-0.6B/config.json`, `tokenizer.json` and `tokenizer_config.json`, plus `transformers`
  5.27.0 `models/qwen3/modeling_qwen3.py`.

## Architecture

| Aspect | Llama-2 / llama2.c (stories15M) | Qwen3-0.6B | Source | BrettAI |
|---|---|---|---|---|
| Hidden size | 288 | 1024 (`hidden_size`) | config.json | `ModelConfig.Dim` |
| Layers | 6 | 28 (`num_hidden_layers`) | config.json | `NLayers` |
| Query heads | 6 | 16 (`num_attention_heads`) | config.json | `NHeads` |
| **Head size** | `dim / n_heads` = 48 | **128, explicit** (`head_dim`), *not* 1024 / 16 = 64 | config.json; `Qwen3Attention.__init__` | `HeadDim`; so `QDim` = 2048 ≠ `Dim` |
| **KV heads (GQA)** | 6 (= query heads) | **8**: 2 query heads share each KV head | `num_key_value_heads`; `repeat_kv()` | `KvMul`, `kvHead = h / KvMul` in `Attention` |
| **QK-norm** | none | **RMSNorm on every q and k head** (128 wide), before RoPE; separate weights for q and k, shared by all heads | `Qwen3Attention.forward`: `self.q_norm(self.q_proj(x).view(...))` | `UseQkNorm`, `Transformer.ApplyQkNorm` |
| **RoPE pairing** | adjacent `(i, i+1)` | **half-split** `(j, j+64)` | run.c RoPE loop vs. `rotate_half()` + `cat((freqs, freqs))` | `RopeStyle`, `Rope.ApplyRopeHalfSplit` |
| **RoPE theta** | 10,000 (hard-coded in run.c) | **1,000,000** (`rope_theta`) | run.c `powf(10000.0f, …)`; config.json | `RopeTheta` |
| RoPE scaling | none | none (`rope_scaling: null`) | config.json | rejected if set |
| **Norm epsilon** | 1e-5 (hard-coded in run.c) | **1e-6** (`rms_norm_eps`) | run.c `rmsnorm()`; config.json | `NormEpsilon` |
| Attention biases | none | none (`attention_bias: false`); Qwen2 had q/k/v biases | config.json | loader rejects unknown tensors |
| Sliding-window attention | no | no (`use_sliding_window: false`) | config.json | rejected if set |
| Feed-forward | SwiGLU, 768 wide | SwiGLU, 3072 wide (`intermediate_size`), `hidden_act: silu` | `Qwen3MLP.forward` | same code; `gate/up/down` = `w1/w3/w2` |
| **Tied embeddings** | shared (header `vocab_size > 0`) | tied (`tie_word_embeddings: true`). The file *also* contains `lm_head.weight`, byte-identical to `embed_tokens`; HF ignores it (`_tied_weights_keys`) | config.json; checked with an MD5 comparison | `Classifier` aliases `TokenEmbedding`; `inspect` prints a note |
| Attention scale | `score /= sqrtf(head_size)` | `scaling = head_dim ** -0.5` (multiply) | both sources | BrettAI divides; difference is last-bit only |
| Context | 256 | 40,960 (`max_position_embeddings`) | config.json | KV cache sized by `--context` (default 2048) |
| Weights file | custom: 7-int header + fp32 | safetensors, **bf16** | file headers | `Llama2cCheckpointReader` / `SafetensorsReader` + `BFloat16` |
| Parameters | 15.2 M | 596 M (751 M counting the duplicate `lm_head`) | `brettai inspect` | |

The RMSNorm formula itself is the same: `weight * x / sqrt(mean(x²) + eps)`. HF computes
`x * rsqrt(variance + eps)` and then multiplies by the weight. Multiplication is commutative, so only `rsqrt`
vs. `1/sqrt` rounding differs.

## Tokenizer and prompt format

| Aspect | llama2.c | Qwen3 | BrettAI |
|---|---|---|---|
| Vocabulary | 32,000 | 151,643 regular + 26 added tokens; the embedding table has 151,936 rows (padded) | `VocabSize` = rows; `DefinedTokenCount` = real tokens |
| Algorithm | SentencePiece-style BPE: merge the pair with the **highest score** | byte-level BPE: merge the pair with the **lowest rank** (earliest learned) | `Llama2cTokenizer` / `ByteLevelBpeTokenizer` |
| Unit | Unicode characters, with byte fallback `<0xXX>` | always UTF-8 bytes, shown via the GPT-2 byte-to-unicode map (`Ġ` = space) | `ByteToUnicode` |
| Normalization | none | NFC | `string.Normalize(FormC)` |
| Pre-split | none (dummy prefix space instead) | regex from `tokenizer.json`: contractions, words, **single digits**, punctuation, whitespace | `ByteLevelBpeTokenizer.PreTokenize` |
| BOS | prepended (id 1) | none (`add_bos_token: false`) | `ITokenizer.AddsBos` |
| Special tokens | `<s>`, `</s>` | `<\|endoftext\|>` 151643, `<\|im_start\|>` 151644, `<\|im_end\|>` 151645, `<think>` 151667, `</think>` 151668, … | split out before BPE |
| Stop tokens | BOS (TinyStories separates stories with it) | `<\|im_end\|>`, `<\|endoftext\|>` (generation_config.json `eos_token_id`) | `LoadedModel.StopTokenIds` |
| Prompt format | plain text | ChatML: `<\|im_start\|>role\n…<\|im_end\|>\n` | `ChatTemplate.Render` |
| Thinking | n/a | the model writes `<think>…</think>` first. Disabled by pre-filling an empty `<think>\n\n</think>\n\n` (the template's `enable_thinking=False` path) | `--no-think` |

## Verified behaviour

- **Token IDs:** identical to HF for 25 test strings (ASCII, whitespace runs, CRLF, contractions, digits,
  accents, a combining accent that needs NFC, CJK, Korean, Cyrillic, Arabic, emoji including ZWJ sequences and
  flags, non-BMP letters, code, JSON, special tokens). The chat template output is identical as well, including multi-turn conversations.
  → `Qwen3TokenizerTests`
- **Logits:** within 1.1e-4 of HF fp32 on the first 5 generation steps of 4 prompts (the test allows 2e-3). Greedy text is identical for all
  60 tokens of the two long runs, and for the two chat answers up to their `<|im_end|>`.
  → `Qwen3GoldenTests`
- **Every intermediate vector:** within a relative 1e-4. → `tools/compare_activations.py`, see
  [VERIFYING.md](VERIFYING.md)
