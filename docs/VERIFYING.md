# Verifying BrettAI against reference implementations

BrettAI's correctness is defined by comparison: the same input must give the same output as a trusted
reference. This page explains how the reference outputs are produced and how to debug a mismatch.

You only need these tools to **regenerate** reference outputs or to debug. The saved outputs in
`tests/golden/` are committed, so `dotnet test` works without them.

## Milestone 1: llama2.c (`run.c`)

### 1. Build llama2.c on Windows

llama2.c is a single C file. On Windows we compile it with Zig, which bundles a C compiler (clang) and the
MinGW Windows headers in one ~50 MB download, with no Visual Studio required.

```powershell
winget install zig.zig        # once
./tools/llama2c/build.ps1     # clones llama2.c into tools/llama2c/llama2.c and builds two programs
```

This produces:

| Program | What it is |
|---|---|
| `tools/llama2c/bin/run.exe` | Karpathy's `run.c`, unmodified apart from a MinGW build fix |
| `tools/llama2c/bin/brettai_ref.exe` | `run.c` plus [`brettai_ref.c`](../tools/llama2c/brettai_ref.c): prints token IDs, activations and RNG values as JSON |

`build.ps1` applies two small patches to a *copy* of the sources (the clone stays pristine):

- [`win-mingw.patch`](../tools/llama2c/win-mingw.patch): llama2.c's `win.c` defines `clock_gettime`, which
  MinGW already provides; the patch removes the duplicate.
- [`dump.patch`](../tools/llama2c/dump.patch): adds `BRETTAI_DUMP_HOOK(...)` calls inside `forward()`, all behind
  `#ifdef BRETTAI_DUMP`, so `run.exe` is unaffected.

The compiler flags matter. `-O2 -ffp-contract=off -mcpu=baseline` and **no** `-ffast-math` keep the C compiler
from reordering float additions or fusing multiply-adds, so `run.c` rounds the same way BrettAI's plain C#
loops do. (On Linux/WSL the equivalent is `gcc -O2 -ffp-contract=off -o run run.c -lm`.)

### 2. Run it

```powershell
./tools/llama2c/bin/run.exe models/stories15M.bin -z models/tokenizer.bin -t 0 -n 200 -i "Once upon a time"
./src/BrettAI.Cli/bin/Release/net10.0/brettai.exe generate --model models/stories15M.bin --prompt "Once upon a time" --steps 200 --temperature 0
```

The two stories are identical. (`run.exe` writes Windows line endings because C's stdout is in text mode, so
a byte-level `diff` shows every line as changed; compare ignoring `\r`.)

Flag mapping:

| run.c | brettai | meaning |
|---|---|---|
| `-t` | `--temperature` | 0 = greedy |
| `-p` | `--top-p` | nucleus sampling |
| `-s` | `--seed` | RNG seed |
| `-n` | `--steps` | total positions including the prompt |
| `-i` | `--prompt` | |
| `-z` | `--tokenizer` | |

### 3. Golden files and golden tests

```powershell
pwsh ./tools/llama2c/make_golden.ps1
```

writes `tests/golden/llama2c/`:

| File | Content |
|---|---|
| `encode.json` | `run.c encode()` token IDs for 12 prompts (ASCII, whitespace, newlines, digits, accents, Japanese, emoji) |
| `stories15M_greedy.json` | greedy generation, "Once upon a time", 200 steps |
| `stories15M_greedy_empty.json` | greedy generation from an empty prompt |
| `stories15M_topp_seed42.json` | temperature 0.8, top-p 0.9, seed 42 |
| `stories15M_mult_seed7.json` | temperature 1.0, top-p off, seed 7 |
| `stories42M_greedy.json`, `stories110M_greedy.json` | greedy, bigger models (if downloaded) |
| `rng.json` | the first 10 values of run.c's xorshift RNG for seed 42 |

The tests in [`Llama2cGoldenTests.cs`](../tests/BrettAI.Tests/Llama2cGoldenTests.cs) and
[`Llama2cTokenizerTests.cs`](../tests/BrettAI.Tests/Llama2cTokenizerTests.cs) require the token sequences to be
**identical**, including the sampled runs (which works because BrettAI ports run.c's RNG exactly).

### 4. When outputs differ: compare layer by layer

Both engines can write every intermediate vector of the forward pass to a text file, in the same format:

```powershell
$S = "$env:TEMP/brettai"; mkdir $S -Force
./src/BrettAI.Cli/bin/Release/net10.0/brettai.exe generate --model models/stories15M.bin --prompt "Once upon a time" --steps 8 --temperature 0 --dump-activations $S/ours.txt --dump-positions 4
./tools/llama2c/bin/brettai_ref.exe generate models/stories15M.bin models/tokenizer.bin "Once upon a time" 8 0 0.9 1 $S/ref.txt 4
python tools/compare_activations.py $S/ours.txt $S/ref.txt            # stops at the first divergence
python tools/compare_activations.py $S/ours.txt $S/ref.txt --all      # every checkpoint
```

The checkpoints, in forward-pass order, are: `embedding`, then per layer `attn_norm`, `q_rope`, `k_rope`,
`attn_heads`, `x_after_attn`, `ffn_out`, `x_after_ffn`, then `final_norm` and `logits`. The first checkpoint
that differs points at the operation with the bug.

**What to expect.** With `--tolerance 0` the first difference appears at layer 0 `ffn_out`, about 6e-8: everything
before it is bit-identical. `ffn_out` is the first place that calls `exp()` on non-trivial values (inside SiLU), and
.NET's `MathF.Exp` and the C library's `expf` may differ in the last bit. Those tiny differences grow a little
through the layers (logits differ by about 2e-5) but never change which token is chosen. With the default
tolerance of 1e-4 all checkpoints agree.

## Milestone 2: Hugging Face transformers (Qwen3)

The reference for Qwen3 is Hugging Face `transformers`, run in **fp32 with eager attention** (the plain
softmax(QKᵀ)V code path, no fused kernels), so it computes the same thing BrettAI does.

### One-time setup (Python venv)

```powershell
py -3 -m venv tools/.venv
tools/.venv/Scripts/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
tools/.venv/Scripts/python -m pip install -r tools/requirements.txt
```

Verified with torch 2.15.0+cpu and transformers 5.27.0. On Windows, set `$env:PYTHONIOENCODING = "utf-8"` so
emoji print.

### Regenerating the golden files

```powershell
$py = "tools/.venv/Scripts/python"
& $py tools/reference_qwen3.py tokenize                       # -> tests/golden/qwen3/tokenize.json (25 strings + 5 chat renders)
& $py tools/reference_qwen3.py generate --name raw_once_upon --prompt "Once upon a time"
& $py tools/reference_qwen3.py generate --name chat_nothink --chat --no-think --prompt "What is the capital of France?"
& $py tools/reference_qwen3.py generate --name chat_think --chat --prompt "What is 12 times 7?"
& $py tools/reference_qwen3.py generate --name chat_system_nothink --chat --no-think --system "You are a pirate. Answer briefly." --prompt "Describe the sea in one sentence, with an emoji."
& $py tools/reference_qwen3.py generate --name chat_multiturn --chat --no-think --history history.json --prompt "What is my name?" --max-new-tokens 40
```

`history.json` for the last one holds the first turn of the conversation. The assistant message is BrettAI's own
greedy answer to the first message, which `ChatSessionTests` also checks:

```json
[{"role":"user","content":"My name is Alex and my favourite colour is green."},
 {"role":"assistant","content":"Hello, Alex! I'm glad to meet you. I love green too, and it's a great color for a peaceful and creative mood. Let me know if there's anything else I can help with! 😊"}]
```

(The model then answers "I'm sorry, I can't ask about your name": a weakness of the 0.6B model, reproduced
exactly by Hugging Face.)

Each `generate` file holds the exact prompt text, input ids, 60 greedy tokens (or fewer if the model stops), the
decoded text, and for the first 5 steps the top-20 logits plus every 1000th logit.

`Qwen3TokenizerTests` and `Qwen3GoldenTests` check BrettAI against them. They skip themselves if
`models/Qwen3-0.6B` is missing.

### What "matching" means here

| Check | Target | Result |
|---|---|---|
| Token ids (25 strings: ASCII, CJK, Arabic, emoji/ZWJ/flags, non-BMP letters, code, special tokens) | exact | exact |
| Chat template strings (with/without thinking, with system) | exact | exact |
| Logits, first 5 steps of 4 prompts | within 2e-3 | max difference 1.1e-4 |
| Greedy text | ≥ 50 tokens identical | all 60 (or up to `<\|im_end\|>`) identical in all 4 |

**Why not bit-exact, as with llama2.c?** Both engines use the same fp32 weights (bf16 → fp32 is exact), but they add
numbers in a different order. PyTorch's matrix multiply splits each dot product into blocks and uses SIMD lanes
and fused multiply-add; BrettAI adds left to right. Float addition isn't associative, so each dot product can differ
in the last bit or two (~1e-7 relative). Across 28 layers this grows to ~1e-4 in the logits. A real bug (wrong RoPE
pairing, a missing QK-norm, a wrong epsilon) produces differences of 1 or more. Greedy text could still diverge
late in a long generation if two tokens are almost tied; `--trace` shows such near-ties.

### Layer-by-layer comparison

```powershell
$brettai = "src/BrettAI.Cli/bin/Release/net10.0/brettai.exe"
& $py tools/reference_qwen3.py dump --prompt "Once upon a time" --out ref.txt --positions 3
& $brettai generate --model models/Qwen3-0.6B --prompt "Once upon a time" --steps 4 --temperature 0 --dump-activations ours.txt --dump-positions 3
python tools/compare_activations.py ours.txt ref.txt
```

The reference dump uses PyTorch forward hooks for the same checkpoints, plus `q_norm` and `k_norm`. The two RoPE
checkpoints are recomputed with transformers' own `apply_rotary_pos_emb`.

**Result:** all 765 checkpoints agree within a relative 1e-4. Embeddings are bit-identical. After that, the
relative differences are ~1e-6 in layer 0 and ~1e-5 at the logits.

The tolerance is relative (`max|diff| ≤ tol × max(1, max|ref|)`) because Qwen3's residual stream contains a few
values in the thousands (≈ 5900 in layer 27), where an absolute difference of 0.01 is still only ~1e-6 relative.
`--absolute` switches back to an absolute bound.


## Milestone 3: chat

Automated (`ChatSessionTests`):

- **Turn 2 with KV-cache reuse equals Hugging Face reading the whole conversation:** same 82 prompt tokens, same
  greedy answer.
- **Cancelling** after the first token stops the answer, and the next turn still works.
- **`--max-tokens`** stops the answer at the limit; an answer cut off while thinking is stored as empty.
- **A full context window** stops the answer; the next turn is refused with a clear error; `/clear` resets.
- **The multi-turn chat template** (earlier answers with their `<think>` block removed) matches
  `apply_chat_template` (`Qwen3TokenizerTests`).

By hand (a test can't press Ctrl+C):

```powershell
& src/BrettAI.Cli/bin/Release/net10.0/brettai.exe chat --model models/Qwen3-0.6B --threads 8
```

1. Ask "Count slowly from 1 to 100." and press **Ctrl+C** while it streams. You should see
   `[stopped by Ctrl+C. ...]`, and the `>` prompt comes back.
2. Ask a follow-up such as "What number did you stop at?". The model sees its own partial answer.
3. `/clear`, then ask the follow-up again. The model has no idea what you mean.
4. Press **Ctrl+C** at the empty `>` prompt. The program exits.
5. Type `/exit` in a new session. The program exits.
