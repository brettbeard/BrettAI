# BrettAI: Project Plan

The project-management side of the effort: phases, tasks, what "done" means for each, prerequisites,
risks and pending decisions. The *technical* design (classes, data flow, architecture differences) lives in
[PLAN.md](PLAN.md); this document says **what gets done, in what order, and how we know it's finished**.

Status legend: `[ ]` not started · `[~]` in progress · `[x]` done · `[-]` dropped

---

## 1. Goal and scope

**Goal:** understand how an LLM generates text by building a readable, from-scratch C# inference engine
whose output provably matches reference implementations.

**In scope**
- CPU-only, fp32, single model family (Llama-style decoder transformers).
- Two models: TinyStories (llama2.c format) and Qwen3-0.6B (Hugging Face safetensors).
- Hand-written tokenizers, sampling, chat template, CLI, learning tools (`--trace`, `tokenize`, `inspect`).
- Tests, golden reference comparisons, and teaching documentation.

**Out of scope**
- Performance work (SIMD, quantization, GPU, batching), other model families, GGUF, training or fine-tuning,
  a server/API, a GUI.

**Success criteria (the whole project)**
1. TinyStories greedy output matches llama2.c token for token.
2. Qwen3-0.6B token IDs match `transformers` exactly, logits within tolerance, greedy text identical for ≥ 50 tokens.
3. A C# developer with no ML background can follow `docs/HOW-IT-WORKS.md` from text to sampled token,
   jumping into the code at every step.
4. `dotnet test` passes on a clean clone (golden tests skip themselves when model files are absent).

---

## 2. Phases at a glance

```
 M0 Plan ──► S Setup ──► M1 TinyStories ──► M2 Qwen3-0.6B ──► M3 Chat CLI ──► Wrap-up
   (done*)     (tools,      (llama2.c port,     (safetensors, BPE,   (multi-turn,     (docs polish,
               models)       verified vs C)      verified vs HF)      KV cache reuse)   final review)
                  ▲                                    ▲
                  └── Zig/C compiler needed here ──────┘── Python venv needed here
```

| Phase | Main deliverable | Verified by | Relative size | Review gate |
|---|---|---|---|---|
| M0 Plan | `PLAN.md`, this file | your review | S | ✋ you approve, decisions answered |
| S Setup | tools installed, models downloaded | smoke checks (§3) | S | folded into M1 review |
| M1 TinyStories | working `generate`, `tokenize`, `inspect` for stories*.bin | token-for-token match vs run.c | L | ✋ stop + commit |
| M2 Qwen3 | Qwen3-0.6B runs; byte-level BPE; ChatML; thinking | IDs / logits / greedy text vs `transformers` | XL | ✋ stop + commit |
| M3 Chat | `brettai chat` with history, `/clear`, Ctrl+C | manual session script + unit tests | M | ✋ stop + commit |
| Wrap-up | docs complete, glossary links checked | read-through | S | ✋ final review |

Sizes are relative (S < M < L < XL), not time estimates. M2 is the largest because it has a new file format,
a new tokenizer, architecture changes, and a heavier verification setup.

---

## 3. Task breakdown

### M0: Plan
- [x] M0.1 Write `docs/PLAN.md` (technical design).
- [x] M0.2 Initialize git, `.gitignore` excluding model files.
- [x] M0.3 Write this project plan.
- [x] M0.4 **You:** review both plans and answer the pending decisions in §5. (2026-12-09: all recommendations accepted)

**Done when:** decisions D1–D6 are answered.

### S: Setup (prerequisites)
| ID | Task | Needed by | Who (D6) | Smoke check | Status |
|---|---|---|---|---|---|
| S1 | Download `stories15M.bin` from `huggingface.co/karpathy/tinyllamas` into `models/` | M1 | Claude | file size ≈ 58 MB | [x] |
| S2 | Download `tokenizer.bin` from the `karpathy/llama2.c` GitHub repo into `models/` | M1 | Claude | file size ≈ 424 KB | [x] (also stories42M, stories110M) |
| S3 | Install a C compiler (recommended: `winget install zig.zig`) | M1 | Claude | `zig version` | [x] Zig 0.17.1 |
| S4 | Clone llama2.c into `tools/llama2c/llama2.c/` (git-ignored), build `run.exe` | M1 | Claude | `run.exe stories15M.bin -t 0 -n 20` prints a story | [x] via `tools/llama2c/build.ps1` |
| S5 | Download `Qwen/Qwen3-0.6B` (`config.json`, `model.safetensors`, `tokenizer.json`, `tokenizer_config.json`) into `models/Qwen3-0.6B/` | M2 | Claude | `model.safetensors` ≈ 1.5 GB | [x] downloaded early (+ `generation_config.json`) |
| S6 | Create Python venv `tools/.venv` with CPU `torch`, `transformers`, `safetensors` (pinned in `tools/requirements.txt`) | M2 | Claude | `python -c "import transformers"` | [x] torch 2.15.0+cpu, transformers 5.27.0 |

Optional: `stories42M.bin` / `stories110M.bin` for extra M1 checks.

### M1: TinyStories (port of llama2.c `run.c`)
| ID | Task | Done when | Status |
|---|---|---|---|
| M1.1 | Scaffold solution: Core, Cli, Tests on `net10.0`, nullable, warnings as errors | `dotnet build` + `dotnet test` green; `brettai --help` runs | [x] |
| M1.2 | `TensorMath`: MatVec, RmsNorm, Softmax, Silu, ArgMax | hand-calculated unit tests pass, incl. softmax on `[1000,1001,1002]` | [x] |
| M1.3 | `Rope` (interleaved pairs, run.c style) | 4-element test at pos 0 (identity) and pos 1 | [x] |
| M1.4 | `ModelConfig` + `Llama2cCheckpointReader` + `TransformerWeights` | reader asserts bytes consumed = file size; shared-classifier rule tested | [x] |
| M1.5 | `brettai inspect` for .bin | prints config, tensor table, ~15M params | [x] |
| M1.6 | `Llama2cTokenizer` encode/decode | round-trip tests; IDs equal run.c's for 5+ prompts (golden JSON) | [x] |
| M1.7 | `brettai tokenize` | prints ID + piece per token | [x] |
| M1.8 | `Transformer.Forward` + `KvCache` + `RunState` | produces finite logits; feeds M1.10 | [x] |
| M1.9 | `XorShiftRng` + `Sampler` (greedy, temperature, top-p) | RNG sequence equals run.c's for a seed; top-p unit tests | [x] |
| M1.10 | `Generator` + `brettai generate` + tok/s timing | **greedy output = run.c token for token** (stories15M, 200 steps) | [x] |
| M1.11 | Seeded sampling parity | `-t 0.8 -s 42` output = run.c's | [x] |
| M1.12 | `--trace` (top-5 per token, optional layer stats) | visible in CLI; snapshot test of formatting | [x] verified manually (no snapshot test) |
| M1.13 | Activation dump + `tools/llama2c/dump.patch` + `compare_activations.py` | runs end-to-end on stories15M (kept even if M1.10 passed first time) | [x] |
| M1.14 | Golden tests with auto-skip | pass with models present, skip without | [x] |
| M1.15 | Docs: README, `VERIFYING.md`, `HOW-IT-WORKS.md` + `GLOSSARY.md` (Llama-2 path) | every step links to a real file/method | [x] |
| M1.16 | Check stories42M / stories110M (if downloaded) | greedy match vs run.c | [x] |
| M1.17 | Summary + commit | ✋ wait for review | [x] |

### M2: Qwen3-0.6B
| ID | Task | Done when | Status |
|---|---|---|---|
| M2.1 | Read `modeling_qwen3.py`, `config.json`, chat template; write `QWEN3-VS-LLAMA2.md` | every row in PLAN.md §4 confirmed or corrected, with citations | [x] all rows confirmed; head_dim 128 ≠ 1024/16 and duplicate `lm_head` found |
| M2.2 | `SafetensorsReader` + `BFloat16` | unit test on a tiny hand-built safetensors file; `inspect` lists all Qwen tensors | [x] |
| M2.3 | `Qwen3ModelLoader` (config.json → ModelConfig, tensor-name mapping) | every tensor mapped; unmapped tensor throws | [x] also validates config (no bias / sliding window / rope_scaling) |
| M2.4 | Forward-pass switches: GQA head dim, QK-norm, half-split RoPE, epsilon, theta | `// QWEN3 DIFFERENCE:` on each; TinyStories golden tests still pass | [x] TinyStories goldens still pass |
| M2.5 | `tools/reference_qwen3.py` (IDs, logits, greedy text, layer dumps) | writes `tests/golden/qwen3_*.json` | [x] files are `tests/golden/qwen3/*.json` |
| M2.6 | `ByteLevelBpeTokenizer` (+ byte↔unicode, special tokens, regex from tokenizer.json) | IDs exactly equal to HF for the prompt set (ASCII, whitespace, CJK, emoji…) | [x] 25 strings exact |
| M2.7 | `Utf8StreamDecoder` | emoji split across tokens prints correctly; round-trip tests | [x] |
| M2.8 | Logits comparison | max abs diff within tolerance for first N positions; argmax agrees | [x] max 1.1e-4 (tolerance 2e-3) |
| M2.9 | Greedy text comparison | identical for ≥ 50 tokens | [x] all 60 tokens, 4 prompts |
| M2.10 | `ChatTemplate` (ChatML) + stop on `<|im_end|>` | exact prompt string matches HF `apply_chat_template` output | [x] |
| M2.11 | Thinking mode: `--no-think`, dimmed/labeled thinking output | both modes match HF template string | [x] ANSI dim; plain tags when redirected |
| M2.12 | Docs: extend HOW-IT-WORKS + GLOSSARY (GQA, QK-norm, bf16, byte-level BPE…) | links valid | [x] + VERIFYING, README |
| M2.13 | Summary + commit | ✋ wait for review | [x] |

### M3: Chat CLI
| ID | Task | Done when | Status |
|---|---|---|---|
| M3.1 | Decide history strategy (KV-cache reuse vs re-feed) incl. the "think content dropped from history" subtlety | decision written in docs with reasoning | [x] option 2 (reuse the longest common prefix); reasoning in `ChatSession` doc comment + HOW-IT-WORKS |
| M3.2 | `brettai chat`: streaming, multi-turn history | 3-turn conversation remembers earlier facts | [x] follow-ups use earlier turns ("And divided by 2?" → 21); turn 2 matches HF token for token |
| M3.3 | `/clear`, `/exit`, Ctrl+C cancels current answer only | manual checks listed in VERIFYING.md | [x] unit tests for cancel logic; the Ctrl+C key itself checked by hand (VERIFYING.md) |
| M3.4 | Context-full handling | clear message + fallback, no crash | [x] stops the answer, then a message suggesting /clear or --context |
| M3.5 | Statelessness comment + docs section | present | [x] |
| M3.6 | Summary + commit | ✋ wait for review | [x] |

### Wrap-up
- [x] W1 Read-through of all docs top to bottom as a newcomer; fix gaps. (PLAN.md marked historical; logit figure, `$brettai` in VERIFYING, bf16 link fixed)
- [x] W2 Verify every code link in HOW-IT-WORKS / GLOSSARY points at an existing method. (all docs checked by script: every link and identifier resolves)
- [x] W3 Clean-clone test: `git clone` → `dotnet test` passes with no models present. (35 passed, 25 skipped, 0 failed)
- [x] W4 Push to GitHub (`github.com/brettbeard/BrettAI`, public): add `origin`, check no model files or
      secrets are tracked, push `main`. ✋ you confirm before the push.

---

## 4. Risks and mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| Tiny float differences flip a greedy choice late in a long generation | M2 text match fails after many tokens | Spec only requires ≥ 50 tokens; trace shows the near-tie; logits tolerance check separates "bug" from "rounding" |
| .NET regex `\p{L}`/`\p{N}` Unicode tables differ slightly from Python's `regex` module | rare tokenization mismatches on exotic text | Test prompt set includes CJK/emoji/accents; document any known edge case |
| Qwen3 is slow in naive C# (~1 tok/s, long prefill) | slow verification and chat | Decision D4; verification runs use short prompts and few logit positions |
| Memory: ~2.4 GB fp32 weights + KV cache | out-of-memory on small machines | KV cache sized by `--context` (default 2048), not the model max |
| Porting run.c's unsigned xorshift RNG wrong | seeded runs don't match | Unit test against a sequence printed by run.c |
| run.c on Windows needs `win.c` (mmap shim) | build friction | Zig build command documented; WSL as fallback |
| Chat template details (thinking blocks, whitespace) | prompt differs from HF by a token | Compare our string to `apply_chat_template` output byte for byte |
| Large Python/torch install | setup friction | CPU-only wheel; only needed to regenerate golden files |

---

## 5. Decisions

| ID | Decision | Recommendation | Answer |
|---|---|---|---|
| D1 | CLI parsing: hand-written vs `System.CommandLine` | hand-written | accepted |
| D2 | One `Transformer` with switches vs one class per model | one class with switches | accepted |
| D3 | Models in git-ignored `models/` folder | yes | accepted |
| D4 | Allow opt-in `--threads` `Parallel.For` in MatVec (default 1)? | yes, opt-in only | accepted; implemented in M2 (`--threads`, results identical) |
| D5 | Commit small golden JSON files under `tests/golden/` | yes | accepted |
| D6 | Who does setup tasks S1–S6 (downloads, Zig, Python venv)? | me, with your OK per install | accepted: Claude does setup |

---

## 6. Working rhythm

- Work strictly in milestone order; each ends with a summary (what was built, how it was verified),
  a git commit, and a stop for your review.
- Task checkboxes and the decision table in this file are updated as work progresses, and committed with each milestone.
- Anything structural not covered by PLAN.md is raised as a question before it's built.
