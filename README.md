# BrettAI

An educational LLM inference engine written from scratch in C#. CPU only, fp32, plain `float[]` and `for`
loops, no ML libraries. The goal is to *see* every step of how a language model turns text into more text,
and to be able to step through it in the debugger.

It follows Andrej Karpathy's [llama2.c](https://github.com/karpathy/llama2.c) `run.c` closely, and its output
is verified **token for token** against it. It also runs **Qwen3-0.6B**, a real chat model with a "thinking"
mode, verified against Hugging Face `transformers`.

| Milestone | Status |
|---|---|
| M1: TinyStories (Llama-2 architecture, llama2.c format) | done: matches llama2.c exactly |
| M2: Qwen3-0.6B (safetensors, byte-level BPE, chat template) | done: token ids exact, logits within 1.1e-4, greedy text identical |
| M3: Chat CLI | done: multi-turn chat with KV-cache reuse; matches transformers |

Start with [docs/HOW-IT-WORKS.md](docs/HOW-IT-WORKS.md): it follows one token through the whole engine.
Terms are explained in [docs/GLOSSARY.md](docs/GLOSSARY.md). How Qwen3 differs from Llama-2:
[docs/QWEN3-VS-LLAMA2.md](docs/QWEN3-VS-LLAMA2.md).

## Requirements

- .NET 10 SDK
- The model files (below), not included in the repo
- Only for regenerating reference outputs: Zig (C compiler) for llama2.c, Python + `transformers` for Qwen3; see
  [docs/VERIFYING.md](docs/VERIFYING.md)

## Download the models

Put them in the `models/` folder (it's git-ignored):

```powershell
mkdir models
curl.exe -L -o models/stories15M.bin  https://huggingface.co/karpathy/tinyllamas/resolve/main/stories15M.bin
curl.exe -L -o models/tokenizer.bin   https://github.com/karpathy/llama2.c/raw/master/tokenizer.bin
# optional, bigger TinyStories models:
curl.exe -L -o models/stories42M.bin  https://huggingface.co/karpathy/tinyllamas/resolve/main/stories42M.bin
curl.exe -L -o models/stories110M.bin https://huggingface.co/karpathy/tinyllamas/resolve/main/stories110M.bin

# Qwen3-0.6B (about 1.5 GB)
mkdir models/Qwen3-0.6B
foreach ($f in "config.json", "generation_config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json") {
    curl.exe -L -o "models/Qwen3-0.6B/$f" "https://huggingface.co/Qwen/Qwen3-0.6B/resolve/main/$f"
}
```

## Build, run, test

```powershell
dotnet build -c Release
$brettai = "src/BrettAI.Cli/bin/Release/net10.0/brettai.exe"

# Generate a story (greedy, deterministic)
& $brettai generate --model models/stories15M.bin --prompt "Once upon a time" --steps 200 --temperature 0

# Sample with temperature and top-p, reproducibly
& $brettai generate --model models/stories15M.bin --prompt "Once upon a time" --temperature 0.8 --top-p 0.9 --seed 42

# See the top-5 candidates at every step, plus hidden-state statistics per layer
& $brettai generate --model models/stories15M.bin --prompt "Once upon a time" --steps 12 --temperature 0 --trace --trace-layers

# How does text become numbers?
& $brettai tokenize "Hello, café 😀" --tokenizer models/tokenizer.bin

# What's inside the model file?
& $brettai inspect models/stories15M.bin

# Chat with Qwen3 (type /clear to forget, /exit to quit, Ctrl+C to stop an answer)
& $brettai chat --model models/Qwen3-0.6B --threads 8
& $brettai chat --model models/Qwen3-0.6B --threads 8 --no-think --system "You are a pirate."

# Qwen3: point --model at the folder. Use --threads to spread the matrix multiplies over cores.
& $brettai generate --model models/Qwen3-0.6B --prompt "Once upon a time" --steps 60 --temperature 0 --threads 8
& $brettai generate --model models/Qwen3-0.6B --chat --no-think --prompt "Write a haiku about debugging." --threads 8
& $brettai generate --model models/Qwen3-0.6B --chat --prompt "What is 17 + 25?" --steps 1000 --threads 8   # thinking shown dimmed
& $brettai generate --model models/Qwen3-0.6B --chat --system "You are a pirate." --prompt "Hi!" --no-think --threads 8
& $brettai tokenize "Hello, café 😀 <|im_end|>" --model models/Qwen3-0.6B
& $brettai inspect models/Qwen3-0.6B

# Tests. Golden tests skip themselves if the models aren't downloaded:
# without models 35 pass and 25 skip; with all models downloaded all 60 pass.
dotnet test
```

`--tokenizer` defaults to `tokenizer.bin` next to the model file (TinyStories) or `tokenizer.json` in the model
folder (Qwen3). `--context N` sets the KV cache size (Qwen3 default 2048; the model supports 40,960).
`--threads N` (default 1) parallelizes `MatVec` over output rows and gives identical results. Use a Release build
for generation: Debug builds are several times slower.

## Layout

```
src/BrettAI.Core/      the engine
  Config/              ModelConfig: the hyperparameters
  Weights/             TransformerWeights, Llama2cCheckpointReader, SafetensorsReader, BFloat16, Qwen3ModelLoader
  Primitives/          TensorMath (MatVec, RmsNorm, Softmax, SiLU, ArgMax), Rope
  Model/               Transformer.Forward, KvCache, RunState
  Tokenization/        Llama2cTokenizer, ByteLevelBpeTokenizer (+ ByteToUnicode), Utf8StreamDecoder
  Sampling/            Sampler (greedy / temperature / top-p), XorShiftRng
  Generation/          Generator (the token loop), ChatSession (multi-turn), ChatTemplate, ThinkingTracker
  Diagnostics/         --trace, --trace-layers, --dump-activations
src/BrettAI.Cli/       brettai generate | chat | tokenize | inspect
tests/BrettAI.Tests/   unit tests + golden tests against llama2.c and transformers
tests/golden/          saved reference outputs (llama2c/, qwen3/)
tools/                 llama2.c reference build, reference_qwen3.py, activation comparison
docs/                  PLAN, PROJECT-PLAN, HOW-IT-WORKS, GLOSSARY, VERIFYING, QWEN3-VS-LLAMA2
```

## Credits

The Llama-2 inference logic is a port of [llama2.c](https://github.com/karpathy/llama2.c) by Andrej Karpathy (MIT
license). The TinyStories models are from [karpathy/tinyllamas](https://huggingface.co/karpathy/tinyllamas).
Qwen3-0.6B is by the Qwen team ([Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B), Apache 2.0).

## License

MIT; see [LICENSE](LICENSE), which also carries llama2.c's MIT notice. The model files are not part of this
repository and keep their own licenses.
