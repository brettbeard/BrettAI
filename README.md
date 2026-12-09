# BrettAI

An educational LLM inference engine written from scratch in C#. CPU only, fp32, plain `float[]` and `for`
loops, no ML libraries. The goal is to *see* every step of how a language model turns text into more text,
and to be able to step through it in the debugger.

It follows Andrej Karpathy's [llama2.c](https://github.com/karpathy/llama2.c) `run.c` closely, and its output
is verified **token for token** against it.

| Milestone | Status |
|---|---|
| M1: TinyStories (Llama-2 architecture, llama2.c format) | done: matches llama2.c exactly |
| M2: Qwen3-0.6B (safetensors, byte-level BPE, chat template) | planned |
| M3: Chat CLI | planned |

Start with [docs/HOW-IT-WORKS.md](docs/HOW-IT-WORKS.md): it follows one token through the whole engine.
Terms are explained in [docs/GLOSSARY.md](docs/GLOSSARY.md).

## Requirements

- .NET 10 SDK
- The model files (below), not included in the repo
- Only for regenerating reference outputs: Zig (C compiler) for llama2.c; see [docs/VERIFYING.md](docs/VERIFYING.md)

## Download the models

Put them in the `models/` folder (it's git-ignored):

```powershell
mkdir models
curl.exe -L -o models/stories15M.bin  https://huggingface.co/karpathy/tinyllamas/resolve/main/stories15M.bin
curl.exe -L -o models/tokenizer.bin   https://github.com/karpathy/llama2.c/raw/master/tokenizer.bin
# optional, bigger TinyStories models:
curl.exe -L -o models/stories42M.bin  https://huggingface.co/karpathy/tinyllamas/resolve/main/stories42M.bin
curl.exe -L -o models/stories110M.bin https://huggingface.co/karpathy/tinyllamas/resolve/main/stories110M.bin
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

# Tests (golden tests skip themselves if the models aren't downloaded)
dotnet test
```

`--tokenizer` defaults to `tokenizer.bin` next to the model file. Use a Release build for generation: Debug
builds are several times slower.

## Layout

```
src/BrettAI.Core/      the engine
  Config/              ModelConfig: the hyperparameters
  Weights/             TransformerWeights + Llama2cCheckpointReader
  Primitives/          TensorMath (MatVec, RmsNorm, Softmax, SiLU, ArgMax), Rope
  Model/               Transformer.Forward, KvCache, RunState
  Tokenization/        Llama2cTokenizer, Utf8StreamDecoder
  Sampling/            Sampler (greedy / temperature / top-p), XorShiftRng
  Generation/          Generator: the token loop
  Diagnostics/         --trace, --trace-layers, --dump-activations
src/BrettAI.Cli/       brettai generate | tokenize | inspect
tests/BrettAI.Tests/   unit tests + golden tests against llama2.c
tests/golden/          saved reference outputs from llama2.c
tools/                 llama2.c reference build, activation comparison
docs/                  PLAN, PROJECT-PLAN, HOW-IT-WORKS, GLOSSARY, VERIFYING
```

## Credits

The Llama-2 inference logic is a port of [llama2.c](https://github.com/karpathy/llama2.c) by Andrej Karpathy (MIT
license). The TinyStories models are from [karpathy/tinyllamas](https://huggingface.co/karpathy/tinyllamas).
