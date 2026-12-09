#!/usr/bin/env python3
"""
reference_qwen3.py: the Hugging Face `transformers` reference for BrettAI's Qwen3 support.

It runs the official implementation (modeling_qwen3.py) and saves what BrettAI must reproduce:

  tokenize   token ids for a fixed set of test strings, plus the ChatML prompt strings produced by the
             official chat template (thinking on and off).          -> tests/golden/qwen3/tokenize.json
  generate   for one prompt: the input ids, greedy-decoded output ids and text, and the logits of the first
             few generation steps (top 20 plus a fixed sample of 152 ids).   -> tests/golden/qwen3/<name>.json
  dump       every intermediate activation for the prompt positions, in the same text format as
             BrettAI's --dump-activations, for tools/compare_activations.py.

The model runs in fp32 with the "eager" attention implementation (plain matmul + softmax), the closest match
to BrettAI's loops. See docs/VERIFYING.md for setup.

Usage (from the repo root):
  tools/.venv/Scripts/python tools/reference_qwen3.py tokenize
  tools/.venv/Scripts/python tools/reference_qwen3.py generate --name chat_nothink --chat --no-think --prompt "What is the capital of France?"
  tools/.venv/Scripts/python tools/reference_qwen3.py dump --prompt "Once upon a time" --out ref.txt --positions 4
"""
import argparse
import json
import os
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_MODEL = os.path.join(REPO, "models", "Qwen3-0.6B")
GOLDEN = os.path.join(REPO, "tests", "golden", "qwen3")

# Strings that exercise every stage of the byte-level BPE tokenizer.
TOKENIZE_CASES = [
    "Hello, world!",
    "Once upon a time",
    "",
    " leading space",
    "multiple   spaces   here",
    "trailing spaces   ",
    "tabs\tand\nnewlines\n\n\nend",
    "Windows\r\nline\r\nendings",
    "I'm sure they'll say it's John's, we'd've known.",
    "I'M SHOUTING, IT'S LOUD",
    "The year 2024 had 366 days; pi is 3.14159.",
    "café naïve façade résumé",
    "é (e + combining acute) should NFC-normalize to é",
    "日本語のテキストと中文文本",
    "한국어 텍스트",
    "Привет, мир!",
    "مرحبا بالعالم",
    "emoji 😀 test 🦙 family 👨‍👩‍👧‍👦 flag 🇫🇷",
    "math 𝐀𝐁𝐂 and ancient 𐌰𐌱",
    "def add(a, b):\n    return a + b  # comment\n",
    "{\"json\": [1, 2, 3], \"ok\": true}",
    "<|im_start|>user\nHi there<|im_end|>\n<|im_start|>assistant\n",
    "<think>\nLet me think.\n</think>\n\nAnswer.",
    "Not special: <|im_start without the end, <think without the bracket",
    "    indented code\n        more",
]

CHAT_CASES = [
    {"messages": [{"role": "user", "content": "What is the capital of France?"}], "enable_thinking": True},
    {"messages": [{"role": "user", "content": "What is the capital of France?"}], "enable_thinking": False},
    {"messages": [{"role": "system", "content": "You are a helpful assistant."},
                  {"role": "user", "content": "Hi!"}], "enable_thinking": False},
    # Multi-turn: earlier answers are re-sent; the template drops their <think> blocks.
    {"messages": [{"role": "user", "content": "My name is Alex."},
                  {"role": "assistant", "content": "Nice to meet you, Alex!"},
                  {"role": "user", "content": "What is my name?"}], "enable_thinking": False},
    {"messages": [{"role": "system", "content": "Be brief."},
                  {"role": "user", "content": "2+2?"},
                  {"role": "assistant", "content": "<think>\nEasy: 4.\n</think>\n\n4"},
                  {"role": "user", "content": "Times 3?"}], "enable_thinking": True},
]

LOGIT_SAMPLE_STRIDE = 1000  # logits saved for ids 0, 1000, 2000, ... (a fixed spread across the vocabulary)


def load(model_dir, need_model=True):
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = None
    if need_model:
        # fp32 everywhere, eager attention: the closest equivalent of BrettAI's plain loops.
        model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32, attn_implementation="eager")
        model.eval()
    return tokenizer, model


def build_prompt(tokenizer, args):
    """The exact text fed to the tokenizer: raw, or rendered with the official chat template."""
    if not args.chat:
        return args.prompt
    messages = []
    if args.system:
        messages.append({"role": "system", "content": args.system})
    if args.history:
        with open(args.history, encoding="utf-8") as f:
            messages.extend(json.load(f))   # earlier turns: [{"role": ..., "content": ...}, ...]
    messages.append({"role": "user", "content": args.prompt})
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                         enable_thinking=not args.no_think)


def write_json(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
        f.write("\n")
    print(f"wrote {os.path.relpath(path, REPO)}")


def cmd_tokenize(args):
    tokenizer, _ = load(args.model, need_model=False)
    cases = []
    for text in TOKENIZE_CASES:
        ids = tokenizer.encode(text, add_special_tokens=True)
        cases.append({"text": text, "ids": ids, "decoded": tokenizer.decode(ids)})
    chats = []
    for case in CHAT_CASES:
        rendered = tokenizer.apply_chat_template(case["messages"], tokenize=False, add_generation_prompt=True,
                                                 enable_thinking=case["enable_thinking"])
        chats.append({**case, "rendered": rendered, "ids": tokenizer.encode(rendered)})
    write_json(os.path.join(GOLDEN, "tokenize.json"), {"cases": cases, "chat": chats})


@torch.no_grad()
def cmd_generate(args):
    tokenizer, model = load(args.model)
    prompt = build_prompt(tokenizer, args)
    input_ids = tokenizer.encode(prompt)
    out = model.generate(
        torch.tensor([input_ids]),
        max_new_tokens=args.max_new_tokens,
        do_sample=False, temperature=None, top_p=None, top_k=None,   # pure greedy
        return_dict_in_generate=True, output_logits=True,
    )
    generated = out.sequences[0, len(input_ids):].tolist()

    logits = []
    for step, step_logits in enumerate(out.logits[: args.logit_steps]):
        row = step_logits[0].float()
        top = torch.topk(row, 20)
        logits.append({
            "step": step,
            "top_ids": top.indices.tolist(),
            "top_logits": [float(v) for v in top.values],
            "sample_ids": list(range(0, row.shape[0], LOGIT_SAMPLE_STRIDE)),
            "sample_logits": [float(row[i]) for i in range(0, row.shape[0], LOGIT_SAMPLE_STRIDE)],
        })

    write_json(os.path.join(GOLDEN, f"{args.name}.json"), {
        "prompt_text": prompt,
        "user_prompt": args.prompt,
        "chat": args.chat,
        "no_think": args.no_think,
        "system": args.system,
        "history": json.load(open(args.history, encoding="utf-8")) if args.history else [],
        "input_ids": input_ids,
        "generated_ids": generated,
        "generated_text": tokenizer.decode(generated),
        "logits": logits,
        "torch": torch.__version__,
        "transformers": __import__("transformers").__version__,
    })


@torch.no_grad()
def cmd_dump(args):
    """Runs the prompt through the model once and writes the same checkpoints as BrettAI's Transformer.Observe."""
    tokenizer, model = load(args.model)
    prompt = build_prompt(tokenizer, args)
    input_ids = tokenizer.encode(prompt)
    n_pos = min(args.positions, len(input_ids))
    records = []   # (name, layer, tensor [seq, n])

    def keep(name, layer, tensor):
        """tensor: [seq, ...] for the single batch item; flattened to [seq, n] (heads concatenated)."""
        t = tensor.detach().float()
        records.append((name, layer, t.reshape(t.shape[0], -1)))

    inner = model.model
    hooks = []
    hooks.append(inner.embed_tokens.register_forward_hook(lambda m, i, o: keep("embedding", -1, o[0])))
    for layer_index, layer in enumerate(inner.layers):
        attn = layer.self_attn
        hooks.append(layer.input_layernorm.register_forward_hook(
            lambda m, i, o, l=layer_index: keep("attn_norm", l, o[0])))
        # q_norm / k_norm outputs have shape [batch, seq, heads, head_dim]
        hooks.append(attn.q_norm.register_forward_hook(lambda m, i, o, l=layer_index: keep("q_norm", l, o[0])))
        hooks.append(attn.k_norm.register_forward_hook(lambda m, i, o, l=layer_index: keep("k_norm", l, o[0])))

        # q_rope / k_rope: recompute with HF's own apply_rotary_pos_emb from the normed q/k and the cos/sin
        # that Qwen3Model passes into the attention module.
        def attn_pre_hook(module, a, kwargs, l=layer_index):
            hidden = kwargs.get("hidden_states", a[0] if a else None)
            cos, sin = kwargs["position_embeddings"]
            shape = (*hidden.shape[:-1], -1, module.head_dim)
            q = module.q_norm(module.q_proj(hidden).view(shape)).transpose(1, 2)
            k = module.k_norm(module.k_proj(hidden).view(shape)).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            keep("q_rope", l, q.transpose(1, 2)[0])
            keep("k_rope", l, k.transpose(1, 2)[0])
        hooks.append(attn.register_forward_pre_hook(attn_pre_hook, with_kwargs=True))

        hooks.append(attn.o_proj.register_forward_pre_hook(lambda m, a, l=layer_index: keep("attn_heads", l, a[0][0])))
        hooks.append(layer.post_attention_layernorm.register_forward_pre_hook(
            lambda m, a, l=layer_index: keep("x_after_attn", l, a[0][0])))
        hooks.append(layer.mlp.register_forward_hook(lambda m, i, o, l=layer_index: keep("ffn_out", l, o[0])))
        hooks.append(layer.register_forward_hook(
            lambda m, i, o, l=layer_index: keep("x_after_ffn", l, (o[0] if isinstance(o, tuple) else o)[0])))
    hooks.append(inner.norm.register_forward_hook(lambda m, i, o: keep("final_norm", -1, o[0])))
    hooks.append(model.lm_head.register_forward_hook(lambda m, i, o: keep("logits", -1, o[0])))

    model(torch.tensor([input_ids]), use_cache=False)
    for h in hooks:
        h.remove()

    # Write in BrettAI's order: for each position, every checkpoint in forward-pass order.
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        for pos in range(n_pos):
            for name, layer, tensor in records:
                values = tensor[pos].tolist()
                f.write(f"{name}\t{layer}\t{pos}\t{len(values)}\t" + " ".join(f"{v:.9g}" for v in values) + "\n")
    print(f"wrote {args.out}: {len(records)} checkpoints x {n_pos} positions; input ids {input_ids[:n_pos]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["tokenize", "generate", "dump"])
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--prompt", default="Once upon a time")
    parser.add_argument("--chat", action="store_true", help="wrap the prompt with the official chat template")
    parser.add_argument("--no-think", action="store_true", help="chat template with enable_thinking=False")
    parser.add_argument("--system", default=None, help="optional system message (with --chat)")
    parser.add_argument("--history", default=None, help="JSON file with earlier chat messages (with --chat)")
    parser.add_argument("--name", default="generate", help="golden file name (generate)")
    parser.add_argument("--max-new-tokens", type=int, default=60)
    parser.add_argument("--logit-steps", type=int, default=5)
    parser.add_argument("--out", default="qwen3_ref_dump.txt", help="output file (dump)")
    parser.add_argument("--positions", type=int, default=4, help="positions to dump (dump)")
    args = parser.parse_args()
    torch.manual_seed(0)
    {"tokenize": cmd_tokenize, "generate": cmd_generate, "dump": cmd_dump}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
