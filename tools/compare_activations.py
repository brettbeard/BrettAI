#!/usr/bin/env python3
"""
compare_activations.py: find the first place where two engines' forward passes diverge.

Both engines write the same text format, one vector per line:
    name <TAB> layer <TAB> pos <TAB> count <TAB> v0 v1 v2 ...

Producers:
    BrettAI:        brettai generate ... --dump-activations ours.txt --dump-positions 4
    llama2.c:       tools/llama2c/bin/brettai_ref.exe generate <model> <tokenizer> <prompt> <steps> <temp> <topp> <seed> ref.txt 4
    (Milestone 2:   tools/reference_qwen3.py --dump-activations ref.txt)

Usage:
    python tools/compare_activations.py ours.txt ref.txt [--tolerance 1e-4] [--absolute] [--all]

Tolerance is RELATIVE by default: a checkpoint passes if  max|ours - ref| <= tolerance * max(1, max|ref|).
Hidden states can contain a few very large values (Qwen3's residual stream reaches several thousand), and an
error of 0.01 on a value of 6000 is a rounding difference, not a bug. --absolute uses a plain absolute bound.

The checkpoints are listed in forward-pass order (per position: embedding, then per layer attn_norm,
q_rope, k_rope, attn_heads, x_after_attn, ffn_out, x_after_ffn, then final_norm, logits). The FIRST checkpoint
whose max absolute difference exceeds the tolerance is where the bug is: everything before it agrees, so the
operation that produced it is the suspect.

Standard library only: no numpy needed.
"""
import argparse
import sys


def load(path):
    """Returns (ordered list of keys, dict key -> list of floats). key = (pos, layer, name)."""
    order = []
    values = {}
    with open(path, encoding="utf-8") as f:
        for line_number, line in enumerate(f, 1):
            line = line.rstrip("\n")
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) != 5:
                sys.exit(f"{path}:{line_number}: expected 5 tab-separated fields, got {len(parts)}")
            name, layer, pos, count, data = parts
            vector = [float(v) for v in data.split(" ")] if data else []
            if len(vector) != int(count):
                sys.exit(f"{path}:{line_number}: count says {count}, found {len(vector)} values")
            key = (int(pos), int(layer), name)
            order.append(key)
            values[key] = vector
    return order, values


def describe(key):
    pos, layer, name = key
    where = f"layer {layer:2d}" if layer >= 0 else "        "
    return f"pos {pos:3d}  {where}  {name}"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("ours")
    parser.add_argument("reference")
    parser.add_argument("--tolerance", type=float, default=1e-4, help="allowed difference, relative to the vector's scale (default 1e-4)")
    parser.add_argument("--absolute", action="store_true", help="treat --tolerance as an absolute bound")
    parser.add_argument("--all", action="store_true", help="print every checkpoint, not just up to the first divergence")
    args = parser.parse_args()

    our_order, ours = load(args.ours)
    _, ref = load(args.reference)

    first_bad = None
    compared = 0
    for key in our_order:
        if key not in ref:
            print(f"{describe(key)}: missing from reference, skipped")
            continue
        a, b = ours[key], ref[key]
        if len(a) != len(b):
            print(f"{describe(key)}: LENGTH MISMATCH {len(a)} vs {len(b)}")
            first_bad = first_bad or key
            if not args.all:
                break
            continue
        diffs = [abs(x - y) for x, y in zip(a, b)]
        max_diff = max(diffs) if diffs else 0.0
        worst = diffs.index(max_diff) if diffs else 0
        compared += 1
        scale = 1.0 if args.absolute else max(1.0, max(abs(v) for v in b) if b else 1.0)
        status = "ok" if max_diff <= args.tolerance * scale else "DIVERGES"
        if args.all or status != "ok":
            print(f"{describe(key)}: max |diff| = {max_diff:.3e} (relative {max_diff / scale:.1e}) at index {worst} "
                  f"(ours {a[worst]:.7g}, ref {b[worst]:.7g})  {status}")
        if status != "ok" and first_bad is None:
            first_bad = key
            if not args.all:
                print(f"  first 8 ours: {[round(v, 6) for v in a[:8]]}")
                print(f"  first 8 ref : {[round(v, 6) for v in b[:8]]}")
                break

    if first_bad is None:
        print(f"All {compared} checkpoints agree within {args.tolerance:g}.")
        return 0
    print(f"\nFirst divergence: {describe(first_bad)}. Everything before it matched, so look at the step that produces it.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
