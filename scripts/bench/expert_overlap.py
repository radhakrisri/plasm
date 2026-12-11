#!/usr/bin/env python3
"""MoE expert-overlap measurement for Qwen4-35B-A3B decode (S6, #28).

Parses the JSONL dumps produced by `scripts/bench/moe_dump/moe_dump.cpp`
(run inside the S3/S6 llama.cpp container; it registers llama.cpp's own
ggml eval callback and records every `ffn_moe_topk-<layer>` tensor — the
top-8 expert selection of `llm_graph_context::build_moe_ffn`), then computes
the distribution of **distinct experts per group of B consecutive tokens**
for B in {1, 2, 4, 8, 16}, per layer and averaged.

Dump line format (one JSON object per line):

    {"step": -1, "tensor": "ffn_moe_topk-12", "n_expert": 8,
     "n_tokens": 512, "ids": [...]}

`step` -1 is the prompt batch (possibly several ubatch chunks per layer, in
arrival order), `step` >= 0 is a generated token. `ids` is the tensor
[n_expert, n_tokens] flattened column-fastest: `ids[tok*n_expert + k]` is
expert k of token tok.

Caveat (recorded in docs/gfx1151/expert-overlap.md): consecutive *generated*
tokens only approximate a speculative batch, which verifies draft
continuations of one prompt; prompt tokens are likewise consecutive text,
not drafts. The measurement calibrates the `overlap` factor of
`scripts/bench/roofline.py`:

    overlap = (E_measured(B) - K) / (E_indep(B) - K),
    E_indep(B) = N (1 - (1 - K/N)^B)     (roofline.expected_distinct_experts)

so that `roofline.step_active_bytes(info, B, overlap=overlap)` reproduces
the measured distinct-expert count.

Usage:
  expert_overlap.py DUMP1.jsonl [DUMP2.jsonl ...] [--batch 1 2 4 8 16]
      [--json] [--roofline]

  --roofline prints the calibrated overlap factor and the B=8 ceiling that
  `scripts/bench/roofline.py --batch 8 --overlap <factor>` would compute.

Stdlib only (plus sibling modules roofline.py / gguf_info.py for --roofline,
which needs --gguf shards for the byte counts).
"""
import argparse
import json
import sys
from typing import Dict, FrozenSet, List, Optional, Sequence


class OverlapError(RuntimeError):
    pass


DEFAULT_BATCHES = (1, 2, 4, 8, 16)


def parse_dump(text: str) -> Dict[str, List[FrozenSet[int]]]:
    """Parse a moe_dump JSONL dump into {tensor_name: [expert-set per token]}.

    Lines are concatenated in file order per layer: prompt chunks (step -1)
    first, then generated tokens (step 0, 1, ...). Steps must not go backwards
    within a layer (the dumper emits them in order).
    """
    layers: Dict[str, List[FrozenSet[int]]] = {}
    # track ordering per layer: (step, seq_index) must be non-decreasing
    last_step: Dict[str, int] = {}
    n_lines = 0
    for lineno, raw in enumerate(text.splitlines(), 1):
        raw = raw.strip()
        if not raw:
            continue
        try:
            rec = json.loads(raw)
        except json.JSONDecodeError as e:
            raise OverlapError(f"line {lineno}: not JSON: {e}") from e
        for key in ("step", "tensor", "n_expert", "n_tokens", "ids"):
            if key not in rec:
                raise OverlapError(f"line {lineno}: missing key '{key}'")
        step = int(rec["step"])
        name = str(rec["tensor"])
        n_expert = int(rec["n_expert"])
        n_tokens = int(rec["n_tokens"])
        ids = rec["ids"]
        if len(ids) != n_expert * n_tokens:
            raise OverlapError(
                f"line {lineno}: {name}: ids length {len(ids)} != "
                f"n_expert*n_tokens {n_expert * n_tokens}")
        if n_expert < 1 or n_tokens < 1:
            raise OverlapError(f"line {lineno}: {name}: empty tensor")
        prev = last_step.get(name)
        if prev is not None and step < prev:
            raise OverlapError(
                f"line {lineno}: {name}: step {step} after step {prev} "
                f"(out-of-order dump)")
        last_step[name] = step
        seq = layers.setdefault(name, [])
        # ids[tok * n_expert + k] -> expert k of token tok
        for tok in range(n_tokens):
            seq.append(frozenset(ids[tok * n_expert:(tok + 1) * n_expert]))
        n_lines += 1
    if n_lines == 0:
        raise OverlapError("dump contains no records")
    return layers


def window_distinct(seq: Sequence[FrozenSet[int]], batch: int) -> List[int]:
    """Distinct-expert count for every window of `batch` consecutive tokens."""
    if batch < 1:
        raise ValueError("batch must be >= 1")
    if len(seq) < batch:
        return []
    counts: Dict[int, int] = {}
    for s in seq[:batch]:
        for e in s:
            counts[e] = counts.get(e, 0) + 1
    out = [len(counts)]
    for i in range(batch, len(seq)):
        for e in seq[i - batch]:
            c = counts[e] - 1
            if c:
                counts[e] = c
            else:
                del counts[e]
        for e in seq[i]:
            counts[e] = counts.get(e, 0) + 1
        out.append(len(counts))
    return out


def mean_distinct(seq: Sequence[FrozenSet[int]], batch: int) -> Optional[float]:
    """Mean distinct experts over all full B-windows; None if seq too short."""
    counts = window_distinct(seq, batch)
    if not counts:
        return None
    return sum(counts) / len(counts)


def per_layer_means(layers: Dict[str, List[FrozenSet[int]]],
                    batches: Sequence[int] = DEFAULT_BATCHES):
    """{batch: (mean_over_layers, {layer: mean})} for one dump."""
    result = {}
    for b in batches:
        per_layer = {}
        for name, seq in sorted(layers.items()):
            m = mean_distinct(seq, b)
            if m is not None:
                per_layer[name] = m
        vals = list(per_layer.values())
        mean = sum(vals) / len(vals) if vals else None
        result[b] = (mean, per_layer)
    return result


def calibrate_overlap(e_measured: float, n_experts: int, n_active: int,
                      batch: int) -> float:
    """The `overlap` factor (roofline.py convention) that reproduces a
    measured mean distinct-expert count.

    roofline.step_active_bytes uses eff = K*(1-overlap) + E_indep(B)*overlap;
    setting eff = E_measured gives
        overlap = (E_measured - K) / (E_indep(B) - K),  clamped to [0, 1].
    """
    import roofline
    e_indep = roofline.expected_distinct_experts(n_experts, n_active, batch)
    if e_indep <= n_active:
        raise OverlapError("degenerate routing model (E_indep <= K)")
    return max(0.0, min(1.0, (e_measured - n_active) / (e_indep - n_active)))


def _fmt(x: Optional[float]) -> str:
    return "  n/a" if x is None else f"{x:6.2f}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("dumps", nargs="+", help="moe_dump JSONL file(s)")
    ap.add_argument("--batch", type=int, nargs="+", default=list(DEFAULT_BATCHES))
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    all_layers: Dict[str, List[FrozenSet[int]]] = {}
    for path in args.dumps:
        with open(path) as f:
            for name, seq in parse_dump(f.read()).items():
                # multiple dumps: keep layers separate per file by prefixing
                key = name if len(args.dumps) == 1 else f"{path}:{name}"
                all_layers.setdefault(key, []).extend(seq)

    stats = per_layer_means(all_layers, args.batch)
    n_tokens = {k: len(v) for k, v in all_layers.items()}
    n_layers = len(all_layers)

    if args.json:
        out = {
            "n_layers": n_layers,
            "tokens_per_layer": n_tokens,
            "batches": {
                str(b): {
                    "mean": stats[b][0],
                    "per_layer": stats[b][1],
                } for b in args.batch
            },
        }
        print(json.dumps(out, indent=2))
        return 0

    print(f"layers: {n_layers}, tokens/layer: "
          + ", ".join(f"{min(v)}..{max(v)}" for v in [n_tokens.values()]))
    header = f"{'layer':<24}" + "".join(f"{'B=' + str(b):>9}" for b in args.batch)
    print(header)
    for name in sorted(all_layers):
        row = f"{name:<24}"
        for b in args.batch:
            m = mean_distinct(all_layers[name], b)
            row += f"{_fmt(m):>9}"
        print(row)
    row = f"{'MEAN':<24}"
    for b in args.batch:
        row += f"{_fmt(stats[b][0]):>9}"
    print(row)
    return 0


if __name__ == "__main__":
    sys.exit(main())