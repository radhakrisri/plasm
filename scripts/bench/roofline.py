#!/usr/bin/env python3
"""Decode roofline for a MoE GGUF: active bytes per decoded token and the
resulting tok/s ceiling at a measured memory bandwidth. Stdlib only.

Byte accounting (per decoded token, batch 1):
  - attention + norms: every layer's attn_q/k/v/o projections and norms
    (full tensors: a GEMV touches all of them).
  - routed experts: only `expert_used_count` of `expert_count` experts are
    read per token per layer, so active experts cost
    total_expert_bytes * n_active / n_experts.
  - shared experts ("*_shouted"): always active, counted in full.
  - token embedding: a lookup touches one row, not the whole table.
  - output head: a GEMV over the full matrix (one row if tied to embedding).

Usage:
  roofline.py --gguf MODEL.gguf --bandwidth-gbs 210 [--json]
"""
import argparse
import json
import re
import sys
from dataclasses import dataclass

import gguf_info

_BLK_RE = re.compile(r"^blk\.(\d+)\.")


@dataclass
class ModelInfo:
    arch: str
    n_layers: int
    n_experts: int
    n_experts_active: int
    attn_bytes: int          # attention projections + norms, all layers
    experts_total_bytes: int  # routed experts, all layers
    experts_active_bytes: int
    shared_bytes: int
    embedding_bytes: int      # one row of token_embd
    output_bytes: int
    other_bytes: int
    total_bytes: int          # whole tensor table

    @property
    def active_bytes_per_token(self) -> int:
        return (
            self.attn_bytes
            + self.experts_active_bytes
            + self.shared_bytes
            + self.embedding_bytes
            + self.output_bytes
            + self.other_bytes
        )


def _family(name: str) -> str:
    if "per_layer_token_embd" in name:
        # PLE lookup table: indexed per token/layer, never a full GEMV.
        return "ple"
    if "token_embd" in name:
        return "embedding"
    if name.startswith("output") or "output.weight" == name.split(".", 1)[-1]:
        return "output"
    if "shouted" in name or "shexp" in name:
        return "shared"
    if "exps" in name:
        return "experts"
    if "attn" in name or "norm" in name:
        return "attn"
    return "other"


def _hidden_dim(g: gguf_info.GGUF) -> int:
    for t in g.tensors:
        if "token_embd" in t.name and "per_layer" not in t.name \
                and len(t.dims) == 2:
            # [n_embd, n_vocab] or [n_vocab, n_embd]; hidden is the small one
            return min(t.dims)
    for key in ("embedding_length", "general.embedding_length"):
        if key in g.metadata:
            return int(g.metadata[key])
    raise gguf_info.GGUFError("cannot determine hidden dim")


def _expert_counts(g: gguf_info.GGUF):
    """(n_experts_total, n_experts_active). Prefer tensor shape, fall back
    to metadata; active defaults to 8 (A3B-class models)."""
    arch = str(g.metadata.get("general.architecture", ""))
    n_exp = n_act = None
    for t in g.tensors:
        if _family(t.name) == "experts" and t.name.endswith(
            ("gate_exps.weight", "up_exps.weight", "exps.weight")
        ):
            if len(t.dims) >= 2:
                n_exp = t.dims[1]
            break
    for suffix in ("expert_count", "expert_num"):
        for key in (f"{arch}.{suffix}", suffix):
            if key in g.metadata:
                n_exp = int(g.metadata[key])
    for suffix in ("expert_used_count", "num_experts_per_tok"):
        for key in (f"{arch}.{suffix}", suffix):
            if key in g.metadata:
                n_act = int(g.metadata[key])
    if n_exp is None:
        # Model has no routed experts (dense): nothing to scale.
        n_exp, n_act = 1, 1
    if n_act is None:
        n_act = 8
    return n_exp, n_act


def analyze(g: gguf_info.GGUF) -> ModelInfo:
    n_layers = 0
    buckets = {k: 0 for k in ("attn", "experts", "shared", "other")}
    emb = out = None
    for t in g.tensors:
        m = _BLK_RE.match(t.name)
        if m:
            n_layers = max(n_layers, int(m.group(1)) + 1)
        nb = gguf_info.tensor_nbytes(t.gtype, t.dims)
        fam = _family(t.name)
        if fam == "ple":
            continue  # PLE lookup table: indexed per token, never streamed
        if fam == "embedding":
            emb = t
        elif fam == "output":
            out = t
        elif fam in buckets:
            buckets[fam] += nb
        else:
            buckets["other"] += nb

    n_experts, n_active = _expert_counts(g)
    n_active = min(n_active, n_experts)
    hidden = _hidden_dim(g)

    # embedding lookup: one row. For quant types this is fractional on
    # average; round up to whole bytes.
    if emb is not None:
        if emb.gtype in (0, 1, 30):  # F32/F16/BF16
            embedding_bytes = hidden * gguf_info.type_size(emb.gtype)
        else:
            embedding_bytes = -(-hidden * gguf_info.type_size(emb.gtype)
                              // gguf_info.block_size(emb.gtype))
    else:
        embedding_bytes = 0

    # output head: full matrix, or one row when tied to the embedding.
    if out is not None:
        output_bytes = gguf_info.tensor_nbytes(out.gtype, out.dims)
    elif emb is not None:
        output_bytes = embedding_bytes
    else:
        output_bytes = 0

    experts_total = buckets["experts"]
    experts_active = experts_total * n_active // n_experts

    return ModelInfo(
        arch=str(g.metadata.get("general.architecture", "?")),
        n_layers=n_layers,
        n_experts=n_experts,
        n_experts_active=n_active,
        attn_bytes=buckets["attn"],
        experts_total_bytes=experts_total,
        experts_active_bytes=experts_active,
        shared_bytes=buckets["shared"],
        embedding_bytes=embedding_bytes,
        output_bytes=output_bytes,
        other_bytes=buckets["other"],
        total_bytes=sum(gguf_info.tensor_nbytes(t.gtype, t.dims) for t in g.tensors),
    )


def decode_ceiling_tps(bandwidth_bytes_per_s: float, bytes_per_token: float) -> float:
    return bandwidth_bytes_per_s / bytes_per_token


# --------------------------------------------------------------------------
# MoE expert-union batch model (mirrors scripts/gfx1151/roofline.py, S5)
# --------------------------------------------------------------------------
def expected_distinct_experts(n_expert: int, n_active: int, batch: int) -> float:
    """Expected distinct experts touched by `batch` tokens under uniform
    independent routing: E = N * (1 - (1 - K/N)^B).

    Qwen4-35B-A3B: N=256, K=8 -> E(8) ~= 57.4, i.e. ~7.2x the routed bytes
    of a single token's expert set per verify step.
    """
    if batch < 1:
        raise ValueError("batch must be >= 1")
    if n_active >= n_expert:
        return float(n_expert)
    return n_expert * (1.0 - (1.0 - n_active / n_expert) ** batch)


def step_active_bytes(info: ModelInfo, batch: int = 1, overlap: float = 1.0) -> float:
    """Weight bytes read per verify step of `batch` tokens.

    `overlap` is the fraction of INDEPENDENT routing (review convention,
    same as S5): 1.0 -> independent union bound (E(B) distinct experts);
    0.0 -> full overlap (all tokens share one K-expert set). Only the
    routed-expert stream scales; shared experts and all non-expert weights
    are read once per step regardless of routing.
    """
    if batch < 1:
        raise ValueError("batch must be >= 1")
    if info.n_experts > 1:
        e = expected_distinct_experts(info.n_experts, info.n_experts_active, batch)
        eff = info.n_experts_active * (1.0 - overlap) + e * overlap
        non_expert = info.active_bytes_per_token - info.experts_active_bytes
        routed = info.experts_total_bytes * int(round(eff)) // info.n_experts
        return non_expert + routed
    # dense (or no routed experts): one weight stream per step
    return info.active_bytes_per_token


def batch_ceiling_tps(
    bandwidth_bytes_per_s: float, info: ModelInfo, batch: int = 1, overlap: float = 1.0
) -> float:
    """Bandwidth ceiling in tok/s for a `batch`-wide verify step."""
    return bandwidth_bytes_per_s / step_active_bytes(info, batch, overlap) * batch


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--gguf", required=True, action="append",
                    help="path to a GGUF shard (repeat for split models)")
    ap.add_argument("--bandwidth-gbs", type=float, help="measured read bandwidth, GB/s (1e9)")
    ap.add_argument("--bandwidth-gibs", type=float, help="measured read bandwidth, GiB/s (2^30)")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--batch", type=int, default=1,
                    help="verify-step width for the MoE expert-union bound")
    ap.add_argument("--overlap", type=float, default=1.0,
                    help="fraction of independent routing (1.0 = union bound)")
    args = ap.parse_args(argv)

    info = analyze(gguf_info.merge_ggufs(
        *[gguf_info.parse_path(p) for p in args.gguf]))
    d = info.__dict__
    d["active_bytes_per_token"] = info.active_bytes_per_token
    if args.bandwidth_gbs or args.bandwidth_gibs:
        bw = (args.bandwidth_gbs or 0) * 1e9 + (args.bandwidth_gibs or 0) * 2**30
        d["bandwidth_bytes_per_s"] = bw
        d["decode_ceiling_tps"] = decode_ceiling_tps(bw, info.active_bytes_per_token)
        if args.batch != 1 or args.overlap != 1.0:
            step = step_active_bytes(info, args.batch, args.overlap)
            d["batch"] = args.batch
            d["overlap"] = args.overlap
            d["step_active_bytes"] = step
            d["batch_ceiling_tps"] = batch_ceiling_tps(bw, info, args.batch,
                                                       args.overlap)
    if args.json:
        print(json.dumps(d, indent=2))
    else:
        for k, v in d.items():
            print(f"{k:24} {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())