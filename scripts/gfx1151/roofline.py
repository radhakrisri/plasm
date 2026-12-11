#!/usr/bin/env python3
"""S5 roofline model for Qwen4-35B-A3B decode on gfx1151 (Strix Halo).

Backlog: https://github.com/radhakrisri/plasm/issues/21 (S5). Pure python,
no GPU needed; consumed by docs/gfx1151/design.md and re-runnable:

    python3 scripts/gfx1151/roofline.py                 # default table
    python3 scripts/gfx1151/roofline.py --moe --measured 224.29
    python3 scripts/gfx1151/roofline.py --measured 204.31

Also parses the machine-readable output of scripts/gfx1151/bw_probe.hip
(a HIP read/write/copy bandwidth microbenchmark run on strix hosts under
`flock /srv/plasm/gpu.lock`):

    BW_PROBE v1 device="..." arch=gfx1151
    BW_PROBE buf_bytes=2147483648 iters=32 waves_per_cu=16
    BW_PROBE read_gbps=204.31 read_gbps_best=207.90
    BW_PROBE write_gbps=171.02
    BW_PROBE copy_gbps=168.55
    BW_PROBE done rc=0

All GB/s figures are decimal (1 GB = 1e9 bytes), matching AMD marketing and
DDR/LPDDR data-rate convention.
"""
import argparse
import re
import sys

# --------------------------------------------------------------------------
# Qwen4-35B-A3B architecture constants — mirrored from
# kernels/gfx1201/qwen4/qwen4_consts.inc (Q4_N_* / Q4_SSM_* defines).
# --------------------------------------------------------------------------
QWEN4_35B_A3B = {
    "n_layer": 40,          # Q4_N_LAYER
    "n_embd": 2048,         # Q4_N_EMBD
    "n_vocab": 248320,      # Q4_N_VOCAB
    "n_expert": 256,        # Q4_N_EXPERT
    "n_expert_used": 8,     # Q4_N_EXPERT_USED
    "ff_exp": 512,          # Q4_N_FF_EXP  (per-expert intermediate dim)
    "ff_shexp": 512,        # Q4_N_FF_SHEXP (shared expert, always active)
    "n_head": 16,           # Q4_N_HEAD
    "n_head_kv": 2,         # Q4_N_HEAD_KV
    "head_dim": 256,        # Q4_HEAD_DIM
    "q_width_mult": 2,      # Qcur_full[h, 0..511]: Q + output gate per head
    "gdn_n_k_heads": 16,    # Q4_SSM_N_K_HEADS
    "gdn_n_v_heads": 32,    # Q4_SSM_N_V_HEADS
    "gdn_head_dim": 128,    # SSM head dim (Q4_SSM_D_STATE / Q4_SSM_VAL_DIM)
    "gdn_z_mult": 1,        # z gate width == v width (k_gdn_norm_gate_q8)
    "n_gdn_layer": 30,      # Gated DeltaNet layers (Q4_N_LAYER - 10 GQA)
    "n_gqa_layer": 10,      # full-attention layers
}
# Per-layer non-weight-matrix overhead (HC combiners, RMSNorm weights, SSM
# conv kernels, ba/dt biases): approximation, ~1 M params/layer total.
_PER_LAYER_OVERHEAD = 1_000_000


def _moe_params(c):
    """One expert = gate+up+down (2048->512, 2048->512, 512->2048)."""
    one = 3 * c["n_embd"] * c["ff_exp"]
    return (c["n_expert_used"] + 1) * one * c["n_layer"]  # +1 = shared expert


def _one_expert_params(c):
    """Params of a single routed expert across all layers."""
    return 3 * c["n_embd"] * c["ff_exp"] * c["n_layer"]


def _gdn_layer_params(c):
    """Gated DeltaNet projection stack (Qwen3-Next style).

    in_proj q+k+v+z: q/k = n_k_heads*head_dim, v = n_v_heads*head_dim,
    z gate matches v; out_proj v_dim -> n_embd; + per-layer overhead.
    """
    qk = c["gdn_n_k_heads"] * c["gdn_head_dim"]
    v = c["gdn_n_v_heads"] * c["gdn_head_dim"]
    z = v * c["gdn_z_mult"]
    in_proj = c["n_embd"] * (qk + qk + v + z)
    out_proj = v * c["n_embd"]
    conv = c["n_embd"] * 2 * 4  # short conv on qkv-ish stream, d_conv=4
    return in_proj + out_proj + conv + _PER_LAYER_OVERHEAD


def _gqa_layer_params(c):
    """Full-attention layer: q(+gate), k, v, o projections + overhead."""
    q = c["n_head"] * c["head_dim"] * c["q_width_mult"]
    kv = c["n_head_kv"] * c["head_dim"]
    o = c["n_head"] * c["head_dim"]
    return (c["n_embd"] * (q + 2 * kv) + o * c["n_embd"]
            + _PER_LAYER_OVERHEAD)


def active_params(c=QWEN4_35B_A3B):
    """Total active parameters per decoded token (embeddings included).

    LM head is tied to the embedding matrix (no extra matrix); the 2-bit
    head screen reads a separate small quantised copy accounted for
    separately in design.md, not here.
    """
    return (_moe_params(c)
            + c["n_gdn_layer"] * _gdn_layer_params(c)
            + c["n_gqa_layer"] * _gqa_layer_params(c)
            + c["n_vocab"] * c["n_embd"])


def active_bytes_per_token(c=QWEN4_35B_A3B, bpw=4.85):
    """Active weight bytes per token at `bpw` bits/weight.

    Default 4.85 bpw ~= llama.cpp UD-Q4_K_M mix (Q4_K/Q5_K/Q6_K blend).
    KV cache and SSM state traffic are small (<1% at seq <= 2048, B <= 8)
    and deliberately excluded: the roofline is weight-stream bound.
    """
    return active_params(c) * bpw / 8.0


def ceiling_toks(bw_gbps, bytes_per_token, batch=1):
    """Bandwidth ceiling in tok/s.

    `batch` = speculative verify width (DFlash2/MTP): one weight stream
    serves up to `batch` tokens per step, so the ceiling scales linearly.

    WARNING: this is the FULL-OVERLAP bound only. It assumes every token in
    the step reads the same routed-expert bytes. For MoE models use
    `moe_ceiling_toks`, which interpolates between this bound and the
    independent-routing union bound.
    """
    return bw_gbps * 1e9 / bytes_per_token * batch


# --------------------------------------------------------------------------
# MoE expert-union batch model
# --------------------------------------------------------------------------
def expected_distinct_experts(b, c=QWEN4_35B_A3B):
    """Expected number of distinct experts touched by `b` tokens under
    uniform independent routing: E = N * (1 - (1 - K/N)^B).

    Qwen4-35B-A3B: N=256, K=8 -> E(8) ~= 57.4, i.e. 7.18x the routed
    bytes of a single token's expert set.
    """
    if b < 1:
        raise ValueError("batch must be >= 1")
    n, k = c["n_expert"], c["n_expert_used"]
    return n * (1.0 - (1.0 - k / n) ** b)


def step_params(b, overlap=1.0, c=QWEN4_35B_A3B):
    """Weight params read per verify step of `b` tokens.

    `overlap` is the fraction of INDEPENDENT routing (review convention):
      overlap=1.0 -> independent union bound (E(B) distinct experts);
      overlap=0.0 -> full overlap (all tokens share one K-expert set,
                      equals `active_params`);
    in between interpolates the distinct-expert count.

    The shared expert and all non-expert weights are read once per step
    regardless of routing; only the routed-expert stream is scaled by the
    effective distinct count (the naive variant that also scales the shared
    expert over-counts by ~8%).
    """
    if b < 1:
        raise ValueError("batch must be >= 1")
    one = _one_expert_params(c)
    e = expected_distinct_experts(b, c)
    eff = c["n_expert_used"] * (1.0 - overlap) + e * overlap
    shared = active_params(c) - _moe_params(c) + one  # non-expert + shared exp
    return shared + eff * one


def moe_ceiling_toks(bw_gbps, b, overlap=1.0, bpw=4.85, c=QWEN4_35B_A3B):
    """MoE-aware bandwidth ceiling in tok/s for a `b`-wide verify step."""
    return bw_gbps * 1e9 / (step_params(b, overlap, c) * bpw / 8.0) * b


# --------------------------------------------------------------------------
# bw_probe.hip output parsing
# --------------------------------------------------------------------------
class BwProbeError(RuntimeError):
    pass


_KV_RE = re.compile(r"(\w+)=(-?[\d.]+)")


def parse_bw_probe(stdout):
    """Parse `BW_PROBE key=value` lines; tolerate unrelated noise lines."""
    out = {}
    for line in stdout.splitlines():
        line = line.strip()
        if not line.startswith("BW_PROBE"):
            continue
        for k, v in _KV_RE.findall(line):
            if k in ("device", "arch"):
                # keep string metadata verbatim (strip quotes)
                m2 = re.search(k + r'="?([^"\s]+)"?', line)
                if m2:
                    out[k] = m2.group(1)
                continue
            out[k] = float(v) if "." in v else int(v)
    if "read_gbps" not in out:
        raise BwProbeError(
            "no 'BW_PROBE read_gbps=' line found; did bw_probe.hip run?")
    return out


# --------------------------------------------------------------------------
# Table
# --------------------------------------------------------------------------
def format_table(bw_points, c=QWEN4_35B_A3B, bpw=4.85):
    """Roofline table: one row per (bandwidth, label) point."""
    b = active_bytes_per_token(c, bpw)
    n = active_params(c)
    lines = [
        f"active params/token: {n / 1e9:.3f} B, "
        f"weight bytes/token @ {bpw} bpw: {b / 1e9:.3f} GB",
        "",
        f"{'bandwidth (GB/s)':>18}  {'source':<28}  "
        f"{'B=1 tok/s':>10}  {'B=8 tok/s':>10}",
    ]
    for bw, label in bw_points:
        lines.append(
            f"{bw:>18.2f}  {label:<28}  "
            f"{ceiling_toks(bw, b, 1):>10.1f}  "
            f"{ceiling_toks(bw, b, 8):>10.1f}")
    return "\n".join(lines)


def format_moe_table(bw_points, bs=(1, 8), bpw=4.85, c=QWEN4_35B_A3B):
    """Roofline table with MoE expert-union bounds: for each bandwidth,
    the B=1 ceiling and, per batch width, the independent-routing and
    full-overlap ceilings."""
    lines = [
        f"step params: B=1 {step_params(1, c=c) / 1e9:.3f} B | "
        f"B=8 indep {step_params(8, overlap=1.0, c=c) / 1e9:.3f} B | "
        f"B=8 overlap {step_params(8, overlap=0.0, c=c) / 1e9:.3f} B "
        f"(E(8)={expected_distinct_experts(8, c):.1f} distinct experts)",
        "",
        f"{'bandwidth (GB/s)':>18}  {'source':<24}  {'B=1':>8}  "
        + "  ".join(f"{'B=' + str(b) + ' indep':>11}"
                    f"{'B=' + str(b) + ' overlap':>13}" for b in bs),
    ]
    for bw, label in bw_points:
        row = (f"{bw:>18.2f}  {label:<24}  "
               f"{moe_ceiling_toks(bw, 1, bpw=bpw, c=c):>8.1f}")
        for b in bs:
            row += (f"{moe_ceiling_toks(bw, b, overlap=1.0, bpw=bpw, c=c):>11.1f}"
                    f"{moe_ceiling_toks(bw, b, overlap=0.0, bpw=bpw, c=c):>13.1f}")
        lines.append(row)
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bpw", type=float, default=4.85,
                    help="bits per weight of the active mix (default 4.85)")
    ap.add_argument("--measured", type=float, action="append", default=[],
                    metavar="GBPS", help="measured read GB/s row(s)")
    ap.add_argument("--parse", metavar="FILE",
                    help="parse a bw_probe.hip output file and add its row")
    ap.add_argument("--moe", action="store_true",
                    help="print the MoE expert-union table instead")
    args = ap.parse_args(argv)

    points = [(256.0, "LPDDR5X-8000 theoretical"),
              (180.0, "LPDDR5X pessimistic")]
    if args.parse:
        with open(args.parse) as f:
            m = parse_bw_probe(f.read())
        points.append((m["read_gbps"], "bw_probe strix (median)"))
        points.append((m["read_gbps_best"], "bw_probe strix (best)"))
    for bw in args.measured:
        points.append((bw, "manual"))
    if args.moe:
        print(format_moe_table(points, bpw=args.bpw))
    else:
        print(format_table(points, bpw=args.bpw))
    return 0


if __name__ == "__main__":
    sys.exit(main())