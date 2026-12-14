#!/usr/bin/env python3
"""F5a M3: real kernels at the F4 graph's REAL geometries, timed with k_run.

Answers the task question directly: what does one dispatch of a *real*
kernel cost at the geometry graph.py assigns it, next to the empty-kernel
dispatch floor through the SAME k_run harness?  Run on a Strix host:

    flock /srv/plasm/gpu.lock python3 -m \
        kernels.gfx1151.qwen4.parity.bench_f5

Cases (geometry taken from build_graph(), 2026-06 dispatch census):

  empty_g131072   k_empty (s_endpgm) at the largest GEMV_Q8 geometry
                  (grid_x=131072, block_x=32 -> 4096 WGs): harness floor.
  gemv_q8_big     k_gemv_q8 M=8192 K=8192 (grid_x=131072, 4096 WGs),
                  Q8_0 weights = 64 MiB per dispatch (HC_DIM=8192 model
                  constant; K=HC_DIM assumed projection width).
  gemv_q8_small   k_gemv_q8 M=64 K=8192 (grid_x=1024, 32 WGs): smallest
                  GEMV_Q8 geometry in the graph.
  rmsnorm_g4      k_rmsnorm n_groups=4 dim=2048 (grid_x=1024, block_x=256,
                  lds=1024): the graph's HC_NORM geometry.
  qk_norm_rope    k_qk_norm_rope (grid_x=4608, block_x=256, lds=1024):
                  the graph's QK_NORM_ROPE geometry (18 WGs, parity case).
  q4k_expert /    expert GEMV (F3) at the REAL ffn_gate/up_exps geometry:
  q5k_expert      M=512 rows, K=2048, one expert (576/704 KiB of weights).
  q4k_experts8 /  8 experts' rows packed as M=4096 so one dispatch streams
  q5k_experts8    8 experts (4.5/5.5 MiB) instead of re-reading a cached
                  expert; the honest DRAM-bandwidth view.

The pure arithmetic (report_row/format_row/pack helpers) is unit-tested in
tests/gfx1151/test_bench_f5.py; everything below main() touches /dev/kfd
via run_case and must run under the GPU lock.
"""
import json
import os
import struct
import sys

from . import container, run_case

_QWEN4 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_BUILD = os.path.join(_QWEN4, "build")


# --------------------------------------------------------------------------
# pure helpers (unit-tested)
# --------------------------------------------------------------------------
def report_row(name, total_ns, ndisp, bench_bytes):
    """Derive per-dispatch ns and achieved GB/s from a k_run bench result."""
    if ndisp < 1:
        raise ValueError("ndisp must be >= 1")
    ns = total_ns // ndisp
    gb = None
    if bench_bytes > 0:
        gb = bench_bytes / ns  # bytes/ns == GB/s (1e9/1e9)
    return {"name": name, "ndisp": ndisp, "ns_per_dispatch": ns,
            "gb_per_s": gb, "bench_bytes": bench_bytes}


def format_row(row):
    gb = "n/a" if row["gb_per_s"] is None else f"{row['gb_per_s']:.2f} GB/s"
    return (f"{row['name']:16s} ndisp={row['ndisp']:<4d} "
            f"ns_per_dispatch={row['ns_per_dispatch']:<10d} {gb}")


def pack_dim_eps(dim, eps):
    return struct.unpack("<Q", struct.pack("<If", dim, eps))[0]


def pack_pos_log2theta(pos, log2_theta):
    return struct.unpack("<Q", struct.pack("<If", pos, log2_theta))[0]


def xq8_1_bytes(k):
    """q8_1 activation block: 32 x i8 + f32 scale + f32 sum = 40 B / 32."""
    return k // 32 * 40


def q8_0_bytes(m, k):
    """Q8_0 weights: 34 B per block of 32 weights (1 B scale per 32)."""
    return m * (k // 32 * 34)


def q4_k_bytes(m, k):
    """Q4_K weights: 144 B per super-block of 256 weights."""
    return m * (k // 256 * 144)


def q5_k_bytes(m, k):
    """Q5_K weights: 176 B per super-block of 256 weights."""
    return m * (k // 256 * 176)


# --------------------------------------------------------------------------
# GPU driver
# --------------------------------------------------------------------------
def _blob(name):
    with open(os.path.join(_BUILD, name), "rb") as f:
        return f.read()


def _bench(name, kernel_bin, segments, kernarg, grid_x, block_x,
           lds_bytes, bench_bytes, ndisp):
    _, timing = run_case.run_kernel(
        kernel_bin, segments, kernarg, grid_x, block_x,
        lds_bytes=lds_bytes, bench_bytes=bench_bytes, ndisp=ndisp,
        timeout=600)
    if timing is None:
        raise run_case.RunError(f"{name}: k_run returned no timing")
    return report_row(name, timing["total_ns"], timing["ndisp"], bench_bytes)


def bench_empty(ndisp=50):
    return _bench("empty_g131072", _blob("k_empty.bin"), [],
                  [], 131072, 32, 0, 1, ndisp)


def bench_gemv_q8_big(ndisp=20):
    m, k = 8192, 8192
    y = bytearray(m * 4)
    w = os.urandom(q8_0_bytes(m, k))    # Q8_0: weights dominate
    x = os.urandom(xq8_1_bytes(k))
    kernarg = [container.seg_ref(0), container.seg_ref(1),
               container.seg_ref(2), m | (k << 32)]
    return _bench("gemv_q8_big", _blob("k_gemv_q8.bin"), [bytes(y), w, x],
                  kernarg, 131072, 32, 0, q8_0_bytes(m, k) + xq8_1_bytes(k),
                  ndisp)


def bench_gemv_q8_small(ndisp=50):
    m, k = 64, 8192
    y = bytearray(m * 4)
    w = os.urandom(q8_0_bytes(m, k))
    x = os.urandom(xq8_1_bytes(k))
    kernarg = [container.seg_ref(0), container.seg_ref(1),
               container.seg_ref(2), m | (k << 32)]
    return _bench("gemv_q8_small", _blob("k_gemv_q8.bin"),
                  [bytes(y), w, x], kernarg, 1024, 32, 0,
                  q8_0_bytes(m, k) + xq8_1_bytes(k), ndisp)


def bench_rmsnorm(ndisp=50):
    n_groups, dim = 4, 2048
    n = n_groups * dim
    out = bytearray(n * 4)
    x = os.urandom(n * 4)
    # w is indexed w[(g&3)*dim + i] -> ((n_groups-1)&3)+1 groups of dim
    w_bytes = (((n_groups - 1) & 3) + 1) * dim * 4
    w = os.urandom(w_bytes)
    kernarg = [container.seg_ref(0), container.seg_ref(1),
               container.seg_ref(2), pack_dim_eps(dim, 1e-5),
               container.seg_ref(3)]
    q8 = bytearray(n // 32 * 40)
    return _bench("rmsnorm_g4", _blob("k_rmsnorm.bin"),
                  [bytes(out), x, w, bytes(q8)], kernarg,
                  n_groups * 256, 256, 1024, 2 * n * 4 + w_bytes, ndisp)


def bench_qk_norm_rope(ndisp=50):
    head_dim, n_q, n_kv, max_seq = 256, 16, 2, 64
    q_out = bytearray(n_q * head_dim * 4)
    gate_out = bytearray(n_q * head_dim * 4)
    qcur = bytearray(n_q * 2 * head_dim * 4)
    k_in = bytearray(n_kv * head_dim * 4)
    v_in = bytearray(n_kv * head_dim * 4)
    k_cache = bytearray(max_seq * n_kv * head_dim * 4)
    v_cache = bytearray(max_seq * n_kv * head_dim * 4)
    q_norm = bytearray(head_dim * 4)
    k_norm = bytearray(head_dim * 4)
    kernarg = [container.seg_ref(i) for i in range(9)] + [
        pack_pos_log2theta(3, 512.0)]
    segs = [bytes(q_out), bytes(gate_out), bytes(qcur), bytes(k_in),
            bytes(v_in), bytes(k_cache), bytes(v_cache), bytes(q_norm),
            bytes(k_norm)]
    bench_bytes = (2 * n_q * head_dim * 4 + n_q * 2 * head_dim * 4
                   + 2 * n_kv * head_dim * 4
                   + 2 * n_kv * head_dim * 4 + 2 * head_dim * 4)
    return _bench("qk_norm_rope", _blob("k_qk_norm_rope.bin"), segs,
                  kernarg, 18 * 256, 256, 1024, bench_bytes, ndisp)


def _bench_block_k(name, kernel_bin, m, k, bench_bytes_extra, ndisp):
    """Shared driver for the Q4_K / Q5_K expert GEMV rows.

    Geometry is the real one expert tensor gives: rows = N (512 experts),
    K = 2048 (ffn down width), one W row per (n, e) pair.  For the 8-expert
    rows the 8 experts' rows are packed as M = 8*N so a single dispatch
    streams 8 experts of weights (5.5 MiB for Q5_K) instead of re-reading
    one cached expert 8 times.
    """
    y = bytearray(m * 4)
    w = os.urandom(bench_bytes_extra)
    x = os.urandom(xq8_1_bytes(k))
    kernarg = [container.seg_ref(0), container.seg_ref(1),
               container.seg_ref(2), m | (k << 32)]
    return _bench(name, _blob(kernel_bin), [bytes(y), w, x], kernarg,
                  (m + 1) // 2 * 32, 32, 0, bench_bytes_extra + xq8_1_bytes(k),
                  ndisp)


def bench_q4k_expert(ndisp=50):
    m, k = 512, 2048
    return _bench_block_k("q4k_expert", "k_gemv_q4_k.bin", m, k,
                          q4_k_bytes(m, k), ndisp)


def bench_q5k_expert(ndisp=50):
    m, k = 512, 2048
    return _bench_block_k("q5k_expert", "k_gemv_q5_k.bin", m, k,
                          q5_k_bytes(m, k), ndisp)


def bench_q4k_experts8(ndisp=20):
    m, k = 8 * 512, 2048
    return _bench_block_k("q4k_experts8", "k_gemv_q4_k.bin", m, k,
                          q4_k_bytes(m, k), ndisp)


def bench_q5k_experts8(ndisp=20):
    m, k = 8 * 512, 2048
    return _bench_block_k("q5k_experts8", "k_gemv_q5_k.bin", m, k,
                          q5_k_bytes(m, k), ndisp)


def main(argv=None):
    rows = [bench_empty(), bench_gemv_q8_small(), bench_gemv_q8_big(),
            bench_rmsnorm(), bench_qk_norm_rope(),
            bench_q4k_expert(), bench_q5k_expert(),
            bench_q4k_experts8(), bench_q5k_experts8()]
    for row in rows:
        print(format_row(row))
    print(json.dumps(rows, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))