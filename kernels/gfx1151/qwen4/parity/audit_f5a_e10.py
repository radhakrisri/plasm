#!/usr/bin/env python3
"""F5a E10: per-case GPU page-fault attribution for the bench_f5 geometries.

The coordinator flagged strix-1 kernel-log GPU page faults (k_run, VAs just
past the arena) during the E8 window.  A kernel that reads out of bounds
still returns a timing, so bench_f5 numbers alone cannot rule faults out.
This driver re-runs every bench_f5 case in isolation and counts kernel-log
fault lines inside each case's journal window:

    flock /srv/plasm/gpu.lock python3 -m \
        kernels.gfx1151.qwen4.parity.audit_f5a_e10

It additionally verifies the gemv_q8_big OUTPUT (not just timing) at the
bench geometry (M=8192, K=8192, grid_x=131072) against parity.ref on
sampled rows -- an OOB read/write in the weights or activation segments
shows up as wrong values or a fault, not as a plausible time.

Run on a Strix host under the GPU lock; journalctl -k must be readable.
"""
import argparse
import struct
import subprocess
import sys
import time

from . import bench_f5, ref, run_case


def _kernel_log(since_s, until_s):
    r = subprocess.run(
        ["journalctl", "-k", "--no-pager", "-o", "short-iso",
         "--since", f"@{since_s - 1}", "--until", f"@{until_s + 1}"],
        capture_output=True, text=True, timeout=30)
    if r.returncode != 0:
        raise RuntimeError(f"journalctl -k failed: {r.stderr.strip()}")
    return [ln for ln in r.stdout.splitlines() if "fault" in ln.lower()]


def audit_case(name, fn):
    t0 = time.time()
    try:
        row = fn()
        err = None
    except Exception as e:  # noqa: BLE001 - report, don't crash the audit
        row, err = None, e
    t1 = time.time()
    faults = _kernel_log(t0, t1)
    status = "OK" if err is None else f"ERROR {type(err).__name__}: {err}"
    print(f"[{name}] {status} faults={len(faults)}")
    if row is not None:
        print(f"    {bench_f5.format_row(row)}")
    for ln in faults:
        print(f"    kernel-log: {ln}")
    return len(faults), err is None


def ref_row(W, x, m, k):
    """parity.ref reference for ONE output row (full-M ref is too slow)."""
    xd = ref.dequant_x_q8_1(x, k)
    row_bytes = k // 32 * 34
    base = m * row_bytes
    acc = 0.0
    for b in range(k // 32):
        dw, qs = ref.dequant_q8_0_block(W, base + b * 34)
        xb = xd[b * 32:(b + 1) * 32]
        acc += dw * sum(q * xv for q, xv in zip(qs, xb))
    return acc


def synth_q8_0(m, k, seed=1151):
    """Valid Q8_0 weights: sane f16 scale (0.01) + random i8 per 32-block.

    os.urandom is NOT usable here: random 16-bit scales are frequently
    NaN/Inf in f16 and the comparison degenerates to nan == nan (E10)."""
    import random

    rnd = random.Random(seed)
    scale = struct.pack("<e", 0.01)
    block = scale + bytes(rnd.randrange(256) for _ in range(32))
    return (block * (k // 32)) * m


def audit_gemv_q8_big_output(rows=(0, 1, 4095, 8191), tolerance=1e-3):
    """gemv_q8_big at bench geometry: OUTPUT vs parity.ref on sampled rows."""
    import os
    import random

    from . import container

    m, k = 8192, 8192
    rnd = random.Random(1151)
    x = [rnd.uniform(-2.0, 2.0) for _ in range(k)]
    xq8_1 = ref.quantize_x_q8_1(x)
    w = synth_q8_0(m, k)
    kernel = os.path.join(bench_f5._BUILD, "k_gemv_q8.bin")
    with open(kernel, "rb") as f:
        kernel_bin = f.read()
    y = bytearray(m * 4)
    kernarg = [container.seg_ref(0), container.seg_ref(1),
               container.seg_ref(2), m | (k << 32)]
    t0 = time.time()
    outs, timing = run_case.run_kernel(
        kernel_bin, [bytes(y), w, xq8_1], kernarg, 131072, 32,
        bench_bytes=bench_f5.q8_0_bytes(m, k) + bench_f5.xq8_1_bytes(k),
        ndisp=1, timeout=600)
    t1 = time.time()
    faults = _kernel_log(t0, t1)
    got = struct.unpack_from(f"<{m}f", bytes(outs[0]))
    worst = 0.0
    for r in rows:
        want = ref_row(w, xq8_1, r, k)
        g = got[r]
        if g != g or want != want:  # NaN guard: a nan comparison is void
            print(f"    row {r:5d}: NaN in got/want -- invalid check")
            return 1
        denom = max(abs(want), 1.0)
        e = abs(got[r] - want) / denom
        worst = max(worst, e)
        print(f"    row {r:5d}: got {got[r]: .6f} want {want: .6f} "
              f"rel_err {e:.2e}")
    ok = worst < tolerance and not faults
    print(f"[gemv_q8_big_output] rows={list(rows)} worst_rel_err={worst:.2e} "
          f"tolerance={tolerance} faults={len(faults)} "
          f"{'OK' if ok else 'FAIL'}")
    return 0 if ok else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--only", help="run a single case by name")
    args = ap.parse_args(argv)

    cases = [
        ("empty_g131072", bench_f5.bench_empty),
        ("gemv_q8_small", bench_f5.bench_gemv_q8_small),
        ("gemv_q8_big", bench_f5.bench_gemv_q8_big),
        ("rmsnorm_g4", bench_f5.bench_rmsnorm),
        ("qk_norm_rope", bench_f5.bench_qk_norm_rope),
    ]
    if args.only:
        cases = [c for c in cases if c[0] == args.only]
        if not cases:
            print(f"unknown case {args.only}", file=sys.stderr)
            return 2

    total_faults = 0
    all_ok = True
    for name, fn in cases:
        n, ok = audit_case(name, fn)
        total_faults += n
        all_ok = all_ok and ok
    rc = audit_gemv_q8_big_output()
    all_ok = all_ok and rc == 0
    print(f"TOTAL faults={total_faults} verdict={'CLEAN' if all_ok else 'FAULTS FOUND'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())