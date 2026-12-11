#!/usr/bin/env python3
"""Parse the stdout of upstream PR #2's gfx1151 binaries (spike S7).

Upstream PR powderluv/plasm#2 (johnlockejrr/plasm `gfx1151-port`, MIT) ships
zero-libc assembly binaries that print plain, unframed lines:

* ``kfd_smoke``      — ``*** KFD-GFX1201 SMOKE PASS: ... ***`` or ``FAIL stage=...``
* ``dense/test_kernels`` — ``TEST-GFX1201: all 8 kernels completed ...`` or FAIL
* ``qwen4/qwen4_kfd`` — a stats line at the end of each decode run::

      Decoded tokens: 64  Decode time (ms): 801  Speed (tok/s x100): 7990  MTP steps: 32  Avg tok/step (x100): 200

  One line, double-space separated (each field is a separate zero-libc
  print with no newline).

  ``Speed (tok/s x100)`` and ``Avg tok/step (x100)`` are the engine's own
  integer x100 fixed-point values (tok/s*100 = tokens*100000/decode_ms,
  integer division); this parser converts them to floats but never
  recomputes tok/s from the other fields.

Stdlib only, no GPU. Used by scripts/bench/upstream-pr2/run.sh consumers and
by docs/gfx1151/baseline-upstream-pr2.md.
"""
from __future__ import annotations

import argparse
import math
import re
import sys

# A stats run is complete only when all five fields are present, on ONE line
# (the engine prints them double-space separated, no newlines); a crash
# mid-line must not yield a half-run.
_QWEN4_RUN_RE = re.compile(
    r"^Decoded tokens: (\d+)"
    r"  Decode time \(ms\): (\d+)"
    r"  Speed \(tok/s x100\): (\d+)"
    r"  MTP steps: (\d+)"
    r"  Avg tok/step \(x100\): (\d+)",
    re.MULTILINE,
)

_SMOKE_PASS_RE = re.compile(r"SMOKE PASS")
_SMOKE_FAIL_RE = re.compile(r"KFD-GFX1201 FAIL ")
_DENSE_PASS_RE = re.compile(r"all 8 kernels completed")
_DENSE_FAIL_RE = re.compile(r"TEST-GFX1201 FAIL ")


def parse_qwen4_stats(text: str) -> list[dict]:
    """Return one dict per complete qwen4_kfd stats block, in order.

    Keys: tokens, decode_ms, tps (tok/s, float), mtp_steps, tok_per_step.
    """
    runs = []
    for m in _QWEN4_RUN_RE.finditer(text):
        tokens, decode_ms, tps_x100, mtp_steps, acc_x100 = (int(g) for g in m.groups())
        runs.append(
            {
                "tokens": tokens,
                "decode_ms": decode_ms,
                "tps": tps_x100 / 100.0,
                "mtp_steps": mtp_steps,
                "tok_per_step": acc_x100 / 100.0,
            }
        )
    return runs


def parse_kfd_smoke(text: str) -> tuple[int, int]:
    """Count (passes, fails) in kfd_smoke output."""
    passes = sum(1 for line in text.splitlines() if _SMOKE_PASS_RE.search(line))
    fails = sum(1 for line in text.splitlines() if _SMOKE_FAIL_RE.search(line))
    return passes, fails


def parse_dense(text: str) -> tuple[int, int]:
    """Count (passes, fails) in dense/test_kernels output."""
    passes = sum(1 for line in text.splitlines() if _DENSE_PASS_RE.search(line))
    fails = sum(1 for line in text.splitlines() if _DENSE_FAIL_RE.search(line))
    return passes, fails


def summarize(runs: list[dict]) -> dict:
    """Mean/min/max/stddev (population) of tok/s over decode runs."""
    if not runs:
        raise ValueError("no runs to summarize")
    tps = [r["tps"] for r in runs]
    mean = sum(tps) / len(tps)
    var = sum((t - mean) ** 2 for t in tps) / len(tps)
    return {
        "runs": len(runs),
        "tps_mean": mean,
        "tps_min": min(tps),
        "tps_max": max(tps),
        "tps_stddev": math.sqrt(var),
        "tok_per_step_mean": sum(r["tok_per_step"] for r in runs) / len(runs),
    }


def pass_rate(passes: int, fails: int) -> float:
    """Pass percentage; raises if nothing ran."""
    total = passes + fails
    if total == 0:
        raise ValueError("no runs recorded")
    return 100.0 * passes / total


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "files",
        nargs="*",
        help="stdout captures to parse (default: stdin)",
    )
    args = ap.parse_args(argv)

    if args.files:
        text = "".join(open(f, encoding="utf-8", errors="replace").read() for f in args.files)
    else:
        text = sys.stdin.read()

    runs = parse_qwen4_stats(text)
    if runs:
        s = summarize(runs)
        for i, r in enumerate(runs, 1):
            print(
                f"run {i}: {r['tokens']} tokens in {r['decode_ms']} ms "
                f"= {r['tps']:.2f} tok/s, {r['tok_per_step']:.2f} tok/step "
                f"({r['mtp_steps']} MTP steps)"
            )
        print(
            f"summary: {s['runs']} runs, mean {s['tps_mean']:.2f} tok/s "
            f"(min {s['tps_min']:.2f}, max {s['tps_max']:.2f}, "
            f"sd {s['tps_stddev']:.2f}), mean {s['tok_per_step_mean']:.2f} tok/step"
        )
    else:
        print("no qwen4 stats blocks found")

    p, f = parse_kfd_smoke(text)
    if p + f:
        print(f"kfd_smoke: {p} pass / {f} fail ({pass_rate(p, f):.1f} %)")
    p, f = parse_dense(text)
    if p + f:
        print(f"dense: {p} pass / {f} fail ({pass_rate(p, f):.1f} %)")
    return 0


if __name__ == "__main__":
    sys.exit(main())