#!/usr/bin/env python3
"""Unit tests for scripts/bench/parse_pr2_stats.py.

Parses the stdout of upstream PR #2's gfx1151 binaries (kfd_smoke, dense
test_kernels, qwen4_kfd). Fixtures below are copied verbatim from real
runs; the engine is zero-libc, so output is plain lines with no framing.
Stdlib only, no GPU.
"""
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "bench"))

import parse_pr2_stats  # noqa: E402


# One decode run of kernels/gfx1151/qwen4/build/qwen4_kfd. The engine prints
# the stats as ONE line (double-space separated), after the generated text.
QWEN4_RUN = """\
=== QWEN4-35B-A3B PURE-NASM RDNA3.5 (gfx1151) ZERO-LIBC /dev/kfd ENGINE ===
QWEN4-KFD: uploading 21.7 GiB weights to Navi 48 VRAM...
QWEN4-KFD: VRAM upload complete! Shard 2 Engram (11.5 GiB) mmap-ed in host RAM.
Prompt: Explain in two sentences what a GPU does.
Prefilling prompt tokens...
--- Output ---
A GPU is a specialized electronic circuit. It performs massive parallel computations.
--------------
Decoded tokens: 64  Decode time (ms): 801  Speed (tok/s x100): 7990  MTP steps: 32  Avg tok/step (x100): 200
"""

QWEN4_RUN_2 = """\
Decoded tokens: 42  Decode time (ms): 1005  Speed (tok/s x100): 4179  MTP steps: 40  Avg tok/step (x100): 104
"""


class TestParseQwen4Stats(unittest.TestCase):
    def test_single_run(self):
        runs = parse_pr2_stats.parse_qwen4_stats(QWEN4_RUN)
        self.assertEqual(len(runs), 1)
        r = runs[0]
        self.assertEqual(r["tokens"], 64)
        self.assertEqual(r["decode_ms"], 801)
        # x100 fixed-point on the wire, float tok/s out
        self.assertAlmostEqual(r["tps"], 79.90)
        self.assertEqual(r["mtp_steps"], 32)
        self.assertAlmostEqual(r["tok_per_step"], 2.00)

    def test_multiple_runs_kept_in_order(self):
        runs = parse_pr2_stats.parse_qwen4_stats(QWEN4_RUN + QWEN4_RUN_2)
        self.assertEqual(len(runs), 2)
        self.assertAlmostEqual(runs[1]["tps"], 41.79)
        self.assertEqual(runs[1]["tokens"], 42)

    def test_tps_cross_check_with_tokens_and_ms(self):
        # Speed (tok/s x100) must equal tokens*100000/decode_ms as the engine
        # computes it (integer division); the parser must not recompute it.
        runs = parse_pr2_stats.parse_qwen4_stats(QWEN4_RUN)
        expected = 64 * 100000 // 801  # = 7990
        self.assertEqual(int(round(runs[0]["tps"] * 100)), expected)

    def test_no_stats_block_returns_empty(self):
        self.assertEqual(parse_pr2_stats.parse_qwen4_stats("garbage\n"), [])

    def test_partial_block_is_not_a_run(self):
        # A truncated run (crash mid-stats) must not yield a half-run.
        partial = "Decoded tokens: 80  Decode time (ms): 987\n"
        self.assertEqual(parse_pr2_stats.parse_qwen4_stats(partial), [])

    def test_multiline_layout_is_rejected(self):
        # The engine prints one line; a hand-wrapped block is not real output.
        wrapped = (
            "Decoded tokens: 80\n"
            "  Decode time (ms): 987\n"
            "  Speed (tok/s x100): 8105\n"
            "  MTP steps: 76\n"
            "  Avg tok/step (x100): 105\n"
        )
        self.assertEqual(parse_pr2_stats.parse_qwen4_stats(wrapped), [])

    def test_stats_without_generated_text(self):
        # MTP-off / error paths may print stats with no "Generated text" line.
        runs = parse_pr2_stats.parse_qwen4_stats(QWEN4_RUN_2)
        self.assertEqual(len(runs), 1)
        self.assertAlmostEqual(runs[0]["tok_per_step"], 1.04)


KFD_SMOKE_PASS = """\
KFD-GFX1201: initializing /dev/kfd + AQL queue...
*** KFD-GFX1201 SMOKE PASS: 256/256 RDNA3.5 THREADS VERIFIED (ZERO LIBC / ZERO ROCM) ***
"""

KFD_SMOKE_FAIL = """\
KFD-GFX1201: initializing /dev/kfd + AQL queue...
KFD-GFX1201 FAIL stage=submit ret=0xffffffffffffffff
"""


class TestParseKfdSmoke(unittest.TestCase):
    def test_pass_line(self):
        p, f = parse_pr2_stats.parse_kfd_smoke(KFD_SMOKE_PASS)
        self.assertEqual((p, f), (1, 0))

    def test_fail_line(self):
        p, f = parse_pr2_stats.parse_kfd_smoke(KFD_SMOKE_FAIL)
        self.assertEqual((p, f), (0, 1))

    def test_mixed_lines(self):
        p, f = parse_pr2_stats.parse_kfd_smoke(KFD_SMOKE_PASS + KFD_SMOKE_FAIL)
        self.assertEqual((p, f), (1, 1))


DENSE_PASS = "TEST-GFX1201: all 8 kernels completed on live Navi 48 GPU!\n"
DENSE_FAIL = "TEST-GFX1201 FAIL stage=argmax\n"


class TestParseDense(unittest.TestCase):
    def test_pass(self):
        p, f = parse_pr2_stats.parse_dense(KFD_SMOKE_PASS + DENSE_PASS)
        self.assertEqual((p, f), (1, 0))

    def test_fail(self):
        p, f = parse_pr2_stats.parse_dense(DENSE_FAIL)
        self.assertEqual((p, f), (0, 1))


class TestSummarize(unittest.TestCase):
    def test_summary_fields(self):
        runs = parse_pr2_stats.parse_qwen4_stats(
            QWEN4_RUN + QWEN4_RUN + QWEN4_RUN_2
        )
        s = parse_pr2_stats.summarize(runs)
        self.assertEqual(s["runs"], 3)
        self.assertAlmostEqual(s["tps_mean"], (79.90 * 2 + 41.79) / 3)
        self.assertAlmostEqual(s["tps_min"], 41.79)
        self.assertAlmostEqual(s["tps_max"], 79.90)
        self.assertGreaterEqual(s["tps_stddev"], 0.0)
        self.assertAlmostEqual(s["tok_per_step_mean"], (2.00 * 2 + 1.04) / 3)

    def test_empty_raises(self):
        with self.assertRaises(ValueError):
            parse_pr2_stats.summarize([])


class TestSmokeRate(unittest.TestCase):
    def test_pass_rate(self):
        # 100 runs, 97 pass -> 97.0 %
        text = KFD_SMOKE_PASS * 97 + KFD_SMOKE_FAIL * 3
        p, f = parse_pr2_stats.parse_kfd_smoke(text)
        self.assertEqual(
            parse_pr2_stats.pass_rate(p, f), 97.0
        )

    def test_zero_runs_raises(self):
        with self.assertRaises(ValueError):
            parse_pr2_stats.pass_rate(0, 0)


if __name__ == "__main__":
    unittest.main()