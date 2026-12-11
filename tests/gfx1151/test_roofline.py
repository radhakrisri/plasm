"""Unit tests for scripts/gfx1151/roofline.py (S5 roofline + BW-bench parsing).

Pure-python tests, no GPU required. Run from repo root:

    python3 -m unittest discover -s tests -v

Covers:
  - parse_bw_probe(): machine-readable output of scripts/gfx1151/bw_probe.hip
  - active_bytes_per_token(): Qwen4-35B-A3B active-weight bytes/token model
  - ceiling_toks(): bandwidth ceiling in tok/s
  - format_table(): the roofline table emitted by `python3 roofline.py`
"""
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "gfx1151"))

import roofline  # noqa: E402

# Realistic output of bw_probe.hip (format documented in bw_probe.hip header):
BW_PROBE_OUT = """\
BW_PROBE v1 device="AMD Radeon 8060S Graphics" arch=gfx1151
BW_PROBE buf_bytes=2147483648 iters=32 waves_per_cu=16
BW_PROBE read_gbps=204.31 read_gbps_best=207.90
BW_PROBE write_gbps=171.02
BW_PROBE copy_gbps=168.55
BW_PROBE done rc=0
"""

BW_PROBE_OUT_NOISY = """\
hipErrorNoDevice: no devices
BW_PROBE v1 device="AMD Radeon 8060S Graphics" arch=gfx1151
BW_PROBE buf_bytes=2147483648 iters=32 waves_per_cu=16
BW_PROBE read_gbps=199.00 read_gbps_best=205.50
BW_PROBE write_gbps=170.00
BW_PROBE copy_gbps=160.00
BW_PROBE done rc=0
"""


class TestParseBwProbe(unittest.TestCase):
    def test_parse_fields(self):
        m = roofline.parse_bw_probe(BW_PROBE_OUT)
        self.assertEqual(m["read_gbps"], 204.31)
        self.assertEqual(m["read_gbps_best"], 207.90)
        self.assertEqual(m["write_gbps"], 171.02)
        self.assertEqual(m["copy_gbps"], 168.55)
        self.assertEqual(m["buf_bytes"], 2147483648)
        self.assertEqual(m["iters"], 32)

    def test_parse_tolerates_noise(self):
        m = roofline.parse_bw_probe(BW_PROBE_OUT_NOISY)
        self.assertEqual(m["read_gbps"], 199.00)
        self.assertEqual(m["read_gbps_best"], 205.50)

    def test_parse_missing_raises(self):
        with self.assertRaises(roofline.BwProbeError):
            roofline.parse_bw_probe("hipErrorNoDevice: no devices\n")


class TestActiveBytes(unittest.TestCase):
    def test_model_dims_match_consts(self):
        # Mirror kernels/gfx1201/qwen4/qwen4_consts.inc (Q4_N_* defines).
        c = roofline.QWEN4_35B_A3B
        self.assertEqual(c["n_layer"], 40)
        self.assertEqual(c["n_embd"], 2048)
        self.assertEqual(c["n_expert"], 256)
        self.assertEqual(c["n_expert_used"], 8)
        self.assertEqual(c["ff_exp"], 512)
        self.assertEqual(c["n_vocab"], 248320)
        self.assertEqual(c["n_gdn_layer"], 30)
        self.assertEqual(c["n_gqa_layer"], 10)

    def test_active_params_are_plausible(self):
        # "A3B": total active parameters (embeddings included) must land in
        # 2.5B..3.5B for a sanity-checked roofline.
        n = roofline.active_params(roofline.QWEN4_35B_A3B)
        self.assertGreater(n, 2.5e9)
        self.assertLess(n, 3.5e9)

    def test_bytes_per_token_scales_with_bpw(self):
        b4 = roofline.active_bytes_per_token(roofline.QWEN4_35B_A3B, bpw=4.0)
        b8 = roofline.active_bytes_per_token(roofline.QWEN4_35B_A3B, bpw=8.0)
        self.assertAlmostEqual(b8 / b4, 2.0, places=6)
        # Q4_K_M (~4.85 bpw) of ~3B active params -> ~1.7-2.0 GB/token
        b = roofline.active_bytes_per_token(roofline.QWEN4_35B_A3B, bpw=4.85)
        self.assertGreater(b, 1.7e9)
        self.assertLess(b, 2.1e9)

    def test_expert_count_used_matters(self):
        c = dict(roofline.QWEN4_35B_A3B)
        c["n_expert_used"] = 16
        b16 = roofline.active_bytes_per_token(c, bpw=4.85)
        b8 = roofline.active_bytes_per_token(roofline.QWEN4_35B_A3B, bpw=4.85)
        self.assertGreater(b16, b8)


class TestCeiling(unittest.TestCase):
    def test_ceiling_math(self):
        # 200 GB/s / 2 GB per token = 100 tok/s
        self.assertAlmostEqual(roofline.ceiling_toks(200.0, 2.0e9), 100.0, places=6)

    def test_speculative_multiplies(self):
        # DFlash2 B=8 verify: one weight read serves up to 8 tokens.
        c1 = roofline.ceiling_toks(200.0, 2.0e9, batch=1)
        c8 = roofline.ceiling_toks(200.0, 2.0e9, batch=8)
        self.assertAlmostEqual(c8, 8.0 * c1, places=6)


class TestFormatTable(unittest.TestCase):
    def test_table_has_rows_for_each_bw(self):
        tbl = roofline.format_table(
            [(180.0, "LPDDR5X pessimistic"),
             (204.31, "strix-1 measured (bw_probe)")])
        self.assertIn("180.0", tbl)
        self.assertIn("204.31", tbl)
        self.assertIn("tok/s", tbl)
        self.assertIn("B=1", tbl)
        self.assertIn("B=8", tbl)


if __name__ == "__main__":
    unittest.main()