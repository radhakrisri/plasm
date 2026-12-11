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

# ---------------------------------------------------------------------------
# Expert-union (MoE) batch model — review feedback: B=8 ceiling must not
# assume all verified tokens share one expert set. Independent routing over
# Q4_N_EXPERT=256 experts with Q4_N_EXPERT_USED=8 gives expected distinct
# experts E(B) = 256*(1-(1-8/256)^B) ~= 57.4 at B=8, i.e. ~7.2x the B=1
# routed-expert bytes, between which and full overlap the truth lies.
# ---------------------------------------------------------------------------
class TestExpertUnion(unittest.TestCase):
    def test_expected_distinct_b1_equals_topk(self):
        self.assertAlmostEqual(roofline.expected_distinct_experts(1), 8.0)

    def test_expected_distinct_b8_matches_binomial(self):
        # 256*(1-(1-8/256)^8) = 57.4157...
        self.assertAlmostEqual(roofline.expected_distinct_experts(8),
                               57.4157, delta=0.01)

    def test_distinct_monotonic_and_bounded(self):
        prev = 0.0
        for b in range(1, 33):
            e = roofline.expected_distinct_experts(b)
            self.assertGreaterEqual(e, prev)
            self.assertLessEqual(e, 256.0)
            prev = e

    def test_b_below_one_raises(self):
        with self.assertRaises(ValueError):
            roofline.expected_distinct_experts(0)
        with self.assertRaises(ValueError):
            roofline.step_params(0)

    def test_step_params_b1_equals_active_params(self):
        self.assertAlmostEqual(
            roofline.step_params(1), roofline.active_params(), delta=1.0)

    def test_step_params_full_overlap_b8_equals_active(self):
        # overlap=0.0 -> every token routes to the same 8 experts
        self.assertAlmostEqual(
            roofline.step_params(8, overlap=0.0),
            roofline.active_params(), delta=1.0)

    def test_step_params_independent_b8(self):
        # shared (1.954 B incl. shared expert) + 57.42 distinct experts
        # * 0.1258 B = ~9.18 B params per step
        self.assertAlmostEqual(roofline.step_params(8, overlap=1.0),
                               9.18e9, delta=0.05e9)

    def test_overlap_interpolates_between_bounds(self):
        full = roofline.step_params(8, overlap=0.0)   # same experts for all
        indep = roofline.step_params(8, overlap=1.0)  # independent routing
        mid = roofline.step_params(8, overlap=0.5)
        self.assertGreater(indep, full)   # independent reads more
        self.assertGreater(indep, mid)
        self.assertGreater(mid, full)

    def test_ceiling_independent_b8_strix_band(self):
        # ~322 tok/s under independent routing (naive over-count bound:
        # ~300; full overlap: ~1000).
        c = roofline.moe_ceiling_toks(224.29, 8, overlap=1.0)
        self.assertGreater(c, 300.0)
        self.assertLess(c, 350.0)

    def test_ceiling_independent_b8_r9700_band(self):
        # ~920 tok/s under independent routing (naive: ~850; overlap: ~2845)
        c = roofline.moe_ceiling_toks(640.0, 8, overlap=1.0)
        self.assertGreater(c, 840.0)
        self.assertLess(c, 1000.0)

    def test_ceiling_b1_matches_legacy(self):
        legacy = roofline.ceiling_toks(
            224.29, roofline.active_bytes_per_token(), batch=1)
        self.assertAlmostEqual(
            roofline.moe_ceiling_toks(224.29, 1, overlap=1.0), legacy)

    def test_format_moe_table_contains_bounds(self):
        t = roofline.format_moe_table([(224.29, "strixfx")])
        self.assertIn("indep", t)
        self.assertIn("overlap", t)
