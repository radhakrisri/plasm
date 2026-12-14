#!/usr/bin/env python3
"""Golden test: parity/ref.py Q5_K dequantizer vs ggml's dequantize_row_q5_K.

The fixtures in tests/gfx1151/fixtures/q5k_golden/ are REAL bytes sliced
from blk.32.ffn_gate_exps.weight (Q5_K, Qwen4-35B-A3B-UD-Q4_K_M) and
dequantized by llama.cpp's dequantize_row_q5_K at pinned commit
1579b02545274244eb159d204218d8dfab37baf0 (eval-qwen-llama image on
strix-2).  generate.sh in the fixture directory reproduces them exactly;
manifest.json pins sha256 of every raw and reference file.

The Q5_K super-block layout is NEVER hand-decoded: ref.py's decoder mirrors
ggml-quants.c (the pinned golden source — note the C struct order is
d, dmin, scales[12], qh[32], qs[128], 176 B; the 5th bit of low element
64c+l is bit 2c of qh[l], of high element 64c+32+l is bit 2c+1) and this
test pins it against real model bytes.  Offline test: no GPU, no model
needed (fixtures are in-repo), so it runs in the CI offline job's no-skip
gate (tests/gfx1151).
"""
import hashlib
import json
import math
import struct
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from kernels.gfx1151.qwen4.parity import ref  # noqa: E402

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "q5k_golden"

# ggml dequantizes in f32 (d1 = d*sc; y = d1*q - m1, each step rounded);
# ref.py computes the same exact formula in f64.  A wrong layout, wrong
# nibble order, or mismatched scale/min/5th-bit pairing gives O(1) errors;
# the tolerance below only absorbs f32-vs-f64 rounding of the same formula.
REL_TOL = 1e-5
ABS_TOL = 1e-12


class TestQ5KDequantGolden(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = json.loads((FIXTURES / "manifest.json").read_text())

    def test_fixtures_present_and_pinned(self):
        """Fixture bytes match the manifest (raw + ggml reference)."""
        self.assertEqual(len(self.manifest["rows"]), 4)
        self.assertEqual(self.manifest["type"], "Q5_K")
        for row in self.manifest["rows"]:
            raw = (FIXTURES / row["file"]).read_bytes()
            self.assertEqual(len(raw), 1408, row["file"])  # 8 * 176 B
            self.assertEqual(hashlib.sha256(raw).hexdigest(), row["sha256"],
                             row["file"])
            refb = (FIXTURES / row["ref_file"]).read_bytes()
            self.assertEqual(len(refb), 2048 * 4, row["ref_file"])
            self.assertEqual(hashlib.sha256(refb).hexdigest(),
                             row["ref_sha256"], row["ref_file"])

    def test_dequant_matches_ggml(self):
        """ref.dequant_q5_k_row reproduces ggml's dequantize_row_q5_K."""
        for row in self.manifest["rows"]:
            with self.subTest(row=row["file"]):
                raw = (FIXTURES / row["file"]).read_bytes()
                want = struct.unpack(
                    "<2048f", (FIXTURES / row["ref_file"]).read_bytes())
                got = ref.dequant_q5_k_row(raw)
                self.assertEqual(len(got), 2048)
                worst = 0.0
                for i, (g, w) in enumerate(zip(got, want)):
                    self.assertTrue(
                        math.isclose(g, w, rel_tol=REL_TOL, abs_tol=ABS_TOL),
                        f"{row['file']}[{i}]: got {g!r} want {w!r}")
                    worst = max(worst, abs(g - w) / max(abs(w), ABS_TOL))
                print(f"  {row['file']}: max rel err {worst:.3e}")


if __name__ == "__main__":
    unittest.main()