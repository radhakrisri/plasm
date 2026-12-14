#!/usr/bin/env python3
"""Offline unit tests for ref.ref_gdn_step (Gated DeltaNet 128x128 step).

No GPU, no model: pure CPU cross-checks of kernels/gfx1151/qwen4/parity/
ref.py against the gfx1201 verify_unit.py math (kernels/gfx1201/qwen4/
verify_unit.py, section 5) and hand-computable states.  The hardware
parity of the real kernel against this reference is
tests/gfx1151_hw/test_delta128_parity.py.
"""
import math
import random
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from kernels.gfx1151.qwen4.parity import ref

EPS = 1e-6


def _verify_unit_s0(q, k, v, zv, beta, ssm_norm):
    """The S=0 degenerate math of gfx1201 verify_unit.py section 5,
    transcribed verbatim (independent of ref.py)."""
    qn = [x / math.sqrt(sum(t * t for t in q) + EPS) / math.sqrt(128.0)
          for x in q]
    kn = [x / math.sqrt(sum(t * t for t in k) + EPS) for x in k]
    b = 1.0 / (1.0 + math.exp(-beta))
    kq = sum(a * c for a, c in zip(kn, qn))
    o = [kq * v[j] * b for j in range(128)]
    inv_r = 1.0 / math.sqrt(sum(t * t for t in o) / 128.0 + EPS)
    return [o[j] * inv_r * ssm_norm[j] * (1.0 / (1.0 + math.exp(-zv[j])))
            for j in range(128)]


class TestGdnRefS0(unittest.TestCase):
    def test_zero_state_matches_verify_unit(self):
        """S=0: ref_gdn_step == gfx1201 verify_unit.py section-5 formula."""
        rng = random.Random(123)
        ssm_norm = [rng.uniform(0.5, 1.5) for _ in range(128)]
        for _ in range(3):
            q = [rng.gauss(0.0, 0.5) for _ in range(128)]
            k = [rng.gauss(0.0, 0.5) for _ in range(128)]
            v = [rng.gauss(0.0, 0.5) for _ in range(128)]
            z = [rng.gauss(0.0, 0.5) for _ in range(128)]
            beta = rng.gauss(0.0, 1.0)
            alpha = rng.gauss(-2.0, 1.0)
            dt_bias = rng.gauss(-2.0, 1.0)
            ssm_a = -rng.uniform(0.1, 10.0)
            got, s_new = ref.ref_gdn_step(
                q, k, v, z, beta, alpha, dt_bias, ssm_a, ssm_norm,
                [0.0] * (128 * 128))
            want = _verify_unit_s0(q, k, v, z, beta, ssm_norm)
            for j in range(128):
                self.assertAlmostEqual(got[j], want[j], places=9)
            # S=0 with any g still gives S[i,j] = kn[i]*delta[j]:
            kn0 = k[0] / math.sqrt(sum(t * t for t in k) + EPS)
            b = 1.0 / (1.0 + math.exp(-beta))
            self.assertAlmostEqual(s_new[0 * 128 + 0], kn0 * v[0] * b,
                                   places=9)


class TestGdnRefHandComputed(unittest.TestCase):
    def test_unit_q_k_state(self):
        """q = k = e_0 makes every sum collapse to column-0 terms, so the
        whole step is hand-computable in closed form."""
        q = [0.0] * 128
        q[0] = 1.0
        k = [0.0] * 128
        k[0] = 1.0
        rng = random.Random(7)
        v = [rng.gauss(0.0, 1.0) for _ in range(128)]
        z = [rng.gauss(0.0, 1.0) for _ in range(128)]
        ssm_norm = [rng.uniform(0.5, 1.5) for _ in range(128)]
        S = [rng.gauss(0.0, 0.1) for _ in range(128 * 128)]
        beta, alpha, dt_bias = 0.3, -1.0, -2.0
        ssm_a = -0.5
        got, s_new = ref.ref_gdn_step(
            q, k, v, z, beta, alpha, dt_bias, ssm_a, ssm_norm, S)
        # closed form (kn[0] = qn-scale: 1/sqrt(1+eps), not exactly 1)
        qn0 = 1.0 / math.sqrt(1.0 + EPS) / math.sqrt(128.0)
        kn0 = 1.0 / math.sqrt(1.0 + EPS)
        g = math.exp(ssm_a * math.log1p(math.exp(alpha + dt_bias)))
        b = 1.0 / (1.0 + math.exp(-beta))
        out = [0.0] * 128
        for j in range(128):
            col = [S[i * 128 + j] * g for i in range(128)]
            kv_mem = kn0 * col[0]                # kn = kn0 * e_0
            delta = (v[j] - kv_mem) * b
            col[0] += kn0 * delta                # rank-1 on row 0 only
            out[j] = col[0] * qn0                # qn = qn0 * e_0
        inv_r = 1.0 / math.sqrt(sum(t * t for t in out) / 128.0 + EPS)
        want = [out[j] * inv_r * ssm_norm[j] / (1.0 + math.exp(-z[j]))
                for j in range(128)]
        for j in range(128):
            self.assertAlmostEqual(got[j], want[j], places=9)
        # state: column j scaled by g, row 0 gets +kn0*delta
        for j in range(0, 128, 17):
            col = [S[i * 128 + j] * g for i in range(128)]
            kv_mem = kn0 * col[0]
            delta = (v[j] - kv_mem) * b
            self.assertAlmostEqual(s_new[0 * 128 + j], col[0] + kn0 * delta,
                                   places=9)
            self.assertAlmostEqual(s_new[1 * 128 + j], col[1], places=9)

    def test_k_head_mapping_pinned_to_llama_cpp(self):
        """k_head(hv) = hv % H_k - llama.cpp ggml_compute_forward_gated_
        delta_net (iq1 = iv1 % neq1) is the authority; guards against the
        stale `hv >> 1` mapping in gfx1201 verify_unit.py drifting back."""
        m = ref.gdn_k_head_map(32, 16)
        self.assertEqual(m, [hv % 16 for hv in range(32)])
        self.assertEqual(m[:16], list(range(16)))   # identity below H_k
        self.assertEqual(m[16], 0)                  # hv=16 -> 0 (>>1 would give 8)
        self.assertEqual(m[31], 15)                 # hv=31 -> 15 (>>1 would give 15 too,
                                                    # but hv=17: 1 vs 8 differs)
        self.assertEqual(m[17], 1)


if __name__ == "__main__":
    unittest.main()