#!/usr/bin/env python3
"""F3 parity test: gfx1151 k_gemv_q5_k (Q5_K expert weights x Q8_1 activations).

HARDWARE TEST — lives in tests/gfx1151_hw/ (needs /dev/kfd and the model),
NOT tests/gfx1151/ (toolchain/golden only, gated offline).  The CI gpu job
runs it under the no-skip gate on the self-hosted gfx1151 runner:

    make -C kernels/gfx1151/qwen4 all kernels
    PLASM_MODEL_DIR=/srv/plasm/models/qwen4-35b-a3b \
      flock /srv/plasm/gpu.lock python3 scripts/ci/no_skip_gate.py \
        --package tests/gfx1151_hw

(TEST_FIRST history: written BEFORE k_gemv_q5_k.asm exists; red until the
kernel is built, then green — same cycle as test_gemv_q4k_expert_parity.py.)

Inputs are REAL GGUF expert tensors from blk.32.ffn_gate_exps.weight
(Q5_K, dims [K=2048, N=512, E=256], ne0 contiguous; row (n, e) occupies
K//256 * 176 = 1408 bytes at element offset e*ne0*ne1 + n*ne0).  The Q5_K
decoder under test (ref.dequant_q5_k_row) is pinned against ggml by
tests/gfx1151/test_q5k_dequant_golden.py on in-repo fixtures.

Tolerance: same reasoning as the Q4_K parity test — kernel accumulates f32
(v_dot4 per 8-element group + f32 FMA per group), reference f64; relative
error against max(|ref|, 1) stays ~1e-4 for K=2048, 1e-3 leaves head-room
without hiding real bugs (a wrong quant layout gives O(1) errors).
"""
import os
import random
import struct
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from kernels.gfx1151.qwen4.parity import gguf_tensor, ref, run_case

MODEL_DIR = gguf_tensor.default_model_dir()
KERNEL_BIN = REPO_ROOT / "kernels" / "gfx1151" / "qwen4" / "build" / "k_gemv_q5_k.bin"
KRUN = REPO_ROOT / "kernels" / "gfx1151" / "qwen4" / "build" / "k_run"

TENSOR_NAME = "blk.32.ffn_gate_exps.weight"   # Q5_K expert tensor
K_FULL = 2048                                  # ne0, contiguous per row
M_TEST = 64
TOLERANCE = 1e-3

# Q5_K geometry (pinned by tests/gfx1151/test_q5k_dequant_golden.py)
BLOCK_ELEMS = 256
BLOCK_BYTES = 176


def _row_offset(n, e, ne0, ne1):
    """Byte offset of row (n, e): ne0 fastest, then ne1, then expert."""
    elem = e * ne0 * ne1 + n * ne0
    assert elem % BLOCK_ELEMS == 0
    return elem // BLOCK_ELEMS * BLOCK_BYTES


def _synthetic_q5_k(rnd, M, K):
    """Deterministic synthetic Q5_K weights: M*K/256 super-blocks with valid
    finite f16 d/dmin (positive, in-range) and uniformly random 6-bit
    scale/min bytes, qh 5th-bit bytes and qs nibble bytes.  Synthetic
    coverage so a bug masked by the real tensor's value distribution can't
    hide (F5a: k_gemv_q8 returned NaN on valid synthetic weights while the
    real-weight parity passed)."""
    out = bytearray()
    for _ in range(M * K // BLOCK_ELEMS):
        d = struct.pack("<e", 2.0 ** rnd.uniform(-9.0, -3.0))
        dmin = struct.pack("<e", 2.0 ** rnd.uniform(-11.0, -5.0))
        scales = bytes(rnd.randrange(256) for _ in range(12))
        qh = bytes(rnd.randrange(256) for _ in range(32))
        qs = bytes(rnd.randrange(256) for _ in range(128))
        out += d + dmin + scales + qh + qs
    assert len(out) == M * K // BLOCK_ELEMS * BLOCK_BYTES
    return bytes(out)


def _have_env():
    return os.path.isdir(MODEL_DIR) and os.path.exists(KERNEL_BIN) and os.path.exists(KRUN)


class TestGemvQ5KExpertParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not os.path.isdir(MODEL_DIR):
            raise unittest.SkipTest(f"model dir {MODEL_DIR} not present")
        if not os.path.exists(KRUN):
            raise unittest.SkipTest(
                f"k_run not built ({KRUN}); run make -C kernels/gfx1151/qwen4 all")
        if not os.path.exists(KERNEL_BIN):
            # RED: the kernel does not exist yet — fail (not skip) so the
            # red is loud, same contract as test_gemv_q4k_expert_parity.py.
            raise AssertionError(
                f"k_gemv_q5_k.bin not built ({KERNEL_BIN}); "
                "run make -C kernels/gfx1151/qwen4 kernels")
        cls.model = gguf_tensor.load_model(MODEL_DIR)

    def _run_case(self, M, K, W_bytes, seed=0):
        rnd = random.Random(seed)
        x = [rnd.uniform(-2.0, 2.0) for _ in range(K)]
        xq8_1 = ref.quantize_x_q8_1(x)
        want = ref.ref_gemv_q5_k(W_bytes, xq8_1, M, K)
        got, _timing = run_case.gemv_q8_case(
            W_bytes, xq8_1, M, K, kernel_path=str(KERNEL_BIN))
        return got, want

    def test_q5k_gemv_expert0_rows(self):
        """Expert 0, first M_TEST=64 rows, K=2048 (8 super-blocks/row)."""
        t = self.model.find(TENSOR_NAME)
        self.assertIsNotNone(t, f"{TENSOR_NAME} not found in model")
        self.assertEqual(t.type_name, "Q5_K")
        ne0, ne1 = t.dims[0], t.dims[1]
        self.assertEqual(ne0, K_FULL)
        row_bytes = ne0 // BLOCK_ELEMS * BLOCK_BYTES
        W = self.model.tensor_slice(
            TENSOR_NAME, _row_offset(0, 0, ne0, ne1), M_TEST * row_bytes)

        got, want = self._run_case(M_TEST, ne0, W)
        err = ref.max_rel_err(got, want)
        self.assertLess(err, TOLERANCE,
                        f"max relative error {err} >= {TOLERANCE}")

    def test_q5k_gemv_last_expert_last_row(self):
        """Boundary: (n=511, e=255) — last row of the last expert, M=1."""
        t = self.model.find(TENSOR_NAME)
        ne0, ne1, ne2 = t.dims[0], t.dims[1], t.dims[2]
        row_bytes = ne0 // BLOCK_ELEMS * BLOCK_BYTES
        off = _row_offset(ne1 - 1, ne2 - 1, ne0, ne1)
        W = self.model.tensor_slice(TENSOR_NAME, off, row_bytes)

        got, want = self._run_case(1, ne0, W, seed=11)
        err = ref.max_rel_err(got, want)
        self.assertLess(err, TOLERANCE,
                        f"max relative error {err} >= {TOLERANCE}")


class TestGemvQ5KSyntheticParity(unittest.TestCase):
    """Synthetic-weight parity for k_gemv_q5_k (no model needed).  Real-tensor
    parity alone can mask bugs when the tensor's value distribution is
    narrow; deterministic synthetic blocks (valid f16 d/dmin, random scales,
    qh 5th bits and nibbles) cover the full input space the kernel must
    decode."""

    @classmethod
    def setUpClass(cls):
        if not os.path.exists(KRUN):
            raise unittest.SkipTest(
                f"k_run not built ({KRUN}); run make -C kernels/gfx1151/qwen4 all")
        if not os.path.exists(KERNEL_BIN):
            raise AssertionError(
                f"k_gemv_q5_k.bin not built ({KERNEL_BIN}); "
                "run make -C kernels/gfx1151/qwen4 kernels")

    def _run(self, M, K, seed):
        rnd = random.Random(seed)
        W = _synthetic_q5_k(rnd, M, K)
        x = [rnd.uniform(-2.0, 2.0) for _ in range(K)]
        xq8_1 = ref.quantize_x_q8_1(x)
        want = ref.ref_gemv_q5_k(W, xq8_1, M, K)
        got, _ = run_case.gemv_q8_case(
            W, xq8_1, M, K, kernel_path=str(KERNEL_BIN))
        # finite-output guard (F5a lesson): NaN/Inf must fail loudly here
        for i, g in enumerate(got):
            self.assertTrue(g == g and abs(g) != float("inf"),
                            f"y[{i}] not finite: {g}")
        err = ref.max_rel_err(got, want)
        self.assertLess(err, TOLERANCE,
                        f"max relative error {err} >= {TOLERANCE}")

    def test_q5k_synthetic_m64_k2048(self):
        self._run(64, 2048, seed=7)

    def test_q5k_synthetic_odd_m_clamp(self):
        """Odd M exercises the row1 clamp + skipped y store."""
        self._run(63, 2048, seed=8)

    def test_q5k_synthetic_single_block(self):
        self._run(16, 256, seed=9)


if __name__ == "__main__":
    unittest.main()