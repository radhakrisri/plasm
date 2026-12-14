#!/usr/bin/env python3
"""F3 parity test: gfx1151 k_gemv_q8 (Q8_0 weights x Q8_1 activations).

HARDWARE TEST — lives in tests/gfx1151_hw/ (needs /dev/kfd and the model),
NOT tests/gfx1151/ (toolchain/golden only, gated offline).  The CI gpu job
runs it under the no-skip gate on the self-hosted gfx1151 runner:

    make -C kernels/gfx1151/qwen4 all kernels
    PLASM_MODEL_DIR=/srv/plasm/models/qwen4-35b-a3b \
      flock /srv/plasm/gpu.lock python3 scripts/ci/no_skip_gate.py \
        --package tests/gfx1151_hw

(TEST_FIRST history: this test was written BEFORE the kernel existed.  It
failed (red) until kernels/gfx1151/qwen4/build/k_gemv_q8.bin was built and
passes, then stayed green forever after.)

Inputs are REAL GGUF tensors from /srv/plasm/models/qwen4-35b-a3b
(PLASM_MODEL_DIR overrides).  The CPU reference lives in
kernels/gfx1151/qwen4/parity/ref.py; the comparison tolerance is stated in
each test (f32 kernel accumulation vs f64 reference).

Requirements to run (skips cleanly otherwise):
  * a Strix host with /dev/kfd (k_run needs it),
  * kernels/gfx1151/qwen4/build/k_run and the kernel blob built
    (`make -C kernels/gfx1151/qwen4 all kernels`),
  * the model directory present.

On shared hosts wrap the run in `flock /srv/plasm/gpu.lock`.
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
KERNEL_BIN = REPO_ROOT / "kernels" / "gfx1151" / "qwen4" / "build" / "k_gemv_q8.bin"
KRUN = REPO_ROOT / "kernels" / "gfx1151" / "qwen4" / "build" / "k_run"

# Tensor under test: blk.0.attn_qkv_gate.weight, Q8_0, dims [K=2048, M=12288]
# (ggml dims: ne0=K contiguous, ne1=M rows).  We slice the first M_TEST rows.
TENSOR_NAME = "blk.0.attn_qkv_gate.weight"
M_TEST = 64
K_FULL = 2048

# Tolerance: the kernel accumulates f32 (v_dot4_i32_i8 per 8-element group,
# then one f32 FMA per group); the reference accumulates f64.  Relative
# error against max(|ref|, 1) stays ~1e-4 for K=2048; 1e-3 leaves 10x head-
# room without hiding real bugs (a wrong quant layout gives O(1) errors).
TOLERANCE = 1e-3


def _have_env():
    return os.path.isdir(MODEL_DIR) and os.path.exists(KERNEL_BIN) and os.path.exists(KRUN)


class TestGemvQ8Parity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not os.path.isdir(MODEL_DIR):
            raise unittest.SkipTest(f"model dir {MODEL_DIR} not present")
        if not os.path.exists(KRUN):
            raise unittest.SkipTest(
                f"k_run not built ({KRUN}); run make -C kernels/gfx1151/qwen4 all")
        if not os.path.exists(KERNEL_BIN):
            # RED: the kernel does not exist yet - this is the failing state
            # the TDD cycle starts from.  Fail (not skip) so the red is loud.
            raise AssertionError(
                f"k_gemv_q8.bin not built ({KERNEL_BIN}); "
                "run make -C kernels/gfx1151/qwen4 kernels")
        cls.model = gguf_tensor.load_model(MODEL_DIR)

    def _run_case(self, M, K, W_bytes, seed=0):
        rnd = random.Random(seed)
        x = [rnd.uniform(-2.0, 2.0) for _ in range(K)]
        xq8_1 = ref.quantize_x_q8_1(x)
        want = ref.ref_gemv_q8_0(W_bytes, xq8_1, M, K)
        got, _timing = run_case.gemv_q8_case(
            W_bytes, xq8_1, M, K, kernel_path=str(KERNEL_BIN))
        return got, want

    def test_q8_gemv_real_tensor_rows(self):
        """Real Q8_0 tensor: first M_TEST=64 rows, K=2048 (8 iterations)."""
        t = self.model.find(TENSOR_NAME)
        self.assertIsNotNone(t, f"{TENSOR_NAME} not found in model")
        self.assertEqual(t.type_name, "Q8_0")
        K = t.dims[0]          # ne0 = K (contiguous)
        self.assertEqual(K, K_FULL)
        row_bytes = K // 32 * 34
        W = self.model.tensor_bytes(TENSOR_NAME)[:M_TEST * row_bytes]

        got, want = self._run_case(M_TEST, K, W)
        err = ref.max_rel_err(got, want)
        self.assertLess(err, TOLERANCE,
                        f"max relative error {err} >= {TOLERANCE}")

    def test_q8_gemv_one_iteration(self):
        """Boundary: K=256 (a single 256-element iteration), M=1."""
        t = self.model.find(TENSOR_NAME)
        K = 256
        row_bytes = K // 32 * 34
        W = self.model.tensor_bytes(TENSOR_NAME)[:row_bytes]

        got, want = self._run_case(1, K, W, seed=7)
        err = ref.max_rel_err(got, want)
        self.assertLess(err, TOLERANCE,
                        f"max relative error {err} >= {TOLERANCE}")

    def test_q8_gemv_synthetic_weights(self):
        """Valid synthetic Q8_0 weights (deterministic): real tensors can mask
        bugs (k_gemv_q8 returned NaN everywhere while real-weight tests passed
        under a NaN-blind checker). Varied f16 scales and full-range i8 qs,
        M=34 (odd, exercises the row1 clamp), K=1024."""
        M, K = 34, 1024
        rnd = random.Random(1234)
        W = bytearray()
        for _ in range(M):
            for _ in range(K // 32):
                W += struct.pack("<e", rnd.choice((0.003, 0.01, -0.02, 0.05)))
                W += struct.pack("<32b", *[rnd.randint(-127, 127) for _ in range(32)])
        got, want = self._run_case(M, K, bytes(W), seed=99)
        self.assertEqual(len(got), M)
        err = ref.max_rel_err(got, want)
        self.assertLess(err, TOLERANCE,
                        f"max relative error {err} >= {TOLERANCE}")


if __name__ == "__main__":
    unittest.main()
