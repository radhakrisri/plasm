#!/usr/bin/env python3
"""F4 parity test: gfx1151 k_rmsnorm (grouped RMSNorm, k_hc_norm contract).

TEST-FIRST: this test is written BEFORE the kernel exists.  It must fail
(red) on a Strix host until kernels/gfx1151/qwen4/build/k_rmsnorm.bin is
built and passes, then stay green forever after.

Kernel contract (port of kernels/gfx1201/qwen4/kernels/k_hc_norm.asm):
  kernarg (40 B, 5 u64 slots):
    +0x00 u64 out          f32[n_groups*dim]   (output activations)
    +0x08 u64 x            f32[n_groups*dim]   (input activations)
    +0x10 u64 w            f32[norm weights]
    +0x18 u32 dim, f32 eps (packed in one u64 slot)
    +0x20 u64 out_q8       Q8_1 output (n_groups*dim/32 * 40 B), 0 = skip
  Launch: block_x = 256, grid_x = n_groups * 256, lds_bytes = 1024.
  Semantics: per group g,
    out[g*dim+i] = x[g*dim+i] * rsq(mean(x[g*dim..]^2) + eps) * w[(g&3)*dim+i]

Inputs are REAL GGUF norm-weight tensors from /srv/plasm/models/qwen4-35b-a3b
(PLASM_MODEL_DIR overrides); activations are seeded-random f32.  The CPU
reference lives in kernels/gfx1151/qwen4/parity/ref.py (f64 accumulation);
the kernel accumulates in f32, so the tolerance is stated per test.

Requirements to run (fails loudly otherwise - skips are CI failures here):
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

from kernels.gfx1151.qwen4.parity import container, gguf_tensor, ref, run_case

MODEL_DIR = gguf_tensor.default_model_dir()
KERNEL_BIN = REPO_ROOT / "kernels" / "gfx1151" / "qwen4" / "build" / "k_rmsnorm.bin"
KRUN = REPO_ROOT / "kernels" / "gfx1151" / "qwen4" / "build" / "k_run"

# Real norm-weight tensors (F32) confirmed present in the model:
#   blk.0.hc_attn_norm.weight  F32[8192]  -> 4 groups x dim=2048
#   blk.0.ssm_norm.weight      F32[128]   -> 1 group  x dim=128
# Tolerance: kernel accumulates f32 (serial f32 FMAC per thread + LDS tree
# over 256 partials) and uses v_rcp/v_rsq approximations; reference is f64.
# Relative error stays ~1e-5; 1e-3 leaves 100x head-room without hiding real
# bugs (a wrong group/weight indexing gives O(1) errors).
TOLERANCE = 1e-3
EPS = 1e-5


def _rmsnorm_case(x, w, dim, eps, n_groups, with_q8=False):
    """One k_rmsnorm dispatch. Returns (out_f32 list, out_q8 bytes or None)."""
    n = n_groups * dim
    assert len(x) == n and len(w) >= ((max(range(n_groups), default=0) & 3) + 1) * dim
    out = bytearray(n * 4)
    q8 = bytearray(n // 32 * 40) if with_q8 else None
    segs = [bytes(out), container.f32_array(x), container.f32_array(w)]
    kernarg = [
        container.seg_ref(0),   # out
        container.seg_ref(1),   # x
        container.seg_ref(2),   # w
        dim | (struct.unpack("<I", struct.pack("<f", eps))[0] << 32),
        container.seg_ref(3) if with_q8 else 0,   # out_q8 (0 = skip)
    ]
    if with_q8:
        segs.append(bytes(q8))
    with open(KERNEL_BIN, "rb") as f:
        kernel_bin = f.read()
    outs, _timing = run_case.run_kernel(
        kernel_bin, segs, kernarg,
        grid_x=n_groups * 256, block_x=256, lds_bytes=1024)
    out_got = list(struct.unpack("<" + "f" * n, outs[0][:4 * n]))
    q8_got = outs[3] if with_q8 else None
    return out_got, q8_got


def _have_env():
    return os.path.isdir(MODEL_DIR) and os.path.exists(KERNEL_BIN) and os.path.exists(KRUN)


class TestRmsnormParity(unittest.TestCase):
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
                f"k_rmsnorm.bin not built ({KERNEL_BIN}); "
                "run make -C kernels/gfx1151/qwen4 kernels")
        cls.model = gguf_tensor.load_model(MODEL_DIR)

    def test_real_hc_attn_norm_4_groups(self):
        """Real blk.0.hc_attn_norm.weight F32[8192]: 4 groups x dim=2048."""
        t = self.model.find("blk.0.hc_attn_norm.weight")
        self.assertIsNotNone(t, "blk.0.hc_attn_norm.weight not found in model")
        self.assertEqual(t.type_name, "F32")
        self.assertEqual(t.dims[0], 8192)
        w = list(struct.unpack("<8192f", self.model.tensor_bytes(
            "blk.0.hc_attn_norm.weight")))
        dim, n_groups = 2048, 4
        rnd = random.Random(11)
        x = [rnd.uniform(-2.0, 2.0) for _ in range(n_groups * dim)]
        got, _ = _rmsnorm_case(x, w, dim, EPS, n_groups)
        want = ref.ref_grouped_rmsnorm(x, w, dim, EPS, n_groups)
        err = ref.max_rel_err(got, want)
        self.assertLess(err, TOLERANCE,
                        f"max relative error {err} >= {TOLERANCE}")

    def test_real_ssm_norm_single_group(self):
        """Real blk.0.ssm_norm.weight F32[128]: 1 group x dim=128 (< block)."""
        t = self.model.find("blk.0.ssm_norm.weight")
        self.assertIsNotNone(t, "blk.0.ssm_norm.weight not found in model")
        self.assertEqual(t.type_name, "F32")
        self.assertEqual(t.dims[0], 128)
        w = list(struct.unpack("<128f", self.model.tensor_bytes(
            "blk.0.ssm_norm.weight")))
        dim, n_groups = 128, 1
        rnd = random.Random(13)
        x = [rnd.uniform(-2.0, 2.0) for _ in range(dim)]
        got, _ = _rmsnorm_case(x, w, dim, EPS, n_groups)
        want = ref.ref_grouped_rmsnorm(x, w, dim, EPS, n_groups)
        err = ref.max_rel_err(got, want)
        self.assertLess(err, TOLERANCE,
                        f"max relative error {err} >= {TOLERANCE}")

    def test_q8_epilogue_matches_f32_output(self):
        """Fused Q8_1 epilogue: dequant(out_q8) tracks the kernel's own f32
        out within half a quantization step of each 32-element block."""
        t = self.model.find("blk.0.ssm_norm.weight")
        w = list(struct.unpack("<128f", self.model.tensor_bytes(
            "blk.0.ssm_norm.weight")))
        dim, n_groups = 128, 1
        rnd = random.Random(17)
        x = [rnd.uniform(-2.0, 2.0) for _ in range(dim)]
        got, q8 = _rmsnorm_case(x, w, dim, EPS, n_groups, with_q8=True)
        deq = ref.dequant_x_q8_1(q8, dim)
        self.assertEqual(len(deq), dim)
        # per-block bound: |deq - out| <= amax/64 (q rounding <= amax/254,
        # 4x margin), amax from the kernel's own f32 output.
        for i in range(0, dim, 32):
            blk = got[i:i + 32]
            amax = max(abs(v) for v in blk)
            for j in range(32):
                self.assertLessEqual(
                    abs(deq[i + j] - blk[j]), amax / 64.0 + 1e-30,
                    f"q8 dequant mismatch at {i + j}")


if __name__ == "__main__":
    unittest.main()