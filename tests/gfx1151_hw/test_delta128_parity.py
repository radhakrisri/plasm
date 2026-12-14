#!/usr/bin/env python3
"""F4 parity test: gfx1151 k_delta128 (Gated DeltaNet 128x128 step).

TEST-FIRST: written BEFORE the gfx1151 kernel exists.  It must fail (red)
on a Strix host until kernels/gfx1151/qwen4/build/k_delta128.bin is built
and passes, then stay green forever after.

Kernel contract (port of kernels/gfx1201/qwen4/kernels/k_delta128.asm):
  32 workgroups (hv = 0..31, hk = hv & 15 - GGUF
  _LinearAttentionVReorderBase tiled order, per the kernel's `and 15`;
  note verify_unit.py's `hv >> 1` is stale), 128 threads (j = 0..127):
    1. L2-norm q[hk] (scaled 1/sqrt(128)) & k[hk] (eps=1e-6) -> LDS
    2. g = exp(ssm_a[hv] * softplus(alpha[hv] + dt_bias[hv])),
       b = sigmoid(beta[hv])
    3. S[hv,:,j] *= g; kv_mem = sum_i S[i,j]*k[i]; delta = (v[j]-kv_mem)*b
    4. S[hv,:,j] += k[:] * delta; out[j] = sum_i S[i,j]*q[i]
    5. RMSNorm(out, ssm_norm, eps=1e-6) * sigmoid(z[hv,j]) -> Q8_1 gdn_out
  kernarg (64 B, 8 u64 slots):
    +0x00 u64 gdn_out  Q8_1 128 blocks x 40B = 5120B
                       (f32 d, f32 s, 32 x i8 per block; the kernel's
                       epilogue fuses WAVE32_QUANT_Q8_1 - inherited from
                       the gfx1201 source, whose header comment "float
                       [4096]" is stale)
                       +0x08 u64 qkv_conv f32[8192]
                                               (Q[2048] | K[2048] | V[4096])
    +0x10 u64 z        f32[4096]      +0x18 u64 ba f32[64] (beta[32]|alpha[32])
    +0x20 u64 state    f32[32,128,128] (in-out)
    +0x28 u64 dt_bias  f32[32]        +0x30 u64 ssm_a f32[32]
    +0x38 u64 ssm_norm f32[128]
  Launch: block_x = 128, grid_x = 32*128 = 4096, lds_bytes = 2048.

CPU reference: kernels/gfx1151/qwen4/parity/ref.py ref_gdn_step (f64,
mirrors the gfx1201 verify_unit.py math).  The kernel accumulates in f32
and uses v_rcp/v_rsq approximations, so the tolerance is stated below.

Requirements to run (fails loudly otherwise - skips are CI failures here):
  * a Strix host with /dev/kfd, kernels/gfx1151/qwen4/build/k_run built,
  * the kernel blob built (`make -C kernels/gfx1151/qwen4 kernels`),
  * the model directory present (real blk.0.ssm_norm.weight).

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
KERNEL_BIN = (REPO_ROOT / "kernels" / "gfx1151" / "qwen4" / "build"
              / "k_delta128.bin")
KRUN = REPO_ROOT / "kernels" / "gfx1151" / "qwen4" / "build" / "k_run"

# The kernel emits Q8_1 (fused WAVE32_QUANT_Q8_1 epilogue).  Per-element
# error vs the f64 ref: 0.5 LSB of the block scale d = amax/127, plus f32
# accumulation and v_rcp/v_rsq slack - we allow 1.5 * d per element, which
# still catches any indexing/contract bug (those give O(amax) errors).
Q8_LSB_SLACK = 1.5
EPS = 1e-6
N_HEADS = 32


def _dequant_q8_1(buf):
    """Q8_1 buffer -> (values f32[4096], per-element block scale d)."""
    vals, scales = [], []
    for i in range(0, len(buf), 40):
        d, _s = struct.unpack_from("<ff", buf, i)
        qs = struct.unpack_from("<32b", buf, i + 8)
        vals.extend(d * q for q in qs)
        scales.extend([d] * 32)
    return vals, scales


def _delta128_case(qkv_conv, z, beta_alpha, dt_bias, ssm_a, ssm_norm, state):
    """One k_delta128 dispatch (all 32 heads).  Returns (out dequantized
    f32[4096], per-element block scales, state_out f32[32*128*128])."""
    n_out = N_HEADS * 128
    n_state = N_HEADS * 128 * 128
    assert len(qkv_conv) == 8192 and len(z) == n_out
    assert len(state) == n_state
    out = bytearray(128 * 40)  # Q8_1: 128 blocks x 40B
    st = bytearray(container.f32_array(state))  # in-out segment
    segs = [
        bytes(out),                    # 0 gdn_out
        container.f32_array(qkv_conv),  # 1 qkv_conv
        container.f32_array(z),         # 2 z
        container.f32_array(beta_alpha),  # 3 ba (beta|alpha)
        bytes(st),                     # 4 state (in-out)
        container.f32_array(dt_bias),  # 5 dt_bias
        container.f32_array(ssm_a),    # 6 ssm_a
        container.f32_array(ssm_norm),  # 7 ssm_norm
    ]
    kernarg = [container.seg_ref(i) for i in range(8)]
    with open(KERNEL_BIN, "rb") as f:
        kernel_bin = f.read()
    outs, _timing = run_case.run_kernel(
        kernel_bin, segs, kernarg,
        grid_x=N_HEADS * 128, block_x=128, lds_bytes=2048)
    # NOTE: read the RETURNED segment - the host-side `out` bytearray is
    # never written by the kernel (results come back in outs).
    out_got, ds = _dequant_q8_1(bytes(outs[0][:128 * 40]))
    st_got = list(struct.unpack("<" + "f" * n_state,
                                outs[4][:4 * n_state]))
    return out_got, ds, st_got


def _want_all(qkv_conv, z, beta_alpha, dt_bias, ssm_a, ssm_norm, state):
    """ref_gdn_step over all 32 heads; returns (out, state_out)."""
    out, state_out = [], []
    kmap = ref.gdn_k_head_map(N_HEADS, 16)  # llama.cpp: iq1 = iv1 % neq1
    for hv in range(N_HEADS):
        hk = kmap[hv]
        q = qkv_conv[hk * 128:(hk + 1) * 128]
        k = qkv_conv[2048 + hk * 128:2048 + (hk + 1) * 128]
        v = qkv_conv[4096 + hv * 128:4096 + (hv + 1) * 128]
        zv = z[hv * 128:(hv + 1) * 128]
        S = state[hv * 128 * 128:(hv + 1) * 128 * 128]
        o, s_new = ref.ref_gdn_step(
            q, k, v, zv, beta_alpha[hv], beta_alpha[32 + hv],
            dt_bias[hv], ssm_a[hv], ssm_norm, S)
        out.extend(o)
        state_out.extend(s_new)
    return out, state_out


def _inputs(seed):
    rng = random.Random(seed)
    qkv_conv = [rng.gauss(0.0, 0.5) for _ in range(8192)]
    z = [rng.gauss(0.0, 0.5) for _ in range(N_HEADS * 128)]
    beta = [rng.gauss(0.0, 1.0) for _ in range(N_HEADS)]
    alpha = [rng.gauss(-2.0, 1.0) for _ in range(N_HEADS)]
    beta_alpha = beta + alpha
    dt_bias = [rng.gauss(-2.0, 1.0) for _ in range(N_HEADS)]
    ssm_a = [-rng.uniform(0.1, 10.0) for _ in range(N_HEADS)]
    return qkv_conv, z, beta_alpha, dt_bias, ssm_a


class TestDelta128Parity(unittest.TestCase):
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
                f"k_delta128.bin not built ({KERNEL_BIN}); "
                "run make -C kernels/gfx1151/qwen4 kernels")
        cls.model = gguf_tensor.load_model(MODEL_DIR)
        t = cls.model.find("blk.0.ssm_norm.weight")
        if t is None:
            raise AssertionError("blk.0.ssm_norm.weight not found in model")
        cls.ssm_norm = list(struct.unpack("<128f", cls.model.tensor_bytes(
            "blk.0.ssm_norm.weight")))

    def test_zero_state_matches_ref(self):
        """S=0 (prefill-like first step): all 32 heads vs ref_gdn_step."""
        qkv_conv, z, ba, dt_bias, ssm_a = _inputs(101)
        state = [0.0] * (N_HEADS * 128 * 128)
        got, ds, _st = _delta128_case(qkv_conv, z, ba, dt_bias, ssm_a,
                                      self.ssm_norm, state)
        want, _w = _want_all(qkv_conv, z, ba, dt_bias, ssm_a,
                             self.ssm_norm, state)
        err = max(abs(a - b) / (Q8_LSB_SLACK * d + 1e-6)
                  for a, b, d in zip(got, want, ds))
        self.assertLess(err, 1.0,
                        f"max (Q8_1-normalized) error {err} >= 1.0")

    def test_random_state_matches_ref(self):
        """Non-zero state exercises decay + kv_mem + rank-1 update."""
        qkv_conv, z, ba, dt_bias, ssm_a = _inputs(202)
        rng = random.Random(7)
        state = [rng.gauss(0.0, 0.1)
                 for _ in range(N_HEADS * 128 * 128)]
        got, ds, st_got = _delta128_case(qkv_conv, z, ba, dt_bias, ssm_a,
                                         self.ssm_norm, state)
        want, want_st = _want_all(qkv_conv, z, ba, dt_bias, ssm_a,
                                  self.ssm_norm, state)
        err = max(abs(a - b) / (Q8_LSB_SLACK * d + 1e-6)
                  for a, b, d in zip(got, want, ds))
        self.assertLess(err, 1.0,
                        f"out (Q8_1-normalized) error {err} >= 1.0")
        # state parity: absolute tolerance (state magnitudes ~0.1, f32)
        st_err = max(abs(a - b) for a, b in zip(st_got, want_st))
        self.assertLess(st_err, 1e-4,
                        f"state max absolute error {st_err} >= 1e-4")


if __name__ == "__main__":
    unittest.main()