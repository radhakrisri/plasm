#!/usr/bin/env python3
"""F4 b4_fast parity test: gfx1151 k_delta128_b4_fast (4-token GDN fast path).

TEST-FIRST: written BEFORE the gfx1151 kernel exists.  On a Strix host it
must fail (red) until kernels/gfx1151/qwen4/build/k_delta128_b4_fast.bin is
built and passes, then stay green forever after.

OUTPUT-FORMAT ANSWER (the open question from the F4-kernels dispatch notes):
k_delta128_b4_fast does NOT produce Q8_1 output.  The gfx1201 source
(kernels/gfx1201/qwen4/kernels/k_delta128_b4_fast.asm) has no fused
epilogue: it overwrites v with the f32 PRE-NORM out in place
(qkv_conv + t*32768 + 16384 + hv*512 + j*4) and checkpoints the state to
four S_out slots.  The separate k_gdn_norm_gate_q8 kernel
(kernels/gfx1201/qwen4/kernels/k_gdn_norm_gate_q8.asm) applies RMSNorm +
sigmoid(z) gate and Q8_1-quantizes into gdn_out_q8_base + t*5120.  So this
test expects pre-norm f32 + 4 state checkpoints, and pins that gdn_out is
left untouched by this kernel (only the epilogue writes it).

Kernel contract (96-byte kernarg, 12 pointer slots):
  +0x00 gdn_out_q8 (stride 5120 B/tok; NOT written by this kernel)
  +0x08 qkv_conv   (stride 32768 B/tok: Q[0:2048], K[2048:4096],
                    V[4096:8192] f32; V region overwritten with out)
  +0x10 z          (stride 49152 B/tok; read by the EPILOGUE, not here)
  +0x18 ba         (stride 256 B/tok: beta[0:32], alpha[32:64] f32)
  +0x20 S_in       float[32,128,128]
  +0x28 dt_bias[32]  +0x30 ssm_a[32]  +0x38 ssm_norm[128]
  +0x40..0x58 S_out[0..3]  float[32,128,128] each (one per token)

Launch geometry: grid_x = 256 workgroups * 32 threads = 8192, block_x = 32,
lds = 0.  Workgroup id s2 = hv*8 + tile (32 heads x 8 tiles of 16 j).
Head->k-head map: hv % 16 (ref.gdn_k_head_map; llama.cpp authority).

CPU reference: kernels/gfx1151/qwen4/parity/ref.py ref_gdn_step_prenorm
(f64).  Tolerances: state and pre-norm out are absolute 1e-4 (f32 kernel vs
f64 ref; the existing single-token k_delta128 test measured 4.4e-8 on state
and this kernel runs the same math 4 tokens deep).
"""
import os
import random
import struct
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from kernels.gfx1151.qwen4.parity import container, ref
from kernels.gfx1151.qwen4.parity.run_case import run_kernel, find_krun

MODEL_DIR = os.environ.get("PLASM_MODEL_DIR", "/srv/plasm/models")
KRUN = find_krun()
KERNEL_BIN = str(REPO_ROOT / "kernels/gfx1151/qwen4/build/k_delta128_b4_fast.bin")

N_HEADS = 32
N_K_HEADS = 16
N_TOK = 4
QKV_STRIDE_F32 = 8192        # 32768 B per token
Z_STRIDE_F32 = 12288         # 49152 B per token
BA_STRIDE_F32 = 64           # 256 B per token
STATE_F32 = N_HEADS * 128 * 128
GDN_OUT_STRIDE_B = 5120

GRID_X = 256 * 32
BLOCK_X = 32


def _inputs(seed):
    """4 tokens of plausible decode-step inputs (f64 python floats)."""
    rng = random.Random(seed)
    qkv = [rng.gauss(0.0, 0.5) for _ in range(N_TOK * QKV_STRIDE_F32)]
    z = [rng.gauss(0.0, 0.5) for _ in range(N_TOK * Z_STRIDE_F32)]
    ba = []
    for _t in range(N_TOK):
        beta = [rng.gauss(0.0, 1.0) for _ in range(N_HEADS)]
        alpha = [rng.gauss(-2.0, 1.0) for _ in range(N_HEADS)]
        ba.extend(beta)
        ba.extend(alpha)
    dt_bias = [rng.gauss(-2.0, 1.0) for _ in range(N_HEADS)]
    ssm_a = [-rng.uniform(0.1, 10.0) for _ in range(N_HEADS)]
    return qkv, z, ba, dt_bias, ssm_a


def _b4_case(qkv, z, ba, dt_bias, ssm_a, state_in, ssm_norm):
    """One k_delta128_b4_fast dispatch (4 tokens, all 32 heads).

    Returns the returned segments: outs[1] = qkv_conv (V region now holds
    the pre-norm out), outs[8..11] = S_out[0..3].
    """
    gdn_out = bytearray(GDN_OUT_STRIDE_B * N_TOK)  # must stay untouched
    segs = [
        bytes(gdn_out),                      # 0 gdn_out_q8 (not written)
        container.f32_array(qkv),            # 1 qkv_conv (in-out)
        container.f32_array(z),              # 2 z
        container.f32_array(ba),             # 3 ba (beta|alpha per token)
        container.f32_array(state_in),       # 4 S_in
        container.f32_array(dt_bias),        # 5 dt_bias
        container.f32_array(ssm_a),          # 6 ssm_a
        container.f32_array(ssm_norm),       # 7 ssm_norm
    ]
    for _t in range(N_TOK):
        segs.append(container.f32_array([0.0] * STATE_F32))  # S_out[t]
    kernarg = [container.seg_ref(i) for i in range(len(segs))]
    with open(KERNEL_BIN, "rb") as f:
        kernel_bin = f.read()
    outs, _timing = run_kernel(
        kernel_bin, segs, kernarg,
        grid_x=GRID_X, block_x=BLOCK_X, lds_bytes=0)
    return outs


def _check_all_heads(test, outs, qkv, ba, dt_bias, ssm_a, state_in,
                     state_tol, out_tol):
    """Thread ref_gdn_step_prenorm over 4 tokens per head and compare
    S_out[t] and the in-place pre-norm out.  Also pins gdn_out untouched."""
    # contract: b4_fast never writes gdn_out (the epilogue does)
    for t in range(N_TOK):
        got = outs[0][t * GDN_OUT_STRIDE_B:(t + 1) * GDN_OUT_STRIDE_B]
        test.assertEqual(got, bytes(len(got)),
                         f"gdn_out token {t} was written by k_delta128_b4_fast")
    kmap = ref.gdn_k_head_map(N_HEADS, N_K_HEADS)  # llama.cpp: hv % 16
    qkv_out = list(struct.unpack("<" + "f" * (N_TOK * QKV_STRIDE_F32),
                                 outs[1][:4 * N_TOK * QKV_STRIDE_F32]))
    for hv in range(N_HEADS):
        hk = kmap[hv]
        S = state_in[hv * 16384:(hv + 1) * 16384]
        for t in range(N_TOK):
            tb = t * QKV_STRIDE_F32
            q = qkv[tb + hk * 128:tb + (hk + 1) * 128]
            k = qkv[tb + 2048 + hk * 128:tb + 2048 + (hk + 1) * 128]
            v = qkv[tb + 4096 + hv * 128:tb + 4096 + (hv + 1) * 128]
            prenorm, S = ref.ref_gdn_step_prenorm(
                q, k, v, ba[t * BA_STRIDE_F32 + hv],
                ba[t * BA_STRIDE_F32 + 32 + hv], dt_bias[hv], ssm_a[hv], S)
            # state checkpoint S_out[t]
            got_st = list(struct.unpack_from(
                "<16384f", outs[8 + t], hv * 16384 * 4))
            st_err = max(abs(a - b) for a, b in zip(got_st, S))
            test.assertLess(
                st_err, state_tol,
                f"head {hv} token {t}: S_out max abs err {st_err} >= "
                f"{state_tol}")
            # pre-norm out, written in place over v
            ob = tb + 4096 + hv * 128
            got_out = qkv_out[ob:ob + 128]
            out_err = max(abs(a - b) for a, b in zip(got_out, prenorm))
            test.assertLess(
                out_err, out_tol,
                f"head {hv} token {t}: pre-norm out max abs err {out_err} "
                f">= {out_tol}")


class TestDelta128B4FastParity(unittest.TestCase):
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
                f"k_delta128_b4_fast.bin not built ({KERNEL_BIN}); "
                "run make -C kernels/gfx1151/qwen4 kernels")

    def test_zero_state_b4_fast(self):
        """S=0, 4 tokens: all 32 heads, S_out[0..3] + pre-norm out."""
        qkv, z, ba, dt_bias, ssm_a = _inputs(301)
        state_in = [0.0] * STATE_F32
        ssm_norm = self._ssm_norm()
        outs = _b4_case(qkv, z, ba, dt_bias, ssm_a, state_in, ssm_norm)
        _check_all_heads(self, outs, qkv, ba, dt_bias, ssm_a, state_in,
                         1e-4, 1e-4)

    def test_random_state_b4_fast(self):
        """Non-zero state, 4 tokens: decay + rank-1 accumulate across steps."""
        qkv, z, ba, dt_bias, ssm_a = _inputs(402)
        rng = random.Random(9)
        state_in = [rng.gauss(0.0, 0.1) for _ in range(STATE_F32)]
        ssm_norm = self._ssm_norm()
        outs = _b4_case(qkv, z, ba, dt_bias, ssm_a, state_in, ssm_norm)
        _check_all_heads(self, outs, qkv, ba, dt_bias, ssm_a, state_in,
                         1e-4, 1e-4)

    @classmethod
    def _ssm_norm(cls):
        if getattr(cls, "ssm_norm", None) is None:
            import kernels.gfx1151.qwen4.parity.gguf_tensor as gguf_tensor
            model = gguf_tensor.load_model(MODEL_DIR)
            t = model.find("blk.0.ssm_norm.weight")
            if t is None:
                raise AssertionError("blk.0.ssm_norm.weight not found in model")
            cls.ssm_norm = list(struct.unpack(
                "<128f", model.tensor_bytes("blk.0.ssm_norm.weight")))
        return cls.ssm_norm


if __name__ == "__main__":
    unittest.main()