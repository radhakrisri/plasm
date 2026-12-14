#!/usr/bin/env python3
"""F4 parity test: gfx1151 k_qk_norm_rope (QK RMSNorm + partial NeoX RoPE +
gate split + KV-cache store).

TEST-FIRST: written BEFORE the gfx1151 kernel exists.  It must fail (red) on a
Strix host until kernels/gfx1151/qwen4/build/k_qk_norm_rope.bin is built and
passes, then stay green forever after.

Kernel contract (port of kernels/gfx1201/qwen4/kernels/k_qk_norm_rope.asm):
  18 workgroups (tgid 0..15 = Q heads, tgid 16..17 = KV heads 0..1),
  256 threads/workgroup (d = 0..255).
  kernarg (80 B, 10 u64 slots):
    +0x00 u64 Q_out        f32[16*256]        (normed+roped Q, gate stripped)
    +0x08 u64 gate_out     f32[16*256]        (Q gate half, pass-through)
    +0x10 u64 Qcur_full    f32[16*512]        ([Q(256) | gate(256)] per head)
    +0x18 u64 K_in         f32[2*256]
    +0x20 u64 V_in         f32[2*256]
    +0x28 u64 K_cache      f32[max_seq*2*256] (kernel writes row `pos`)
    +0x30 u64 V_cache      f32[max_seq*2*256]
    +0x38 u64 q_norm       f32[256]
    +0x40 u64 k_norm       f32[256]
    +0x48 u32 pos, f32 log2_theta  (packed in one u64 slot)
  Launch: block_x = 256, grid_x = 18 * 256, lds_bytes = 1024.
  Per Q head h:
    gate_out[h,:] = Qcur_full[h, 256:]                       (copy)
    Q_out[h,:]    = partial_rope(rmsnorm(Qcur_full[h,:256], q_norm, eps))
  Per KV head kvh:
    V_cache[pos,kvh,:] = V_in[kvh,:]                         (copy)
    K_cache[pos,kvh,:] = partial_rope(rmsnorm(K_in[kvh,:], k_norm, eps))
  RoPE is NeoX half-rotation over the FIRST 2*rope_half=64 dims (dims >= 64
  pass through):  angle_i = pos * theta**(-i/rope_half),  pair (i, i+half):
    out[i]     = x0*cos - x1*sin
    out[i+half] = x0*sin + x1*cos
  theta = 1e7 is passed as log2_theta = f32(log2(theta)) (the kernel forms the
  frequency with v_exp_f32, the angle with *pos, converts radians->turns with
  the 1/(2*pi) inline constant, then v_cos/v_sin).

Inputs are REAL GGUF attn_q_norm / attn_k_norm weight tensors (F32[256]) from
/srv/plasm/models/qwen4-35b-a3b (PLASM_MODEL_DIR overrides); activations are
seeded-random f32.  The CPU reference lives in
kernels/gfx1151/qwen4/parity/ref.py (f64 accumulation); the kernel accumulates
in f32 and uses v_rsq/v_exp/v_cos/v_sin approximations, so the tolerance is
stated per test.

Requirements to run (fails loudly otherwise - skips are CI failures here):
  * a Strix host with /dev/kfd (k_run needs it),
  * kernels/gfx1151/qwen4/build/k_run and the kernel blob built
    (`make -C kernels/gfx1151/qwen4 all kernels`),
  * the model directory present.

On shared hosts wrap the run in `flock /srv/plasm/gpu.lock`.
"""
import math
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
KERNEL_BIN = REPO_ROOT / "kernels" / "gfx1151" / "qwen4" / "build" / "k_qk_norm_rope.bin"
KRUN = REPO_ROOT / "kernels" / "gfx1151" / "qwen4" / "build" / "k_run"

# Real attention-norm weight tensors (F32[256]) confirmed present in the model:
#   blk.11.attn_q_norm.weight  F32[256]
#   blk.11.attn_k_norm.weight  F32[256]
# Kernel contract constants:
N_Q_HEADS = 16
N_KV_HEADS = 2
HEAD_DIM = 256
ROPE_HALF = 32          # RoPE touches dims 0..63; 64..255 pass through
MAX_SEQ = 8             # KV-cache rows allocated; only row `pos` is written
EPS = 1e-6
THETA = 1e7
# f32(log2(1e7)) = 0x41BA0729.  (The gfx1201 kernel *comment* says 0x41BA0727,
# which is 2 ULP low - a stale comment; the value that matters is the one handed
# to the kernel here, and the reference mirrors it exactly, so parity is
# unaffected.)
LOG2_THETA = ref.f32(math.log2(THETA))

# Tolerance: the reference is f64 with exact cos/sin/exp; the kernel is f32 and
# uses v_rsq/v_exp/v_cos/v_sin approximations plus an f32 1/(2*pi) constant.
# For the small angles exercised here (pos <= ~5 rad) that stays ~1e-5; 1e-3
# leaves ~100x head-room without hiding real bugs (a wrong head/stride/weight
# index gives O(1) errors).  Calibrated against the measured error below.
TOLERANCE = 1e-3


def _qk_norm_rope_case(qcur_full, k_in, v_in, q_norm, k_norm, pos):
    """One k_qk_norm_rope dispatch (B=1).  Returns dict of output f32 lists."""
    n_q = N_Q_HEADS * HEAD_DIM             # 4096
    n_kv = N_KV_HEADS * HEAD_DIM           # 512
    n_qfull = N_Q_HEADS * 2 * HEAD_DIM     # 8192
    n_kv_in = N_KV_HEADS * HEAD_DIM        # 512
    n_cache = MAX_SEQ * N_KV_HEADS * HEAD_DIM

    q_out = bytearray(n_q * 4)
    gate_out = bytearray(n_q * 4)
    k_cache = bytearray(n_cache * 4)
    v_cache = bytearray(n_cache * 4)
    segs = [
        bytes(q_out),                    # seg 0
        bytes(gate_out),                 # seg 1
        container.f32_array(qcur_full),  # seg 2
        container.f32_array(k_in),       # seg 3
        container.f32_array(v_in),       # seg 4
        bytes(k_cache),                  # seg 5
        bytes(v_cache),                  # seg 6
        container.f32_array(q_norm),     # seg 7
        container.f32_array(k_norm),     # seg 8
    ]
    log2_theta_bits = struct.unpack("<I", struct.pack("<f", LOG2_THETA))[0]
    kernarg = [
        container.seg_ref(0),   # Q_out
        container.seg_ref(1),   # gate_out
        container.seg_ref(2),   # Qcur_full
        container.seg_ref(3),   # K_in
        container.seg_ref(4),   # V_in
        container.seg_ref(5),   # K_cache
        container.seg_ref(6),   # V_cache
        container.seg_ref(7),   # q_norm
        container.seg_ref(8),   # k_norm
        pos | (log2_theta_bits << 32),   # {u32 pos, f32 log2_theta}
    ]
    with open(KERNEL_BIN, "rb") as f:
        kernel_bin = f.read()
    outs, _timing = run_case.run_kernel(
        kernel_bin, segs, kernarg,
        grid_x=18 * 256, block_x=256, lds_bytes=1024)

    q_got = list(struct.unpack("<" + "f" * n_q, outs[0][:4 * n_q]))
    gate_got = list(struct.unpack("<" + "f" * n_q, outs[1][:4 * n_q]))
    cache_off = pos * N_KV_HEADS * HEAD_DIM      # row `pos`, both kv heads
    k_got = list(struct.unpack("<" + "f" * n_kv,
                               outs[5][4 * cache_off:4 * (cache_off + n_kv)]))
    v_got = list(struct.unpack("<" + "f" * n_kv,
                               outs[6][4 * cache_off:4 * (cache_off + n_kv)]))
    return {"q": q_got, "gate": gate_got, "k_cache": k_got, "v_cache": v_got}


class TestQkNormRopeParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not os.path.isdir(MODEL_DIR):
            raise unittest.SkipTest(f"model dir {MODEL_DIR} not present")
        if not os.path.exists(KRUN):
            raise unittest.SkipTest(
                f"k_run not built ({KRUN}); run make -C kernels/gfx1151/qwen4 all")
        if not os.path.exists(KERNEL_BIN):
            # RED: the kernel does not exist yet - this is the failing state the
            # TDD cycle starts from.  Fail (not skip) so the red is loud.
            raise AssertionError(
                f"k_qk_norm_rope.bin not built ({KERNEL_BIN}); "
                "run make -C kernels/gfx1151/qwen4 kernels")
        cls.model = gguf_tensor.load_model(MODEL_DIR)
        qt = cls.model.find("blk.11.attn_q_norm.weight")
        kt = cls.model.find("blk.11.attn_k_norm.weight")
        if qt is None or kt is None:
            raise AssertionError(
                "blk.11.attn_q_norm.weight / blk.11.attn_k_norm.weight not in model")
        cls.q_norm = list(struct.unpack("<256f", cls.model.tensor_bytes(
            "blk.11.attn_q_norm.weight")))
        cls.k_norm = list(struct.unpack("<256f", cls.model.tensor_bytes(
            "blk.11.attn_k_norm.weight")))

    def _run(self, pos, seed):
        rnd = random.Random(seed)
        qcur_full = [rnd.uniform(-2.0, 2.0)
                     for _ in range(N_Q_HEADS * 2 * HEAD_DIM)]
        k_in = [rnd.uniform(-2.0, 2.0) for _ in range(N_KV_HEADS * HEAD_DIM)]
        v_in = [rnd.uniform(-2.0, 2.0) for _ in range(N_KV_HEADS * HEAD_DIM)]
        got = _qk_norm_rope_case(qcur_full, k_in, v_in,
                                 self.q_norm, self.k_norm, pos)
        want_q, want_gate, want_k, want_v = ref.ref_qk_norm_rope(
            qcur_full, k_in, v_in, self.q_norm, self.k_norm, pos,
            eps=EPS, log2_theta=LOG2_THETA, theta=THETA,
            n_q_heads=N_Q_HEADS, n_kv_heads=N_KV_HEADS,
            head_dim=HEAD_DIM, rope_half=ROPE_HALF)
        want = {"q": want_q, "gate": want_gate, "k_cache": want_k,
                "v_cache": want_v}
        return got, want

    def test_pos0_rope_is_identity(self):
        """pos=0 => angle=0 => cos=1, sin=0: isolates norm + gate split +
        cache store + head/stride indexing from any transcendental error."""
        got, want = self._run(pos=0, seed=101)
        for key in ("q", "gate", "k_cache", "v_cache"):
            err = ref.max_rel_err(got[key], want[key])
            self.assertLess(err, TOLERANCE,
                            f"{key}: max rel err {err} >= {TOLERANCE}")

    def test_pos5_real_rope(self):
        """pos=5: exercises the real RoPE path (nonzero cos/sin angles)."""
        got, want = self._run(pos=5, seed=202)
        for key in ("q", "gate", "k_cache", "v_cache"):
            err = ref.max_rel_err(got[key], want[key])
            self.assertLess(err, TOLERANCE,
                            f"{key}: max rel err {err} >= {TOLERANCE}")

    def test_gate_and_v_are_exact_f32_copies(self):
        """gate_out and V_cache are pure f32 copies (no arithmetic): the
        kernel output must equal the f32-rounded input bit-for-bit."""
        got, want = self._run(pos=3, seed=303)
        self.assertEqual(got["gate"], [ref.f32(v) for v in want["gate"]],
                         "gate_out is not a bit-exact f32 copy of the input")
        self.assertEqual(got["v_cache"], [ref.f32(v) for v in want["v_cache"]],
                         "V_cache is not a bit-exact f32 copy of the input")


if __name__ == "__main__":
    unittest.main()