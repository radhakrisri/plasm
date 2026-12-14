#!/usr/bin/env python3
"""F3 M1 golden test: host-side model of k_gemv_q4_k's dot scheme vs ref.

Offline (no GPU, no model dir): uses the in-repo ggml-pinned Q4_K fixture
rows (tests/gfx1151/fixtures/q4k_golden, real bytes of
blk.10.ffn_gate_exps.weight), so it runs in the CI offline no-skip gate.

Purpose: settle the Q4_K nibble->element pairing for the gfx1151 kernel
BEFORE any asm is written, against ref.ref_gemv_q4_k (which mirrors
ggml-quants.c dequantize_row_q4_K, pinned by test_q4k_dequant_golden.py).
Two pairings are modeled:

  "legacy"   — the resume-notes val4a scheme: 4 qs bytes -> 8 nibbles with
               the low/high nibble of ONE byte treated as ADJACENT
               elements, paired against 8 contiguous Q8_1 activations.
  "corrected"— the coordinator's layout correction (authority: ggml
               dequantize_row_q4_K, ggml-quants.c:1539): the low nibbles
               of 32 consecutive bytes are 32 consecutive elements and
               the high nibbles are the NEXT 32.  So 4 consecutive qs
               bytes give lo4 = dw & 0x0F0F0F0F (elements 64c+4bl..+3,
               sub-block 2c) and hi4 = (dw>>4) & 0x0F0F0F0F (elements
               64c+32+4bl..+3, sub-block 2c+1), each paired with the
               matching 4 contiguous Q8_1 activations of blocks 2c/2c+1.

Lane mapping modeled (this is what k_gemv_q4_k.asm will implement):
  32 lanes / 256-element super-block; lane L -> chunk c = L>>3,
  byte-in-chunk bl = L&7; qs dword at qs-region offset L*4 (identity
  32*(L>>3) + 4*(L&7) == 4*L).  Per lane: two i32 dot4s + two i32
  sum-of-qx, then acc += dx_lo*(d*sc_lo*dv_lo - dmin*m_lo*dq_lo)
  + dx_hi*(d*sc_hi*dv_hi - dmin*m_hi*dq_hi), f32 steps as the kernel
  does them (v_dot4_i32_i8 -> v_cvt_f32 -> f32 muls/FMAs).
"""
import random
import struct
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from kernels.gfx1151.qwen4.parity import ref  # noqa: E402

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "q4k_golden"
K = 2048          # fixture rows are 8 super-blocks = 1152 B
BLOCK_ELEMS = 256
BLOCK_BYTES = 144
TOLERANCE = 1e-3  # same tolerance as the hw parity tests; wrong layouts
                  # give O(1) errors, so this only absorbs f32 rounding.


def _model_lane_acc_corrected(sb_bytes, L, act_blocks):
    """f32 lane accumulator for the CORRECTED pairing (kernel's scheme)."""
    d_w = ref.f16_to_f32(sb_bytes[0:2])
    dmin_w = ref.f16_to_f32(sb_bytes[2:4])
    scales = sb_bytes[4:16]
    qs = sb_bytes[16:144]
    c = L >> 3            # 64-element chunk 0..3
    bl = L & 7            # 4-byte group within the chunk
    dw32 = struct.unpack_from("<I", qs, L * 4)[0]
    acc = 0.0
    for half in (0, 1):
        j = 2 * c + half                    # sub-block 2c (lo nibbles) / 2c+1 (hi)
        sc, m = ref._get_scale_min_k4(j, scales)
        shift = 8 * 0 + half * 4            # nibble shift: lo=0, hi=4
        dot = 0
        dq = 0
        blk = act_blocks[j]                 # Q8_1 block j (elements 32j..32j+31)
        d_act, qx = blk
        qbase = 4 * bl                      # element 64c+32*half+4bl -> qs idx 4bl
        for i in range(4):
            nib = (dw32 >> (8 * i + shift)) & 0xF
            dot += nib * qx[qbase + i]
            dq += qx[qbase + i]
        # kernel f32 steps: cvt dot/dq to f32, d*sc / dmin*m, mul, sub, FMA
        dv = ref.f32(float(dot))
        dqv = ref.f32(float(dq))
        dsc = ref.f32(d_w * float(sc))
        dmm = ref.f32(dmin_w * float(m))
        term = ref.f32(ref.f32(dsc * dv) - ref.f32(dmm * dqv))
        acc = ref.f32(acc + ref.f32(d_act * term))
    return acc


def _model_lane_acc_legacy(sb_bytes, L, act_blocks):
    """f32 lane accumulator for the resume-notes val4a scheme (WRONG)."""
    d_w = ref.f16_to_f32(sb_bytes[0:2])
    dmin_w = ref.f16_to_f32(sb_bytes[2:4])
    scales = sb_bytes[4:16]
    qs = sb_bytes[16:144]
    # val4a: low/high nibbles of each of 4 consecutive bytes as 8 adjacent
    # "elements"; they are actually elements 64c+bi and 64c+32+bi.
    dw32 = struct.unpack_from("<I", qs, L * 4)[0]
    vals = []
    for i in range(4):
        b = (dw32 >> (8 * i)) & 0xFF
        vals.append(b & 0xF)
        vals.append((b >> 4) & 0xF)
    # 8 contiguous elements 8L..8L+7 -> one Q8_1 block, j = L>>2
    j = L >> 2
    d_act, qx = act_blocks[j]
    qbase = (L & 3) * 8
    dot = 0
    dq = 0
    for i in range(8):
        dot += vals[i] * qx[qbase + i]
        dq += qx[qbase + i]
    sc, m = ref._get_scale_min_k4(j, scales)
    dv = ref.f32(float(dot))
    dqv = ref.f32(float(dq))
    dsc = ref.f32(d_w * float(sc))
    dmm = ref.f32(dmin_w * float(m))
    term = ref.f32(ref.f32(dsc * dv) - ref.f32(dmm * dqv))
    return ref.f32(d_act * term)


def model_gemv_q4_k(W, xq8_1, M, K, pairing="corrected"):
    """Pure-Python model of k_gemv_q4_k's arithmetic -> list of M floats.

    W: M rows x K Q4_K elements (row = K//256*144 bytes, K contiguous).
    xq8_1: plasm Q8_1 activation buffer (40-byte blocks).
    """
    assert pairing in ("corrected", "legacy")
    lane_acc = _model_lane_acc_corrected if pairing == "corrected" \
        else _model_lane_acc_legacy
    row_bytes = K // 256 * BLOCK_BYTES
    y = []
    for m in range(M):
        # activation Q8_1 blocks for the whole K: (d, qs[32]); 40 B each
        act_blocks = []
        for i in range(0, len(xq8_1), 40):
            d, s = struct.unpack_from("<ff", xq8_1, i)
            qs = struct.unpack_from("<32b", xq8_1, i + 8)
            act_blocks.append((d, qs))
        total = 0.0  # wave reduction: f64 sum of the 32 f32 lane accs
        for sb in range(K // 256):
            sb_bytes = W[m * row_bytes + sb * BLOCK_BYTES:
                          m * row_bytes + (sb + 1) * BLOCK_BYTES]
            for L in range(32):
                total += lane_acc(sb_bytes, L, act_blocks[sb * 8:])
        y.append(total)
    return y


class TestGemvQ4KDotModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import json
        manifest = json.loads((FIXTURES / "manifest.json").read_text())
        cls.rows = []
        for row in manifest["rows"]:
            W = (FIXTURES / row["file"]).read_bytes()
            cls.rows.append((row["file"], W))

    def _case(self, W, seed):
        rnd = random.Random(seed)
        x = [rnd.uniform(-2.0, 2.0) for _ in range(K)]
        xq8_1 = ref.quantize_x_q8_1(x)
        want = ref.ref_gemv_q4_k(W, xq8_1, 1, K)
        return want, xq8_1

    def test_corrected_pairing_matches_ref(self):
        """The corrected nibble-pairing model matches ref_gemv_q4_k."""
        for name, W in self.rows:
            want, xq8_1 = self._case(W, seed=hash(name) & 0xFFFF)
            got = model_gemv_q4_k(W, xq8_1, 1, K, pairing="corrected")
            err = ref.max_rel_err(got, want)
            self.assertLess(err, TOLERANCE,
                            f"{name}: corrected pairing rel err {err}")

    def test_legacy_val4a_pairing_is_rejected(self):
        """Arbiter record: the resume-notes val4a pairing is WRONG.

        This test pins the reason for the coordinator's correction: the
        legacy low/high-of-one-byte adjacency gives O(1) errors against
        the ggml-pinned reference, so it must never reach the kernel.
        """
        for name, W in self.rows:
            want, xq8_1 = self._case(W, seed=hash(name) & 0xFFFF)
            got = model_gemv_q4_k(W, xq8_1, 1, K, pairing="legacy")
            err = ref.max_rel_err(got, want)
            self.assertGreaterEqual(
                err, TOLERANCE,
                f"{name}: legacy val4a pairing unexpectedly PASSED "
                f"(rel err {err}) — arbiter lost power")


if __name__ == "__main__":
    unittest.main()