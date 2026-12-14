#!/usr/bin/env python3
"""F3 S1 golden test: per-lane Q4_K scale/nibble extraction vs ggml authority.

test_gemv_q4k_dot_model.py models the pairing with ref._get_scale_min_k4
directly; it cannot see the k_gemv_q4_k.asm per-lane BIT EXPRESSIONS that
decode sc/m from the three per-lane b32 loads (P0/P1/P2) and the hi nibbles
from the qs dword.  Those expressions had two wrong-value bugs (resume
notes, "Current parity state" section):

  1. hi-nibble mask: `v22 = (qs>>4) & (qs & 0x0F0F0F0F)` ANDs with the
     DATA instead of the mask, so hi nibbles are wrong wherever a qs byte
     has a clear low-nibble bit under a set high-nibble bit.
  2. hi-path (c>=2) sc_hi: the first term reads (P1>>4)&0xF (high nibble
     of S[2c+4], the m_lo source) instead of (P1>>8)&0xF (low nibble of
     S[2c+5]).

MEASURED (host model vs ref._get_scale_min_k4, 40k random super-blocks,
2026-12-15): sc_lo, m_lo and m_hi of the 83e800e asm ALREADY match ggml
exactly — the resume-notes claim that "hi-path mins use the wrong source"
is stale (the current code uses P0/P1 there, and (X>>10)&0x30 correctly
captures bits 14-15).  Only sc_hi mismatches (37453/40000 samples), plus
the hi-nibble mask bug.

This test mirrors the asm expressions literally (little-endian b32 loads:
byte0 = lowest address; P0 = u32@+4+2c, P1 = u32@+8+2c, P2 = u32@+2c over
the 144-byte superblock, scales at +4..+16) and pins them against
ref._get_scale_min_k4 (ggml-pinned).  Authority: ggml get_scale_min_k4,
  sc = (S[j+4] & 0xF) | ((S[j-4] >> 6) << 4)
  m  = (S[j+4] >> 4) | ((S[j]   >> 6) << 4)   for j >= 4, j = 2c (lo), 2c+1 (hi)
"""
import random
import struct
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from kernels.gfx1151.qwen4.parity import ref  # noqa: E402


def _u32(sb, off):
    return struct.unpack_from("<I", sb, off)[0]


def kernel_hi_expressions(P0, P1, P2, fixed):
    """sc_lo/sc_hi/m_lo/m_hi exactly as k_gemv_q4_k.asm Q4K_ROW computes.

    fixed=False mirrors the (buggy) asm at 83e800e; fixed=True mirrors the
    S1 fix.  Registers/masks per the asm: s25=0x0F, s24=0x30.
    """
    # shared: (P1 >> 4) & 0x0F  — feeds m_lo (correct) ...
    t_shared = (P1 >> 4) & 0x0F
    # sc_lo(hi) = (P1 & 0x0F) | ((P2 >> 2) & 0x30)   [correct in both]
    sc_lo = (P1 & 0x0F) | ((P2 >> 2) & 0x30)
    # sc_hi(hi): want (S[2c+5]&0xF) | ((S[2c-3]>>6)<<4)
    #   = ((P1>>8)&0xF) | ((P2>>10)&0x30);  asm had (P1>>4) for the first
    #   term (the m_lo source nibble).  Second term was already right.
    if fixed:
        sc_hi = ((P1 >> 8) & 0x0F) | ((P2 >> 10) & 0x30)
    else:
        sc_hi = ((P1 >> 4) & 0x0F) | ((P2 >> 10) & 0x30)
    # m_lo(hi) = ((P1>>4)&0xF) | ((P0>>2)&0x30)      [correct in both]
    m_lo = t_shared | ((P0 >> 2) & 0x30)
    # m_hi(hi) = ((P1>>12)&0xF) | ((P0>>10)&0x30)     [correct in both;
    # (X>>10)&0x30 captures bits 14-15 = the >>6<<4 term of get_scale_min_k4]
    m_hi = ((P1 >> 12) & 0x0F) | ((P0 >> 10) & 0x30)
    return sc_lo, sc_hi, m_lo, m_hi


def kernel_hi_nibble(qs32, fixed):
    """hi4 = qs>>4 masked; asm ANDed with (qs & mask) instead of the mask."""
    lo = qs32 & 0x0F0F0F0F
    shifted = (qs32 >> 4) & 0xFFFFFFFF
    if fixed:
        return shifted & 0x0F0F0F0F
    return shifted & lo  # the buggy expression


class TestHiNibbleExtraction(unittest.TestCase):
    def test_buggy_expression_is_wrong(self):
        """RED record: (qs>>4) & (qs & mask) != (qs>>4) & mask."""
        rnd = random.Random(1234)
        bad = 0
        for _ in range(10000):
            qs32 = rnd.getrandbits(32)
            if kernel_hi_nibble(qs32, fixed=False) != \
               kernel_hi_nibble(qs32, fixed=True):
                bad += 1
        self.assertGreater(bad, 0,
                           "buggy hi-nibble expression never differs — "
                           "the bug record lost power")

    def test_fixed_expression_is_exact(self):
        """GREEN: (qs>>4) & 0x0F0F0F0F gives the hi nibble of every byte."""
        rnd = random.Random(1234)
        for _ in range(10000):
            qs32 = rnd.getrandbits(32)
            got = kernel_hi_nibble(qs32, fixed=True)
            for i in range(4):
                self.assertEqual((got >> (8 * i)) & 0xF,
                                 (qs32 >> (8 * i + 4)) & 0xF)


class TestHiPathScaleMinExtraction(unittest.TestCase):
    """P0/P1/P2 expressions vs ref._get_scale_min_k4 for c = 2, 3."""

    def _sb(self, rnd):
        """Random 144-byte superblock: valid f16 d/dmin, random scale bytes."""
        sb = bytearray(144)
        sb[0:2] = struct.pack("<e", 2.0 ** rnd.randint(-11, -3))
        sb[2:4] = struct.pack("<e", 2.0 ** rnd.randint(-11, -3))
        for i in range(12):
            sb[4 + i] = rnd.getrandbits(8)
        for i in range(128):
            sb[16 + i] = rnd.getrandbits(8)
        return bytes(sb)

    def _check(self, fixed):
        rnd = random.Random(99)
        mism = {"sc_lo": 0, "sc_hi": 0, "m_lo": 0, "m_hi": 0}
        for _ in range(20000):
            sb = self._sb(rnd)
            scales = sb[4:16]
            for c in (2, 3):
                P0 = _u32(sb, 4 + 2 * c)
                P1 = _u32(sb, 8 + 2 * c)
                P2 = _u32(sb, 2 * c)
                sc_lo, sc_hi, m_lo, m_hi = kernel_hi_expressions(
                    P0, P1, P2, fixed)
                want = {
                    "sc_lo": ref._get_scale_min_k4(2 * c, scales)[0],
                    "m_lo": ref._get_scale_min_k4(2 * c, scales)[1],
                    "sc_hi": ref._get_scale_min_k4(2 * c + 1, scales)[0],
                    "m_hi": ref._get_scale_min_k4(2 * c + 1, scales)[1],
                }
                for name, got in (("sc_lo", sc_lo), ("sc_hi", sc_hi),
                                  ("m_lo", m_lo), ("m_hi", m_hi)):
                    if got != want[name]:
                        mism[name] += 1
        return mism

    def test_buggy_expressions_differ_from_ggml(self):
        """RED record: the 83e800e asm sc_hi expression disagrees with ggml."""
        mism = self._check(fixed=False)
        # Measured: sc_lo/m_lo/m_hi of the old asm already matched ggml;
        # only sc_hi (wrong first term) was wrong.
        self.assertEqual(mism["sc_lo"], 0)
        self.assertEqual(mism["m_lo"], 0)
        self.assertEqual(mism["m_hi"], 0)
        self.assertGreater(mism["sc_hi"], 0,
                           "buggy sc_hi expression matched ggml everywhere "
                           "— bug record lost power")

    def test_fixed_expressions_match_ggml(self):
        """GREEN: the S1 asm expressions equal _get_scale_min_k4 exactly."""
        mism = self._check(fixed=True)
        self.assertEqual(mism, {"sc_lo": 0, "sc_hi": 0, "m_lo": 0, "m_hi": 0})


if __name__ == "__main__":
    unittest.main()