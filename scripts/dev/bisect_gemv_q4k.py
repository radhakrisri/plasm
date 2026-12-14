#!/usr/bin/env python3
"""F3 S1 hardware bisection: crafted Q4_K super-blocks, M=1 K=256.

Compares GPU got vs ggml ref vs the host model (which matches ref) so a
mismatch localizes the faulty asm path.  Run on strix-1 under the gpu lock.
"""
import random
import struct
import sys

sys.path.insert(0, ".")
from kernels.gfx1151.qwen4.parity import ref, run_case  # noqa: E402
from tests.gfx1151.test_gemv_q4k_dot_model import model_gemv_q4_k  # noqa: E402

K = 256
M = 1
BIN = "kernels/gfx1151/qwen4/build/k_gemv_q4_k.bin"


def sb(d=0.0, dmin=0.0, scales=None, qs=None):
    b = struct.pack("<e", d) + struct.pack("<e", dmin)
    b += bytes(scales or [0] * 12)
    b += bytes(qs or [0] * 128)
    assert len(b) == 144
    return b


def run(name, W):
    rnd = random.Random(5)
    x = [rnd.uniform(-2.0, 2.0) for _ in range(K)]
    xq8_1 = ref.quantize_x_q8_1(x)
    want = ref.ref_gemv_q4_k(W, xq8_1, M, K)[0]
    model = model_gemv_q4_k(W, xq8_1, M, K, pairing="corrected")[0]
    got, _ = run_case.gemv_q8_case(W, xq8_1, M, K, kernel_path=BIN)
    got = got[0]
    tag = []
    if abs(got - want) > 1e-3 * max(abs(want), 1.0):
        tag.append("GPU!=REF")
    if abs(model - want) > 1e-3 * max(abs(want), 1.0):
        tag.append("MODEL!=REF")
    print(f"{name:38s} got={got:+.6f} want={want:+.6f} model={model:+.6f} "
          f"{' '.join(tag) if tag else 'OK'}")


rnd = random.Random(3)
qrand = [rnd.randrange(256) for _ in range(128)]

# A: everything zero -> y must be 0 (accum/store path)
run("A all-zero", sb())

# B: d=1,dmin=0, all scales=1 -> sc=1(j<4),m=1(j<4); qs random
run("B d=1 scales=all1 qs=rand", sb(d=1.0, scales=[1] * 12, qs=qrand))

# E (lo path): j=0..3 sc=1 (S[0..3]=1), m=0 (S[4..7]=0), d=1, dmin=0
#   -> w = nibbles of sub-blocks 0..3 only
run("E lo-path sc=1", sb(d=1.0, scales=[1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0],
                         qs=qrand))

# C (hi path): j=4..7 sc=1 (S[8..11]=1), m=0 (S[0..7]=0 -> S[j]>>6=0,
#   S[j+4]>>4=0), d=1, dmin=0 -> w = nibbles of sub-blocks 4..7 only
run("C hi-path sc=1", sb(d=1.0, scales=[0] * 8 + [1, 1, 1, 1], qs=qrand))

# D: hi-path m term: j=5 sc=1 (S[9]=1), m=(S[5]>>6)<<4 with S[5]=0x80 -> m=32
#   d=1,dmin=1; sub-block 4 zeroed (S[8]=0). w[160..191] = q - 32.
run("D hi-path m=32 (j=5)", sb(d=1.0, dmin=1.0,
                               scales=[0, 0, 0, 0, 0, 0x80, 0, 0, 0, 1, 0, 0],
                               qs=qrand))

# D2: lo-path m term of hi chunk: j=4 sc=1 (S[8]=1), m=(S[4]>>6)<<4, S[4]=0xC0
#   -> m=48; j=5 zeroed (S[9]=0)
run("D2 lo-half m=48 (j=4)", sb(d=1.0, dmin=1.0,
                                scales=[0, 0, 0, 0, 0xC0, 0, 0, 0, 1, 0, 0, 0],
                                qs=qrand))

# D3: j=7 sc: (S[11]&0xF)|((S[3]>>6)<<4); S[3]=0x40 -> +16, S[11]=2 -> sc=18
run("D3 sc_hi j=7 (sc=18)", sb(d=1.0,
                               scales=[0, 0, 0, 0x40, 0, 0, 0, 0, 0, 0, 0, 2],
                               qs=qrand))

# D4: lo-path sc_hi of chunk 1: j=3 sc = S[3]&63 = 63 (S[3]=63)
run("D4 sc j=3 (=63)", sb(d=1.0, scales=[0, 0, 0, 63, 0, 0, 0, 0, 0, 0, 0, 0],
                          qs=qrand))

# F: dmin path lo chunks: j=1 m = S[5]&63 = 7; d=2,dmin=0.5
run("F lo-path m=7 dmin=.5", sb(d=2.0, dmin=0.5,
                                scales=[0, 0, 0, 0, 0, 7, 0, 0, 0, 0, 0, 0],
                                qs=qrand))

# G: random full case (the shape that fails in parity)
run("G random-ish (d=1 sc=rand)",
    sb(d=1.0, dmin=0.25, scales=[rnd.randrange(64) for _ in range(12)],
       qs=qrand))