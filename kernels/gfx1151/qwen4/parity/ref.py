#!/usr/bin/env python3
"""CPU reference math for the gfx1151 Qwen4 parity harness (stdlib only).

Conventions mirror the kernel family:

  Q8_0 weight block (34 bytes / 32 elements):
      +0x00  f16  dw   (weight scale)
      +0x02  i8x32 qw  (weight quants)
      w[k] = float(dw) * qw[k]

  Q8_1 activation block (40 bytes / 32 elements), the format produced by
  kernels/gfx1201/qwen4/kernels/k_quant_q8_1.asm and consumed by the GEMV:
      +0x00  f32  d    (amax / 127)
      +0x04  f32  s    (d * sum(q) - min correction; unused for Q8_0 weights)
      +0x08  i8x32 qx  (activation quants)
      x[k] = d * qx[k]

  GEMV (B=1):  y[m] = sum_k W[m, k] * x[k], W row-major M x K, K % 256 == 0.

  Q4_K super-block (144 bytes / 256 elements) — expert-weight format for
  blk.10-33 ffn_{gate,up}_exps; semantics copied from llama.cpp
  ggml-quants.c dequantize_row_q4_K + get_scale_min_k4 (pinned commit
  1579b02545274244eb159d204218d8dfab37baf0, eval-qwen-llama image) and
  pinned on real model bytes by tests/gfx1151/test_q4k_dequant_golden.py:
      +0x00  f16   d      (super-block scale)
      +0x02  f16   dmin   (super-block min)
      +0x04  u8x12 scales (8 sub-block scales + mins, 6-bit packed)
      +0x10  u8x128 qs    (4-bit quants; per 32-byte chunk: low nibbles =
                           even sub-block, high nibbles = odd sub-block)
      w[i] = d*sc[j]*q - dmin*m[j]  (i in sub-block j of 32 elements)

The GPU accumulates in f32 with v_dot4_i32_i8 per 8-element group and a
per-group f32 scale; this reference computes the same sum in f64, so parity
tests compare within a small f32-rounding tolerance (stated per test).
"""
import struct

# ---------------------------------------------------------------------------
# f16 helpers
# ---------------------------------------------------------------------------

def f16_to_f32(b):
    """Decode a 2-byte little-endian f16 to a Python float."""
    return struct.unpack("<e", b)[0]


def f32(x):
    """Round a Python float to f32 precision (returns float)."""
    return struct.unpack("<f", struct.pack("<f", x))[0]


# ---------------------------------------------------------------------------
# Q8_1 activation quantization (CPU mirror of k_quant_q8_1)
# ---------------------------------------------------------------------------

def quantize_x_q8_1(x):
    """Quantize a list/array of f32 activations to Q8_1 blocks (40 B each).

    len(x) must be a multiple of 32.  Returns bytes.  Mirrors
    k_quant_q8_1.asm: d = amax * (1/127) [f32 multiply, as the kernel does],
    q = clamp(rndne(x * (127/amax)), -127, 127), s = d * sum(q).
    """
    if len(x) % 32 != 0:
        raise ValueError("len(x) must be a multiple of 32")
    out = bytearray()
    ONE_127 = f32(1.0 / 127.0)  # 0x3C010204 as the kernel uses
    for i in range(0, len(x), 32):
        blk = x[i:i + 32]
        amax = max(abs(v) for v in blk)
        if amax > 0.0:
            d = f32(amax * ONE_127)
            inv = f32(127.0 / amax)
            qs = []
            for v in blk:
                q = _rndne(v * inv)
                if q > 127:
                    q = 127
                elif q < -127:
                    q = -127
                qs.append(int(q))
        else:
            d = 0.0
            inv = 0.0
            qs = [0] * 32
        s = f32(d * sum(qs))
        out += struct.pack("<ff", d, s)
        out += struct.pack("<32b", *qs)
    return bytes(out)


def _rndne(v):
    """Round to nearest, ties to even (Python's round() does this)."""
    return round(v)


def dequant_x_q8_1(xq8_1, k):
    """Reconstruct dequantized activations from a Q8_1 buffer -> list of f32."""
    x = []
    for i in range(0, len(xq8_1), 40):
        d, s = struct.unpack_from("<ff", xq8_1, i)
        qs = struct.unpack_from("<32b", xq8_1, i + 8)
        for j in range(32):
            x.append(f32(d * qs[j]))
    assert len(x) >= k
    return x[:k]


# ---------------------------------------------------------------------------
# Q8_0 weight dequantization
# ---------------------------------------------------------------------------

def dequant_q8_0_block(b, off):
    """Decode one 34-byte Q8_0 block at byte offset `off` -> (dw, qs[32])."""
    dw = f16_to_f32(b[off:off + 2])
    qs = struct.unpack_from("<32b", b, off + 2)
    return dw, qs


# ---------------------------------------------------------------------------
# Q4_K weight dequantization (K-quant super-block)
# ---------------------------------------------------------------------------

def _get_scale_min_k4(j, scales):
    """ggml get_scale_min_k4: sub-block j's (scale, min) as u8 values.

    Copied verbatim from llama.cpp ggml-quants.c (pinned commit
    1579b02545274244eb159d204218d8dfab37baf0); do not hand-derive.
    """
    if j < 4:
        return scales[j] & 63, scales[j + 4] & 63
    return ((scales[j + 4] & 0xF) | ((scales[j - 4] >> 6) << 4),
            (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4))


def dequant_q4_k_row(data):
    """Dequantize one or more Q4_K super-blocks (144 B each, 256 elems).

    data: bytes whose length is a multiple of 144.  Returns a list of
    floats (256 per super-block), computed in f64 with the same formula
    ggml evaluates in f32:

        for each 64-element chunk (4 per super-block):
            sub-block j   -> 32 low  nibbles of the chunk's 32 bytes
            sub-block j+1 -> 32 high nibbles of the same 32 bytes
            w[i] = (d*sc)*q - (dmin*m)

    Mirrors dequantize_row_q4_K from llama.cpp ggml-quants.c (pinned
    commit 1579b02545274244eb159d204218d8dfab37baf0); pinned against real
    model bytes by tests/gfx1151/test_q4k_dequant_golden.py.
    """
    if len(data) % 144 != 0:
        raise ValueError("Q4_K data must be a multiple of 144 bytes")
    out = []
    for base in range(0, len(data), 144):
        d = f16_to_f32(data[base:base + 2])
        dmin = f16_to_f32(data[base + 2:base + 4])
        scales = data[base + 4:base + 16]
        qs = data[base + 16:base + 144]
        j = 0
        for chunk in range(4):
            sc1, m1 = _get_scale_min_k4(j, scales)
            sc2, m2 = _get_scale_min_k4(j + 1, scales)
            d1, mm1 = d * sc1, dmin * m1
            d2, mm2 = d * sc2, dmin * m2
            q = qs[chunk * 32:chunk * 32 + 32]
            for lo in q:
                out.append(d1 * (lo & 0xF) - mm1)
            for hi in q:
                out.append(d2 * (hi >> 4) - mm2)
            j += 2
    return out


# ---------------------------------------------------------------------------
# Reference GEMV: Q8_0 weights x Q8_1 activations
# ---------------------------------------------------------------------------

def ref_gemv_q8_0(W, xq8_1, M, K):
    """y[m] = sum_k dequant(W)[m,k] * dequant(xq8_1)[k], f64 accumulation.

    W: bytes, M rows x K elements, row-major (K contiguous per row).
    xq8_1: Q8_1 activation buffer for K elements.
    Returns a list of M floats.
    """
    if K % 32 != 0:
        raise ValueError("K must be a multiple of 32")
    row_bytes = K // 32 * 34
    x = dequant_x_q8_1(xq8_1, K)
    y = []
    for m in range(M):
        base = m * row_bytes
        acc = 0.0
        for b in range(K // 32):
            dw, qs = dequant_q8_0_block(W, base + b * 34)
            xb = x[b * 32:(b + 1) * 32]
            acc += dw * sum(q * xv for q, xv in zip(qs, xb))
        y.append(acc)
    return y


def ref_gemv_q4_k(W, xq8_1, M, K):
    """y[m] = sum_k dequant(W_q4_k)[m,k] * dequant(xq8_1)[k], f64 accumulation.

    W: bytes, M rows x K elements of Q4_K (row = K//256 * 144 bytes, K
    contiguous per row — the expert-slice layout of blk.N.ffn_*_exps).
    xq8_1: Q8_1 activation buffer for K elements.
    Returns a list of M floats.
    """
    if K % 256 != 0:
        raise ValueError("K must be a multiple of 256 (Q4_K super-block)")
    row_bytes = K // 256 * 144
    x = dequant_x_q8_1(xq8_1, K)
    y = []
    for m in range(M):
        w = dequant_q4_k_row(W[m * row_bytes:(m + 1) * row_bytes])
        y.append(sum(wv * xv for wv, xv in zip(w, x)))
    return y


def max_rel_err(got, want):
    """Max relative error |g-w|/max(|w|,1) over corresponding elements."""
    worst = 0.0
    for g, w in zip(got, want):
        denom = max(abs(w), 1.0)
        e = abs(g - w) / denom
        if e > worst:
            worst = e
    return worst
