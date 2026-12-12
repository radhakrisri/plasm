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


def max_rel_err(got, want):
    """Max relative error |g-w|/max(|w|,1) over corresponding elements."""
    worst = 0.0
    for g, w in zip(got, want):
        denom = max(abs(w), 1.0)
        e = abs(g - w) / denom
        if e > worst:
            worst = e
    return worst


# ---------------------------------------------------------------------------
# Grouped RMSNorm (CPU mirror of the k_hc_norm / k_rmsnorm contract)
# ---------------------------------------------------------------------------

def ref_grouped_rmsnorm(x, w, dim, eps, n_groups):
    """out[g*dim+i] = x[g*dim+i] * rsq(sum_j x[g*dim+j]^2 / dim + eps) * w[...]

    Mirrors the gfx1201 k_hc_norm kernel contract ported to gfx1151
    (k_rmsnorm): each workgroup (group g) normalizes the `dim` contiguous
    elements of x at g*dim; the norm weight slice for group g starts at
    (g & 3) * dim (4 weight sets, as in Qwen4 hyper-connection norms).
    Accumulates in f64; x and w are lists of floats of length
    n_groups*dim and (g_max&3)*dim+dim respectively.
    """
    import math
    if len(x) < n_groups * dim:
        raise ValueError("x too short")
    out = []
    for g in range(n_groups):
        xs = x[g * dim:(g + 1) * dim]
        mean_sq = sum(v * v for v in xs) / dim
        scale = 1.0 / math.sqrt(mean_sq + eps)
        wbase = (g & 3) * dim
        ws = w[wbase:wbase + dim]
        out.extend(xs[i] * scale * ws[i] for i in range(dim))
    return out
