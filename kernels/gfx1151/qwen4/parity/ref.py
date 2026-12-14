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
import math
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
    WAVE32_QUANT_Q8_1 (q8_1_inline_r11.inc): d = amax * (1/127) [f32
    multiply, as the kernel does], q = clamp(rndne(x * (127/amax)), -127,
    127), s = d * sum(q).

    Authority for the arithmetic (coordinator directive, F4/M3):
    llama.cpp quantize_row_q8_1_ref (ggml/src/ggml-quants.c:299, pinned
    eval-qwen-llama container) computes d = amax/127, id = d ? 1/d : 0,
    qs = roundf(v*id), s = sum(qs)*d - the same semantics.  Deliberate
    plasm deviations: 40-byte blocks with f32 d/s instead of ggml's
    36-byte f16 d/s (plasm-internal layout, consumed by k_gemv_q8's
    40-byte stride), and an explicit +-127 clamp (ggml relies on
    |v| <= amax).  The GEMV dot consumes d*qs only (dequant_x_q8_1
    ignores s), so the s representation cannot change GEMV results.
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


# ---------------------------------------------------------------------------
# QK RMSNorm + partial NeoX RoPE + gate split + KV-cache store
# (CPU mirror of the k_qk_norm_rope contract)
# ---------------------------------------------------------------------------

def ref_rmsnorm_row(x, w, eps):
    """out[i] = x[i] * rsq(sum_j x[j]^2 / n + eps) * w[i], f64 accumulation.

    Single-row RMSNorm over `n = len(x)` contiguous elements with a full
    (unsliced) weight vector `w` of the same length - the per-head norm done
    by k_qk_norm_rope (as opposed to ref_grouped_rmsnorm's (g&3) weight
    slicing for the hyper-connection norms).
    """
    import math
    n = len(x)
    if len(w) < n:
        raise ValueError("w too short")
    mean_sq = sum(v * v for v in x) / n
    scale = 1.0 / math.sqrt(mean_sq + eps)
    return [x[i] * scale * w[i] for i in range(n)]


def ref_partial_rope(y, pos, log2_theta, head_dim, rope_half):
    """NeoX partial RoPE on the first 2*rope_half dims of `y` (length head_dim).

    Mirrors k_qk_norm_rope's angle formula exactly:
        angle_i = pos * 2**((-i / rope_half) * log2_theta)   [radians]
               = pos * theta**(-i / rope_half)
    with pair (i, i + rope_half) for i in 0..rope_half-1:
        out[i]           = y[i]*cos(angle)       - y[i+half]*sin(angle)
        out[i + rope_half] = y[i]*sin(angle) + y[i+half]*cos(angle)
    Dims >= 2*rope_half pass through untouched.  `log2_theta` is the SAME f32
    value handed to the kernel in the kernarg (f32(math.log2(theta))), so the
    reference and the kernel agree on the frequency by construction; only f32
    vs f64 arithmetic and the v_exp/v_cos/v_sin approximations differ.
    Accumulates in f64.
    """
    import math
    if len(y) < head_dim:
        raise ValueError("y too short")
    out = list(y[:head_dim])
    for i in range(rope_half):
        angle = pos * (2.0 ** ((-i / rope_half) * log2_theta))
        c = math.cos(angle)
        s = math.sin(angle)
        x0 = y[i]
        x1 = y[i + rope_half]
        out[i] = x0 * c - x1 * s
        out[i + rope_half] = x0 * s + x1 * c
    return out


def ref_qk_norm_rope(qcur_full, k_in, v_in, q_norm, k_norm, pos,
                     eps=1e-6, log2_theta=None, theta=1e7,
                     n_q_heads=16, n_kv_heads=2, head_dim=256,
                     rope_half=32):
    """Full k_qk_norm_rope contract (B=1), CPU mirror, f64 accumulation.

    Layout (matches the kernel header):
      qcur_full: n_q_heads * 2 * head_dim floats.  Per head h the 512 floats
        are [Q(0..255), gate(256..511)] - the kernel splits them back out.
      k_in, v_in: n_kv_heads * head_dim floats each.
      q_norm, k_norm: head_dim floats each (real attn_q/attn_k_norm weights).
      pos: int token position = the KV-cache row written.

    Per Q head h:
      gate_out[h, :] = qcur_full[h, head_dim:]        (gate passes through)
      Q_out[h, :]    = partial_rope(rmsnorm(qcur_full[h, :head_dim], q_norm))
    Per KV head kvh:
      v_cache[kvh, :] = v_in[kvh, :]                  (V copies to cache)
      k_cache[kvh, :] = partial_rope(rmsnorm(k_in[kvh, :], k_norm))

    Returns (q_out, gate_out, k_cache, v_cache); q_out/gate_out are
    n_q_heads*head_dim floats, k_cache/v_cache are n_kv_heads*head_dim floats
    (the single [pos] row).
    """
    if log2_theta is None:
        import math
        log2_theta = f32(math.log2(theta))
    q_out, gate_out = [], []
    for h in range(n_q_heads):
        row = qcur_full[h * 2 * head_dim:(h + 1) * 2 * head_dim]
        if len(row) < 2 * head_dim:
            raise ValueError("qcur_full too short")
        q, gate = row[:head_dim], row[head_dim:]
        gate_out.extend(gate)
        normed = ref_rmsnorm_row(q, q_norm, eps)
        q_out.extend(ref_partial_rope(normed, pos, log2_theta,
                                      head_dim, rope_half))
    k_cache, v_cache = [], []
    for kvh in range(n_kv_heads):
        krow = k_in[kvh * head_dim:(kvh + 1) * head_dim]
        vrow = v_in[kvh * head_dim:(kvh + 1) * head_dim]
        if len(krow) < head_dim or len(vrow) < head_dim:
            raise ValueError("k_in/v_in too short")
        v_cache.extend(vrow)
        normed = ref_rmsnorm_row(krow, k_norm, eps)
        k_cache.extend(ref_partial_rope(normed, pos, log2_theta,
                                        head_dim, rope_half))
    return q_out, gate_out, k_cache, v_cache


# ---------------------------------------------------------------------------
# Gated DeltaNet 128x128 step (CPU mirror of gfx1201 k_delta128, f64)
# ---------------------------------------------------------------------------

def _sigmoid(x):
    if x >= 0.0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def _softplus(x):
    # numerically stable log(1 + exp(x))
    if x > 30.0:
        return x
    return math.log1p(math.exp(x))


def gdn_k_head_map(n_v_heads=32, n_k_heads=16):
    """Gated DeltaNet value-head -> q/k-head mapping: k_head(hv) = hv % H_k.

    Authority: llama.cpp ggml-cpu/ops.cpp ggml_compute_forward_gated_delta_net
    (iq1 = iv1 % neq1; ik1 = iv1 % nek1), checked in the pinned
    eval-qwen-llama container - NOT the stale `hv >> 1` in gfx1201
    verify_unit.py and NOT the kernel comment.  When the reference and an
    upstream kernel disagree, llama.cpp/ggml decides.
    """
    return [hv % n_k_heads for hv in range(n_v_heads)]


def ref_gdn_step_prenorm(q, k, v, beta, alpha, dt_bias, ssm_a, S,
                         eps=1e-6):
    """One Gated DeltaNet step for ONE head, PRE-NORM output.

    Same math as ref_gdn_step steps 1-4, stopping before the RMSNorm +
    sigmoid-gate of step 5.  This is exactly the contract of
    kernels/gfx1201/qwen4/kernels/k_delta128_b4_fast.asm (F4 b4_fast):
    it overwrites v with the f32 pre-norm out IN PLACE (qkv_conv
    +t*32768 +16384 +hv*512 +j*4) and checkpoints the state to its
    S_out[t] slot; a separate k_gdn_norm_gate_q8 dispatch applies step 5
    and Q8_1-quantizes (that kernel, not this one, produces gdn_out).

    Args (all plain Python floats/lists, f64 accumulation):
      q, k, v  : 128 floats each (this head's projections)
      beta, alpha, dt_bias, ssm_a : floats (this head's scalars)
      S        : flat 128*128 floats, row-major S[i*128 + j] (state in)

    Returns (out_prenorm, S_new): out_prenorm 128 floats, S_new the flat
    updated state.
    """
    n = 128
    if len(q) < n or len(k) < n or len(v) < n:
        raise ValueError("q/k/v too short")
    if len(S) < n * n:
        raise ValueError("S too short")
    inv_sq = 1.0 / math.sqrt(float(n))
    qn = [x / math.sqrt(sum(t * t for t in q) + eps) * inv_sq for x in q]
    kn = [x / math.sqrt(sum(t * t for t in k) + eps) for x in k]
    g = math.exp(ssm_a * _softplus(alpha + dt_bias))
    b = _sigmoid(beta)
    # decay + kv_mem + delta (column j of S)
    S_new = [0.0] * (n * n)
    delta = [0.0] * n
    for j in range(n):
        kv_mem = 0.0
        for i in range(n):
            S_new[i * n + j] = S[i * n + j] * g
            kv_mem += S_new[i * n + j] * kn[i]
        delta[j] = (v[j] - kv_mem) * b
    # rank-1 update, then read out with qn
    out = [0.0] * n
    for i in range(n):
        kd = kn[i]
        for j in range(n):
            S_new[i * n + j] += kd * delta[j]
    for j in range(n):
        acc = 0.0
        for i in range(n):
            acc += S_new[i * n + j] * qn[i]
        out[j] = acc
    return out, S_new


def ref_gdn_step(q, k, v, z, beta, alpha, dt_bias, ssm_a, ssm_norm, S,
                 eps=1e-6):
    """One Gated DeltaNet step for ONE head; CPU mirror of k_delta128.

    Mirrors the gfx1201 kernel contract (kernels/gfx1201/qwen4/kernels/
    k_delta128.asm header) and the S=0 degenerate math of gfx1201
    verify_unit.py exactly: steps 1-4 are ref_gdn_step_prenorm (qn/kn,
    g/b, decay + kv_mem + delta, rank-1 update, out = S' . qn); step 5
    then normalizes and gates:

      5. out[j] *= rsq(mean(out^2) + eps) * ssm_norm[j] * sigmoid(z[j])

    Args (all plain Python floats/lists, f64 accumulation):
      q, k, v, z : 128 floats each (this head's projections)
      beta, alpha, dt_bias, ssm_a : floats (this head's scalars)
      ssm_norm   : 128 floats
      S          : flat 128*128 floats, row-major S[i*128 + j] (state in)

    Returns (out, S_new): out is 128 floats (post-norm+gate), S_new the
    flat updated state.
    """
    n = 128
    if len(q) < n or len(k) < n or len(v) < n or len(z) < n:
        raise ValueError("q/k/v/z too short")
    if len(ssm_norm) < n or len(S) < n * n:
        raise ValueError("ssm_norm/S too short")
    out, S_new = ref_gdn_step_prenorm(q, k, v, beta, alpha, dt_bias,
                                      ssm_a, S, eps=eps)
    inv_r = 1.0 / math.sqrt(sum(t * t for t in out) / n + eps)
    return ([out[j] * inv_r * ssm_norm[j] * _sigmoid(z[j]) for j in range(n)],
            S_new)
