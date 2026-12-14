#!/usr/bin/env python3
"""Offline unit tests for the F3 parity harness itself (no GPU, no model).

Covers, with synthetic data only:
  * parity/gguf_tensor.py  - GGUF v3 header/KV/tensor-info parsing and
    tensor DATA extraction from a synthesized mini-GGUF;
  * parity/container.py    - container build/parse round-trip and layout
    invariants (256-aligned kernel, 4096-aligned segments);
  * parity/ref.py          - Q8_1 quantize/dequantize round-trip and a
    hand-computed reference GEMV micro-case.

Runs anywhere python3 exists (offline CI job included).
"""
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from kernels.gfx1151.qwen4.parity import container, gguf_tensor, ref


# ---------------------------------------------------------------------------
# Synthetic GGUF builder (minimal, v3, little-endian)
# ---------------------------------------------------------------------------

def _gguf_string(s):
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _build_mini_gguf(tensors):
    """Build a tiny GGUF v3 file.

    tensors: list of (name, dims, type_id, payload bytes).  The data section
    is placed at a 32-byte-aligned offset after the tensor-info table with
    deliberate slack so alignment handling is actually exercised.  Tensor
    dims are packed as u64 per the real GGUF v3 layout.  Returns
    (image_bytes, data_base).
    """
    align = 32
    out = bytearray()
    out += struct.pack("<II", gguf_tensor.GGUF_MAGIC, 3)
    out += struct.pack("<QQ", len(tensors), 1)  # tensor_count, kv_count

    # one KV: general.alignment = 32 (u32)
    out += _gguf_string("general.alignment")
    out += struct.pack("<II", 4, 32)  # type UINT32, value 32

    info_positions = []
    for name, dims, type_id, _payload in tensors:
        out += _gguf_string(name)
        out += struct.pack("<I", len(dims))
        out += struct.pack("<" + "Q" * len(dims), *dims)
        info_positions.append(len(out))
        out += struct.pack("<IQ", type_id, 0)  # offset field (patched below)

    # data section starts 32-aligned from here; add slack so a naive "data
    # starts right after the table" reader gets it wrong.
    pos = len(out)
    data_base = (pos + align - 1) // align * align
    pad = data_base - pos
    assert pad > 0, "test needs non-zero slack"
    out += b"\xAA" * pad

    offset = 0
    for i, (name, dims, type_id, payload) in enumerate(tensors):
        # patch this tensor's offset field (relative to data_base)
        struct.pack_into("<Q", out, info_positions[i] + 4, offset)
        out += payload
        offset += len(payload)
    return bytes(out), data_base


class TestGgufTensor(unittest.TestCase):
    def test_parse_and_extract(self):
        q8_payload = bytes(range(34)) * 3          # 3 Q8_0 blocks
        iq_payload = bytes(range(136)) * 2         # 2 IQ4_XS blocks
        img, data_base = _build_mini_gguf([
            ("blk.0.test_q8", [32, 3], 8, q8_payload),
            ("blk.0.test_iq", [256, 2], 23, iq_payload),
        ])
        with tempfile.NamedTemporaryFile(suffix=".gguf", delete=False) as tf:
            tf.write(img)
            path = tf.name
        try:
            g = gguf_tensor.GGUFFile(path)
            self.assertEqual(g.metadata["general.alignment"], 32)
            self.assertEqual(g.data_base % 32, 0)
            t0 = g.find("blk.0.test_q8")
            self.assertIsNotNone(t0)
            self.assertEqual(t0.type_name, "Q8_0")
            self.assertEqual(t0.dims, [32, 3])
            self.assertEqual(t0.nbytes, 102)
            self.assertEqual(g.tensor_bytes(t0), q8_payload)
            t1 = g.find("blk.0.test_iq")
            self.assertEqual(t1.type_name, "IQ4_XS")
            self.assertEqual(t1.nbytes, 272)
            self.assertEqual(g.tensor_bytes(t1), iq_payload)
            self.assertIsNone(g.find("nope"))
        finally:
            os.unlink(path)

    def test_data_base_is_aligned(self):
        # The data section must start at a 32-aligned file offset; a wrong
        # reader would slice garbage.  Verified implicitly by the exact
        # payload match above, asserted explicitly here.
        img, data_base = _build_mini_gguf([("t", [32], 8, bytes(34))])
        self.assertEqual(data_base % 32, 0)
        self.assertGreater(data_base, 64)   # non-trivial header

    def test_real_gguf_dim_encoding_is_u64(self):
        """GGUF v3 stores tensor dims as u64, not u32.

        Verified against the real Qwen4-35B-A3B-UD-Q4_K_M shards on the
        strix hosts: blk.0.ffn_gate_inp.weight has dims (2048, 256) encoded
        as two little-endian u64s.  A u32 reader desyncs the tensor-info
        table and dies with a bogus string length (MemoryError) partway
        through.  This test hand-builds spec-conformant bytes.
        """
        payload = bytes(range(34)) * 2  # two Q8_0 blocks
        out = bytearray()
        out += struct.pack("<II", gguf_tensor.GGUF_MAGIC, 3)
        out += struct.pack("<QQ", 1, 0)          # 1 tensor, 0 KV pairs
        name = b"blk.0.hand_built"
        out += struct.pack("<Q", len(name)) + name
        out += struct.pack("<I", 2)              # n_dims
        out += struct.pack("<QQ", 32, 2)         # dims as u64 (spec)
        out += struct.pack("<IQ", 8, 0)          # type Q8_0, offset 0
        pos = len(out)
        out += b"\xAA" * ((32 - pos % 32) % 32 or 32)
        out += payload
        with tempfile.NamedTemporaryFile(suffix=".gguf", delete=False) as tf:
            tf.write(bytes(out))
            path = tf.name
        try:
            g = gguf_tensor.GGUFFile(path)
            t = g.find("blk.0.hand_built")
            self.assertIsNotNone(t)
            self.assertEqual(t.dims, [32, 2])
            self.assertEqual(t.type_name, "Q8_0")
            self.assertEqual(g.tensor_bytes(t), payload)
        finally:
            os.unlink(path)


class TestContainer(unittest.TestCase):
    def test_roundtrip(self):
        seg0 = bytes(range(256))
        seg1 = b"\xAB" * 1000
        kern = bytearray(300)
        kern[0x100:0x104] = struct.pack("<I", 0xBFB00000)
        img = container.build_container(
            bytes(kern), [seg0, seg1],
            [container.seg_ref(0), container.seg_ref(1), 42],
            grid_x=64, block_x=32, lds_bytes=0, barrier=2,
            bench_bytes=12345, ndisp=3)
        hdr = container.parse_container(img)
        self.assertEqual(hdr["nseg"], 2)
        self.assertEqual(hdr["nka"], 3)
        self.assertEqual(hdr["grid_x"], 64)
        self.assertEqual(hdr["block_x"], 32)
        self.assertEqual(hdr["barrier"], 2)
        self.assertEqual(hdr["bench_bytes"], 12345)
        self.assertEqual(hdr["ndisp"], 3)
        self.assertEqual(hdr["kernel_off"] % 256, 0)
        for off, size in hdr["segs"]:
            self.assertEqual(off % 4096, 0)
        # payloads intact
        off0, size0 = hdr["segs"][0]
        self.assertEqual(img[off0:off0 + size0], seg0)
        off1, size1 = hdr["segs"][1]
        self.assertEqual(img[off1:off1 + size1], seg1)
        # kernel blob intact
        self.assertEqual(img[hdr["kernel_off"]:hdr["kernel_off"] + 300], bytes(kern))
        # kernarg slots intact (unpatched)
        ka = hdr["kernarg_off"]
        self.assertEqual(struct.unpack_from("<QQQ", img, ka),
                         (container.seg_ref(0), container.seg_ref(1), 42))

    def test_rejects_bad_magic(self):
        with self.assertRaises(container.ContainerError):
            container.parse_container(b"\x00" * 128)

    def test_rejects_oversized_kernel(self):
        with self.assertRaises(container.ContainerError):
            container.build_container(b"\x90" * 5000, [], [], 1, 32)


class TestRef(unittest.TestCase):
    def test_q8_1_roundtrip(self):
        vals = [0.5, -1.25, 0.0, 126.5, -127.0, 3.0] + [0.1] * 26
        q = ref.quantize_x_q8_1(vals)
        self.assertEqual(len(q), 40)
        back = ref.dequant_x_q8_1(q, len(vals))
        self.assertEqual(len(back), len(vals))
        # quantization error bounded by d/2 per element
        d, _s = struct.unpack_from("<ff", q, 0)
        for v, b in zip(vals, back):
            self.assertLessEqual(abs(v - b), d / 2 + 1e-6)

    def test_q8_1_zero_block(self):
        q = ref.quantize_x_q8_1([0.0] * 32)
        d, s = struct.unpack_from("<ff", q, 0)
        self.assertEqual(d, 0.0)
        self.assertEqual(s, 0.0)
        self.assertEqual(q[8:40], bytes(32))

    def test_ref_gemv_hand_computed(self):
        # One Q8_0 block: dw = 1.0 (f16 0x3C00), qw = [1,2,3,...] pattern.
        # x: one Q8_1 block with d = 1.0, s = 0, qx = all 1.
        # y = sum_k (dw*qw_k) * (d*qx_k) = 1.0 * sum(qw_k)
        import struct as st
        wblk = st.pack("<e", 1.0) + st.pack("<32b", *([1] * 32))
        self.assertEqual(len(wblk), 34)
        xblk = st.pack("<ff", 1.0, 0.0) + st.pack("<32b", *([1] * 32))
        y = ref.ref_gemv_q8_0(wblk, xblk, 1, 32)
        self.assertEqual(len(y), 1)
        self.assertAlmostEqual(y[0], 32.0, places=4)

        # Two rows: row stride must be 34 bytes.
        w2 = wblk + st.pack("<e", 2.0) + st.pack("<32b", *([1] * 32))
        y2 = ref.ref_gemv_q8_0(w2, xblk, 2, 32)
        self.assertAlmostEqual(y2[0], 32.0, places=4)
        self.assertAlmostEqual(y2[1], 64.0, places=4)

    def test_max_rel_err(self):
        self.assertEqual(ref.max_rel_err([1.0, 2.0], [1.0, 2.0]), 0.0)
        e = ref.max_rel_err([1.1], [1.0])
        self.assertAlmostEqual(e, 0.1, places=6)

    def test_max_rel_err_never_swallows_nan_or_inf(self):
        # NaN > worst is False, so a naive max silently ignored NaN outputs and
        # parity tests passed on all-NaN kernels (found by F3/F5b, 2026-12-14).
        import math
        for bad in (float("nan"), float("inf"), -float("inf")):
            e = ref.max_rel_err([1.0, bad, 2.0], [1.0, 1.0, 2.0])
            self.assertTrue(math.isinf(e) or math.isnan(e), (bad, e))
            self.assertFalse(e <= 1e-3)
        # a NaN in the reference is also an error, not a pass
        self.assertFalse(ref.max_rel_err([1.0], [float("nan")]) <= 1e-3)

    def test_max_rel_err_rejects_length_mismatch(self):
        # zip() truncation let a short output pass against a long reference
        with self.assertRaises(ValueError):
            ref.max_rel_err([1.0], [1.0, 2.0])


if __name__ == "__main__":
    unittest.main()
