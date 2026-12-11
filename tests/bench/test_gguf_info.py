#!/usr/bin/env python3
"""Unit tests for scripts/bench/gguf_info.py (minimal GGUF v3 reader).

Builds synthetic GGUF files in memory (stdlib struct only) so no model is
needed. Stdlib only, no GPU.
"""
import struct
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "bench"))

import gguf_info  # noqa: E402


# ---- minimal GGUF v3 writer (test fixture only) ----

def wstr(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def kv(key: str, gtype: int, value: bytes) -> bytes:
    return wstr(key) + struct.pack("<I", gtype) + value


def kv_u32(key: str, v: int) -> bytes:
    return kv(key, 4, struct.pack("<I", v))


def kv_u64(key: str, v: int) -> bytes:
    return kv(key, 10, struct.pack("<Q", v))


def kv_str(key: str, v: str) -> bytes:
    return kv(key, 8, wstr(v))


def tensor_info(name: str, gtype: int, dims) -> bytes:
    out = wstr(name)
    out += struct.pack("<I", len(dims))
    out += struct.pack("<" + "Q" * len(dims), *dims)
    out += struct.pack("<I", gtype)
    out += struct.pack("<Q", 0)  # offset (data section not present in fixture)
    return out


def build_gguf_file(metadata_entries, tensors):
    md = b"".join(metadata_entries)
    ti = b"".join(tensors)
    nk = len(metadata_entries)
    # header: magic, version u32, tensor_count u64, kv_count u64
    head = b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", len(tensors)) + struct.pack("<Q", nk)
    return head + md + ti


class GGUFReaderTest(unittest.TestCase):
    def test_header_and_metadata(self):
        data = build_gguf_file(
            [
                kv_str("general.architecture", "qwen4moe"),
                kv_str("general.name", "Qwen4-35B-A3B-UD-Q4_K_M"),
                kv_u32("qwen4moe.block_count", 48),
                kv_u64("qwen4moe.context_length", 1048576),
                kv_u32("general.file_type", 21),
            ],
            [],
        )
        g = gguf_info.parse_gguf(data)
        self.assertEqual(g.version, 3)
        self.assertEqual(g.metadata["general.architecture"], "qwen4moe")
        self.assertEqual(g.metadata["general.name"], "Qwen4-35B-A3B-UD-Q4_K_M")
        self.assertEqual(g.metadata["qwen4moe.block_count"], 48)
        self.assertEqual(g.metadata["general.file_type"], 21)
        self.assertEqual(g.tensors, [])

    def test_tensor_info(self):
        # F16 = 1, Q4_K = 12 (ggml_type enum)
        data = build_gguf_file(
            [kv_str("general.architecture", "qwen4moe")],
            [
                tensor_info("token_embd.weight", 1, [512, 64]),
                tensor_info("blk.0.attn_q_proj.weight", 1, [64, 64]),
                tensor_info("blk.0.ffn_gate_exps.weight", 12, [32, 4, 64]),
            ],
        )
        g = gguf_info.parse_gguf(data)
        self.assertEqual(len(g.tensors), 3)
        t = g.tensors[2]
        self.assertEqual(t.name, "blk.0.ffn_gate_exps.weight")
        self.assertEqual(t.gtype, 12)
        self.assertEqual(t.dims, [32, 4, 64])

    def test_tensor_nbytes(self):
        # F16: exact bytes.
        self.assertEqual(gguf_info.tensor_nbytes(1, [512, 64]), 512 * 64 * 2)
        # Q4_K: 144 bytes per 256-weight block, dims padded to block size.
        # 32*4*64 = 8192 weights -> 32 blocks -> 4608 bytes.
        self.assertEqual(gguf_info.tensor_nbytes(12, [32, 4, 64]), 4608)
        # Q4_K with dims not a multiple of 256 pads up.
        self.assertEqual(gguf_info.tensor_nbytes(12, [10, 1, 20]), 256 // 256 * 144)
        # Q8_0: 34 bytes per 32-weight block.
        self.assertEqual(gguf_info.tensor_nbytes(8, [32000, 64]), 32000 * 64 // 32 * 34)

    def test_rejects_bad_magic(self):
        with self.assertRaises(gguf_info.GGUFError):
            gguf_info.parse_gguf(b"NOPE" + b"\x00" * 32)

    def test_rejects_bad_version(self):
        head = b"GGUF" + struct.pack("<II", 99, 0) + struct.pack("<Q", 0)
        with self.assertRaises(gguf_info.GGUFError):
            gguf_info.parse_gguf(head)


class TypeTableTest(unittest.TestCase):
    def test_known_types(self):
        # (gtype, block_size, type_size) for the types UD-Q4_K_M actually uses.
        expected = {
            "F32": (0, 1, 4),
            "F16": (1, 1, 2),
            "Q4_0": (2, 32, 18),
            "Q5_0": (6, 32, 22),
            "Q8_0": (8, 32, 34),
            "Q4_K": (12, 256, 144),
            "Q5_K": (13, 256, 176),
            "Q6_K": (14, 256, 210),
            "BF16": (30, 1, 2),
        }
        for name, (gtype, blck, size) in expected.items():
            self.assertEqual(gguf_info.TYPE_BY_NAME.get(name), (gtype, blck, size), name)
            self.assertEqual(gguf_info.TYPE_BY_ID[gtype][0], name, name)
            self.assertEqual(gguf_info.block_size(gtype), blck, name)
            self.assertEqual(gguf_info.type_size(gtype), size, name)


if __name__ == "__main__":
    unittest.main()

class IQTypeTableTest(unittest.TestCase):
    """IQ block sizes mirror ggml-common.h static_asserts (QK_K=256)."""

    def test_iq4_xs_block_layout(self):
        self.assertEqual(gguf_info.block_size(23), 256)
        self.assertEqual(gguf_info.type_size(23), 136)  # 4.25 bpw
        self.assertEqual(gguf_info.tensor_nbytes(23, [256]), 136)
        self.assertEqual(gguf_info.tensor_nbytes(23, [512]), 272)

    def test_iq4_nl_block_layout(self):
        self.assertEqual(gguf_info.block_size(20), 32)
        self.assertEqual(gguf_info.type_size(20), 18)

    def test_other_iq_sizes(self):
        for gid, (bsz, tsz) in {
            16: (256, 66), 17: (256, 74), 18: (256, 98), 19: (256, 50),
            21: (256, 110), 22: (256, 82), 29: (256, 56),
        }.items():
            self.assertEqual(gguf_info.block_size(gid), bsz, gid)
            self.assertEqual(gguf_info.type_size(gid), tsz, gid)


class MergeSplitShardsTest(unittest.TestCase):
    """Split GGUF shards each list a subset of the tensor table."""

    def test_merge_disjoint_tensors(self):
        a = build_gguf_file([kv_str("general.architecture", "t")],
                            [tensor_info("blk.0.attn_q.weight", 1, [8, 8])])
        b = build_gguf_file([kv_str("general.architecture", "t")],
                            [tensor_info("blk.0.ffn_up.weight", 1, [8, 8])])
        m = gguf_info.merge_ggufs(gguf_info.parse_gguf(a), gguf_info.parse_gguf(b))
        names = sorted(t.name for t in m.tensors)
        self.assertEqual(names, ["blk.0.attn_q.weight", "blk.0.ffn_up.weight"])

    def test_merge_first_wins_on_overlap(self):
        a = build_gguf_file([kv_str("general.architecture", "t")],
                            [tensor_info("blk.0.attn_q.weight", 1, [8, 8])])
        b = build_gguf_file([kv_str("general.architecture", "t")],
                            [tensor_info("blk.0.attn_q.weight", 0, [8, 8])])
        m = gguf_info.merge_ggufs(gguf_info.parse_gguf(a), gguf_info.parse_gguf(b))
        self.assertEqual(len(m.tensors), 1)
        self.assertEqual(m.tensors[0].gtype, 1)  # shard 1 (first) wins


class PleLookupTest(unittest.TestCase):
    """per_layer_token_embd is a PLE lookup table, not a GEMV matrix."""

    def _model(self):
        tensors = [
            tensor_info("token_embd.weight", 13, [2048, 248320]),
            tensor_info("per_layer_token_embd.weight", 20, [128, 160003584]),
            tensor_info("output.weight", 8, [2048, 248320]),
            tensor_info("blk.0.attn_q.weight", 8, [2048, 2048]),
        ]
        return build_gguf_file(
            [kv_str("general.architecture", "qwen4exp"),
             kv_u32("qwen4exp.block_count", 1)], tensors)

    def test_hidden_dim_from_token_embd(self):
        import importlib.util
        from pathlib import Path
        root = Path(__file__).resolve().parents[2]
        spec = importlib.util.spec_from_file_location(
            "rl1", root / "scripts" / "bench" / "roofline.py")
        rl = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(rl)
        info = rl.analyze(gguf_info.parse_gguf(self._model()))
        self.assertEqual(info.embedding_bytes, 2048 * 176 // 256)

    def test_ple_table_excluded_from_active(self):
        import importlib.util
        from pathlib import Path
        root = Path(__file__).resolve().parents[2]
        spec = importlib.util.spec_from_file_location(
            "rl2", root / "scripts" / "bench" / "roofline.py")
        rl = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(rl)
        info = rl.analyze(gguf_info.parse_gguf(self._model()))
        # 11.5 GB of PLE must not land in any active bucket
        self.assertLess(info.active_bytes_per_token, 1 << 30)
