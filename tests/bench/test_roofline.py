#!/usr/bin/env python3
"""Unit tests for scripts/bench/roofline.py: active bytes/token for a MoE
GGUF and the decode ceiling arithmetic. Stdlib only, no GPU.
"""
import struct
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "bench"))
sys.path.insert(0, str(REPO_ROOT / "tests" / "bench"))

import gguf_info  # noqa: E402

# scripts/bench/roofline.py must not shadow (or be shadowed by) the S5
# scripts/gfx1151/roofline.py when both test packages run in one process,
# so load it under a unique module name.
import importlib.util  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "s3_bench_roofline", REPO_ROOT / "scripts" / "bench" / "roofline.py"
)
roofline = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(roofline)
from test_gguf_info import (  # noqa: E402
    build_gguf_file,
    kv_str,
    kv_u32,
    kv_u64,
    tensor_info,
    wstr,
)


def synthetic_model():
    """Tiny MoE: 2 layers, 4 experts, hidden 64, ffn 32.

    Tensors (name, gtype, dims):
      token_embd.weight            F16  [512, 64]     65536 B
      blk.{0,1}.attn_q_proj.weight F16  [64, 64]       8192 B  (x2 layers x4)
      blk.{0,1}.attn_k_proj.weight F16  [64, 64]
      blk.{0,1}.attn_v_proj.weight F16  [64, 64]
      blk.{0,1}.attn_output.weight F16  [64, 64]
      blk.{0,1}.attn_norm.weight   F32  [64]            256 B  (x2)
      blk.{0,1}.ffn_norm.weight    F32  [64]            256 B  (x2)
      blk.{0,1}.ffn_gate_exps.w    Q4_K [32, 4, 64]    4608 B
      blk.{0,1}.ffn_up_exps.w      Q4_K [32, 4, 64]    4608 B
      blk.{0,1}.ffn_down_exps.w    Q4_K [64, 4, 32]    4608 B
      output.weight                F16  [512, 64]     65536 B
    """
    tensors = [tensor_info("token_embd.weight", 1, [512, 64])]
    for i in range(2):
        tensors += [
            tensor_info(f"blk.{i}.attn_q_proj.weight", 1, [64, 64]),
            tensor_info(f"blk.{i}.attn_k_proj.weight", 1, [64, 64]),
            tensor_info(f"blk.{i}.attn_v_proj.weight", 1, [64, 64]),
            tensor_info(f"blk.{i}.attn_output.weight", 1, [64, 64]),
            tensor_info(f"blk.{i}.attn_norm.weight", 0, [64]),
            tensor_info(f"blk.{i}.ffn_norm.weight", 0, [64]),
            tensor_info(f"blk.{i}.ffn_gate_exps.weight", 12, [32, 4, 64]),
            tensor_info(f"blk.{i}.ffn_up_exps.weight", 12, [32, 4, 64]),
            tensor_info(f"blk.{i}.ffn_down_exps.weight", 12, [64, 4, 32]),
        ]
    tensors.append(tensor_info("output.weight", 1, [512, 64]))
    metadata = [
        kv_str("general.architecture", "qwen4moe"),
        kv_u32("qwen4moe.block_count", 2),
        kv_u32("qwen4moe.expert_used_count", 2),  # 2 of 4 experts active
    ]
    return build_gguf_file(metadata, tensors)


class ActiveBytesTest(unittest.TestCase):
    def setUp(self):
        self.g = gguf_info.parse_gguf(synthetic_model())

    def test_expert_geometry_inferred(self):
        info = roofline.analyze(self.g)
        self.assertEqual(info.n_layers, 2)
        self.assertEqual(info.n_experts, 4)
        self.assertEqual(info.n_experts_active, 2)

    def test_active_bytes_breakdown(self):
        info = roofline.analyze(self.g)
        # per layer: 4 attn F16 [64,64] = 32768; 2 norms F32[64] = 512
        # experts per layer: 3 * 4608 = 13824 total; active 2/4 -> 6912
        attn = 2 * (32768 + 512)
        experts_active = 2 * 6912
        # embeddings: one row only (lookup), hidden=64, F16 -> 128 B
        embeddings = 64 * 2
        # output head: full GEMV 65536 B
        output = 65536
        self.assertEqual(info.attn_bytes, attn)
        self.assertEqual(info.experts_active_bytes, experts_active)
        self.assertEqual(info.embedding_bytes, embeddings)
        self.assertEqual(info.output_bytes, output)
        self.assertEqual(
            info.active_bytes_per_token,
            attn + experts_active + embeddings + output,
        )

    def test_total_model_bytes(self):
        info = roofline.analyze(self.g)
        per_layer = 32768 + 512 + 3 * 4608
        expected = 65536 + 2 * per_layer + 65536
        self.assertEqual(info.total_bytes, expected)

    def test_decode_ceiling(self):
        # 200 GB/s over 1 GB per token = 200 tok/s; units are plain bytes.
        self.assertAlmostEqual(roofline.decode_ceiling_tps(200e9, 1e9), 200.0)
        # GiB-based input handled explicitly (same ratio, GiB cancels).
        self.assertAlmostEqual(
            roofline.decode_ceiling_tps(200 * 2**30, 2**30), 200.0
        )


class TiedEmbeddingTest(unittest.TestCase):
    def test_tied_output_counts_one_row(self):
        # No output.weight: token_embd is tied; output should cost one row.
        tensors = [tensor_info("token_embd.weight", 1, [512, 64])]
        for i in range(1):
            tensors += [
                tensor_info(f"blk.{i}.attn_q_proj.weight", 1, [64, 64]),
            ]
        data = build_gguf_file(
            [kv_str("general.architecture", "qwen4moe"), kv_u32("qwen4moe.block_count", 1)],
            tensors,
        )
        info = roofline.analyze(gguf_info.parse_gguf(data))
        self.assertEqual(info.output_bytes, 64 * 2)


class SharedExpertTest(unittest.TestCase):
    def test_shared_experts_counted_active(self):
        tensors = [
            tensor_info("token_embd.weight", 1, [64, 64]),
            tensor_info("blk.0.attn_q_proj.weight", 1, [64, 64]),
            tensor_info("blk.0.ffn_gate_exps.weight", 12, [32, 4, 64]),
            tensor_info("blk.0.ffn_gate_shouted.weight", 12, [32, 64]),
            tensor_info("blk.0.ffn_norm.weight", 0, [64]),
        ]
        data = build_gguf_file(
            [
                kv_str("general.architecture", "qwen4moe"),
                kv_u32("qwen4moe.block_count", 1),
                kv_u32("qwen4moe.expert_used_count", 2),
            ],
            tensors,
        )
        info = roofline.analyze(gguf_info.parse_gguf(data))
        self.assertEqual(info.n_experts, 4)
        self.assertEqual(info.n_experts_active, 2)
        gate_shared = 32 * 64 // 256 * 144  # 2048 weights -> 8 blocks -> 1152 B
        self.assertEqual(gate_shared, 1152)
        self.assertEqual(info.shared_bytes, 1152)


if __name__ == "__main__":
    unittest.main()

def _make_info(n_experts=256, n_active=8):
    """Synthetic ModelInfo with a plausible MoE split for unit tests."""
    experts_total = 256 * 1024 * 1024  # routed expert bytes, all layers
    return roofline.ModelInfo(
        arch="synthetic",
        n_layers=40,
        n_experts=n_experts,
        n_experts_active=n_active,
        attn_bytes=200 * 1024 * 1024,
        experts_total_bytes=experts_total,
        experts_active_bytes=experts_total * n_active // n_experts,
        shared_bytes=50 * 1024 * 1024,
        embedding_bytes=128,
        output_bytes=64 * 1024,
        other_bytes=1024,
        total_bytes=experts_total + 400 * 1024 * 1024,
    )


class TestBatchUnion(unittest.TestCase):
    """MoE expert-union batch model, mirroring scripts/gfx1151/roofline.py."""

    def test_expected_distinct_experts_single_token(self):
        self.assertEqual(roofline.expected_distinct_experts(256, 8, 1), 8)

    def test_expected_distinct_experts_b8(self):
        # E = N * (1 - (1 - K/N)^B); N=256, K=8, B=8 -> ~57.4
        e = roofline.expected_distinct_experts(256, 8, 8)
        self.assertAlmostEqual(e, 57.4, delta=0.5)

    def test_expected_distinct_experts_monotonic_bounded(self):
        prev = 8
        for b in range(2, 64):
            e = roofline.expected_distinct_experts(256, 8, b)
            self.assertGreaterEqual(e, prev)
            self.assertLessEqual(e, 256)
            prev = e

    def test_step_bytes_batch1_equals_active(self):
        info = _make_info(n_experts=256, n_active=8)
        self.assertEqual(
            roofline.step_active_bytes(info, batch=1),
            info.active_bytes_per_token,
        )

    def test_step_bytes_full_overlap_scales_linearly(self):
        info = _make_info(n_experts=256, n_active=8)
        b1 = roofline.step_active_bytes(info, batch=1, overlap=0.0)
        b8 = roofline.step_active_bytes(info, batch=8, overlap=0.0)
        self.assertEqual(b1, b8)

    def test_step_bytes_independent_union_larger_than_single(self):
        info = _make_info(n_experts=256, n_active=8)
        b8 = roofline.step_active_bytes(info, batch=8, overlap=1.0)
        self.assertGreater(b8, info.active_bytes_per_token)
        self.assertLess(b8, 8 * info.active_bytes_per_token)

    def test_batch_ceiling_sublinear(self):
        info = _make_info(n_experts=256, n_active=8)
        bw = 224.29e9
        c1 = roofline.batch_ceiling_tps(bw, info, batch=1)
        c8 = roofline.batch_ceiling_tps(bw, info, batch=8, overlap=1.0)
        self.assertGreater(c8, c1)
        self.assertLess(c8, 8 * c1)
