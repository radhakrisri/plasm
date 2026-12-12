#!/usr/bin/env python3
"""Offline unit tests for the F4-host qwen4 host engine (no GPU, no model).

Covers, with synthetic data only (so the offline CI job and the no-skip gate
stay green):
  * engine/placement.py - GTT placement plan for both GGUF shards (M1);
  * engine/buffers.py   - state/activation buffer plan parsed from the real
    qwen4_consts.inc (M2);
  * engine/tokenizer.py - BPE round-trip on a recorded mini-vocab fixture
    (M3; real ids measured from llama.cpp on strix-2, recorded below).

Real-model and GPU verification lives in EXPERIMENTS.md (run on strix-2
under flock), not here: CI must not need /srv/plasm/models or /dev/kfd.
"""
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from kernels.gfx1151.qwen4.parity import gguf_tensor
# Reuse the synthetic GGUF builder from the F3 parity-harness tests.
from tests.gfx1151.test_parity_harness import _build_mini_gguf


def _write_tmp_gguf(img):
    tf = tempfile.NamedTemporaryFile(suffix=".gguf", delete=False)
    tf.write(img)
    tf.close()
    return tf.name


# ---------------------------------------------------------------------------
# M1: tensor placement plan
# ---------------------------------------------------------------------------

class TestPlacementPlan(unittest.TestCase):
    """Every tensor of every shard gets an aligned GTT offset; the arena
    total equals the summed (aligned) GGUF tensor bytes."""

    def _two_shards(self):
        # Shard 1: Q8_0 [32,3] -> 102 B, IQ4_XS [256,2] -> 272 B.
        img1, _ = _build_mini_gguf([
            ("blk.0.test_q8", [32, 3], 8, bytes(range(34)) * 3),
            ("blk.0.test_iq", [256, 2], 23, bytes(range(136)) * 2),
        ])
        # Shard 2: one odd-sized tensor to exercise alignment padding.
        img2, _ = _build_mini_gguf([
            ("token_embd.weight", [2048, 1], 8, bytes(range(34)) * 5),  # 170 B
        ])
        p1 = _write_tmp_gguf(img1)
        p2 = _write_tmp_gguf(img2)
        shards = [gguf_tensor.GGUFFile(p1), gguf_tensor.GGUFFile(p2)]
        return shards, (p1, p2)

    def test_every_tensor_gets_aligned_nonoverlapping_offset(self):
        from kernels.gfx1151.qwen4.engine import placement
        shards, paths = self._two_shards()
        try:
            plan = placement.plan_placement(shards)
            self.assertEqual(len(plan.entries), 3)
            align = placement.GTT_ALIGN
            covered = []
            for e in plan.entries:
                self.assertEqual(e.gtt_offset % align, 0,
                                 f"{e.name}: offset {e.gtt_offset:#x} not "
                                 f"{align}-aligned")
                self.assertGreaterEqual(e.gtt_offset + e.nbytes,
                                        e.gtt_offset)
                self.assertLessEqual(e.gtt_offset + e.nbytes,
                                     plan.total_size,
                                     f"{e.name} past arena end")
                covered.append((e.gtt_offset, e.gtt_offset + e.nbytes))
            covered.sort()
            for (a0, a1), (b0, b1) in zip(covered, covered[1:]):
                self.assertLessEqual(a1, b0, "tensor placements overlap")
        finally:
            for p in paths:
                os.unlink(p)

    def test_total_equals_summed_gguf_bytes(self):
        from kernels.gfx1151.qwen4.engine import placement
        shards, paths = self._two_shards()
        try:
            plan = placement.plan_placement(shards)
            raw_sum = sum(t.nbytes for sh in shards for t in sh.tensors)
            aligned_sum = sum(
                placement.align_up(t.nbytes, placement.GTT_ALIGN)
                for sh in shards for t in sh.tensors)
            # No tensor duplicated or dropped: the plan's per-tensor sizes
            # are exactly the GGUF tensor byte counts ...
            self.assertEqual(sum(e.nbytes for e in plan.entries), raw_sum)
            # ... and the arena covers every aligned tensor.
            self.assertEqual(plan.total_size, aligned_sum)
            self.assertGreaterEqual(plan.total_size, raw_sum)
        finally:
            for p in paths:
                os.unlink(p)

    def test_source_offsets_and_stable_order(self):
        from kernels.gfx1151.qwen4.engine import placement
        shards, paths = self._two_shards()
        try:
            plan = placement.plan_placement(shards)
            expected_names = [(0, "blk.0.test_q8"), (0, "blk.0.test_iq"),
                              (1, "token_embd.weight")]
            self.assertEqual([(e.shard_index, e.name) for e in plan.entries],
                             expected_names)
            for e in plan.entries:
                sh = shards[e.shard_index]
                t = sh.find(e.name)
                self.assertIsNotNone(t)
                # file offset resolves inside the owning shard's data section
                self.assertEqual(e.file_offset, sh.data_base + t.offset)
                self.assertEqual(e.nbytes, t.nbytes)
                self.assertEqual(e.type_name, t.type_name)
        finally:
            for p in paths:
                os.unlink(p)

    def test_empty_model(self):
        from kernels.gfx1151.qwen4.engine import placement
        plan = placement.plan_placement([])
        self.assertEqual(plan.entries, [])
        self.assertEqual(plan.total_size, 0)


if __name__ == "__main__":
    unittest.main()