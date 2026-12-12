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


# ---------------------------------------------------------------------------
# M2: buffer plan from qwen4_consts.inc
# ---------------------------------------------------------------------------

CONSTS_INC = (REPO_ROOT / "kernels/gfx1201/qwen4/qwen4_consts.inc")


class TestBufferPlan(unittest.TestCase):
    """State/activation buffer plan parsed from the real qwen4_consts.inc."""

    def test_defines_parsed_from_inc(self):
        from kernels.gfx1151.qwen4.engine import buffers
        d = buffers.parse_defines(str(CONSTS_INC))
        self.assertEqual(d["Q4_N_LAYER"], 40)
        self.assertEqual(d["Q4_N_EMBD"], 2048)
        self.assertEqual(d["Q4_HC_DIM"], 8192)
        self.assertEqual(d["Q4_N_VOCAB"], 248320)
        self.assertEqual(d["ST_TOTAL_SIZE"], 0x28000000)      # 640 MiB
        self.assertEqual(d["ST_GDN_STATE"], 0x00000000)
        self.assertEqual(d["ST_KV_K"], 0x1C000000)
        self.assertEqual(d["ST_KV_V"], 0x1EC00000)
        self.assertEqual(d["ACT_LOGITS"], 0x22400000)
        # arithmetic defines evaluate: Q4_PLE_HIST == (4 - 1) * 3
        self.assertEqual(d["Q4_PLE_HIST"], 9)

    def test_regions_nonoverlapping_within_state_bo(self):
        from kernels.gfx1151.qwen4.engine import buffers
        plan = buffers.plan_buffers(str(CONSTS_INC))
        regions = sorted(plan.regions, key=lambda r: r.offset)
        self.assertGreater(len(regions), 40)  # state + all activations
        prev_end = 0
        for r in regions:
            self.assertGreaterEqual(r.offset, prev_end,
                                    f"{r.name} overlaps previous region")
            self.assertGreater(r.size, 0, f"{r.name} has zero size")
            self.assertLessEqual(r.offset + r.size, plan.total_size,
                                 f"{r.name} past end of the state BO")
            prev_end = r.offset + r.size
        self.assertEqual(plan.total_size, 0x28000000)

    def test_state_sizes_derived_from_arch_consts(self):
        from kernels.gfx1151.qwen4.engine import buffers
        plan = buffers.plan_buffers(str(CONSTS_INC))
        reg = {r.name: r for r in plan.regions}
        d = plan.defines
        # 30 GDN layers (40 layers, every 4th is full attention), state
        # [32 v-heads][128][128] f32.
        n_gdn = d["Q4_N_LAYER"] - d["Q4_N_LAYER"] // 4
        self.assertEqual(n_gdn, 30)
        self.assertEqual(
            reg["ST_GDN_STATE"].size,
            n_gdn * d["Q4_SSM_N_V_HEADS"] * d["Q4_SSM_D_STATE"]
            * d["Q4_SSM_D_STATE"] * 4)
        # KV cache: 11 slots (10 trunk + 1 MTP) * 2048 seq * 2 kv-heads
        # * 256 head-dim * f32.
        kv = 11 * 2048 * 2 * 256 * 4
        self.assertEqual(reg["ST_KV_K"].size, kv)
        self.assertEqual(reg["ST_KV_V"].size, kv)
        # Logits: B=6 * vocab * f32, sized off the parsed Q4_N_VOCAB.
        self.assertEqual(reg["ACT_LOGITS"].size, 6 * d["Q4_N_VOCAB"] * 4)
        # GDN conv state: 30 layers * 3 * conv-dim(8192) * f32.
        self.assertEqual(reg["ST_GDN_CONV"].size, 30 * 3 * 8192 * 4)

    def test_activation_gaps_are_consistent(self):
        # Every activation must fit in the gap before the next region; the
        # .inc leaves slack (B=6 sizing), so a wrong size formula would
        # either overlap or blow past the BO.
        from kernels.gfx1151.qwen4.engine import buffers
        plan = buffers.plan_buffers(str(CONSTS_INC))
        act = [r for r in plan.regions if r.name.startswith("ACT_")]
        self.assertGreater(len(act), 25)
        by_off = sorted(plan.regions, key=lambda r: r.offset)
        for r, nxt in zip(by_off, by_off[1:]):
            self.assertLessEqual(r.size, nxt.offset - r.offset,
                                 f"{r.name} does not fit before {nxt.name}")


# ---------------------------------------------------------------------------
# M3: tokenizer (fixture ids measured with llama.cpp on strix-2, see E4)
# ---------------------------------------------------------------------------

from tests.gfx1151 import qwen4_tokenizer_fixture as fx


def _fixture_tokenizer():
    from kernels.gfx1151.qwen4.engine.tokenizer import Qwen4Tokenizer
    toks = [None] * (max(fx.TOKENS) + 1)
    for i, s in fx.TOKENS.items():
        toks[i] = s
    return Qwen4Tokenizer(toks, fx.MERGES)


class TestQwen4Tokenizer(unittest.TestCase):
    def test_encode_matches_llama_cpp_ids(self):
        tk = _fixture_tokenizer()
        for text, ids in fx.CASES:
            self.assertEqual(tk.encode(text), ids, f"encode({text!r})")

    def test_decode_roundtrip(self):
        tk = _fixture_tokenizer()
        for text, ids in fx.CASES:
            self.assertEqual(tk.decode(ids), text, f"decode({ids})")
            self.assertEqual(tk.decode(tk.encode(text)), text)

    def test_empty_input(self):
        tk = _fixture_tokenizer()
        self.assertEqual(tk.encode(""), [])
        self.assertEqual(tk.decode([]), "")

    def test_pretokenizer_qwen35_shapes(self):
        # Scanner semantics of the QWEN35 pretokenizer regex (on
        # metaspace-escaped text) incl. the backtracking corners.
        from kernels.gfx1151.qwen4.engine import tokenizer as T
        self.assertEqual(T.pretokenize("\u0120hello"), ["\u0120hello"])
        self.assertEqual(T.pretokenize("42"), ["4", "2"])  # one char per \p{N}
        self.assertEqual(T.pretokenize("I'm"), ["I", "'m"])  # contraction alt
        self.assertEqual(T.pretokenize("a!b"), ["a", "!b"])  # B: prefix '!' + letters
        self.assertEqual(T.pretokenize("hello,\u0120world!"),
                         ["hello", ",\u0120world", "!"])
        # E: whitespace run ending in newline(s)
        self.assertEqual(T.pretokenize("a \n\nb"), ["a", " \n\n", "b"])
        # F then D: the split-off run keeps all but its last space, and the
        # trailing space joins '!' via D's optional-space prefix.  Measured
        # against unicode_regex_split_custom_qwen35 (llama.cpp v1.1.1
        # src/unicode.cpp) and the raw regex via python 'regex' — see E5.
        self.assertEqual(T.pretokenize("a  !"), ["a", " ", " !"])


if __name__ == "__main__":
    unittest.main()