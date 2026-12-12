#!/usr/bin/env python3
"""Offline unit tests for the F4-host qwen4 host engine (no GPU, no model).

Covers, with synthetic data only (so the offline CI job and the no-skip gate
stay green):
  * engine/placement.py - GTT placement plan for both GGUF shards (M1);
  * engine/buffers.py   - state/activation buffer plan parsed from the real
    qwen4_consts.inc (M2);
  * engine/tokenizer.py - BPE round-trip on a recorded mini-vocab fixture
    (M3; real ids measured from llama.cpp on strix-2, recorded below).

Real-model and GPU verification lives in experiments/f4h.md (run on strix-2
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


# ---------------------------------------------------------------------------
# M4: dispatch graph derived from the gfx1201 reference (main.asm)
#
# The graph is DERIVED from kernels/gfx1201/qwen4/main.asm line-by-line by
# engine/graph.py — never from planning notes.  Issue #10's note said 1158
# dispatches/token ("1 prologue + 30 GDN*28 + 10 attn*30 + 8 PLE + 9 epilogue");
# a mechanical recount of the source gives PLE=7, not 8, hence 1157.  The
# counting script output is recorded in experiments/f4h.md (E6).
# ---------------------------------------------------------------------------

GRAPH_TOTAL = 1157
GRAPH_PHASE_COUNTS = {
    "prologue": 1,            # INIT_HC
    "ple": 7,                 # layer il==1 only: 2 gemv_bf16 + 5 ENQ
    "layer_pre": 40 * 5,      # run_hc_mix(260) x40
    "gdn": 30 * 5,            # il%4!=3: 2 gemv_q4_0 + gemv_q8 + 2 ENQ
    "attn": 10 * 7,           # il%4==3: 4 gemv_q4_0 + quant + 2 ENQ
    "layer_post": 40 * 18,    # HC_COMBINE + run_hc_mix(5) + 12 more
    "epilogue": 9,            # COPY_F32 + run_hc_mix(256) + LM + 2 argmax
}


class TestDispatchGraph(unittest.TestCase):
    """engine/graph.py mirrors main.asm dispatch-for-dispatch (B=1)."""

    @classmethod
    def setUpClass(cls):
        from kernels.gfx1151.qwen4.engine import graph as G
        cls.G = G
        cls.sites = G.build_graph()

    def _tuples(self, phase=None, name=None, occ=None):
        out = [s for s in self.sites
               if (phase is None or s.phase == phase)
               and (name is None or s.name == name)]
        if occ is not None:
            out = [out[occ]]
        return [(s.grid_x, s.block_x, s.lds, s.barrier) for s in out]

    def test_total_sites(self):
        self.assertEqual(len(self.sites), GRAPH_TOTAL)

    def test_phase_counts(self):
        from collections import Counter
        counts = Counter(s.phase for s in self.sites)
        self.assertEqual(dict(counts), GRAPH_PHASE_COUNTS)

    def test_layer_site_counts(self):
        # GDN layer (il%4!=3): 5 pre + 5 gdn + 18 post = 28
        # attn layer (il%4==3): 5 pre + 7 attn + 18 post = 30
        # il==1 (PLE layer) adds 7 more.
        by_il = {}
        for s in self.sites:
            if s.il >= 0:
                by_il.setdefault(s.il, []).append(s)
        self.assertEqual(sorted(by_il), list(range(40)))
        for il, sites in by_il.items():
            # GDN layer = 5 pre + 5 gdn + 18 post = 28; the attn mixer is 7
            # sites (+2); il==1 adds the 7-site PLE block.
            want = 28 + (2 if il % 4 == 3 else 0) + (7 if il == 1 else 0)
            self.assertEqual(len(sites), want, f"il={il}")

    def test_mixer_alternation_and_ple(self):
        phases_by_il = {}
        for s in self.sites:
            if s.il >= 0:
                phases_by_il.setdefault(s.il, set()).add(s.phase)
        for il, ph in phases_by_il.items():
            want_mixer = "attn" if il % 4 == 3 else "gdn"
            self.assertIn(want_mixer, ph, f"il={il}")
            self.assertNotIn("attn" if want_mixer == "gdn" else "gdn", ph)
            if il == 1:
                self.assertIn("ple", ph)
            else:
                self.assertNotIn("ple", ph)

    def test_prologue_epilogue_shapes(self):
        # INIT_HC: broadcast emb -> ACT_RES_HC[0..3] (main.asm ENQ, barrier 2=SYS)
        self.assertEqual(self._tuples("prologue", "INIT_HC"), [(2048, 256, 0, 2)])
        # Last dispatch of the token: ARGMAX_S2 (256, 256, 2048, 1)
        self.assertEqual(self.sites[-1].name, "ARGMAX_S2")
        self.assertEqual(self._tuples("epilogue", "ARGMAX_S2"), [(256, 256, 2048, 1)])
        self.assertEqual(self._tuples("epilogue", "ARGMAX_S1"), [(65536, 256, 2048, 1)])
        self.assertEqual(self._tuples("epilogue", "COPY_F32"), [(2048, 256, 0, 1)])

    def test_known_site_shapes(self):
        # (phase, name, occurrence-within-phase+name) -> (grid, block, lds, barrier)
        # Every value read off main.asm; grids follow the helper formulas
        # (gemv_q4_0: M*8, gemv_q8: M*16, gemv_f32/bf16: M*32, quant: K).
        want = {
            # PLE (il==1)
            ("ple", "GEMV_BF16", 0): (262144, 32, 0, 1),   # ple_key M=Q4_HC_DIM
            ("ple", "GEMV_BF16", 1): (65536, 32, 0, 0),    # ple_val M=Q4_N_EMBD
            ("ple", "HC_NORM", 0): (1024, 256, 1024, 1),
            ("ple", "HC_NORM", 1): (1024, 256, 1024, 0),
            ("ple", "PLE_GATE", 0): (1024, 256, 1024, 1),
            ("ple", "HC_NORM", 2): (1024, 256, 1024, 1),
            ("ple", "PLE_CONV_ADD", 0): (8192, 256, 0, 1),
            # layer_pre = run_hc_mix(260)
            ("layer_pre", "HC_NORM", 0): (1024, 256, 1024, 1),
            ("layer_pre", "GEMV_Q8", 0): (4160, 32, 0, 1),    # down M=260
            ("layer_pre", "SCALE_SILU", 0): (256, 256, 0, 1),
            ("layer_pre", "GEMV_Q8", 1): (131072, 32, 0, 1),  # up M=Q4_HC_DIM
            ("layer_pre", "HC_PRE_MIX", 0): (2048, 256, 0, 1),
            # GDN mixer
            ("gdn", "GEMV_Q4_0", 0): (98304, 32, 0, 1),    # QKVZ M=12288
            ("gdn", "GEMV_Q8", 0): (1024, 32, 0, 0),       # BA M=64
            ("gdn", "CONV4_SILU", 0): (8192, 256, 0, 1),
            ("gdn", "DELTA128", 0): (4096, 128, 2048, 1),
            ("gdn", "GEMV_Q4_0", 1): (16384, 32, 0, 1),    # out M=Q4_N_EMBD
            # full-attn mixer
            ("attn", "GEMV_Q4_0", 0): (65536, 32, 0, 1),   # Q M=8192
            ("attn", "GEMV_Q4_0", 1): (4096, 32, 0, 0),    # K M=512
            ("attn", "GEMV_Q4_0", 2): (4096, 32, 0, 0),    # V M=512
            ("attn", "QK_NORM_ROPE", 0): (4608, 256, 1024, 1),
            ("attn", "GQA_GATE_FAST", 0): (512, 32, 0, 1),
            ("attn", "QUANT_Q8_1", 0): (4096, 32, 0, 1),
            ("attn", "GEMV_Q4_0", 3): (16384, 32, 0, 1),   # out M=Q4_N_EMBD
            # layer_post
            ("layer_post", "HC_COMBINE", 0): (8192, 256, 0, 1),
            ("layer_post", "GEMV_BF16", 0): (8192, 32, 0, 1),   # router M=256
            ("layer_post", "GEMV_Q4_0", 0): (4096, 32, 0, 0),   # shexp gate M=512
            ("layer_post", "GEMV_Q4_0", 1): (4096, 32, 0, 0),   # shexp up M=512
            ("layer_post", "GEMV_F32", 0): (32, 32, 0, 0),      # shexp gate M=1
            ("layer_post", "MOE_ROUTER", 0): (256, 256, 3072, 1),
            ("layer_post", "SWIGLU", 0): (512, 256, 0, 0),
            ("layer_post", "MOE_Q4K", 0): (131072, 32, 0, 1),  # gate experts
            ("layer_post", "MOE_Q4K", 1): (131072, 32, 0, 0),  # up experts
            ("layer_post", "GEMV_Q4_0", 2): (16384, 32, 0, 0), # shexp down M=2048
            ("layer_post", "SWIGLU", 1): (4096, 256, 0, 1),
            ("layer_post", "MOE_Q4K", 2): (65536, 32, 0, 1),   # down reduce
            ("layer_post", "HC_COMBINE", 1): (8192, 256, 0, 1),
            # epilogue
            ("epilogue", "GEMV_Q8", 0): (4096, 32, 0, 1),      # down M=256
            ("epilogue", "GEMV_Q4_0", 0): (1986560, 32, 0, 1),  # LM head
        }
        for (phase, name, occ), expected in want.items():
            got = self._tuples(phase, name, occ)
            self.assertEqual(got, [expected], f"{phase}/{name}[{occ}]")

    def test_moe_kernel_name_count(self):
        # run_moe_by_type switches kernel by runtime quant type; for the
        # Q4_K_M model that is MOE_Q4K — 3 per layer x 40 = 120.
        self.assertEqual(len(self._tuples(None, "MOE_Q4K")), 120)

    def test_sane_geometry(self):
        for s in self.sites:
            self.assertGreater(s.grid_x, 0, s)
            self.assertIn(s.block_x, (32, 128, 256), s)
            self.assertIn(s.lds, (0, 1024, 2048, 3072), s)
            self.assertIn(s.barrier, (0, 1, 2), s)
            self.assertGreaterEqual(s.seq, 0)
            # kfd_enqueue computes num_wg = grid_x / block_x with a hardware
            # div: grid must be a nonzero multiple of block.
            self.assertGreaterEqual(s.grid_x, s.block_x, s)
            self.assertEqual(s.grid_x % s.block_x, 0, s)
        self.assertEqual([s.seq for s in self.sites], list(range(GRAPH_TOTAL)))

    def test_csv_roundtrip(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "graph.csv")
            self.G.write_csv(self.sites, p)
            back = self.G.read_csv(p)
        self.assertEqual(len(back), len(self.sites))
        for a, b in zip(back, self.sites):
            self.assertEqual((a.seq, a.name, a.grid_x, a.block_x,
                              a.lds, a.barrier, a.phase, a.il),
                             (b.seq, b.name, b.grid_x, b.block_x,
                              b.lds, b.barrier, b.phase, b.il))

    def test_bin_roundtrip(self):
        # The stub_runner binary format must round-trip the geometry the
        # GPU runner actually consumes (grid/block/lds/barrier).
        import struct
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "graph.bin")
            self.G.write_bin(self.sites, p)
            with open(p, "rb") as f:
                raw = f.read()
            magic, n = struct.unpack_from("<II", raw, 0)
            self.assertEqual(magic, self.G.GRAPH_MAGIC)
            self.assertEqual(n, len(self.sites))
            self.assertEqual(len(raw), 8 + 16 * len(self.sites))
            back = self.G.read_bin(p)
        self.assertEqual(len(back), len(self.sites))
        for a, b in zip(back, self.sites):
            self.assertEqual((a.seq, a.grid_x, a.block_x, a.lds, a.barrier),
                             (b.seq, b.grid_x, b.block_x, b.lds, b.barrier))

    def test_bin_rejects_bad_magic(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "bad.bin")
            with open(p, "wb") as f:
                f.write(b"\x00" * 8)
            with self.assertRaises(self.G.GraphParseError):
                self.G.read_bin(p)

    def test_drift_raises(self):
        # A truncated main.asm must fail loudly, never silently mis-derive.
        import tempfile
        src = self.G.DEFAULT_MAIN.read_text()
        with tempfile.NamedTemporaryFile("w", suffix=".asm", delete=False) as f:
            f.write("\n".join(src.splitlines()[:400]))
            truncated = f.name
        try:
            with self.assertRaises(self.G.GraphParseError):
                self.G.build_graph(main_path=truncated)
        finally:
            os.unlink(truncated)


if __name__ == "__main__":
    unittest.main()