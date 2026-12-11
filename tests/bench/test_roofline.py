#!/usr/bin/env python3
"""Unit tests for scripts/bench/roofline.py: active bytes/token for a MoE
GGUF and the decode ceiling arithmetic. Stdlib only, no GPU.
"""
import struct
import subprocess
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "bench"))
sys.path.insert(0, str(REPO_ROOT / "tests" / "bench"))

import gguf_info  # noqa: E402
import roofline  # noqa: E402  (single roofline script since D1/#29)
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
    """MoE expert-union batch model (S5, folded into this script by D1)."""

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


# ---------------------------------------------------------------------------
# D1 (#29): the S5 scripts/gfx1151/roofline.py is folded into this script so
# the roofline takes bytes from the GGUF (scripts/bench/gguf_info.py) instead
# of an assumed uniform bpw. The bw_probe parsing and the roofline table move
# here; scripts/gfx1151/roofline.py is deleted.
# ---------------------------------------------------------------------------
BW_PROBE_OUT = """\
BW_PROBE v1 device="AMD Radeon 8060S Graphics" arch=gfx1151
BW_PROBE buf_bytes=2147483648 iters=32 waves_per_cu=16
BW_PROBE read_gbps=204.31 read_gbps_best=207.90
BW_PROBE write_gbps=171.02
BW_PROBE copy_gbps=168.55
BW_PROBE done rc=0
"""

BW_PROBE_OUT_NOISY = """\
hipErrorNoDevice: no devices
BW_PROBE v1 device="AMD Radeon 8060S Graphics" arch=gfx1151
BW_PROBE read_gbps=199.00 read_gbps_best=205.50
BW_PROBE write_gbps=170.00
BW_PROBE done rc=0
"""


class TestParseBwProbe(unittest.TestCase):
    def test_parse_fields(self):
        m = roofline.parse_bw_probe(BW_PROBE_OUT)
        self.assertEqual(m["read_gbps"], 204.31)
        self.assertEqual(m["read_gbps_best"], 207.90)
        self.assertEqual(m["write_gbps"], 171.02)
        self.assertEqual(m["copy_gbps"], 168.55)
        self.assertEqual(m["buf_bytes"], 2147483648)
        self.assertEqual(m["iters"], 32)
        self.assertEqual(m["arch"], "gfx1151")

    def test_parse_tolerates_noise(self):
        m = roofline.parse_bw_probe(BW_PROBE_OUT_NOISY)
        self.assertEqual(m["read_gbps"], 199.00)
        self.assertEqual(m["read_gbps_best"], 205.50)

    def test_parse_missing_raises(self):
        with self.assertRaises(roofline.BwProbeError):
            roofline.parse_bw_probe("hipErrorNoDevice: no devices\n")


class TestMoeTable(unittest.TestCase):
    """format_moe_table(): the doc table, now from GGUF-measured bytes."""

    def test_table_columns_and_header(self):
        tbl = roofline.format_moe_table(
            _make_info(), [(224.29, "bw_probe strix-1 measured")])
        self.assertIn("B=1", tbl)
        self.assertIn("indep", tbl)
        self.assertIn("overlap", tbl)
        self.assertIn("224.29", tbl)
        self.assertIn("bw_probe strix-1 measured", tbl)
        # E(8) ~ 57.4 distinct experts of 256 in the step-bytes header
        self.assertIn("57.4", tbl)

    def test_table_ceilings_match_model_functions(self):
        info = _make_info(n_experts=256, n_active=8)
        bw = 224.29
        tbl = roofline.format_moe_table(info, [(bw, "x")])
        c1 = roofline.batch_ceiling_tps(bw * 1e9, info, batch=1)
        c8i = roofline.batch_ceiling_tps(bw * 1e9, info, batch=8, overlap=1.0)
        c8o = roofline.batch_ceiling_tps(bw * 1e9, info, batch=8, overlap=0.0)
        for c in (c1, c8i, c8o):
            self.assertIn(f"{c:.1f}", tbl)

    def test_table_uses_gguf_bytes_not_bpw(self):
        # The whole point of D1: bytes come from the GGUF tensor table, not
        # an assumed uniform bpw. Adding non-expert bytes (attn) must lower
        # the B=1 ceiling by exactly that byte share, and the B=8 independent
        # bound (which also scales routed-expert bytes) must move less.
        info_a = _make_info()
        info_b = _make_info()
        info_b.attn_bytes *= 2
        bw = 224.29e9
        c1a = roofline.batch_ceiling_tps(bw, info_a, batch=1)
        c1b = roofline.batch_ceiling_tps(bw, info_b, batch=1)
        self.assertLess(c1b, c1a)
        # 1/ceiling is linear in active bytes: the drop equals attn's share
        self.assertAlmostEqual(
            1.0 / c1b, 1.0 / c1a + info_a.attn_bytes / bw,
            delta=(1.0 / c1a) * 1e-9)
        # ... and the table rows are formatted from those same numbers
        ta = roofline.format_moe_table(info_a, [(224.29, "a")])
        tb = roofline.format_moe_table(info_b, [(224.29, "b")])
        self.assertIn(f"{c1a:.1f}", ta)
        self.assertIn(f"{c1b:.1f}", tb)


class TestTableCli(unittest.TestCase):
    """`roofline.py --gguf ... --table --measured ... --parse ...` end to end."""

    def _run_main(self, argv):
        import contextlib
        import io
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            gguf_path = str(Path(td) / "model.gguf")
            Path(gguf_path).write_bytes(synthetic_model())
            probe_path = str(Path(td) / "bw_probe.txt")
            Path(probe_path).write_text(BW_PROBE_OUT)
            argv = [a.replace("@GGUF@", gguf_path)
                     .replace("@PROBE@", probe_path) for a in argv]
            buf = io.StringIO()
            err = io.StringIO()
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(err):
                rc = roofline.main(argv)
            self.assertEqual(rc, 0)
            return buf.getvalue()

    def test_table_mode_with_parse_and_measured(self):
        out = self._run_main([
            "--gguf", "@GGUF@", "--table",
            "--parse", "@PROBE@", "--measured", "224.29",
        ])
        self.assertIn("B=1", out)
        self.assertIn("indep", out)
        self.assertIn("overlap", out)
        self.assertIn("204.31", out)   # bw_probe median row
        self.assertIn("207.90", out)   # bw_probe best row
        self.assertIn("224.29", out)   # --measured row

    def test_table_mode_requires_gguf(self):
        with self.assertRaises(SystemExit):
            self._run_main(["--table", "--measured", "224.29"])

    def test_argparse_errors_do_not_leak_to_stderr(self):
        """Discovery must stay quiet: argparse usage must not hit stderr.

        Regression guard: `test_table_mode_requires_gguf` used to print the
        full argparse usage block into `python3 -m unittest discover tests`
        output, which reads like a gate failure.
        """
        proc = subprocess.run(
            [sys.executable, "-m", "unittest",
             "bench.test_roofline.TestTableCli.test_table_mode_requires_gguf"],
            capture_output=True, text=True, cwd=str(REPO_ROOT / "tests"),
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertNotIn("usage:", proc.stderr)
        self.assertNotIn("--gguf", proc.stderr)

