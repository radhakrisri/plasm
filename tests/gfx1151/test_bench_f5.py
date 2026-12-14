#!/usr/bin/env python3
"""Unit tests for the F5a M3 real-geometry bench report math.

The GPU-side driver is parity/bench_f5.py (run on a Strix host); these tests
cover only its pure arithmetic (ns/dispatch, GB/s, kernarg packing helpers)
so they run anywhere.
"""
import os
import struct
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

from kernels.gfx1151.qwen4.parity import bench_f5  # noqa: E402


class TestReportRow(unittest.TestCase):
    def test_ns_per_dispatch(self):
        row = bench_f5.report_row("case", total_ns=5_000_000, ndisp=25,
                                  bench_bytes=1_000_000)
        self.assertEqual(row["ns_per_dispatch"], 200_000)

    def test_gb_per_s(self):
        # 1e9 bytes in 1e9 ns = 1 GB/s exactly.
        row = bench_f5.report_row("case", total_ns=1_000_000_000, ndisp=1,
                                  bench_bytes=1_000_000_000)
        self.assertAlmostEqual(row["gb_per_s"], 1.0, places=6)

    def test_gb_per_s_none_without_bytes(self):
        row = bench_f5.report_row("case", total_ns=1000, ndisp=2,
                                  bench_bytes=0)
        self.assertIsNone(row["gb_per_s"])
        self.assertEqual(row["ns_per_dispatch"], 500)

    def test_ndisp_zero_rejected(self):
        with self.assertRaises(ValueError):
            bench_f5.report_row("case", total_ns=1, ndisp=0, bench_bytes=0)

    def test_format_row(self):
        row = bench_f5.report_row("gemv", total_ns=2_000_000, ndisp=4,
                                  bench_bytes=64_000_000)
        line = bench_f5.format_row(row)
        self.assertIn("gemv", line)
        self.assertIn("500000", line)       # ns/dispatch
        self.assertIn("GB/s", line)


class TestKernargHelpers(unittest.TestCase):
    def test_pack_dim_eps_roundtrip(self):
        packed = bench_f5.pack_dim_eps(2048, 1e-5)
        self.assertIsInstance(packed, int)
        dim, eps = struct.unpack("<If", struct.pack("<Q", packed))
        self.assertEqual(dim, 2048)
        self.assertAlmostEqual(eps, 1e-5, places=9)

    def test_pack_pos_log2theta_roundtrip(self):
        packed = bench_f5.pack_pos_log2theta(7, 512.0)
        pos, log2_theta = struct.unpack("<If", struct.pack("<Q", packed))
        self.assertEqual(pos, 7)
        self.assertAlmostEqual(log2_theta, 512.0, places=6)

    def test_xq8_1_bytes(self):
        self.assertEqual(bench_f5.xq8_1_bytes(8192), 8192 // 32 * 40)

    def test_q4_k_bytes(self):
        # real expert geometry: 512 rows x 2048 -> 576 KiB
        self.assertEqual(bench_f5.q4_k_bytes(512, 2048), 512 * 8 * 144)

    def test_q5_k_bytes(self):
        # real expert geometry: 512 rows x 2048 -> 704 KiB
        self.assertEqual(bench_f5.q5_k_bytes(512, 2048), 512 * 8 * 176)


if __name__ == "__main__":
    unittest.main()