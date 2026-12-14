"""Unit tests for the workgroup histogram over dispatch-graph sites (F5a M1).

Synthetic graphs only — no GPU, no main.asm parsing.  The histogram answers:
how many workgroups does one decode step launch, and which sites dominate?
"""

import unittest

from kernels.gfx1151.qwen4.engine.graph import Site
from kernels.gfx1151.qwen4.engine.wg_histogram import (
    site_workgroups,
    histogram,
)


def _site(seq, name, grid_x, block_x, phase="layer_post", il=0):
    return Site(seq=seq, name=name, grid_x=grid_x, block_x=block_x,
                lds=0, barrier=0, phase=phase, il=il)


class TestSiteWorkgroups(unittest.TestCase):
    def test_basic(self):
        self.assertEqual(site_workgroups(_site(0, "GEMV", 1024, 128)), 8)

    def test_one_wg(self):
        self.assertEqual(site_workgroups(_site(0, "X", 256, 256)), 1)

    def test_small_grid(self):
        self.assertEqual(site_workgroups(_site(0, "X", 32, 32)), 1)

    def test_rejects_non_multiple(self):
        with self.assertRaises(ValueError):
            site_workgroups(_site(0, "X", 100, 32))

    def test_rejects_zero(self):
        with self.assertRaises(ValueError):
            site_workgroups(_site(0, "X", 0, 32))


class TestHistogram(unittest.TestCase):
    def test_total_wgs(self):
        sites = [
            _site(0, "A", 256, 256),    # 1 wg
            _site(1, "B", 1024, 256),   # 4 wg
            _site(2, "C", 512, 256),    # 2 wg
        ]
        h = histogram(sites)
        self.assertEqual(h.total_wgs, 7)
        self.assertEqual(h.total_sites, 3)
        self.assertEqual(h.total_threads, 7 * 256)

    def test_top_ordering(self):
        sites = [
            _site(0, "SMALL", 32, 32),      # 1
            _site(1, "BIG", 62080 * 32, 32),  # 62080 (LM-head-like)
            _site(2, "MED", 4096, 256),     # 16
        ]
        h = histogram(sites)
        top = h.top(2)
        self.assertEqual([t.site.name for t in top], ["BIG", "MED"])
        self.assertEqual([t.wgs for t in top], [62080, 16])

    def test_top_fewer_than_n(self):
        sites = [_site(0, "A", 64, 32)]
        h = histogram(sites)
        self.assertEqual(len(h.top(10)), 1)

    def test_per_site_rows(self):
        sites = [
            _site(0, "A", 256, 256, phase="prologue"),
            _site(1, "B", 1024, 256, phase="layer_post"),
        ]
        h = histogram(sites)
        rows = {r.site.name: r for r in h.rows}
        self.assertEqual(rows["A"].wgs, 1)
        self.assertEqual(rows["B"].wgs, 4)
        self.assertEqual(rows["B"].site.phase, "layer_post")

    def test_empty_graph(self):
        h = histogram([])
        self.assertEqual(h.total_wgs, 0)
        self.assertEqual(h.top(5), [])

    def test_real_graph_shape(self):
        """The real graph: 1157 sites, ~1.01M WGs, LM-head-dominated."""
        from kernels.gfx1151.qwen4.engine.graph import build_graph
        sites = build_graph()
        h = histogram(sites)
        self.assertEqual(h.total_sites, 1157)
        # pinned by experiments/f4h.md E6: 1,010,098 workgroups / 33,722,112 threads
        self.assertEqual(h.total_wgs, 1010098)
        self.assertEqual(h.total_threads, 33722112)
        top1 = h.top(1)[0]
        self.assertEqual(top1.wgs, 62080)  # LM head site


if __name__ == "__main__":
    unittest.main()