"""Unit tests for the WG-sweep graph scaler (F5a M2).

The sweep holds the dispatch count fixed and scales workgroups per site to
fit T = D*ns_per_dispatch + WG*ns_per_workgroup.  Synthetic graphs only.
"""

import tempfile
import unittest
from pathlib import Path

from kernels.gfx1151.qwen4.engine.graph import Site, write_bin, read_bin
from kernels.gfx1151.qwen4.engine.scale_graph import scale_sites


def _site(seq, grid_x, block_x, lds=0, barrier=0):
    return Site(seq=seq, name=f"K{seq}", grid_x=grid_x, block_x=block_x,
                lds=lds, barrier=barrier, phase="layer_post", il=0)


class TestScaleSites(unittest.TestCase):
    def test_uniform_wgs(self):
        sites = [_site(0, 1024, 32), _site(1, 4096, 256)]
        out = scale_sites(sites, wgs_per_site=7)
        self.assertEqual([s.grid_x for s in out], [7 * 256, 7 * 256])
        self.assertEqual([s.block_x for s in out], [256, 256])

    def test_preserves_metadata(self):
        sites = [_site(0, 1024, 32, lds=2048, barrier=3)]
        out = scale_sites(sites, wgs_per_site=2)[0]
        self.assertEqual(out.lds, 2048)
        self.assertEqual(out.barrier, 3)
        self.assertEqual(out.name, "K0")
        self.assertEqual(out.phase, "layer_post")

    def test_seq_renumbered(self):
        sites = [_site(5, 1024, 32), _site(9, 1024, 32)]
        out = scale_sites(sites, wgs_per_site=1)
        self.assertEqual([s.seq for s in out], [0, 1])

    def test_rejects_zero_wgs(self):
        with self.assertRaises(ValueError):
            scale_sites([_site(0, 32, 32)], wgs_per_site=0)

    def test_rejects_bad_block(self):
        sites = [_site(0, 1024, 32)]
        with self.assertRaises(ValueError):
            scale_sites(sites, wgs_per_site=1, block_x=64)
        with self.assertRaises(ValueError):
            scale_sites(sites, wgs_per_site=1, block_x=512)

    def test_accepts_hw_blocks(self):
        sites = [_site(0, 1024, 32)]
        for b in (32, 128, 256):
            out = scale_sites(sites, wgs_per_site=3, block_x=b)
            self.assertEqual(out[0].grid_x, 3 * b)


class TestScaledGraphRoundtrip(unittest.TestCase):
    def test_bin_roundtrip(self):
        sites = scale_sites([_site(0, 1024, 32), _site(1, 8192, 128)],
                            wgs_per_site=5)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "scaled.bin"
            write_bin(sites, p)
            back = read_bin(p)
        self.assertEqual(len(back), 2)
        self.assertEqual([s.grid_x for s in back], [5 * 256, 5 * 256])
        self.assertEqual([s.block_x for s in back], [256, 256])


if __name__ == "__main__":
    unittest.main()