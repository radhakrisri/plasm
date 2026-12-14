"""Workgroup histogram over a dispatch graph (F5a, issue #11).

Answers "where do the workgroups go?" for one decode step: total WGs/token,
top sites by WG count, and which kernel each site is.  Pure derivation from
:func:`kernels.gfx1151.qwen4.engine.graph.build_graph` — no GPU needed.

    python3 -m kernels.gfx1151.qwen4.engine.wg_histogram [--top N]

Workgroup count per site: ``num_wg = grid_x / block_x`` (grid_x is TOTAL
threads; kfd.asm:1257, settled in experiments/f4h.md).
"""

from __future__ import annotations

import argparse
from collections import namedtuple

from .graph import build_graph

#: one row of the histogram
Row = namedtuple("Row", "site wgs threads")


class Histogram:
    """Result of :func:`histogram` over a list of graph sites."""

    __slots__ = ("rows", "total_wgs", "total_threads", "total_sites")

    def __init__(self, rows):
        self.rows = rows
        self.total_wgs = sum(r.wgs for r in rows)
        self.total_threads = sum(r.threads for r in rows)
        self.total_sites = len(rows)

    def top(self, n):
        """The *n* heaviest sites (by workgroup count), heaviest first."""
        return sorted(self.rows, key=lambda r: -r.wgs)[:n]


def site_workgroups(site):
    """Workgroups for one site; raises ValueError on invalid geometry."""
    if site.block_x <= 0 or site.grid_x <= 0:
        raise ValueError(f"site {site.seq}: non-positive geometry "
                         f"grid_x={site.grid_x} block_x={site.block_x}")
    if site.grid_x % site.block_x != 0:
        raise ValueError(f"site {site.seq}: grid_x={site.grid_x} not a "
                         f"multiple of block_x={site.block_x}")
    return site.grid_x // site.block_x


def histogram(sites):
    """Build a :class:`Histogram` from graph sites (order preserved)."""
    rows = []
    for s in sites:
        wgs = site_workgroups(s)
        rows.append(Row(site=s, wgs=wgs, threads=wgs * s.block_x))
    return Histogram(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--expert-type", default="Q4_K")
    args = ap.parse_args(argv)

    sites = build_graph(expert_type=args.expert_type)
    h = histogram(sites)
    print(f"sites/token:        {h.total_sites}")
    print(f"workgroups/token:   {h.total_wgs}")
    print(f"threads/token:      {h.total_threads}")
    print(f"avg WGs/site:       {h.total_wgs / h.total_sites:.1f}")
    print()
    print(f"top {args.top} sites by workgroups:")
    print(f"{'seq':>5} {'kernel':<24} {'phase':<11} {'il':>3} "
          f"{'grid_x':>9} {'block_x':>7} {'WGs':>8} {'%WGs':>6}")
    for r in h.top(args.top):
        s = r.site
        pct = 100.0 * r.wgs / h.total_wgs if h.total_wgs else 0.0
        print(f"{s.seq:>5} {s.name:<24} {s.phase:<11} {s.il:>3} "
              f"{s.grid_x:>9} {s.block_x:>7} {r.wgs:>8} {pct:>5.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())