"""Scale a dispatch graph's geometry for launch-cost sweeps (F5a M2).

Holds the dispatch count fixed and rewrites every site to the same
``wgs_per_site`` workgroups (default block_x=256), so running stub_runner on
the scaled graphs fits

    T(token) = n_sites * ns_per_dispatch + n_sites * wgs_per_site * ns_per_wg

against a single variable (total workgroups/token).  Geometry invariants
match the ones engine/graph.py enforces: ``grid_x % block_x == 0`` and
``block_x in {32, 128, 256}`` (kfd_enqueue hardware-div constraints).

    python3 -m kernels.gfx1151.qwen4.engine.scale_graph \
        --wgs 64 --block 256 --bin build/graph_s64.bin
"""

from __future__ import annotations

import argparse

from .graph import build_graph, read_bin, write_bin

_HW_BLOCKS = (32, 128, 256)


def scale_sites(sites, wgs_per_site, block_x=256):
    """Return a copy of *sites* with every site at *wgs_per_site* WGs.

    lds, barrier, name, phase and il are preserved; seq is renumbered.
    Raises ValueError on invalid inputs.
    """
    if wgs_per_site < 1:
        raise ValueError(f"wgs_per_site must be >= 1, got {wgs_per_site}")
    if block_x not in _HW_BLOCKS:
        raise ValueError(f"block_x must be one of {_HW_BLOCKS}, got {block_x}")
    out = []
    for i, s in enumerate(sites):
        t = s._replace(seq=i, grid_x=wgs_per_site * block_x, block_x=block_x)
        out.append(t)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--wgs", type=int, required=True,
                    help="workgroups per site (uniform)")
    ap.add_argument("--block", type=int, default=256,
                    help="block_x for every site (32/128/256)")
    ap.add_argument("--in-bin", default=None,
                    help="read the graph from a graph.bin instead of "
                         "re-deriving from main.asm (names/phases lost)")
    ap.add_argument("--expert-type", default="Q4_K")
    ap.add_argument("--bin", required=True, help="output graph.bin path")
    args = ap.parse_args(argv)

    if args.in_bin:
        sites = read_bin(args.in_bin)
    else:
        sites = build_graph(expert_type=args.expert_type)
    scaled = scale_sites(sites, args.wgs, args.block)
    write_bin(scaled, args.bin)
    total_wgs = len(scaled) * args.wgs
    print(f"scaled: {len(scaled)} sites x {args.wgs} WGs "
          f"(block_x={args.block}) = {total_wgs} WGs/token -> {args.bin}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())