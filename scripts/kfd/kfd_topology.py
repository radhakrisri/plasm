#!/usr/bin/env python3
"""kfd_topology.py — read AMD KFD topology and derive the exact queue sizes
AMDKFD_IOC_CREATE_QUEUE demands.

Why this exists: `kernels/gfx1151/kfd.asm` is a zero-libc direct-PM4 driver and
reads the same sysfs properties itself at run time.  This module is the
reference implementation of those rules — unit-tested in
`tests/kfd/test_kfd_topology.py`, and runnable on a Strix Halo host to print
the numbers the asm must use (and to check a host's topology by eye):

    python3 scripts/kfd/kfd_topology.py                 # human readable
    python3 scripts/kfd/kfd_topology.py --shell         # KEY=VALUE exports
    python3 scripts/kfd/kfd_topology.py --sysfs DIR --target 110501

The rules (drivers/gpu/drm/amd/amdkfd/kfd_queue.c, kfd_queue_acquire_buffers()):

1. `ctl_stack_size` must equal the topology value **exactly**.
2. The CWSR buffer mapping must be **exactly**
   `ALIGN((cwsr_size + debug_memory_size) * num_xcc, PAGE_SIZE)`; any slack is
   rejected with EINVAL.  `ctx_save_restore_area_size` passed to CREATE_QUEUE
   is the topology `cwsr_size` and must be >= it.
3. `debug_memory_size` is *not* exposed in sysfs.  It is computed by the driver
   as `ALIGN(wave_num * 32, 64)` where
       wave_num = cu_count * simd_per_cu * max_waves_per_simd
       cu_count = simd_count / simd_per_cu
   (cross-check: `ctl_stack_size == ALIGN(cu_count + wave_num * 12 + 8, 4096)`).

Nothing here is gfx1151-specific: the target version is a filter, every size is
read from the selected node, so a future APU with different counts works
without touching the asm.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

DEFAULT_SYSFS = "/sys/class/kfd/kfd/topology/nodes"

#: Strix Halo / gfx1151.  Overridable with --target (or PLASM_KFD_GFX_TARGET
#: for the asm) so a newer APU needs no source change.
GFX_TARGET_GFX1151 = 110501

PAGE_SIZE = 4096

#: Keys every usable GPU node must report with a non-zero value.
REQUIRED_KEYS = (
    "gfx_target_version",
    "drm_render_minor",
    "simd_count",
    "simd_per_cu",
    "max_waves_per_simd",
    "cwsr_size",
    "ctl_stack_size",
)

#: Keys that may be absent on older kernels and then default.
OPTIONAL_INT_KEYS = {"num_xcc": 1}


class TopologyError(RuntimeError):
    """The topology is missing or inconsistent for queue creation."""


def align(value: int, alignment: int) -> int:
    """Round `value` up to a multiple of `alignment` (power of two)."""
    if value % alignment == 0:
        return value
    return value + (alignment - value % alignment)


def parse_properties(text: str) -> dict:
    """Parse a KFD `properties` file ("key value" per line) into a dict."""
    props = {}
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        key, _, value = line.partition(" ")
        props[key] = value.strip()
    return props


def get_int(props: dict, key: str, default: int | None = None) -> int:
    """Integer property; missing optional keys fall back to `default`."""
    if key in props:
        try:
            return int(props[key])
        except ValueError as exc:  # pragma: no cover - defensive
            raise TopologyError(f"property {key}={props[key]!r} is not an integer") from exc
    if key in OPTIONAL_INT_KEYS:
        return OPTIONAL_INT_KEYS[key]
    if default is not None:
        return default
    raise TopologyError(f"property {key} is missing from the KFD topology")


def gfx_target_version(props: dict) -> int:
    return get_int(props, "gfx_target_version")


def drm_render_minor(props: dict) -> int:
    return get_int(props, "drm_render_minor")


def is_gpu_node(props: dict) -> bool:
    """A GPU node reports a non-zero target version and a render node.

    The CPU "node" of an APU reports zeros for every GPU field, so it can never
    be a dispatch target.
    """
    return gfx_target_version(props) != 0 and drm_render_minor(props) != 0


def cu_count(props: dict) -> int:
    simd_count = get_int(props, "simd_count")
    simd_per_cu = get_int(props, "simd_per_cu")
    if simd_per_cu <= 0:
        raise TopologyError("simd_per_cu must be > 0")
    return simd_count // simd_per_cu


def wave_count(props: dict) -> int:
    """Total waves the device can hold: cu_count * simd_per_cu * max_waves."""
    return cu_count(props) * get_int(props, "simd_per_cu") * get_int(props, "max_waves_per_simd")


def debug_memory_size(props: dict) -> int:
    """ALIGN(wave_num * 32, 64) — the driver's CWSR debug area (not in sysfs)."""
    return align(wave_count(props) * 32, 64)


def ctl_stack_from_waves(props: dict) -> int:
    """ctl_stack_size derived from the CU/wave counts (cross-check only)."""
    return align(cu_count(props) + wave_count(props) * 12 + 8, PAGE_SIZE)


def cwsr_size(props: dict) -> int:
    value = get_int(props, "cwsr_size")
    if value <= 0:
        raise TopologyError("cwsr_size must be > 0")
    return value


def ctl_stack_size(props: dict) -> int:
    value = get_int(props, "ctl_stack_size")
    if value <= 0:
        raise TopologyError("ctl_stack_size must be > 0")
    return value


def num_xcc(props: dict) -> int:
    return get_int(props, "num_xcc", 1) or 1


def cwsr_alloc_size(props: dict) -> int:
    """Exact CWSR BO/mapping size CREATE_QUEUE requires (see module docstring)."""
    return align(cwsr_size(props) + debug_memory_size(props), PAGE_SIZE) * num_xcc(props)


def queue_sizes(props: dict) -> dict:
    """Everything kfd.asm needs, with the required keys validated."""
    for key in REQUIRED_KEYS:
        get_int(props, key)
    return {
        "gfx_target_version": gfx_target_version(props),
        "drm_render_minor": drm_render_minor(props),
        "simd_count": get_int(props, "simd_count"),
        "simd_per_cu": get_int(props, "simd_per_cu"),
        "max_waves_per_simd": get_int(props, "max_waves_per_simd"),
        "num_xcc": num_xcc(props),
        "cu_count": cu_count(props),
        "wave_count": wave_count(props),
        "cwsr_size": cwsr_size(props),
        "ctl_stack_size": ctl_stack_size(props),
        "ctl_stack_from_waves": ctl_stack_from_waves(props),
        "debug_memory_size": debug_memory_size(props),
        "cwsr_alloc_size": cwsr_alloc_size(props),
    }


def iter_nodes(sysfs_dir: Path):
    """Yield (node_name, props) for every readable topology node, in order."""
    if not sysfs_dir.is_dir():
        return
    for node in sorted(sysfs_dir.iterdir(), key=lambda p: _node_sort_key(p.name)):
        props_file = node / "properties"
        if not props_file.is_file():
            continue
        try:
            text = props_file.read_text()
        except OSError:  # pragma: no cover - unreadable node
            continue
        yield node.name, parse_properties(text)


def _node_sort_key(name: str):
    try:
        return (0, int(name))
    except ValueError:
        return (1, name)


def select_node(nodes, target: int = GFX_TARGET_GFX1151):
    """Pick the node to dispatch on: `target` if present, else any GPU node.

    Mirrors the scan in kfd.asm (which also honours PLASM_KFD_NODE and
    PLASM_KFD_GFX_TARGET).  CPU nodes are never selectable.
    """
    fallback = None
    for name, props in nodes:
        if not is_gpu_node(props):
            continue
        if gfx_target_version(props) == target:
            return name, props
        if fallback is None:
            fallback = (name, props)
    if fallback is None:
        raise TopologyError(
            f"no KFD node with gfx_target_version {target} (and no other GPU node)")
    return fallback


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sysfs", default=DEFAULT_SYSFS,
                    help=f"KFD topology directory (default {DEFAULT_SYSFS})")
    ap.add_argument("--target", type=lambda v: int(v, 0), default=GFX_TARGET_GFX1151,
                    help=f"preferred gfx_target_version (default {GFX_TARGET_GFX1151})")
    ap.add_argument("--shell", action="store_true",
                    help="print KEY=VALUE lines instead of a table")
    args = ap.parse_args(argv)

    try:
        name, props = select_node(iter_nodes(Path(args.sysfs)), target=args.target)
    except TopologyError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    sizes = queue_sizes(props)
    if args.shell:
        print(f"export PLASM_KFD_NODE={name}")
        for key, value in sizes.items():
            print(f"export PLASM_KFD_{key.upper()}={value}")
        return 0

    print(f"# KFD node {name} (from {args.sysfs})")
    print(f"node={name}")
    for key, value in sizes.items():
        print(f"{key}={value}")
    if sizes["ctl_stack_from_waves"] != sizes["ctl_stack_size"]:
        print(f"warning: derived ctl_stack {sizes['ctl_stack_from_waves']} != "
              f"sysfs {sizes['ctl_stack_size']}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())