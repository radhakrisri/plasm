#!/usr/bin/env python3
"""M1: GTT placement plan for the Qwen4-35B-A3B UD-Q4_K_M shards.

Strix Halo has only a 512 MiB VRAM carve-out and unified memory, so all
weights go to GTT (docs/gfx1151/kfd-bringup.md).  This module turns parsed
GGUF shards (parity/gguf_tensor.py, u64 dims) into a placement plan:

  * one flat GTT arena holding every tensor of every shard;
  * every tensor at a GTT_ALIGN-aligned offset, in shard order then
    tensor-info order (stable, so the GPU-side loader and the host agree);
  * arena total == sum of per-tensor sizes rounded up to GTT_ALIGN, so the
    arena provably covers every GGUF byte exactly once (no overlap, no gap
    inside a tensor, no duplication).

The plan is pure arithmetic - no GPU, no file reads beyond what the GGUF
parser already did - so it is unit-testable offline on synthetic shards.
"""

GTT_ALIGN = 256  # bytes; >= GGUF general.alignment (32), page-friendly


def align_up(value, alignment=GTT_ALIGN):
    if alignment <= 1:
        return value
    rem = value % alignment
    return value if rem == 0 else value + (alignment - rem)


class PlacedTensor:
    """One tensor's slot in the GTT arena."""

    __slots__ = ("name", "shard_index", "file_offset", "gtt_offset",
                 "nbytes", "type_name", "dims")

    def __init__(self, name, shard_index, file_offset, gtt_offset, t):
        self.name = name
        self.shard_index = shard_index
        # Offset of the tensor's bytes inside the shard FILE (data_base is
        # per-shard: split-GGUF offsets are relative to each shard).
        self.file_offset = file_offset
        self.gtt_offset = gtt_offset
        self.nbytes = t.nbytes
        self.type_name = t.type_name
        self.dims = list(t.dims)

    def __repr__(self):
        return (f"PlacedTensor({self.name!r}, shard={self.shard_index}, "
                f"file={self.file_offset:#x}, gtt={self.gtt_offset:#x}, "
                f"nbytes={self.nbytes})")


class PlacementPlan:
    def __init__(self, entries, total_size, align=GTT_ALIGN):
        self.entries = entries
        self.total_size = total_size
        self.align = align

    def __repr__(self):
        return (f"PlacementPlan(tensors={len(self.entries)}, "
                f"total={self.total_size} bytes "
                f"({self.total_size / 2**30:.2f} GiB), align={self.align})")


def plan_placement(shards, align=GTT_ALIGN):
    """Build the GTT placement plan for a list of GGUFFile shards.

    `shards` may also be a load_model() result (anything with `.shards`).
    """
    if hasattr(shards, "shards"):
        shards = shards.shards
    entries = []
    cursor = 0
    for si, sh in enumerate(shards):
        for t in sh.tensors:
            e = PlacedTensor(t.name, si, sh.data_base + t.offset, cursor, t)
            entries.append(e)
            cursor += align_up(t.nbytes, align)
    return PlacementPlan(entries, cursor, align)