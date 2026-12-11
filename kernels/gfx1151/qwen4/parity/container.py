#!/usr/bin/env python3
"""The k_run input-file ("container") format for the gfx1151 parity harness.

A container packs everything the zero-libc runner (kernels/gfx1151/qwen4/
k_run.asm) needs for ONE kernel dispatch batch into a single file that is
read verbatim into a single GTT allocation.  File offset == GPU offset, so
the runner never has to understand the layout beyond the header.

Layout (all offsets absolute from file start, little-endian):

  0x000  header (128 B):
         +0x00 u32  magic = 0x31524B50 ("PKR1")
         +0x04 u32  version = 1
         +0x08 u32  nseg
         +0x0C u32  nka          (kernarg slot count, u64 each)
         +0x10 u64  kernel_size  (bytes of desc+code blob)
         +0x18 u32  grid_x
         +0x1C u32  block_x
         +0x20 u32  lds_bytes
         +0x24 u32  barrier_flag (0 nobar, 1 bar, 2 sys; first dispatch
                                  always gets an acquire from kfd_enqueue)
         +0x28 u64  total_size   (whole file size)
         +0x30 u32  kernarg_off
         +0x34 u32  kernel_off   (must be 256-aligned; desc entry is +0x100)
         +0x38 u64  bench_bytes  (bytes moved per dispatch; 0 = not a bench)
         +0x40 u32  ndisp        (dispatch repetitions; 1 = single shot)
  0x080  segment table: nseg * { u64 file_off, u64 size }
  0x200  kernarg slots: nka * u64
         A slot with bit63 set is a SEGMENT REFERENCE: low 32 bits = segment
         index; the runner patches it to the segment's GPU VA.  Any other
         slot is copied verbatim (scalars).
  0x400  kernel blob (kernel_size bytes)
  0x1000 segments, each starting at a 4096-aligned offset, sizes as recorded.

The runner writes the ENTIRE arena back to the output file, so output
segments are read at the same offsets they were written at.
"""
import struct

MAGIC = 0x31524B50
VERSION = 1
HDR_SIZE = 128
SEGTAB_OFF = 0x080
KERNARG_OFF = 0x200
KERNEL_OFF = 0x400
SEG_OFF = 0x1000
SEG_ALIGN = 4096

SEG_REF = 1 << 63


class ContainerError(Exception):
    pass


def seg_ref(idx):
    return SEG_REF | idx


def build_container(kernel_bin, segments, kernarg, grid_x, block_x,
                    lds_bytes=0, barrier=2, bench_bytes=0, ndisp=1):
    """Build a container image (bytes).

    kernel_bin : bytes  desc+code blob (RDNA_KERNEL_DESC prefix + machine code)
    segments   : list[bytes]  GPU buffers (weights, activations, outputs)
    kernarg    : list[int]    u64 slots; seg_ref(i) for pointer arguments
    """
    if len(kernel_bin) > SEG_OFF - KERNEL_OFF:
        raise ContainerError("kernel blob larger than the 0x400..0x1000 window")
    if 0x80 + 16 * len(segments) > KERNARG_OFF:
        raise ContainerError("too many segments (segment table would hit kernarg)")
    if KERNARG_OFF + 8 * len(kernarg) > KERNEL_OFF:
        raise ContainerError("too many kernarg slots")
    if kernel_bin and len(kernel_bin) % 4:
        raise ContainerError("kernel blob must be 4-byte aligned")

    nseg = len(segments)
    nka = len(kernarg)
    kernel_size = len(kernel_bin)

    # Lay out segments from SEG_OFF.
    seg_offs = []
    cur = SEG_OFF
    for s in segments:
        seg_offs.append(cur)
        cur += (len(s) + SEG_ALIGN - 1) // SEG_ALIGN * SEG_ALIGN
    total = cur if nseg else KERNEL_OFF + kernel_size

    img = bytearray(total)
    hdr = struct.pack("<IIII", MAGIC, VERSION, nseg, nka)
    hdr += struct.pack("<Q", kernel_size)
    hdr += struct.pack("<IIII", grid_x, block_x, lds_bytes, barrier)
    hdr += struct.pack("<Q", total)
    hdr += struct.pack("<II", KERNARG_OFF, KERNEL_OFF)
    hdr += struct.pack("<Q", bench_bytes)
    hdr += struct.pack("<II", ndisp, 0)
    assert len(hdr) <= HDR_SIZE
    img[0:len(hdr)] = hdr

    for i, (off, s) in enumerate(zip(seg_offs, segments)):
        img[SEGTAB_OFF + 16 * i: SEGTAB_OFF + 16 * i + 16] = \
            struct.pack("<QQ", off, len(s))
        img[off:off + len(s)] = s

    for i, slot in enumerate(kernarg):
        img[KERNARG_OFF + 8 * i: KERNARG_OFF + 8 * i + 8] = \
            struct.pack("<Q", slot & 0xFFFFFFFFFFFFFFFF)

    img[KERNEL_OFF:KERNEL_OFF + kernel_size] = kernel_bin
    return bytes(img)


def parse_container(img):
    """Validate a container image and return its fields (dict).

    Used by tests and by the runner-side self-check in k_run (mirrored in
    asm); does NOT resolve segment references.
    """
    if len(img) < HDR_SIZE:
        raise ContainerError("container too small")
    (magic, version, nseg, nka) = struct.unpack_from("<IIII", img, 0)
    if magic != MAGIC:
        raise ContainerError(f"bad magic {magic:#010x}")
    if version != VERSION:
        raise ContainerError(f"unsupported version {version}")
    (kernel_size,) = struct.unpack_from("<Q", img, 0x10)
    (grid_x, block_x, lds_bytes, barrier) = struct.unpack_from("<IIII", img, 0x18)
    (total,) = struct.unpack_from("<Q", img, 0x28)
    (kernarg_off, kernel_off) = struct.unpack_from("<II", img, 0x30)
    (bench_bytes,) = struct.unpack_from("<Q", img, 0x38)
    (ndisp,) = struct.unpack_from("<I", img, 0x40)
    if kernel_off % 256:
        raise ContainerError("kernel_off must be 256-aligned")
    segs = []
    for i in range(nseg):
        off, size = struct.unpack_from("<QQ", img, SEGTAB_OFF + 16 * i)
        if off % SEG_ALIGN:
            raise ContainerError(f"segment {i} not {SEG_ALIGN}-aligned")
        if off + size > total:
            raise ContainerError(f"segment {i} past EOF")
        segs.append((off, size))
    return dict(nseg=nseg, nka=nka, kernel_size=kernel_size, grid_x=grid_x,
                block_x=block_x, lds_bytes=lds_bytes, barrier=barrier,
                total_size=total, kernarg_off=kernarg_off,
                kernel_off=kernel_off, bench_bytes=bench_bytes, ndisp=ndisp,
                segs=segs)


def read_output_segments(img, segs):
    """Extract output segment bytes from a runner output image."""
    out = []
    for off, size in segs:
        out.append(img[off:off + size])
    return out


def f32_array(values):
    return struct.pack("<" + "f" * len(values), *values)


def u32_array(values):
    return struct.pack("<" + "I" * len(values), *values)
