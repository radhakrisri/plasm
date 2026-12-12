#!/usr/bin/env python3
"""Orchestrate one kernel run against the k_run runner (F3 parity harness).

Usage as a library:

    from kernels.gfx1151.qwen4.parity import run_case
    outs, timing = run_case.run_kernel(
        kernel_bin, segments, kernarg, grid_x, block_x, ...)

The runner binary is kernels/gfx1151/qwen4/build/k_run (built by
kernels/gfx1151/qwen4/Makefile).  Every invocation that touches /dev/kfd
must be serialized with the host GPU lock; callers running on a shared
Strix host should wrap the whole test in `flock /srv/plasm/gpu.lock`.
"""
import os
import struct
import subprocess
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_QWEN4_DIR = os.path.dirname(_HERE)          # kernels/gfx1151/qwen4
_GFX1151_DIR = os.path.dirname(_QWEN4_DIR)   # kernels/gfx1151
_REPO_ROOT = os.path.dirname(os.path.dirname(_GFX1151_DIR))

DEFAULT_KRUN = os.path.join(_QWEN4_DIR, "build", "k_run")


class RunError(Exception):
    pass


def find_krun():
    p = os.environ.get("PLASM_KRUN", DEFAULT_KRUN)
    if not os.path.exists(p):
        raise RunError(
            f"k_run runner not found at {p}. Build it with:\n"
            f"  make -C kernels/gfx1151/qwen4 k_run")
    return p


def run_kernel(kernel_bin, segments, kernarg, grid_x, block_x,
               lds_bytes=0, barrier=2, bench_bytes=0, ndisp=1,
               timeout=120, workdir=None):
    """Build a container, run k_run, return (output_segments, timing_dict).

    timing_dict is None for single-shot runs; for bench runs (ndisp > 1) it
    is {"total_ns": int, "ndisp": int}.  Raises RunError on any failure.
    """
    from . import container

    img = container.build_container(
        kernel_bin, segments, kernarg, grid_x, block_x,
        lds_bytes=lds_bytes, barrier=barrier,
        bench_bytes=bench_bytes, ndisp=ndisp)

    workdir = workdir or _QWEN4_DIR
    in_path = os.path.join(workdir, ".krun_in.bin")
    out_path = os.path.join(workdir, ".krun_out.bin")
    with open(in_path, "wb") as f:
        f.write(img)

    krun = find_krun()
    cmd = [krun, in_path, out_path]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True,
                           timeout=timeout)
    except subprocess.TimeoutExpired:
        raise RunError(f"k_run timed out after {timeout}s (GPU hung?)")
    if r.returncode != 0:
        raise RunError(
            f"k_run exited {r.returncode}\nstdout: {r.stdout}\n"
            f"stderr: {r.stderr}\ncontainer: {in_path}")

    with open(out_path, "rb") as f:
        out_img = f.read()
    if len(out_img) != len(img):
        raise RunError(f"output size {len(out_img)} != input {len(img)}")
    hdr = container.parse_container(out_img)
    outs = container.read_output_segments(out_img, hdr["segs"])

    timing = None
    for line in r.stdout.splitlines():
        if line.startswith("KRUN TIME_NS="):
            total_ns = int(line.split("=")[1].split()[0])
            timing = {"total_ns": total_ns, "ndisp": ndisp}
    return outs, timing


def gemv_q8_case(W_bytes, xq8_1, M, K, kernel_path=None, **run_kw):
    """Convenience wrapper for one k_gemv_q8 dispatch.

    Kernarg layout (32 B, matches the gfx1201 k_gemv_q8 contract):
      +0x00 u64 y (f32[M])
      +0x08 u64 W_q8_0 (M*K)
      +0x10 u64 x_q8_1 (K/32 * 40)
      +0x18 u32 M, +0x1C u32 K   (packed in one u64 slot)
    grid_x = ceil(M/2) * 32: the kernel computes TWO rows per wave, and
    kfd dispatches num_wg = grid_x / block_x workgroups, so grid_x must be a
    multiple of block_x (M*16 would dispatch 0 workgroups for odd M).
    Returns y as a list of f32-representable floats.
    """
    from . import container, ref

    kernel_path = kernel_path or os.path.join(
        _QWEN4_DIR, "build", "k_gemv_q8.bin")
    with open(kernel_path, "rb") as f:
        kernel_bin = f.read()

    y = bytearray(M * 4)
    kernarg = [
        container.seg_ref(0),          # y
        container.seg_ref(1),          # W
        container.seg_ref(2),          # x
        M | (K << 32),                 # {u32 M, u32 K}
    ]
    grid_x = ((M + 1) // 2) * 32   # ceil(M/2) waves x 32 threads
    outs, timing = run_kernel(
        kernel_bin,
        [bytes(y), W_bytes, xq8_1],
        kernarg, grid_x, 32,
        **run_kw)
    y_out = outs[0]   # segment 0 is the f32[M] output (W and x are inputs)
    vals = list(struct.unpack("<" + "f" * M, y_out[:4 * M]))
    return vals, timing


def main(argv=None):
    """Self-test CLI: python3 -m kernels.gfx1151.qwen4.parity.run_case --selftest"""
    argv = argv or sys.argv[1:]
    if "--selftest" not in argv:
        print(__doc__)
        return 2
    # Container round-trip with a do-nothing "kernel" (s_endpgm only).
    from . import container
    # Pad to a descriptor-prefixed blob: desc(64B) + code.  k_run never
    # dispatches this (we only test parse/build here), but keep it sane.
    blob = bytearray(256)
    blob[0x100:0x104] = struct.pack("<I", 0xBFB00000)
    seg = bytes(range(64))
    img = container.build_container(bytes(blob), [seg],
                                    [container.seg_ref(0), 7], 1, 32)
    hdr = container.parse_container(img)
    assert hdr["nseg"] == 1 and hdr["nka"] == 2
    assert img[hdr["segs"][0][0]:hdr["segs"][0][0] + 64] == seg
    print("selftest OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
