#!/usr/bin/env python3
"""F3 dispatch-mapping probe driver (measure, don't reason).

Dispatches kernels/gfx1151/qwen4/build/k_probe_tgid.bin through the parity
harness with grid_x=64, block_x=32 (2 workgroups x 1 wave of 32) and prints
the 8 arrays of 64 u32 the probe kernel writes:

    arr0 = v0 at kernel entry   (local id if 0..31 twice, global if 0..63)
    arr1 = ttmp9                (candidate workgroup_id_x)
    arr2..arr7 = s2..s7         (entry SGPR candidates for TGID_X)

Run on a Strix host under the GPU lock:

    PLASM_MODEL_DIR=/srv/plasm/models flock /srv/plasm/gpu.lock \
        python3 -m kernels.gfx1151.qwen4.parity.probe_tgid
"""
import os
import struct
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO_ROOT))

from kernels.gfx1151.qwen4.parity import container, run_case

KERNEL = REPO_ROOT / "kernels" / "gfx1151" / "qwen4" / "build" / "k_probe_tgid.bin"
NAMES = ("v0", "ttmp9", "s2", "s3", "s4", "s5", "s6", "s7")
GRID_X, BLOCK_X = 64, 32
# The kernel always writes 8 arrays x 64 u32 (256 B stride) regardless of
# grid, so the output buffer is sized for the max even on small grids.
BUF_SLOTS = 64


def main():
    grid_x = int(sys.argv[1]) if len(sys.argv) > 1 else GRID_X
    block_x = int(sys.argv[2]) if len(sys.argv) > 2 else BLOCK_X
    if not KERNEL.exists():
        raise SystemExit(
            f"{KERNEL} not built; run make -C kernels/gfx1151/qwen4 kernels")
    kernel_bin = KERNEL.read_bytes()
    out = bytearray(8 * BUF_SLOTS * 4)
    outs, _ = run_case.run_kernel(
        kernel_bin, [bytes(out)], [container.seg_ref(0)], grid_x, block_x)
    vals = struct.unpack("<" + "I" * (8 * BUF_SLOTS),
                         outs[0][:4 * 8 * BUF_SLOTS])
    for i, name in enumerate(NAMES):
        arr = vals[i * BUF_SLOTS:(i + 1) * BUF_SLOTS][:grid_x]
        print(f"{name:>5}: {list(arr)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())