#!/usr/bin/env python3
"""Extract raw Q5_K rows from the real model for the golden fixtures.

Slices rows (n, e) of blk.32.ffn_gate_exps.weight (Q5_K, dims [K=2048,
N=512, E=256], ne0 contiguous) and writes each K=2048 row (8 super-blocks
of 256 elements, 8*176 = 1408 bytes) as row_<i>_n<n>_e<e>.q5k.bin next to
this script (or to --outdir).  Run on a strix host with the model present:

    python3 tests/gfx1151/fixtures/q5k_golden/extract_rows.py [outdir]

The raw bytes alone are not the golden: feed them to q5k_golden.c (built
against the pinned llama.cpp in the eval-qwen-llama image) to produce the
reference f32 dumps — see generate.sh.
"""
import hashlib
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO_ROOT))

from kernels.gfx1151.qwen4.parity import gguf_tensor  # noqa: E402

TENSOR = "blk.32.ffn_gate_exps.weight"
# (n, e) pairs: first row/expert, neighbour, middle, last row/last expert.
ROWS = [(0, 0), (1, 0), (256, 128), (511, 255)]

BLOCK_ELEMS = 256   # Q5_K super-block
BLOCK_BYTES = 176   # Q5_K super-block (d2+dmin2+scales12+qh32+qs128)


def main() -> int:
    outdir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent
    outdir.mkdir(parents=True, exist_ok=True)

    model = gguf_tensor.load_model(gguf_tensor.default_model_dir())
    sh, t = model._by_name[TENSOR]
    ne0, ne1, ne2 = t.dims[0], t.dims[1], t.dims[2]
    assert t.type_name == "Q5_K", t.type_name
    assert ne0 % BLOCK_ELEMS == 0, "rows must be super-block aligned"

    manifest = {
        "tensor": TENSOR,
        "type": t.type_name,
        "dims": list(t.dims),
        "shard": Path(sh.path).name,
        "ggml_commit": "1579b02545274244eb159d204218d8dfab37baf0",
        "rows": [],
    }
    for i, (n, e) in enumerate(ROWS):
        elem = e * ne0 * ne1 + n * ne0          # ne0 fastest-varying
        start = sh.data_base + t.offset + elem // BLOCK_ELEMS * BLOCK_BYTES
        nbytes = ne0 // BLOCK_ELEMS * BLOCK_BYTES
        with sh._open() as f:
            f.seek(start)
            data = f.read(nbytes)
        assert len(data) == nbytes, f"short read at {start:#x}"
        name = f"row_{i}_n{n}_e{e}.q5k.bin"
        (outdir / name).write_bytes(data)
        ref_name = name.replace(".q5k.bin", ".ref.f32.bin")
        manifest["rows"].append({
            "file": name,
            "ref_file": ref_name,
            "n": n, "e": e,
            "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
        })
        print(f"{name}: {len(data)} bytes sha256={manifest['rows'][-1]['sha256'][:16]}")

    (outdir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"manifest.json written ({len(manifest['rows'])} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())