#!/usr/bin/env python3
"""F5a E11 regression: k_touch's workgroup-0 guard must be VERIFIABLE.

The pre-F5a k_touch read ttmp9 for workgroup_id_x AFTER the scratch-pointer
load clobbered s[0:1] (gfx1151 delivers workgroup_id_x in s2 -- isa-delta.md
§5.1, and ttmp9 reads 0 on this silicon), so the "only workgroup 0 stores"
guard admitted EVERY workgroup.  Its verify could not tell: every writer
stored the same tag (idempotent), so verify=OK was vacuous.

The fixed kernel (a) reads s2 into s3 BEFORE the clobbering load and (b)
stores workgroup_id_x (== 0 for the only writer) into a sentinel dword at
byte 1024 (dword 256, past any block_x <= 256 thread region).  stub_runner
pre-POISONS (0xDEADBEEF) each dispatch's 2 KiB scratch region and checks:
  scratch[tid] == tag      for tid < block_x   (the store happened)
  scratch[tid] == poison   for block_x <= tid < 256 (nothing extra wrote)
  scratch[256] == 0        (sentinel: only workgroup 0 wrote it)

These tests make the guard class of bug unhideable:
  test_fixed_stub_verify_ok           -- the shipped kernel passes; this is
                                         RED against the pre-fix k_touch.bin
                                         (it never writes the sentinel, so
                                         the poison there fails verify).
  test_inverted_guard_detected        -- patch s_cbranch_scc0 -> scc1 (WG 0
                                         skips, every other WG stores): the
                                         sentinel ends up nonzero and verify
                                         MUST fail.  Deterministic.
  test_guard_admitting_none_detected  -- patch s_mov_b32 s3, s2 -> s3, s0
                                         (guard compares the kernarg-pointer
                                         low half, never zero): no stores at
                                         all, the poison in the thread region
                                         MUST fail verify.  Deterministic.

Requirements to run (skips elsewhere are CI failures via the strix-1
no-skip gate, same convention as the other tests in this package):
  * a Strix host with /dev/kfd,
  * kernels/gfx1151/qwen4/build/stub_runner and build/k_touch.bin built
    (`make -C kernels/gfx1151/qwen4 stub`).
On shared hosts wrap the run in `flock /srv/plasm/gpu.lock`.
"""
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
QWEN4 = REPO_ROOT / "kernels" / "gfx1151" / "qwen4"
STUB_RUNNER = QWEN4 / "build" / "stub_runner"
K_TOUCH = QWEN4 / "build" / "k_touch.bin"

GRAPH_MAGIC = 0x46344831  # 'F4H1' as a little-endian u32 (engine/graph.py)

# (grid_x, block_x) sites: grid_x is TOTAL threads, so WGs = grid_x/block_x.
# Every site has >= 4 workgroups and block_x spans all three legal values
# {32, 128, 256}.
SITES = [(4096, 32), (8192, 128), (1024, 256), (256, 32)]


def _write_graph(path: Path) -> None:
    rec = struct.pack("<II", GRAPH_MAGIC, len(SITES))
    for grid_x, block_x in SITES:
        rec += struct.pack("<IIII", grid_x, block_x, 0, 2)
    path.write_bytes(rec)


def _run_stub(graph: Path, blob: Path, steps: int = 2) -> subprocess.CompletedProcess:
    return subprocess.run(
        [str(STUB_RUNNER), str(graph), str(blob), str(steps)],
        capture_output=True, text=True, timeout=120, cwd=str(REPO_ROOT),
    )


def _patch_dword(blob: bytes, match_mask: int, match_val: int,
                 transform) -> bytes:
    """Replace the single dword whose (dw & mask) == val with transform(dw)."""
    hits = [i for i in range(0, len(blob) - 3, 4)
            if (struct.unpack_from("<I", blob, i)[0] & match_mask) == match_val]
    assert len(hits) == 1, f"expected exactly 1 patch site, found {len(hits)}"
    i = hits[0]
    dw = struct.unpack_from("<I", blob, i)[0]
    return blob[:i] + struct.pack("<I", transform(dw)) + blob[i + 4:]


def _patch_bytes(blob: bytes, old: bytes, new: bytes) -> bytes:
    assert blob.count(old) == 1, f"expected exactly 1 {old.hex()} site, found {blob.count(old)}"
    i = blob.find(old)
    return blob[:i] + new + blob[i + len(old):]


class TestTouchGuard(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not Path("/dev/kfd").exists():
            raise unittest.SkipTest("no /dev/kfd: test_touch_guard needs a "
                                    "Strix host (the no-skip gate enforces "
                                    "a real run in CI)")
        for p in (STUB_RUNNER, K_TOUCH):
            if not p.exists():
                raise unittest.SkipTest(
                    f"missing {p}: run `make -C kernels/gfx1151/qwen4 stub`")

    def test_fixed_stub_verify_ok(self):
        """The shipped k_touch passes the non-vacuous verify.

        RED against the pre-fix k_touch.bin: it never stores the sentinel
        dword, which stays at the runner's poison value -> exit 6."""
        with tempfile.TemporaryDirectory() as td:
            g = Path(td) / "graph.bin"
            _write_graph(g)
            r = _run_stub(g, K_TOUCH)
        self.assertEqual(r.returncode, 0,
                         f"stub_runner failed ({r.returncode}):\n{r.stdout}{r.stderr}")
        self.assertIn("verify=OK", r.stdout)

    def test_inverted_guard_detected(self):
        """s_cbranch_scc0 -> s_cbranch_scc1: WG 0 skips, all others store.

        The sentinel then holds a nonzero workgroup id (last writer wins,
        and WG 0 never writes), so verify MUST fail with the sentinel
        message.  Deterministic."""
        blob = bytearray(K_TOUCH.read_bytes())
        # s_cbranch_scc0 = 0xBFA1xxxx -> s_cbranch_scc1 = 0xBFA2xxxx
        patched = _patch_dword(bytes(blob), 0xFFFF0000, 0xBFA10000,
                               lambda dw: (dw & 0xFFFF) | 0xBFA20000)
        with tempfile.TemporaryDirectory() as td:
            g = Path(td) / "graph.bin"
            _write_graph(g)
            p = Path(td) / "k_touch_inverted.bin"
            p.write_bytes(patched)
            r = _run_stub(g, p)
        self.assertEqual(r.returncode, 6,
                         f"inverted guard must fail verify, got rc={r.returncode}:\n"
                         f"{r.stdout}{r.stderr}")
        self.assertIn("guard sentinel", r.stdout + r.stderr)

    def test_guard_admitting_none_detected(self):
        """s_mov_b32 s3, s2 -> s_mov_b32 s3, s0: guard never admits a WG.

        s0 at kernel entry is the low half of the kernarg pointer (nonzero),
        so no workgroup stores; the thread region stays poisoned and verify
        MUST fail.  Deterministic."""
        blob = K_TOUCH.read_bytes()
        # s_mov_b32 s3, s2 = BE830002 (LE: 02 00 83 BE)
        # s_mov_b32 s3, s0 = BE830000 (LE: 00 00 83 BE)
        patched = _patch_bytes(blob, bytes.fromhex("020083be"),
                               bytes.fromhex("000083be"))
        with tempfile.TemporaryDirectory() as td:
            g = Path(td) / "graph.bin"
            _write_graph(g)
            p = Path(td) / "k_touch_never.bin"
            p.write_bytes(patched)
            r = _run_stub(g, p)
        self.assertEqual(r.returncode, 6,
                         f"admit-none guard must fail verify, got rc={r.returncode}:\n"
                         f"{r.stdout}{r.stderr}")
        self.assertIn("verify mismatch", r.stdout + r.stderr)


if __name__ == "__main__":
    unittest.main()