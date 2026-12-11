#!/usr/bin/env python3
"""Golden-encoding tests for toolchain/rdna35_gfx11.inc (RDNA 3.5 / gfx1151).

Every case assembles a NASM macro invocation from
``toolchain/rdna35_gfx11.inc`` with ``nasm -f bin`` and compares the emitted
bytes against the same instruction assembled by LLVM MC with:

    $LLVM_MC --triple=amdgcn-amd-amdhsa --mcpu=gfx1151 -show-encoding

``LLVM_MC`` is resolved exactly like ``LLVM_OBJDUMP`` in rdna.py:
CLI/env ``LLVM_MC`` first (CI sets it to the distro llvm-mc, see
``.github/workflows/ci.yml``), then the ROCm default
``/opt/rocm/llvm/bin/llvm-mc``.

The whole suite skips cleanly when nasm or llvm-mc is missing, so the
toolchain-less workstation still runs ``python3 -m unittest discover tests``.
"""
import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
INCLUDE = REPO_ROOT / "toolchain" / "rdna35_gfx11.inc"

DEFAULT_LLVM_MC = "/opt/rocm/llvm/bin/llvm-mc"
TRIPLE = "amdgcn-amd-amdhsa"
MCPU = "gfx1151"


def resolve_llvm_mc():
    """Pick llvm-mc: $LLVM_MC (path or on PATH) > ROCm default."""
    cand = os.environ.get("LLVM_MC") or DEFAULT_LLVM_MC
    if os.path.isabs(cand):
        return cand if os.path.exists(cand) else None
    return shutil.which(cand)


def toolchain_available():
    return shutil.which("nasm") is not None and resolve_llvm_mc() is not None


def nasm_assemble(body: str) -> bytes:
    """Assemble `body` (macro invocations) with the gfx11 include; return .text bytes."""
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "case.asm"
        out = Path(td) / "case.bin"
        src.write_text(f'%include "{INCLUDE}"\n' + body, encoding="ascii")
        proc = subprocess.run(
            ["nasm", "-f", "bin", "-o", str(out), str(src)],
            capture_output=True, text=True,
        )
        if proc.returncode != 0:
            raise AssertionError(
                f"nasm failed for:\n{body}\n--- nasm stderr ---\n{proc.stderr}")
        return out.read_bytes()


_ENC_RE = re.compile(r";\s*encoding:\s*\[?((?:0x[0-9a-fA-F]{2},?\s*)+)\]?")


def llvm_mc_bytes(asm_line: str) -> bytes:
    """Assemble one instruction with llvm-mc and return its encoding bytes."""
    llvm_mc = resolve_llvm_mc()
    proc = subprocess.run(
        [llvm_mc, f"--triple={TRIPLE}", f"--mcpu={MCPU}", "-show-encoding"],
        input=asm_line + "\n", capture_output=True, text=True,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"llvm-mc failed for: {asm_line}\n--- stderr ---\n{proc.stderr}")
    m = _ENC_RE.search(proc.stdout)
    if not m:
        raise AssertionError(
            f"llvm-mc produced no encoding for: {asm_line}\n{proc.stdout}")
    return bytes(int(b, 16) for b in re.findall(r"0x[0-9a-fA-F]{2}", m.group(1)))


@unittest.skipUnless(toolchain_available(),
                     "nasm or llvm-mc not available (set LLVM_MC to override)")
class TestRdna35Gfx11Encodings(unittest.TestCase):
    """Byte-for-byte golden comparison: NASM macro vs llvm-mc gfx1151."""

    maxDiff = None

    def check(self, nasm_call: str, llvm_src: str):
        self.assertEqual(
            nasm_assemble("    " + nasm_call + "\n"),
            llvm_mc_bytes(llvm_src),
            msg=f"macro {nasm_call!r} != llvm-mc {llvm_src!r}",
        )

    # --- s_endpgm (copy-promoted from gfx12: byte-identical) --------------
    def test_s_endpgm(self):
        self.check("R4_S_ENDPGM", "s_endpgm")

    # --- s_barrier (gfx11 single-instruction barrier) ---------------------
    def test_s_barrier(self):
        self.check("R11_S_BARRIER", "s_barrier")

    # --- s_waitcnt vmcnt / lgkmcnt / combined ------------------------------
    def test_s_waitcnt_vmcnt(self):
        for n in (0, 1, 2, 3, 7, 15, 31, 62, 63):
            with self.subTest(vmcnt=n):
                self.check(f"R11_S_WAITCNT_VM {n}", f"s_waitcnt vmcnt({n})")

    def test_s_waitcnt_lgkmcnt(self):
        for n in (0, 1, 2, 5, 7, 15):
            with self.subTest(lgkmcnt=n):
                self.check(f"R11_S_WAITCNT_LGKM {n}", f"s_waitcnt lgkmcnt({n})")

    def test_s_waitcnt_combined(self):
        for vm, lg in ((0, 0), (1, 2), (3, 5), (5, 3), (0, 15),
                       (31, 15), (63, 0), (62, 7)):
            with self.subTest(vmcnt=vm, lgkmcnt=lg):
                self.check(f"R11_S_WAITCNT_VMLGKM {vm}, {lg}",
                           f"s_waitcnt vmcnt({vm}) lgkmcnt({lg})")

    # --- global_load_b32 (64-bit V_MUBUF, saddr operand required) ---------
    def test_global_load_b32(self):
        cases = (
            (5, 6, 2, 16),
            (5, 6, 2, 0),
            (5, 6, 2, -16),
            (5, 6, 2, 4095),
            (5, 6, 2, -4096),
            (100, 200, 100, 16),
            (255, 254, 104, 63),
        )
        for vdst, vaddr, saddr, off in cases:
            with self.subTest(vdst=vdst, vaddr=vaddr, saddr=saddr, off=off):
                self.check(
                    f"R11_GLOBAL_LOAD_B32 {vdst}, {vaddr}, {saddr}, {off}",
                    f"global_load_b32 v{vdst}, v{vaddr}, s[{saddr}:{saddr + 1}] "
                    + (f"offset:{off}" if off else ""),
                )

    # --- global_store_b32 (64-bit V_MUBUF, saddr operand required) --------
    def test_global_store_b32(self):
        cases = (
            (5, 6, 2, 16),
            (5, 6, 2, 0),
            (5, 6, 2, -16),
            (100, 200, 100, 64),
            (255, 254, 104, 4095),
        )
        for vdata, vaddr, saddr, off in cases:
            with self.subTest(vdata=vdata, vaddr=vaddr, saddr=saddr, off=off):
                self.check(
                    f"R11_GLOBAL_STORE_B32 {vdata}, {vaddr}, {saddr}, {off}",
                    f"global_store_b32 v{vdata}, v{vaddr}, s[{saddr}:{saddr + 1}] "
                    + (f"offset:{off}" if off else ""),
                )


if __name__ == "__main__":
    unittest.main()