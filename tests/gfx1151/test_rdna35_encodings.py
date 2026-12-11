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

    # --- global_load_b32 (64-bit V_MUBUF, "off" form, design 6.2) ----------
    # No saddr operand: the address is a 64-bit VGPR pair v[addr:addr+1]
    # and the resource field is S_NULL (0x7C). This is the form clang emits
    # for flat-pointer access on gfx1151.
    def test_global_load_b32(self):
        cases = (
            (5, 6, 16),
            (5, 6, 0),
            (5, 6, -16),
            (5, 6, 4095),
            (5, 6, -4096),
            (100, 200, 16),
            (255, 254, 63),
        )
        for vdst, vaddr, off in cases:
            with self.subTest(vdst=vdst, vaddr=vaddr, off=off):
                self.check(
                    f"R11_GLOBAL_LOAD_B32 {vdst}, {vaddr}, {off}",
                    f"global_load_b32 v{vdst}, v[{vaddr}:{vaddr + 1}], off"
                    + (f" offset:{off}" if off else ""),
                )

    # --- global_store_b32 (64-bit V_MUBUF, "off" form) ----------------------
    # Operand order matches llvm-mc/clang and the gfx12 R4 macro: the
    # ADDRESS (vaddr pair) comes first, the DATA (vdata) second.
    def test_global_store_b32(self):
        cases = (
            (5, 6, 16),
            (5, 6, 0),
            (5, 6, -16),
            (100, 200, 64),
            (254, 255, 4095),
        )
        for vaddr, vdata, off in cases:
            with self.subTest(vaddr=vaddr, vdata=vdata, off=off):
                self.check(
                    f"R11_GLOBAL_STORE_B32 {vaddr}, {vdata}, {off}",
                    f"global_store_b32 v[{vaddr}:{vaddr + 1}], v{vdata}, off"
                    + (f" offset:{off}" if off else ""),
                )

    # --- global load/store widths: remaining ops (batch 2) ------------------
    # 64-bit V_MUBUF op bases (dw0 bits [23:16]): load u8=0x42 i8=0x46
    # u16=0x4A b32=0x52 b64=0x56 b128=0x5E; store b32=0x6A b64=0x6E
    # b128=0x76. All in the "off" form. Pair/group operands take their base
    # register (v[5:6] -> 5); the vaddr operand is always a 64-bit pair.
    def test_global_widths(self):
        cases = (
            ("R11_GLOBAL_LOAD_U8 5, 6, 16",
             "global_load_u8 v5, v[6:7], off offset:16"),
            ("R11_GLOBAL_LOAD_U8 5, 6, 0",
             "global_load_u8 v5, v[6:7], off"),
            ("R11_GLOBAL_LOAD_I8 5, 6, 16",
             "global_load_i8 v5, v[6:7], off offset:16"),
            ("R11_GLOBAL_LOAD_I8 5, 6, 0",
             "global_load_i8 v5, v[6:7], off"),
            ("R11_GLOBAL_LOAD_U16 5, 6, 16",
             "global_load_u16 v5, v[6:7], off offset:16"),
            ("R11_GLOBAL_LOAD_U16 100, 200, -16",
             "global_load_u16 v100, v[200:201], off offset:-16"),
            ("R11_GLOBAL_LOAD_U16 5, 6, 0",
             "global_load_u16 v5, v[6:7], off"),
            # pair widths: macro takes the pair base register
            ("R11_GLOBAL_LOAD_B64 5, 7, 16",
             "global_load_b64 v[5:6], v[7:8], off offset:16"),
            ("R11_GLOBAL_LOAD_B64 5, 7, 0",
             "global_load_b64 v[5:6], v[7:8], off"),
            ("R11_GLOBAL_LOAD_B128 5, 20, 16",
             "global_load_b128 v[5:8], v[20:21], off offset:16"),
            ("R11_GLOBAL_LOAD_B128 5, 20, 0",
             "global_load_b128 v[5:8], v[20:21], off"),
            ("R11_GLOBAL_STORE_B64 10, 5, 16",
             "global_store_b64 v[10:11], v[5:6], off offset:16"),
            ("R11_GLOBAL_STORE_B64 10, 5, 0",
             "global_store_b64 v[10:11], v[5:6], off"),
            ("R11_GLOBAL_STORE_B128 10, 5, 16",
             "global_store_b128 v[10:11], v[5:8], off offset:16"),
            ("R11_GLOBAL_STORE_B128 10, 5, 0",
             "global_store_b128 v[10:11], v[5:8], off"),
        )
        for nasm_call, llvm_src in cases:
            with self.subTest(case=nasm_call):
                self.check(nasm_call, llvm_src)


if __name__ == "__main__":
    unittest.main()