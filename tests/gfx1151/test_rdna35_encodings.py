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

    # --- global load/store "saddr" form (classic MUBUF) ----------------------
    # address = s[saddr:saddr+1] + voffset + off; the saddr field holds the
    # RAW SGPR pair register number (s[4:5] -> 4, s[104:105] -> 104).  This
    # is the form the hardware-verified kernels/gfx1151/k_smoke.asm uses for
    # its pointer-from-kernarg accesses; kernels whose pointers live in SGPR
    # pairs use it to avoid S->V moves.  (design.md 6.5 excludes gfx12's
    # OPTIONAL-saddr-operand globals, not this classic gfx11-native form.)
    def test_global_saddr_form(self):
        cases = (
            ("R11_GLOBAL_LOAD_SADDR_U16 15, 12, 4",
             "global_load_u16 v15, v12, s[4:5]"),
            ("R11_GLOBAL_LOAD_SADDR_U16 100, 200, 104",
             "global_load_u16 v100, v200, s[104:105]"),
            ("R11_GLOBAL_LOAD_SADDR_B32 5, 6, 4",
             "global_load_b32 v5, v6, s[4:5]"),
            ("R11_GLOBAL_LOAD_SADDR_B32 5, 6, 104",
             "global_load_b32 v5, v6, s[104:105]"),
            ("R11_GLOBAL_LOAD_SADDR_B32 255, 254, 0",
             "global_load_b32 v255, v254, s[0:1]"),
            # pair widths: the macro takes the pair/group base register
            ("R11_GLOBAL_LOAD_SADDR_B64 16, 11, 6",
             "global_load_b64 v[16:17], v11, s[6:7]"),
            ("R11_GLOBAL_LOAD_SADDR_B64 5, 7, 6",
             "global_load_b64 v[5:6], v7, s[6:7]"),
            ("R11_GLOBAL_LOAD_SADDR_B128 16, 11, 4",
             "global_load_b128 v[16:19], v11, s[4:5]"),
            ("R11_GLOBAL_STORE_SADDR_B32 0, 1, 0",
             "global_store_b32 v0, v1, s[0:1]"),
            ("R11_GLOBAL_STORE_SADDR_B32 6, 1, 2",
             "global_store_b32 v6, v1, s[2:3]"),
            ("R11_GLOBAL_STORE_SADDR_B32 255, 254, 104",
             "global_store_b32 v255, v254, s[104:105]"),
            # 4-arg offset form (optional 4th operand, default 0): one base
            # pointer addressing a fixed sub-row.  The QK-norm+RoPE kernel
            # loads the gate half at +1024 and stores the rotated y1 half at
            # +128 through a single saddr base.  3-arg call sites are pinned
            # above and must stay byte-identical (off defaults to 0).
            ("R11_GLOBAL_LOAD_SADDR_B32 3, 1, 8, 1024",
             "global_load_b32 v3, v1, s[8:9] offset:1024"),
            ("R11_GLOBAL_LOAD_SADDR_B32 5, 6, 4, 0",
             "global_load_b32 v5, v6, s[4:5]"),
            ("R11_GLOBAL_LOAD_SADDR_B32 100, 200, 104, -16",
             "global_load_b32 v100, v200, s[104:105] offset:-16"),
            ("R11_GLOBAL_STORE_SADDR_B32 1, 13, 4, 128",
             "global_store_b32 v1, v13, s[4:5] offset:128"),
            ("R11_GLOBAL_STORE_SADDR_B32 6, 1, 2, 0",
             "global_store_b32 v6, v1, s[2:3]"),
        )
        for nasm_call, llvm_src in cases:
            with self.subTest(case=nasm_call):
                self.check(nasm_call, llvm_src)

    def test_global_store_saddr_b32_matches_k_smoke_hardware_bytes(self):
        # k_smoke.asm's store `global_store_b32 v0, v1, s[0:1]` is the
        # hardware-verified ground truth on strix-1 (256/256 outputs, 20/20
        # runs, zero kernel-log faults).  Pin the macro to those exact bytes.
        self.assertEqual(
            nasm_assemble("    R11_GLOBAL_STORE_SADDR_B32 0, 1, 0\n").hex().upper(),
            "00006ADC00010000",
        )

    # --- inline float constants (copy-promoted 240..248) ---------------------
    # Every value 240..248 is a valid gfx1151 VOP inline float constant; the
    # whole family was verified BYTE-IDENTICAL to gfx12 with llvm-mc
    # -show-encoding (E54) before promoting the %defines into this include.
    # These had ZERO golden coverage on gfx11 before M3.  Note R_INV2PI is
    # 1/(2*pi) = 0.15915494f = 0x3E22F983 (NOT 0x3F22F983 = 2/pi); the
    # hex-bit pattern below is what llvm-mc maps onto inline constant 248.
    def test_inline_float_constants(self):
        cases = (
            ("R4_V_MUL_F32_E32 9, R_F05, 9",    "v_mul_f32 v9, 0x3F000000, v9"),
            ("R4_V_MUL_F32_E32 9, R_FN05, 9",   "v_mul_f32 v9, 0xBF000000, v9"),
            ("R4_V_MUL_F32_E32 9, R_F1, 9",     "v_mul_f32 v9, 0x3F800000, v9"),
            ("R4_V_MUL_F32_E32 9, R_FN1, 9",    "v_mul_f32 v9, 0xBF800000, v9"),
            ("R4_V_MUL_F32_E32 9, R_F2, 9",     "v_mul_f32 v9, 0x40000000, v9"),
            ("R4_V_MUL_F32_E32 9, R_FN2, 9",    "v_mul_f32 v9, 0xC0000000, v9"),
            ("R4_V_MUL_F32_E32 9, R_F4, 9",     "v_mul_f32 v9, 0x40800000, v9"),
            ("R4_V_MUL_F32_E32 9, R_FN4, 9",    "v_mul_f32 v9, 0xC0800000, v9"),
            ("R4_V_MUL_F32_E32 9, R_INV2PI, 9", "v_mul_f32 v9, 0x3E22F983, v9"),
            # same constants on the add form (different opcode, same src0)
            ("R4_V_ADD_F32_E32 7, R_INV2PI, 7", "v_add_f32 v7, 0x3E22F983, v7"),
        )
        for nasm_call, llvm_src in cases:
            with self.subTest(case=nasm_call):
                self.check(nasm_call, llvm_src)

    # --- v_add_f32 / v_mul_f32 literal form (R4_V_*_F32_LIT) ----------------
    # The LIT macros take a full 32-bit immediate as a trailing dword; src0
    # = 0xFF selects the literal (non-inline-constant) encoding.  llvm-mc is
    # forced onto the same path for any value that is NOT one of the 240..248
    # inline constants, so these values are deliberately outside that set.
    # Previously had ZERO golden coverage on gfx11 (the "opcode 4 vs 3" bug
    # scare was a hand-decode error - E53 assembled these and diffed against
    # llvm-mc: byte-identical).
    def test_v_f32_lit(self):
        cases = (
            ("R4_V_ADD_F32_LIT 7, 0x358637BD, 7",  "v_add_f32 v7, 0x358637BD, v7"),
            ("R4_V_ADD_F32_LIT 0, 0x41200000, 0",  "v_add_f32 v0, 0x41200000, v0"),
            ("R4_V_MUL_F32_LIT 9, 0x3F4CCCCD, 9",  "v_mul_f32 v9, 0x3F4CCCCD, v9"),
            ("R4_V_MUL_F32_LIT 9, 0xC1200000, 9",  "v_mul_f32 v9, 0xC1200000, v9"),
            ("R4_V_MUL_F32_LIT 255, 0x358637BD, 254", "v_mul_f32 v255, 0x358637BD, v254"),
        )
        for nasm_call, llvm_src in cases:
            with self.subTest(case=nasm_call):
                self.check(nasm_call, llvm_src)

    # --- SMEM scalar loads (classic SMECMD, isa-delta 4.5) ------------------
    # gfx1151 SMEM: dw0 = 0xF4000000 | (sdst<<6) | (sbase>>1) | (width<<16),
    # width sel b32=0x00 b64=0x04 b128=0x08 b256=0x0C; dw1 = (S_NULL<<25) |
    # (offset & 0x1FFFFF) with a 21-bit SIGNED offset [-0x100000, 0xFFFFF].
    # NOTE: the gfx12 R4_S_LOAD_B32 masks the offset 24-bit, so for NEGATIVE
    # offsets gfx12 sign-extends (e.g. -16 -> 0xF8FFFFF0) while gfx1151 keeps
    # a 21-bit field (-16 -> 0xF81FFFF0). b32 is therefore NOT safely
    # copy-promotable from gfx12; the negative-offset cases below pin the
    # gfx1151 behaviour (llvm-mc is golden).
    def test_s_load_b32(self):
        cases = (
            (1, 0, 0x10),
            (1, 0, -0x10),
            (1, 0, 0xFFFFF),
            (1, 0, -0x100000),
            (7, 104, 0x40),
            (0, 0, 0),
        )
        for sdst, sbase, off in cases:
            with self.subTest(sdst=sdst, sbase=sbase, off=off):
                self.check(
                    f"R11_S_LOAD_B32 {sdst}, {sbase}, {off}",
                    f"s_load_b32 s{sdst}, s[{sbase}:{sbase + 1}], {off}",
                )

    # --- SMEM wide loads: b64/b128/b256 (new gfx1151 width encoding) -------
    # sdst is the destination base (pair/group); sbase is the even source
    # pair base. Offset is 21-bit signed (same field as b32).
    def test_s_load_wide(self):
        cases = (
            ("R11_S_LOAD_B64 8, 104, 0x40",
             "s_load_b64 s[8:9], s[104:105], 0x40"),
            ("R11_S_LOAD_B64 8, 104, -0x10",
             "s_load_b64 s[8:9], s[104:105], -0x10"),
            ("R11_S_LOAD_B128 8, 104, 0x40",
             "s_load_b128 s[8:11], s[104:105], 0x40"),
            ("R11_S_LOAD_B128 0, 2, 0x10",
             "s_load_b128 s[0:3], s[2:3], 0x10"),
            ("R11_S_LOAD_B256 8, 104, 0x40",
             "s_load_b256 s[8:15], s[104:105], 0x40"),
            ("R11_S_LOAD_B256 0, 2, -0x10",
             "s_load_b256 s[0:7], s[2:3], -0x10"),
        )
        for nasm_call, llvm_src in cases:
            with self.subTest(case=nasm_call):
                self.check(nasm_call, llvm_src)

    def test_v_dot4_i32_i8(self):
        """Golden bytes PINNED, not compared against llvm-mc (signedness was
        settled on gfx1151 hardware).

        design 6.3 / isa-delta 4.7: gfx12's R4_V_DOT4_I32_I8 encodes iu8 +
        neg_lo via the 0x78000000 dw1 bits; gfx1151 instead has a NATIVE
        signed v_dot4_i32_i8, so the macro is re-derived on the gfx11-native
        encoding. dw1 field map: src0=bits[7:0], src1=bits[16:9],
        src2=bits[25:18]; base 0x7C020100 carries constant 1-bits at 8/17.

        dw1 bits [30:29] are the i8-vs-iu8 SIGNEDNESS selector:
          * 0x7c -> v_dot4_i32_i8  (both sources signed int8)   <- this macro
          * 0x1c -> v_dot4_i32_iu8 (src1 unsigned)
        the same 0x60000000 delta as gfx12's 0x78 (i8) / 0x18 (iu8).

        Two llvm-mc versions disagree on gfx1151 ``v_dot4_i32_i8``:
          * ROCm LLVM 24 (strix-1, golden):  ...0207127C  (i8, signed)
          * Ubuntu LLVM 21 (CI distro pkg):  ...0207121C  (the iu8 bytes!)
        LLVM 21 has a gfx1151 gap and emits the iu8 encoding for i8, so a
        test that trusts "whatever llvm-mc is on PATH" would be wrong on CI.

        Settled on HARDWARE (strix-1, kernels/gfx1151 KFD smoke harness, under
        flock): v2=0x80FF7F01 (i8 bytes 1,127,-1,-128), v3=0xFE02FF03
        (3,-1,2,-2), v4=0; ``v_dot4_i32_i8 v5,v2,v3,v4``; the smoke pattern is
        written only if v5==130 (the signed dot product 1*3+127*-1+-1*2+
        -128*-2): encoding ...0207127C (this macro / ROCm LLVM 24) gives
        SMOKE PASS 256/256, encoding ...0207121C (Ubuntu LLVM 21) MISMATCHES
        every lane. => 0x7c is the hardware-correct signed-i8 encoding. The
        pinned bytes below were verified against ROCm LLVM 24 on strix-1.
        """
        cases = (
            ("R4_V_DOT4_I32_I8 1, 2, 3, 4",         "014016CC0207127C"),
            ("R4_V_DOT4_I32_I8 0, 0, 0, 0",         "004016CC0001027C"),
            ("R4_V_DOT4_I32_I8 10, 100, 200, 250",  "0A4016CC6491EB7F"),
            ("R4_V_DOT4_I32_I8 255, 254, 253, 252", "FF4016CCFEFBF37F"),
        )
        for nasm_call, golden_hex in cases:
            with self.subTest(case=nasm_call):
                self.assertEqual(
                    nasm_assemble("    " + nasm_call + "\n").hex().upper(),
                    golden_hex,
                    msg=f"macro {nasm_call!r} != hardware-pinned golden bytes "
                        f"(0x7c signed-i8, verified on gfx1151 hardware; see "
                        f"docstring for the ROCm-LLVM-24 vs Ubuntu-LLVM-21 delta)",
                )

    # --- v_min_f32 / v_max_f32 (classic, design 6.2) -----------------------
    # gfx1151 has NO v_min_num_f32/v_max_num_f32 (llvm-mc rejects them); it
    # offers only the CLASSIC v_min_f32/v_max_f32, which have DIFFERENT NaN
    # semantics (classic propagates NaN, the NUM variants ignore it). Kernels
    # written against the gfx12 NUM variants must clamp explicitly on gfx11
    # (isa-delta 4.8). Encoding: dw0 = (op<<25) | (dst<<17) | (src1<<9) |
    # src0 with op=0x0F (min) / 0x10 (max); src0 bit [8] selects VGPR (1) vs
    # SGPR (0), so VGPR sources are written R_VSRC(n) and bare numbers are
    # SGPRs.  (An earlier macro revision OR'd a constant 0x100 into src0,
    # which made bare SGPR sources read UNINITIALIZED VGPRs - the Q8_1 clamp
    # bug: d stayed right via R_VSRC but s/qs became CWSR garbage. The
    # SGPR cases below pin the fix.)
    def test_v_min_max_f32(self):
        cases = (
            ("R11_V_MIN_F32_E32 1, R_VSRC(2), 3", "v_min_f32_e32 v1, v2, v3"),
            ("R11_V_MAX_F32_E32 1, R_VSRC(2), 3", "v_max_f32_e32 v1, v2, v3"),
            ("R11_V_MIN_F32_E32 0, R_VSRC(0), 0", "v_min_f32_e32 v0, v0, v0"),
            ("R11_V_MAX_F32_E32 0, R_VSRC(0), 0", "v_max_f32_e32 v0, v0, v0"),
            ("R11_V_MIN_F32_E32 200, R_VSRC(150), 100", "v_min_f32_e32 v200, v150, v100"),
            ("R11_V_MAX_F32_E32 200, R_VSRC(150), 100", "v_max_f32_e32 v200, v150, v100"),
            ("R11_V_MAX_F32_E32 255, R_VSRC(254), 253", "v_max_f32_e32 v255, v254, v253"),
            # SGPR src0 (bit [8] = 0): the Q8_1 clamp pattern from
            # q8_1_inline_r11.inc (clamp q to +/-127.0f held in SGPRs).
            # These fail if the macro forces src0 bit [8].
            ("R11_V_MIN_F32_E32 12, 22, 12", "v_min_f32_e32 v12, s22, v12"),
            ("R11_V_MAX_F32_E32 12, 23, 12", "v_max_f32_e32 v12, s23, v12"),
            ("R11_V_MIN_F32_E32 3, 2, 3", "v_min_f32_e32 v3, s2, v3"),
            ("R11_V_MAX_F32_E32 1, 105, 2", "v_max_f32_e32 v1, s105, v2"),
        )
        for nasm_call, llvm_src in cases:
            with self.subTest(case=nasm_call):
                self.check(nasm_call, llvm_src)

    # --- WMMA iu8 / iu4 (design 6.2, isa-delta 4.9) ------------------------
    # gfx1151 WMMA fragment layout differs from gfx12: iu8 uses 4-VGPR A/B
    # fragments (gfx12 uses 2), and iu4 (opcode 0xCC45) is gfx1151-only.
    # gfx1151 also requires a 4th immediate operand. iu8 and iu4 share the
    # dw1 layout; only the dw0 opcode nibble differs. dw0 = 0xCC444000 (iu8)
    # / 0xCC454000 (iu4) | dst; dw1 = 0x1A020100 | (imm<<18) | (B<<9) | A,
    # with A=bits[7:0], B=bits[16:9], imm=bits[26:18].
    def test_wmma_iu8(self):
        cases = (
            ("R11_V_WMMA_I32_16X16X16_IU8 16, 24, 28, 0",
             "v_wmma_i32_16x16x16_iu8 v[16:23], v[24:27], v[28:31], 0"),
            ("R11_V_WMMA_I32_16X16X16_IU8 16, 24, 28, 8",
             "v_wmma_i32_16x16x16_iu8 v[16:23], v[24:27], v[28:31], 8"),
            ("R11_V_WMMA_I32_16X16X16_IU8 64, 64, 68, 0",
             "v_wmma_i32_16x16x16_iu8 v[64:71], v[64:67], v[68:71], 0"),
        )
        for nasm_call, llvm_src in cases:
            with self.subTest(case=nasm_call):
                self.check(nasm_call, llvm_src)

    def test_wmma_iu4(self):
        cases = (
            ("R11_V_WMMA_I32_16X16X16_IU4 16, 24, 26, 0",
             "v_wmma_i32_16x16x16_iu4 v[16:23], v[24:25], v[26:27], 0"),
            ("R11_V_WMMA_I32_16X16X16_IU4 16, 24, 26, 8",
             "v_wmma_i32_16x16x16_iu4 v[16:23], v[24:25], v[26:27], 8"),
        )
        for nasm_call, llvm_src in cases:
            with self.subTest(case=nasm_call):
                self.check(nasm_call, llvm_src)


if __name__ == "__main__":
    unittest.main()