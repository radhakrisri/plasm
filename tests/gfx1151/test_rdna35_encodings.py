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


def llvm_mc_seq_bytes(asm_lines) -> bytes:
    """Assemble a sequence of instructions and return all encoding bytes
    concatenated (one encoding per input line, in order)."""
    llvm_mc = resolve_llvm_mc()
    proc = subprocess.run(
        [llvm_mc, f"--triple={TRIPLE}", f"--mcpu={MCPU}", "-show-encoding"],
        input="\n".join(asm_lines) + "\n", capture_output=True, text=True,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"llvm-mc failed for:\n{chr(10).join(asm_lines)}"
            f"\n--- stderr ---\n{proc.stderr}")
    matches = _ENC_RE.findall(proc.stdout)
    if len(matches) != len(asm_lines):
        raise AssertionError(
            f"llvm-mc produced {len(matches)} encodings for "
            f"{len(asm_lines)} instructions:\n{proc.stdout}")
    return b"".join(
        bytes(int(b, 16) for b in re.findall(r"0x[0-9a-fA-F]{2}", m))
        for m in matches)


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
    # (isa-delta 4.8). Encoding: dw0 = (op<<25) | 0x100 | (dst<<17) |
    # (src1<<9) | src0 with op=0x0F (min) / 0x10 (max); the 0x100 constant
    # bit distinguishes these from the gfx12 NUM encodings.
    def test_v_min_max_f32(self):
        cases = (
            ("R11_V_MIN_F32_E32 1, 2, 3", "v_min_f32_e32 v1, v2, v3"),
            ("R11_V_MAX_F32_E32 1, 2, 3", "v_max_f32_e32 v1, v2, v3"),
            ("R11_V_MIN_F32_E32 0, 0, 0", "v_min_f32_e32 v0, v0, v0"),
            ("R11_V_MAX_F32_E32 0, 0, 0", "v_max_f32_e32 v0, v0, v0"),
            ("R11_V_MIN_F32_E32 200, 150, 100", "v_min_f32_e32 v200, v150, v100"),
            ("R11_V_MAX_F32_E32 200, 150, 100", "v_max_f32_e32 v200, v150, v100"),
            ("R11_V_MAX_F32_E32 255, 254, 253", "v_max_f32_e32 v255, v254, v253"),
        )
        for nasm_call, llvm_src in cases:
            with self.subTest(case=nasm_call):
                self.check(nasm_call, llvm_src)

    # --- DPP ops (design 6.1, copy-promoted from gfx12: byte-identical) ----
    # v_mov_b32_dpp with quad_perm / row modifiers — the forms the wave32
    # reduction path needs. The 16-bit DPP control word occupies dw1[23:8];
    # the row/bank masks (4 bits each) live in dw1[31:24] as
    # (row_mask << 4) | bank_mask, and the macros hardcode row_mask:0xf
    # bank_mask:0xf (the 0xFF base) exactly like the gfx12 R4 macro. The
    # named DPP_* constants make the reduction path readable; their bit
    # layouts were derived by probing llvm-mc and agree between Ubuntu LLVM
    # 21 (CI) and ROCm LLVM 24 (strix hosts) on every case below.
    #   quad_perm:[p0,p1,p2,p3] -> p0 | p1<<2 | p2<<4 | p3<<6   (dw1[15:8]=0)
    #   row_shl/shr/ror/xmask:n -> 0x0100 | op<<4 | n, op: shl=0 shr=1
    #   ror=2 xmask=6 (n = 1..3, or the xmask value 1/2/4/8)
    # Note llvm-mc only parses row_mask/bank_mask when a row modifier is
    # present, and only with values it accepts; the wave32 forms all use
    # row_mask:0xf bank_mask:0xf.
    def test_v_mov_b32_dpp(self):
        cases = (
            ("R4_V_MOV_B32_DPP 1, 2, DPP_QUAD_PERM(1,0,3,2)",
             "v_mov_b32_dpp v1, v2 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf"),
            ("R4_V_MOV_B32_DPP 3, 4, DPP_QUAD_PERM(2,3,0,1)",
             "v_mov_b32_dpp v3, v4 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf"),
            ("R4_V_MOV_B32_DPP 5, 6, DPP_ROW_XMASK(4)",
             "v_mov_b32_dpp v5, v6 row_xmask:4 row_mask:0xf bank_mask:0xf"),
            ("R4_V_MOV_B32_DPP 7, 8, DPP_ROW_XMASK(8)",
             "v_mov_b32_dpp v7, v8 row_xmask:8 row_mask:0xf bank_mask:0xf"),
            ("R4_V_MOV_B32_DPP 10, 11, DPP_ROW_SHL(1)",
             "v_mov_b32_dpp v10, v11 row_shl:1 row_mask:0xf bank_mask:0xf"),
            ("R4_V_MOV_B32_DPP 12, 13, DPP_ROW_SHR(2)",
             "v_mov_b32_dpp v12, v13 row_shr:2 row_mask:0xf bank_mask:0xf"),
            ("R4_V_MOV_B32_DPP 14, 15, DPP_ROW_ROR(3)",
             "v_mov_b32_dpp v14, v15 row_ror:3 row_mask:0xf bank_mask:0xf"),
            ("R4_V_MOV_B32_DPP 255, 254, DPP_QUAD_PERM(3,2,1,0)",
             "v_mov_b32_dpp v255, v254 quad_perm:[3,2,1,0] row_mask:0xf bank_mask:0xf"),
            ("R4_V_MOV_B32_DPP 0, 1, DPP_QUAD_PERM(0,0,0,0)",
             "v_mov_b32_dpp v0, v1 quad_perm:[0,0,0,0] row_mask:0xf bank_mask:0xf"),
        )
        for nasm_call, llvm_src in cases:
            with self.subTest(case=nasm_call):
                self.check(nasm_call, llvm_src)

    # --- wave32 reduction sequence (R4_WAVE32_SUM_F32) ----------------------
    # The whole butterfly + bpermute reduction byte-for-byte against the
    # llvm-mc sequence. This also pins that the named DPP_* constants
    # produce exactly the bytes of the raw ctrl words (0x00B1, 0x004E,
    # 0x0164, 0x0168) they replace in the macro body.
    def test_wave32_sum_f32_sequence(self):
        llvm_src = (
            "v_add_f32_dpp v0, v0, v0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n"
            "v_add_f32_dpp v0, v0, v0 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n"
            "v_add_f32_dpp v0, v0, v0 row_xmask:4 row_mask:0xf bank_mask:0xf\n"
            "v_add_f32_dpp v0, v0, v0 row_xmask:8 row_mask:0xf bank_mask:0xf\n"
            "v_mov_b32_e32 v1, 64\n"
            "ds_bpermute_b32 v1, v1, v0\n"
            "s_waitcnt lgkmcnt(0)\n"
            "v_add_f32_e32 v0, v0, v1"
        )
        self.assertEqual(
            nasm_assemble("    R4_WAVE32_SUM_F32 0, 1\n"),
            llvm_mc_seq_bytes(llvm_src.splitlines()),
            msg="R4_WAVE32_SUM_F32 0, 1 != llvm-mc wave32 reduction sequence",
        )

    # --- VOPD dual-issue (design 6.1, copy-promoted from gfx12) --------------
    # v_dual_fmac_f32 / v_dual_mul_f32: two VOP1 half-instructions in one
    # 8-byte encoding. dw0 = opcode | srcX0[8:0] | vsrcX1[16:9];
    # dw1 = dstX[31:24] | (dstY>>1)[23:17] | srcY1[16:9] | srcY0[8:0].
    # src0 VGPRs encode as 256+n (callers pass R_VSRC(n)); scalar src0
    # encodes as the plain SGPR number. dstY uses a 7-bit >>1 field because
    # the hardware requires dstX and dstY to have OPPOSITE parity (the
    # parity of dstY is implied by dstX). Operand constraints (llvm-mc,
    # identical on gfx1151 and gfx1201, LLVM 21 and ROCm LLVM 24):
    #   * dstX and dstY must have opposite parity;
    #   * the two src0 (and src1) operands must use different VGPR banks —
    #     llvm-mc rejects the same VGPR for both halves ("src0 operands must
    #     use different VGPR banks"); scalar operands are exempt.
    # NOTE: the kernel-local gfx12 pattern that reuses one VGPR for both
    # halves' src0 (k_delta128_b4_fast.asm) is rejected by llvm-mc on both
    # targets; porting those kernels needs distinct src0 registers.
    def test_v_dual_fmac_f32(self):
        cases = (
            ("R4_V_DUAL_FMAC_F32 0, R_VSRC(2), 3, 1, R_VSRC(5), 6",
             "v_dual_fmac_f32 v0, v2, v3 :: v_dual_fmac_f32 v1, v5, v6"),
            ("R4_V_DUAL_FMAC_F32 100, R_VSRC(101), 102, 103, R_VSRC(104), 105",
             "v_dual_fmac_f32 v100, v101, v102 :: v_dual_fmac_f32 v103, v104, v105"),
            ("R4_V_DUAL_FMAC_F32 24, R_VSRC(7), 32, 25, R_VSRC(8), 33",
             "v_dual_fmac_f32 v24, v7, v32 :: v_dual_fmac_f32 v25, v8, v33"),
            ("R4_V_DUAL_FMAC_F32 1, 1, 3, 4, 1, 6",
             "v_dual_fmac_f32 v1, s1, v3 :: v_dual_fmac_f32 v4, s1, v6"),
        )
        for nasm_call, llvm_src in cases:
            with self.subTest(case=nasm_call):
                self.check(nasm_call, llvm_src)

    def test_v_dual_mul_f32(self):
        cases = (
            ("R4_V_DUAL_MUL_F32 1, R_VSRC(2), 3, 4, R_VSRC(5), 6",
             "v_dual_mul_f32 v1, v2, v3 :: v_dual_mul_f32 v4, v5, v6"),
            ("R4_V_DUAL_MUL_F32 2, R_VSRC(3), 4, 3, R_VSRC(5), 6",
             "v_dual_mul_f32 v2, v3, v4 :: v_dual_mul_f32 v3, v5, v6"),
            ("R4_V_DUAL_MUL_F32 100, R_VSRC(101), 102, 103, R_VSRC(104), 105",
             "v_dual_mul_f32 v100, v101, v102 :: v_dual_mul_f32 v103, v104, v105"),
            ("R4_V_DUAL_MUL_F32 1, 1, 3, 4, 1, 6",
             "v_dual_mul_f32 v1, s1, v3 :: v_dual_mul_f32 v4, s1, v6"),
            ("R4_V_DUAL_MUL_F32 0, 2, 3, 1, 2, 6",
             "v_dual_mul_f32 v0, s2, v3 :: v_dual_mul_f32 v1, s2, v6"),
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