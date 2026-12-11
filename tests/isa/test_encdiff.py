"""Unit tests for scripts/isa/encdiff.py (gfx12 -> gfx11 encoding delta).

Tests cover the pure functions (no llvm tools required):
  - parse_macros(): macro name -> (arity, emitted dword count), recursive
  - classify_objdump(): gfx12 vs gfx11 disassembly -> same/different/absent
  - wrap_amdgpu_elf(): ELF e_flags for gfx1201 (0x4E) and gfx1151 (0x4A)

Run: python3 -m unittest discover -s tests -v   (from repo root)
"""
import struct
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "isa"))

import encdiff  # noqa: E402

FIXTURE_INC = """\
%macro T_SOP 1
    dd (0xBF800000 | ((%1) & 0xFFFF))
%endmacro

%macro T_SMEM 2
    dd (0xF4000000 | (((%1) & 0x7F) << 6))
    dd ((124 << 25) | ((%2) & 0xFFFFFF))
%endmacro

%macro T_GLOBAL 3
    dd (0xEE040000 | ((%3) & 0x7F))
    dd ((%1) & 0xFF)
    dd ((((%2) & 0xFFFFFF) << 8) | ((%3) & 0xFF))
%endmacro

%macro T_COMPOSITE 1
    T_SOP %1
    T_SMEM 1, %1
%endmacro

; a comment mentioning %macro NOT_A_MACRO 9
; dd inside a comment must not count
"""


class ParseMacrosTest(unittest.TestCase):
    def setUp(self):
        self.macros = encdiff.parse_macros(FIXTURE_INC)

    def test_arity_and_length(self):
        self.assertEqual(self.macros["T_SOP"], (1, 1))
        self.assertEqual(self.macros["T_SMEM"], (2, 2))
        self.assertEqual(self.macros["T_GLOBAL"], (3, 3))

    def test_composite_length_is_sum(self):
        # T_COMPOSITE = T_SOP (1 dword) + T_SMEM (2 dwords) = 3
        self.assertEqual(self.macros["T_COMPOSITE"], (1, 3))

    def test_comment_not_parsed(self):
        self.assertNotIn("NOT_A_MACRO", self.macros)


def _objdump_out(instructions, longs=0):
    """Fake llvm-objdump -d output: instructions is a list of 'text' lines."""
    lines = ["Disassembly of section .text:", ""]
    addr = 0
    for text in instructions:
        lines.append(f"\t{text}  // {addr:016x}")
        addr += 4
    for _ in range(longs):
        lines.append(f"\t.long 0xdeadbeef  // {addr:016x}")
        addr += 4
    return "\n".join(lines) + "\n"


class ClassifyObjdumpTest(unittest.TestCase):
    def test_same(self):
        out = _objdump_out(["s_endpgm"])
        self.assertEqual(encdiff.classify_objdump(out, out), "same")

    def test_different(self):
        g12 = _objdump_out(["global_load_b32 v5, v6, s[2:3] offset:16"])
        g11 = _objdump_out(["global_load_b32 v5, v6 offset:16"])
        self.assertEqual(encdiff.classify_objdump(g12, g11), "different")

    def test_absent_on_gfx11(self):
        g12 = _objdump_out(["s_barrier_signal -1"])
        g11 = _objdump_out([], longs=1)
        self.assertEqual(encdiff.classify_objdump(g12, g11), "absent")

    def test_absent_marker_words(self):
        g12 = _objdump_out(["s_wait_dscnt 0x0"])
        g11 = _objdump_out([], longs=1)
        self.assertEqual(encdiff.classify_objdump(g12, g11), "absent")
        # 'invalid' or '<unknown>' also mean absent
        g11b = _objdump_out(["<unknown>"])
        self.assertEqual(encdiff.classify_objdump(g12, g11b), "absent")


class WrapElfTest(unittest.TestCase):
    def test_e_flags(self):
        for eflags, want in ((0x4E, b"\x4e\x00\x00\x00"), (0x4A, b"\x4a\x00\x00\x00")):
            elf = encdiff.wrap_amdgpu_elf(b"\x00\xb0\xbf\xbf", "k", e_flags=eflags)
            # e_flags lives at ELF header offset 0x30
            self.assertEqual(elf[0x30:0x34], want)
            self.assertEqual(elf[:4], b"\x7fELF")


class ClassifyMcTest(unittest.TestCase):
    def test_encoding_parse(self):
        out = "\ts_waitcnt vmcnt(0)   ; encoding: [0xf7,0x03,0x89,0xbf]\n"
        self.assertEqual(encdiff.parse_mc_encoding(out), [0xF7, 0x03, 0x89, 0xBF])

    def test_encoding_missing(self):
        self.assertIsNone(encdiff.parse_mc_encoding("error: no such instruction"))

    def test_classify_mc_pair(self):
        same = ([0xF7], [0xF7])
        self.assertEqual(encdiff.classify_mc(*same), "same")
        diff = ([0xF7], [0x01])
        self.assertEqual(encdiff.classify_mc(*diff), "different")
        absent = ([0xF7], None)
        self.assertEqual(encdiff.classify_mc(*absent), "absent")


if __name__ == "__main__":
    unittest.main()