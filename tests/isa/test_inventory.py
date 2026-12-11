"""Unit tests for scripts/isa/inventory.py (macro usage inventory).

Fixture layout mirrors the plasm repo shape:

    fixtures/
      toolchain/defs.inc                 ; defines FOO BAR BAZ COMPOSITE + LOCAL_ONLY
      kernels/gfx1201/qwen4/k1.asm       ; FOO x2
      kernels/gfx1201/qwen4-dflash2/k2.asm ; FOO x1, BAR x1, commented FOO (ignored)
      kernels/gfx1201/dense/k3.asm       ; BAZ x1
      kernels/gfx1201/kfd.asm            ; COMPOSITE x1
      baremetal/x.inc                    ; BAR x1, LOCAL_ONLY x1

Run: python3 -m unittest discover -s tests -v   (from repo root)
"""
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "isa"))

import inventory  # noqa: E402

FIXTURE_FILES = {
    "toolchain/defs.inc": """\
%macro FOO 1
    dd 0x11110000 | %1
%endmacro
%macro BAR 2
    dd 0x22220000 | %1
%endmacro
%macro BAZ 0
    dd 0x33330000
%endmacro
%macro COMPOSITE 1
    FOO %1
%endmacro
%macro LOCAL_ONLY 0
    dd 0
%endmacro
""",
    "kernels/gfx1201/qwen4/k1.asm": """\
bits 64
%include "../../../toolchain/defs.inc"
    FOO 1
    FOO 2
    R4_S_ENDPGM 0
""",
    "kernels/gfx1201/qwen4-dflash2/k2.asm": """\
%include "../../../toolchain/defs.inc"
    FOO 3
    BAR 1, 2
    ; FOO 99  <- commented out, must not count
""",
    "kernels/gfx1201/dense/k3.asm": """\
%include "../../../toolchain/defs.inc"
    BAZ
""",
    "kernels/gfx1201/kfd.asm": """\
%include "../defs.inc"
    COMPOSITE 5
""",
    "baremetal/x.inc": """\
%include "../../toolchain/defs.inc"
    BAR 3, 4
    LOCAL_ONLY
""",
}


class InventoryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        for rel, content in FIXTURE_FILES.items():
            p = root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content)
        cls.root = root
        cls.inv = inventory.build_inventory(root)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_macro_definitions_collected(self):
        self.assertEqual(
            sorted(self.inv["macros"]),
            ["BAR", "BAZ", "COMPOSITE", "FOO", "LOCAL_ONLY"],
        )
        self.assertEqual(self.inv["macros"]["FOO"], "toolchain/defs.inc")

    def test_per_family_counts(self):
        counts = self.inv["usage"]
        self.assertEqual(counts["FOO"]["qwen4"], 2)
        self.assertEqual(counts["FOO"]["qwen4-dflash2"], 1)
        self.assertEqual(counts["FOO"]["gfx1201-common"], 0)
        self.assertEqual(counts["BAR"]["qwen4-dflash2"], 1)
        self.assertEqual(counts["BAR"]["baremetal"], 1)
        self.assertEqual(counts["BAZ"]["dense"], 1)
        self.assertEqual(counts["COMPOSITE"]["gfx1201-common"], 1)
        self.assertEqual(counts["LOCAL_ONLY"]["baremetal"], 1)

    def test_commented_usage_not_counted(self):
        # qwen4-dflash2 has "; FOO 99" which must be ignored.
        self.assertEqual(self.inv["usage"]["FOO"]["qwen4-dflash2"], 1)

    def test_family_totals(self):
        totals = self.inv["family_totals"]
        self.assertEqual(totals["qwen4"], 2)
        self.assertEqual(totals["qwen4-dflash2"], 2)
        self.assertEqual(totals["baremetal"], 2)
        self.assertEqual(totals["dense"], 1)
        self.assertEqual(totals["gfx1201-common"], 1)

    def test_unused_macros(self):
        # All fixture macros are used somewhere:
        self.assertEqual(self.inv["unused"], [])
        # With a used_names override, everything else counts as unused:
        inv2 = type(self).build_inventory_with({"FOO", "BAR"})
        self.assertEqual(inv2["unused"], ["BAZ", "COMPOSITE", "LOCAL_ONLY"])

    @classmethod
    def build_inventory_with(cls, names):
        return inventory.build_inventory(cls.root, used_names=names)

    def test_markdown_renders(self):
        md = inventory.to_markdown(self.inv)
        self.assertIn("FOO", md)
        self.assertIn("qwen4-dflash2", md)
        self.assertIn("unused", md.lower())


if __name__ == "__main__":
    unittest.main()