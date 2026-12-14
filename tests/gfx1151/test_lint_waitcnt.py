"""Offline: no gfx1151 kernel waits only on LGKM with global loads in flight."""
import glob
import os
import sys
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))
sys.path.insert(0, os.path.join(ROOT, "scripts", "ci"))
import lint_waitcnt  # noqa: E402


class LintWaitcntTests(unittest.TestCase):
    def test_flags_lgkm_wait_after_global_load(self):
        bad = ("R11_GLOBAL_LOAD_SADDR_B32 14, 10, 8\n"
               "R11_S_WAITCNT_LGKM 0\n"
               "R4_V_MUL_F32_E32 1, R_VSRC(14), 2\n")
        self.assertEqual(lint_waitcnt.lint(bad), [(2, 1)])

    def test_accepts_vm_and_combined_waits(self):
        ok = ("R11_GLOBAL_LOAD_SADDR_B32 14, 10, 8\nR11_S_WAITCNT_VM 0\n"
              "R11_GLOBAL_LOAD_SADDR_B32 15, 10, 8\nR11_S_WAITCNT_VMLGKM 0, 0\n"
              "R11_S_LOAD_B256 4, 0, 0\nR11_S_WAITCNT_LGKM 0\n")
        self.assertEqual(lint_waitcnt.lint(ok), [])

    def test_ignores_comments(self):
        self.assertEqual(lint_waitcnt.lint(
            "; R11_GLOBAL_LOAD_SADDR_B32 in a comment\nR11_S_WAITCNT_LGKM 0\n"), [])

    def test_repo_kernels_are_clean(self):
        files = sorted(glob.glob(os.path.join(
            ROOT, "kernels", "gfx1151", "**", "*.asm"), recursive=True))
        self.assertTrue(files)
        findings = {f: lint_waitcnt.lint(open(f).read()) for f in files}
        self.assertEqual({f: v for f, v in findings.items() if v}, {})


if __name__ == "__main__":
    unittest.main()
