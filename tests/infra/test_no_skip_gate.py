#!/usr/bin/env python3
"""Unit tests for the CI no-skip gate (task F0.6, milestone 4).

The LLVM_MC lesson from the E1 evaluation: gfx1151 golden-encoding tests
under tests/gfx151/ silently SKIPPED in CI because llvm-mc was missing, and
the job stayed green while nothing was verified. `scripts/ci/no_skip_gate.py`
runs unittest over a package and fails if the summary reports any skip (or
zero tests ran).

These tests prove the gate logic fails on a DELIBERATELY skipped golden test
in a temporary package, and passes on a package with no skips.

Run:  python3 -m unittest tests.infra.test_no_skip_gate -v
"""

import os
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts", "ci"))

import no_skip_gate  # noqa: E402

GATE = os.path.join(REPO_ROOT, "scripts", "ci", "no_skip_gate.py")


class ParseSummaryTests(unittest.TestCase):
    def test_ok_with_skips(self):
        s = no_skip_gate.parse_summary(
            "Ran 12 tests in 1.234s\n\nOK (skipped=3)\n")
        self.assertEqual(s["ran"], 12)
        self.assertEqual(s["skipped"], 3)

    def test_failed_with_mixed_counts(self):
        s = no_skip_gate.parse_summary(
            "Ran 42 tests in 9.8s\n\nFAILED (failures=2, errors=1, skipped=4)\n")
        self.assertEqual((s["ran"], s["failures"], s["errors"], s["skipped"]),
                         (42, 2, 1, 4))

    def test_plain_ok(self):
        s = no_skip_gate.parse_summary("Ran 5 tests in 0.1s\n\nOK\n")
        self.assertEqual((s["ran"], s["skipped"]), (5, 0))

    def test_no_summary(self):
        s = no_skip_gate.parse_summary("boom\n")
        self.assertEqual(s["ran"], 0)


class GateEndToEndTests(unittest.TestCase):
    """The gate must fail on a deliberately skipped golden test."""

    def make_pkg(self, *files):
        tmp = tempfile.TemporaryDirectory(prefix="noskip-test-")
        self.addCleanup(tmp.cleanup)
        pkg = os.path.join(tmp.name, "pkg")
        os.mkdir(pkg)
        with open(os.path.join(pkg, "__init__.py"), "w") as f:
            pass
        for name, body in files:
            with open(os.path.join(pkg, name), "w") as f:
                f.write(body)
        return pkg

    def run_gate(self, pkg):
        return subprocess.run(
            [sys.executable, GATE, "--package", pkg, "--top-dir", pkg],
            capture_output=True, text=True)

    def test_passes_when_nothing_skipped(self):
        pkg = self.make_pkg(("test_ok.py",
                             "import unittest\n"
                             "class T(unittest.TestCase):\n"
                             "    def test_pass(self):\n"
                             "        self.assertTrue(True)\n"))
        proc = self.run_gate(pkg)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("ran=1", proc.stdout)
        self.assertIn("skipped=0", proc.stdout)

    def test_fails_on_deliberately_skipped_golden_test(self):
        # Mirrors tests/gfx1151 golden encodings skipping without LLVM_MC.
        pkg = self.make_pkg(("test_golden.py",
                             "import os\n"
                             "import unittest\n"
                             "@unittest.skipUnless(os.environ.get('NO_SUCH_TOOL'),\n"
                             "                      'LLVM_MC missing')\n"
                             "class TestGolden(unittest.TestCase):\n"
                             "    def test_encoding(self):\n"
                             "        pass\n"))
        proc = self.run_gate(pkg)
        self.assertNotEqual(proc.returncode, 0,
                            "gate must fail when a golden test is skipped")
        out = proc.stdout + proc.stderr
        self.assertIn("skipped=1", out)
        self.assertIn("test_encoding", out)  # names the skipped test

    def test_fails_when_package_is_empty(self):
        pkg = self.make_pkg()
        proc = self.run_gate(pkg)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("ran=0", proc.stdout + proc.stderr)

    def test_fails_on_failures_too(self):
        pkg = self.make_pkg(("test_bad.py",
                             "import unittest\n"
                             "class T(unittest.TestCase):\n"
                             "    def test_fail(self):\n"
                             "        self.fail('nope')\n"))
        proc = self.run_gate(pkg)
        self.assertNotEqual(proc.returncode, 0)

    def test_names_failing_and_erroring_tests_with_reason(self):
        # A failure must be diagnosable from the CI log alone (a #49 gpu-job
        # failure printed only counts, so the culprit could not be named).
        pkg = self.make_pkg(("test_bad.py",
                             "import unittest\n"
                             "class T(unittest.TestCase):\n"
                             "    def test_fail(self):\n"
                             "        \"\"\"Docstring shown by -v between header and dashes.\"\"\"\n"
                             "        self.fail('nope-marker')\n"
                             "    def test_err(self):\n"
                             "        raise RuntimeError('boom-marker')\n"))
        proc = self.run_gate(pkg)
        out = proc.stdout + proc.stderr
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("failing tests:", out)
        self.assertIn("test_fail", out)
        self.assertIn("test_err", out)
        self.assertIn("nope-marker", out)
        self.assertIn("boom-marker", out)


if __name__ == "__main__":
    unittest.main()