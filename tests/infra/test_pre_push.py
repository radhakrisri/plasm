#!/usr/bin/env python3
"""Unit tests for scripts/pre-push.sh — the pre-push decision logic.

The real script is copied into a temp repo whose callees (scripts/verify.sh,
scripts/strix/run.sh, python3) are stubs, so the dispatch decisions are
asserted without running the full gate, ssh/rsync, or the unit suite.
Stdlib only, no toolchain required — must pass in CI's ubuntu:26.04 container.
"""
import os
import stat
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
PRE_PUSH = REPO_ROOT / "scripts" / "pre-push.sh"

STUB_PYTHON3 = """\
#!/bin/sh
printf '%s\\n' "$@" >> "$STUB_LOG_DIR/python3-argv"
echo "--- python3-argv entry ---" >> "$STUB_LOG_DIR/python3-argv"
exit "${STUB_PYTHON3_EXIT:-0}"
"""


class PrePushTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

        # Temp repo with the real pre-push.sh copied in and stubbed callees.
        self.repo = self.root / "repo"
        (self.repo / "scripts" / "strix").mkdir(parents=True)
        (self.repo / "tests").mkdir()
        self.repo_pre_push = self.repo / "scripts" / "pre-push.sh"
        self.repo_pre_push.write_text(PRE_PUSH.read_text())

        # Stub callees. They log argv to STUB_LOG_DIR and exit with
        # STUB_<TOOL>_EXIT (default 0).
        self.stubbin = self.root / "bin"
        self.stubbin.mkdir()
        self.logdir = self.root / "log"
        self.logdir.mkdir()
        for tool in ("verify.sh", "run.sh"):
            p = self.stubbin / tool
            upper = tool.replace(".sh", "").upper()
            p.write_text(
                "#!/bin/sh\n"
                "printf '%s\\n' \"$@\" >> \"$STUB_LOG_DIR/" + tool + "-argv\"\n"
                "exit \"${STUB_" + upper + "_EXIT:-0}\"\n"
            )
            p.chmod(p.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        # Stub callees live at the paths pre-push.sh execs relative to the repo.
        (self.repo / "scripts" / "verify.sh").symlink_to(self.stubbin / "verify.sh")
        (self.repo / "scripts" / "strix" / "run.sh").symlink_to(self.stubbin / "run.sh")

        # python3 stub on PATH.
        pystub = self.stubbin / "python3"
        pystub.write_text(STUB_PYTHON3)
        pystub.chmod(pystub.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

        # An executable objdump stub used for the LLVM_OBJDUMP cases.
        self.objdump = self.root / "llvm-objdump"
        self.objdump.write_text("#!/bin/sh\nexit 0\n")
        self.objdump.chmod(self.objdump.stat().st_mode | stat.S_IXUSR)
        # The hermetic PATH below hides bash itself, so resolve it up front.
        self.bash = shutil.which("bash")

    # -- helpers ---------------------------------------------------------

    def _stub(self, name):
        """Add a fake executable to the stub bin dir."""
        p = self.stubbin / name
        p.write_text("#!/bin/sh\nexit 0\n")
        p.chmod(p.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    def _run(self, env_extra=None):
        env = {
            # hermetic PATH: only the stub dir (no nasm/llvm-* leaks)
            "PATH": str(self.stubbin),
            "STUB_LOG_DIR": str(self.logdir),
            "HOME": str(self.root),
            # Never leak a host's /opt/rocm/llvm/bin/llvm-objdump.
            "PLASM_ROCM_OBJDUMP": str(self.root / "no-rocm-objdump"),
        }
        if env_extra:
            env.update(env_extra)
        return subprocess.run(
            [self.bash, str(self.repo_pre_push)],
            cwd=self.repo, env=env, capture_output=True, text=True,
        )

    def _argv_log(self, tool):
        f = self.logdir / f"{tool}-argv"
        if not f.exists():
            return []
        return f.read_text().splitlines()

    def _python3_calls(self):
        """List of python3 invocations, one list of args per call."""
        raw = self._argv_log("python3")
        calls, cur = [], []
        for line in raw:
            if line == "--- python3-argv entry ---":
                if cur:
                    calls.append(cur)
                cur = []
                continue
            cur.append(line)
        if cur:
            calls.append(cur)
        return calls

    # -- remote path ------------------------------------------------------

    def test_remote_env_var_runs_full_gate_on_host(self):
        self._stub("nasm"); self._stub("llvm-mc")
        r = self._run({"PLASM_PREPUSH_REMOTE": "strix-1"})
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(self._argv_log("run.sh"),
                         ["strix-1", "--", "scripts/verify.sh"])
        # the local gate must not run, no toolchain-free path either
        self.assertEqual(self._argv_log("verify.sh"), [])
        self.assertEqual(self._python3_calls(), [])

    def test_remote_env_var_parameterizes_host(self):
        r = self._run({"PLASM_PREPUSH_REMOTE": "strix-2"})
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(self._argv_log("run.sh"),
                         ["strix-2", "--", "scripts/verify.sh"])

    # -- full local path ---------------------------------------------------

    def test_full_toolchain_runs_full_gate(self):
        self._stub("nasm"); self._stub("llvm-mc"); self._stub("llvm-objdump")
        r = self._run()
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertTrue((self.logdir / "verify.sh-argv").exists(),
                        "verify.sh was not invoked")
        self.assertEqual(self._python3_calls(), [])

    def test_objdump_via_llvm_objdump_env_var(self):
        self._stub("nasm"); self._stub("llvm-mc")
        r = self._run({"LLVM_OBJDUMP": str(self.objdump)})
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertTrue((self.logdir / "verify.sh-argv").exists(),
                        "verify.sh was not invoked with LLVM_OBJDUMP set")

    def test_objdump_via_path_without_env_var(self):
        self._stub("nasm"); self._stub("llvm-mc"); self._stub("llvm-readelf")
        self._stub("llvm-objdump")  # on PATH, no LLVM_OBJDUMP
        r = self._run({"LLVM_OBJDUMP": ""})
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertTrue((self.logdir / "verify.sh-argv").exists())

    # -- toolchain-free path ----------------------------------------------

    def test_missing_toolchain_runs_toolchain_free_checks(self):
        r = self._run()
        self.assertEqual(r.returncode, 0, r.stderr)
        calls = self._python3_calls()
        self.assertEqual(calls, [
            ["-m", "unittest", "discover", "tests"],
            ["scripts/check-workflow-yaml.py"],
        ])
        self.assertEqual(self._argv_log("verify.sh"), [])
        self.assertNotIn("verify.sh", self._argv_log("run.sh"))

    def test_missing_toolchain_prints_clear_note(self):
        r = self._run()
        self.assertEqual(r.returncode, 0, r.stderr)
        note = r.stdout + r.stderr
        self.assertIn("CI", note)
        self.assertIn("scripts/strix/run.sh strix-1 -- scripts/verify.sh", note)

    def test_llvm_objdump_env_var_pointing_at_missing_file_is_toolchain_free(self):
        self._stub("nasm"); self._stub("llvm-mc")
        r = self._run({"LLVM_OBJDUMP": str(self.root / "does-not-exist")})
        self.assertEqual(r.returncode, 0, r.stderr)
        calls = self._python3_calls()
        self.assertEqual(calls[0], ["-m", "unittest", "discover", "tests"])

    def test_only_missing_one_tool_is_toolchain_free(self):
        self._stub("nasm"); self._stub("llvm-mc")  # no objdump
        r = self._run()
        self.assertEqual(r.returncode, 0, r.stderr)
        calls = self._python3_calls()
        self.assertEqual(calls[0], ["-m", "unittest", "discover", "tests"])

    def test_failing_unittest_step_exits_nonzero(self):
        r = self._run({"STUB_PYTHON3_EXIT": "7"})
        self.assertEqual(r.returncode, 7, r.stderr)

    def test_remote_note_mentions_remote_host(self):
        r = self._run({"PLASM_PREPUSH_REMOTE": "strix-2"})
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("strix-2", r.stdout + r.stderr)


if __name__ == "__main__":
    unittest.main()
