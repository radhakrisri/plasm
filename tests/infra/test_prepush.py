#!/usr/bin/env python3
"""Unit tests for the pre-push hook decision logic (task F0.4).

`scripts/prepush.sh` decides what the pre-push gate runs on this machine:

  * full   — local toolchain present (nasm AND llvm-objdump/llvm-mc):
             run the full offline gate `scripts/verify.sh`.
  * remote — `PLASM_PREPUSH_REMOTE=<host>` is set: run the full gate on a
             Strix Halo host via `scripts/strix/run.sh <host> -- scripts/verify.sh`.
  * lite   — toolchain missing and no remote: run only the toolchain-free
             checks (unittest discover + workflow YAML syntax check) and print
             a note that the full gate runs in CI and on a strix host.

The decision is exercised with stubbed toolchain programs placed first on
PATH; ROCm discovery is hermetic via `PLASM_ROCM_LLVM_DIR`.

Run:  python3 -m unittest discover -s tests/infra -v
"""

import os
import subprocess
import tempfile
import unittest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))
PREPUSH = os.path.join(REPO_ROOT, "scripts", "prepush.sh")


def write_stub(directory, name, body="#!/bin/sh\nexit 0\n"):
    path = os.path.join(directory, name)
    with open(path, "w") as f:
        f.write(body)
    os.chmod(path, 0o755)


class PrepushDecideTests(unittest.TestCase):
    """`scripts/prepush.sh decide` must print exactly one mode."""

    def run_decide(self, path_dirs, env_extra=None):
        env = {
            "PATH": os.pathsep.join(path_dirs),
            # Hermetic: no ROCm under this directory.
            "PLASM_ROCM_LLVM_DIR": self.rocm_dir,
        }
        if env_extra:
            env.update(env_extra)
        proc = subprocess.run(
            ["/bin/bash", PREPUSH, "decide"],
            capture_output=True, text=True, env=env,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        return proc.stdout.strip()

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="prepush-test-")
        self.addCleanup(self._tmp.cleanup)
        tmp = self._tmp.name
        self.bare = os.path.join(tmp, "bare")
        self.rocm_dir = os.path.join(tmp, "no-rocm")
        os.mkdir(self.bare)
        os.mkdir(self.rocm_dir)

    def stub_path(self, *tools):
        """A stub bin dir containing the given fake executables."""
        d = os.path.join(self._tmp.name, "bin-" + "-".join(tools))
        os.makedirs(d, exist_ok=True)
        for tool in tools:
            write_stub(d, tool)
        return d

    def test_lite_when_nasm_missing(self):
        # llvm present, nasm missing -> lite.
        mode = self.run_decide([self.stub_path("llvm-objdump")])
        self.assertEqual(mode, "lite")

    def test_lite_when_llvm_missing(self):
        # nasm present, no llvm-objdump/llvm-mc -> lite.
        mode = self.run_decide([self.stub_path("nasm")])
        self.assertEqual(mode, "lite")

    def test_lite_when_both_missing(self):
        mode = self.run_decide([self.bare])
        self.assertEqual(mode, "lite")

    def test_full_when_nasm_and_llvm_objdump_present(self):
        mode = self.run_decide([self.stub_path("nasm", "llvm-objdump")])
        self.assertEqual(mode, "full")

    def test_full_when_nasm_and_llvm_mc_present(self):
        mode = self.run_decide([self.stub_path("nasm", "llvm-mc")])
        self.assertEqual(mode, "full")

    def test_full_when_llvm_objdump_env_points_at_executable(self):
        bin_d = self.stub_path("nasm", "llvm-objdump")
        objdump = os.path.join(bin_d, "llvm-objdump")
        mode = self.run_decide([bin_d], {"LLVM_OBJDUMP": objdump})
        self.assertEqual(mode, "full")

    def test_remote_when_prepush_remote_set_and_toolchain_missing(self):
        mode = self.run_decide(
            [self.bare], {"PLASM_PREPUSH_REMOTE": "strix-1"}
        )
        self.assertEqual(mode, "remote")

    def test_remote_when_prepush_remote_set_even_with_toolchain(self):
        # Opting into the remote full gate wins over the local toolchain.
        mode = self.run_decide(
            [self.stub_path("nasm", "llvm-objdump")],
            {"PLASM_PREPUSH_REMOTE": "strix-1"},
        )
        self.assertEqual(mode, "remote")


class PrepushLiteRunTests(unittest.TestCase):
    """Lite mode runs the toolchain-free checks and propagates failures."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="prepush-lite-")
        self.addCleanup(self._tmp.cleanup)
        tmp = self._tmp.name
        self.bare = os.path.join(tmp, "bare")
        self.rocm_dir = os.path.join(tmp, "no-rocm")
        os.mkdir(self.bare)
        os.mkdir(self.rocm_dir)
        self.calls = os.path.join(tmp, "calls")
        open(self.calls, "w").close()
        # Stub python3: records argv, succeeds by default.
        self.stub_py = os.path.join(tmp, "stubbin")
        os.mkdir(self.stub_py)
        write_stub(
            self.stub_py,
            "python3",
            '#!/bin/sh\necho "$@" >> "$CALLS_FILE"\nexit "${STUB_PY_EXIT:-0}"\n',
        )

    def run_lite(self, stub_exit="0"):
        env = {
            # Stub python3 comes first; the rest of PATH provides coreutils.
            "PATH": os.pathsep.join([self.stub_py, "/usr/bin", "/bin"]),
            "PLASM_ROCM_LLVM_DIR": self.rocm_dir,
            "CALLS_FILE": self.calls,
            "STUB_PY_EXIT": stub_exit,
            # Make sure a stray remote opt-in cannot leak into this test.
            "PLASM_PREPUSH_REMOTE": "",
        }
        return subprocess.run(
            ["/bin/bash", PREPUSH, "lite"],
            capture_output=True, text=True, env=env, cwd=REPO_ROOT,
        )

    def test_lite_runs_unittest_and_yaml_check(self):
        proc = self.run_lite()
        self.assertEqual(proc.returncode, 0, proc.stderr)
        with open(self.calls) as f:
            calls = f.read()
        self.assertIn("-m unittest discover tests", calls)
        self.assertIn("check_workflow_yaml.py", calls)

    def test_lite_prints_full_gate_note(self):
        proc = self.run_lite()
        out = proc.stdout + proc.stderr
        self.assertIn("strix-1", out)
        self.assertIn("scripts/strix/run.sh strix-1 -- scripts/verify.sh", out)
        self.assertIn("PLASM_PREPUSH_REMOTE", out)

    def test_lite_propagates_check_failure(self):
        proc = self.run_lite(stub_exit="1")
        self.assertNotEqual(proc.returncode, 0)


class PrepushRemoteRunTests(unittest.TestCase):
    """Remote mode must delegate to scripts/strix/run.sh <host> -- verify.sh."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="prepush-remote-")
        self.addCleanup(self._tmp.cleanup)
        tmp = self._tmp.name
        self.rocm_dir = os.path.join(tmp, "no-rocm")
        os.mkdir(self.rocm_dir)
        self.calls = os.path.join(tmp, "calls")
        open(self.calls, "w").close()
        # Stub ssh + rsync so a real remote would never be contacted.
        self.stub_bin = os.path.join(tmp, "stubbin")
        os.mkdir(self.stub_bin)
        write_stub(
            self.stub_bin,
            "ssh",
            '#!/bin/sh\necho "ssh $@" >> "$CALLS_FILE"\nexit 0\n',
        )
        write_stub(
            self.stub_bin,
            "rsync",
            '#!/bin/sh\necho "rsync $@" >> "$CALLS_FILE"\nexit 0\n',
        )
        # Stub git: CI containers reject the checkout ("dubious ownership"),
        # and run.sh only needs `rev-parse --show-toplevel` / `--abbrev-ref
        # HEAD`.  Never touch real git in this test.
        write_stub(
            self.stub_bin,
            "git",
            '#!/bin/sh\nfor a in "$@"; do\n'
            '  case "$a" in\n'
            '    --show-toplevel) echo "${STUB_REPO:?}"; exit 0 ;;\n'
            '    --abbrev-ref) echo "stub-branch"; exit 0 ;;\n'
            '  esac\n'
            'done\nexit 0\n',
        )

    def test_remote_delegates_to_strix_run(self):
        env = {
            "PATH": os.pathsep.join([self.stub_bin, "/usr/bin", "/bin"]),
            "PLASM_ROCM_LLVM_DIR": self.rocm_dir,
            "PLASM_PREPUSH_REMOTE": "strix-1",
            "CALLS_FILE": self.calls,
            "STUB_REPO": REPO_ROOT,
        }
        proc = subprocess.run(
            ["/bin/bash", PREPUSH],
            capture_output=True, text=True, env=env, cwd=REPO_ROOT,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        with open(self.calls) as f:
            calls = f.read()
        self.assertIn("strix-1", calls)
        self.assertIn("scripts/verify.sh", calls)
        # The local toolchain-less gate must NOT have been run.
        self.assertNotIn("unittest", calls)


class PrepushHookTests(unittest.TestCase):
    """hooks/pre-push must delegate to scripts/prepush.sh (no hard gate)."""

    def test_hook_delegates_to_prepush_script(self):
        hook = os.path.join(REPO_ROOT, "hooks", "pre-push")
        with open(hook) as f:
            body = f.read()
        self.assertIn("scripts/prepush.sh", body)
        self.assertNotIn("exec \"$(git rev-parse --show-toplevel)/scripts/verify.sh\"", body)


if __name__ == "__main__":
    unittest.main()