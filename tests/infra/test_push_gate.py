#!/usr/bin/env python3
"""Unit tests for the pre-push gate decision logic (eval task A).

`hooks/pre-push` delegates to `scripts/ci/prepush.py`, which decides between:

  * **full**  — `scripts/verify.sh` locally (toolchain present);
  * **lite**  — toolchain-free checks only (unittest + workflow-YAML syntax)
                when nasm / llvm-objdump / llvm-mc are missing locally;
  * **remote** — the full gate on a strix host via `scripts/strix/run.sh`,
                opted into with `PLASM_PREPUSH_REMOTE=<host>`.

These tests must pass everywhere: on a toolchain-less workstation AND in CI's
`ubuntu:26.04` container (which installs nasm + llvm). Every probe therefore
takes explicit inputs (stub PATH dirs, patched module constants) and never
depends on the ambient toolchain.

Run:  python3 -m unittest discover -s tests -v
"""

import importlib.util
import io
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
PREPUSH_PY = REPO_ROOT / "scripts" / "ci" / "prepush.py"
CHECK_YAML_PY = REPO_ROOT / "scripts" / "ci" / "check_workflow_yaml.py"
HOOK = REPO_ROOT / "hooks" / "pre-push"


def load_push_gate():
    spec = importlib.util.spec_from_file_location("push_gate_under_test", PREPUSH_PY)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def make_tool(dirpath: Path, name: str) -> Path:
    tool = dirpath / name
    tool.write_text("#!/bin/sh\nexit 0\n")
    tool.chmod(tool.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return tool


class Recorder:
    """Stand-in for subprocess.run: records argv, returns a fixed exit code."""

    def __init__(self, returncode=0):
        self.calls = []
        self.kwargs = None
        self.returncode = returncode

    def __call__(self, argv, **kwargs):
        self.calls.append([str(a) for a in argv])
        self.kwargs = kwargs
        return subprocess.CompletedProcess(argv, self.returncode)


class DecideModeTest(unittest.TestCase):
    """decide_mode(missing_tools, remote_host): env wins, then toolchain probe."""

    def setUp(self):
        self.pg = load_push_gate()

    def test_missing_tool_without_env_is_lite(self):
        self.assertEqual(self.pg.decide_mode(["nasm"], None), "lite")

    def test_all_tools_present_without_env_is_full(self):
        self.assertEqual(self.pg.decide_mode([], None), "full")

    def test_remote_env_wins_over_present_toolchain(self):
        self.assertEqual(self.pg.decide_mode([], "strix-1"), "remote")

    def test_remote_env_wins_over_missing_toolchain(self):
        self.assertEqual(self.pg.decide_mode(["nasm", "llvm-mc"], "strix-2"), "remote")


class FindToolTest(unittest.TestCase):
    """find_tool(name): PATH first, then $LLVM_OBJDUMP, then the ROCm dir."""

    def setUp(self):
        self.pg = load_push_gate()
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.empty = self.tmp / "empty"
        self.empty.mkdir()

    def tearDown(self):
        self._tmp.cleanup()

    def test_finds_tool_on_path(self):
        make_tool(self.tmp, "nasm")
        found = self.pg.find_tool("nasm", env={"PATH": str(self.tmp)})
        self.assertEqual(Path(found), self.tmp / "nasm")

    def test_llvm_objdump_env_override_wins_over_path(self):
        on_path = make_tool(self.tmp, "llvm-objdump")
        override = make_tool(self.tmp / "rocm", "llvm-objdump") if (self.tmp / "rocm").mkdir() is None else None
        found = self.pg.find_tool(
            "llvm-objdump", env={"PATH": str(self.tmp), "LLVM_OBJDUMP": str(override)}
        )
        self.assertEqual(Path(found), override)
        self.assertNotEqual(Path(found), on_path)

    def test_rocm_dir_fallback(self):
        rocm = self.tmp / "rocm-bin"
        rocm.mkdir()
        make_tool(rocm, "llvm-mc")
        with mock.patch.object(self.pg, "ROCM_LLVM_BIN", rocm):
            found = self.pg.find_tool("llvm-mc", env={"PATH": str(self.empty)})
        self.assertEqual(Path(found), rocm / "llvm-mc")

    def test_missing_tool_returns_none(self):
        with mock.patch.object(self.pg, "ROCM_LLVM_BIN", self.empty):
            found = self.pg.find_tool("nasm", env={"PATH": str(self.empty)})
        self.assertIsNone(found)


class MissingToolsTest(unittest.TestCase):
    def setUp(self):
        self.pg = load_push_gate()

    def test_reports_exactly_the_absent_tools(self):
        toolchain = {"nasm": "/usr/bin/nasm", "llvm-objdump": None, "llvm-mc": None}
        self.assertEqual(self.pg.missing_tools(toolchain), ["llvm-mc", "llvm-objdump"])

    def test_empty_when_all_present(self):
        toolchain = {t: "/bin/x" for t in self.pg.TOOLCHAIN_TOOLS}
        self.assertEqual(self.pg.missing_tools(toolchain), [])


class CommandBuilderTest(unittest.TestCase):
    def setUp(self):
        self.pg = load_push_gate()

    def test_full_command_runs_verify_sh(self):
        cmd = self.pg.full_command()
        self.assertEqual(cmd[-1], str(REPO_ROOT / "scripts" / "verify.sh"))

    def test_remote_command_targets_host_and_verify_sh(self):
        cmd = self.pg.remote_command("strix-1")
        self.assertIn("strix-1", cmd)
        self.assertIn(str(REPO_ROOT / "scripts" / "strix" / "run.sh"), cmd)
        self.assertIn("--", cmd)
        self.assertIn("scripts/verify.sh", cmd)
        # Host must appear before the `--` separator run.sh expects.
        self.assertLess(cmd.index("strix-1"), cmd.index("--"))

    def test_lite_commands_are_unittest_plus_yaml_check(self):
        cmds = self.pg.lite_commands()
        self.assertEqual(len(cmds), 2)
        self.assertEqual(cmds[0][:4], ["python3", "-m", "unittest", "discover"])
        self.assertIn("tests", cmds[0])
        self.assertEqual(cmds[1][0], "python3")
        self.assertEqual(cmds[1][1], str(CHECK_YAML_PY))


class MainTest(unittest.TestCase):
    """main() with an injected runner: right mode, right commands, right note."""

    def setUp(self):
        self.pg = load_push_gate()
        self.rec = Recorder()

    def run_main(self, *, missing, remote_host=None):
        buf = io.StringIO()
        env = {} if remote_host is None else {"PLASM_PREPUSH_REMOTE": remote_host}
        with mock.patch.object(self.pg, "missing_tools", return_value=missing), \
                mock.patch.dict(os.environ, {}, clear=False), \
                mock.patch.object(self.pg.os, "environ", dict(env)), \
                redirect_stdout(buf):
            rc = self.pg.main(run=self.rec)
        return rc, buf.getvalue()

    def test_lite_mode_runs_only_toolchain_free_checks_and_prints_note(self):
        rc, out = self.run_main(missing=["nasm", "llvm-objdump"])
        self.assertEqual(rc, 0)
        self.assertEqual(len(self.rec.calls), 2)
        self.assertEqual(self.rec.calls[0][:4], ["python3", "-m", "unittest", "discover"])
        self.assertEqual(self.rec.calls[1][1], str(CHECK_YAML_PY))
        # The note must say where the full gate actually runs.
        self.assertIn("CI", out)
        self.assertIn("scripts/strix/run.sh strix-1 -- scripts/verify.sh", out)
        self.assertIn("PLASM_PREPUSH_REMOTE", out)

    def test_full_mode_runs_verify_sh(self):
        rc, _ = self.run_main(missing=[])
        self.assertEqual(rc, 0)
        self.assertEqual(len(self.rec.calls), 1)
        self.assertEqual(self.rec.calls[0][-1], str(REPO_ROOT / "scripts" / "verify.sh"))

    def test_remote_mode_runs_run_sh_with_host(self):
        rc, _ = self.run_main(missing=["nasm"], remote_host="strix-2")
        self.assertEqual(rc, 0)
        self.assertEqual(len(self.rec.calls), 1)
        cmd = self.rec.calls[0]
        self.assertIn("strix-2", cmd)
        self.assertIn("--", cmd)
        self.assertIn("scripts/verify.sh", cmd)

    def test_failure_propagates(self):
        self.rec.returncode = 1
        rc, _ = self.run_main(missing=[])
        self.assertNotEqual(rc, 0)


class CleanHookEnvTest(unittest.TestCase):
    """git exports GIT_DIR & friends into hooks; they must not leak into
    child processes, or tests that create throwaway repos (git init/commit)
    operate on the outer repo instead. Observed with `git push` + the hook."""

    def setUp(self):
        self.pg = load_push_gate()

    def test_removes_git_hook_vars_but_keeps_everything_else(self):
        env = {
            "PATH": "/usr/bin", "HOME": "/home/x", "LLVM_OBJDUMP": "/usr/bin/llvm-objdump",
            "GIT_DIR": "/repo/.git", "GIT_WORK_TREE": "/repo",
            "GIT_INDEX_FILE": "/repo/.git/index", "GIT_PREFIX": "",
            "GIT_PUSH_OPTION_COUNT": "0", "GIT_PUSH_OPTION_0": "x",
            "GIT_SSH_COMMAND": "ssh -i key",
        }
        clean = self.pg.clean_hook_env(env)
        for k in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_PREFIX",
                  "GIT_PUSH_OPTION_COUNT", "GIT_PUSH_OPTION_0"):
            self.assertNotIn(k, clean)
        self.assertEqual(clean["PATH"], "/usr/bin")
        self.assertEqual(clean["LLVM_OBJDUMP"], "/usr/bin/llvm-objdump")
        self.assertEqual(clean["GIT_SSH_COMMAND"], "ssh -i key")

    def test_main_runs_children_with_sanitized_env(self):
        rec = Recorder()
        with mock.patch.object(self.pg, "missing_tools", return_value=[]), \
                mock.patch.object(self.pg.os, "environ", {"PATH": "/usr/bin", "GIT_DIR": "/repo/.git"}), \
                redirect_stdout(io.StringIO()):
            self.pg.main(run=rec)
        self.assertEqual(len(rec.calls), 1)
        self.assertNotIn("GIT_DIR", rec.kwargs["env"])


class HookWiringTest(unittest.TestCase):
    """hooks/pre-push is executable and delegates to scripts/ci/prepush.py."""

    def test_hook_is_executable_and_delegates(self):
        self.assertTrue(os.access(HOOK, os.X_OK), "hooks/pre-push must be executable")
        text = HOOK.read_text()
        self.assertIn("scripts/ci/prepush.py", text)

    def test_verify_lite_sh_exists_and_is_executable(self):
        lite = REPO_ROOT / "scripts" / "verify-lite.sh"
        self.assertTrue(lite.is_file())
        self.assertTrue(os.access(lite, os.X_OK))


@unittest.skipUnless(
    importlib.util.find_spec("yaml") is not None, "python3-yaml not installed"
)
class CheckWorkflowYamlTest(unittest.TestCase):
    """The extracted YAML check passes on this repo's own workflows."""

    def test_exits_zero_on_repo_workflows(self):
        proc = subprocess.run(
            [sys.executable, str(CHECK_YAML_PY), str(REPO_ROOT)],
            capture_output=True, text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("ci.yml", proc.stdout)


if __name__ == "__main__":
    unittest.main()