#!/usr/bin/env python3
"""Unit tests for scripts/strix/run.sh with ssh/rsync stubbed on PATH.

Asserts the exact remote commands run.sh builds, the --gpu flock wrapping,
exit-code propagation and argument validation. Stdlib only.
"""
import os
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
RUN_SH = REPO_ROOT / "scripts" / "strix" / "run.sh"

STUB_TEMPLATE = """\
#!/bin/sh
# stub {tool}: log argv one-per-line, then env-var-driven exit code
printf '%s\\n' "$@" >> "$STUB_LOG_DIR/{tool}-argv"
exit "${STUB_{tool_upper}_EXIT:-0}"
"""


class RunShTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

        # A fake git repo with a known branch name.
        self.repo = self.root / "repo"
        self.repo.mkdir()
        self._git("init", "-q", "-b", "test-branch")
        self._git("config", "user.email", "t@t")
        self._git("config", "user.name", "t")
        (self.repo / "f.txt").write_text("x")
        self._git("add", "f.txt")
        self._git("commit", "-qm", "init")

        # Stub ssh/rsync on PATH.
        self.stubdir = self.root / "stub"
        self.stubdir.mkdir()
        for tool in ("ssh", "rsync"):
            p = self.stubdir / tool
            p.write_text(STUB_TEMPLATE.format(tool=tool, tool_upper=tool.upper()))
            p.chmod(p.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        self.logdir = self.root / "log"
        self.logdir.mkdir()

    def _git(self, *args):
        subprocess.run(["git", *args], cwd=self.repo, check=True,
                       capture_output=True, text=True)

    def _run(self, *args, env_extra=None, expect_ok=True):
        env = dict(os.environ)
        env["PATH"] = f"{self.stubdir}:{env['PATH']}"
        env["STUB_LOG_DIR"] = str(self.logdir)
        if env_extra:
            env.update(env_extra)
        return subprocess.run(
            ["bash", str(RUN_SH), *args],
            cwd=self.repo, env=env, capture_output=True, text=True,
        )

    def _argv_log(self, tool):
        f = self.logdir / f"{tool}-argv"
        self.assertTrue(f.exists(), f"{tool} was never called")
        return f.read_text().splitlines()

    # ---- happy path ----------------------------------------------------

    def test_rsync_and_ssh_commands(self):
        r = self._run("strix-1", "--", "make", "-j", "verify")
        self.assertEqual(r.returncode, 0, r.stderr)
        rsync = self._argv_log("rsync")
        self.assertIn("-a", rsync)
        self.assertIn("--delete", rsync)
        self.assertIn("--exclude", rsync)
        self.assertIn(".git", rsync)
        self.assertIn("build", rsync)
        dests = [a for a in rsync if a.startswith("strix-1:")]
        self.assertEqual(dests, ["strix-1:~/work/test-branch/"])
        ssh = self._argv_log("ssh")
        self.assertEqual(ssh[0], "strix-1")
        remote = ssh[1]
        self.assertIn("PLASM_MODEL_DIR=/srv/plasm/models", remote)
        self.assertIn("~/work/test-branch", remote)
        self.assertIn("make -j verify", remote)
        self.assertNotIn("flock", remote)

    def test_gpu_flag_wraps_in_flock(self):
        r = self._run("strix-2", "--gpu", "--", "echo", "hi there")
        self.assertEqual(r.returncode, 0, r.stderr)
        ssh = self._argv_log("ssh")
        remote = ssh[1]
        self.assertIn("flock /srv/plasm/gpu.lock", remote)
        self.assertIn("PLASM_MODEL_DIR=/srv/plasm/models", remote)
        self.assertIn("echo hi there", remote)
        # the flock wrap must come before the workdir cd chain
        self.assertTrue(remote.startswith("flock "), remote)

    def test_exit_code_propagates_from_ssh(self):
        r = self._run("strix-1", "--", "false", env_extra={"STUB_SSH_EXIT": "42"})
        self.assertEqual(r.returncode, 42)

    def test_rsync_failure_stops_before_ssh(self):
        r = self._run("strix-1", "--", "true", env_extra={"STUB_RSYNC_EXIT": "1"})
        self.assertNotEqual(r.returncode, 0)
        self.assertFalse((self.logdir / "ssh-argv").exists())

    # ---- argument handling ---------------------------------------------

    def test_missing_ddash_is_usage_error(self):
        r = self._run("strix-1", "make verify")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("--", r.stderr)
        self.assertFalse((self.logdir / "rsync-argv").exists())

    def test_missing_command_is_usage_error(self):
        r = self._run("strix-1", "--")
        self.assertNotEqual(r.returncode, 0)
        self.assertFalse((self.logdir / "rsync-argv").exists())

    def test_no_secrets_in_argv(self):
        # run.sh must not smuggle anything beyond host/path/command into argv.
        r = self._run("strix-1", "--", "run", "all")
        self.assertEqual(r.returncode, 0, r.stderr)
        for tool in ("ssh", "rsync"):
            for arg in self._argv_log(tool):
                self.assertNotIn("token", arg.lower())


if __name__ == "__main__":
    unittest.main()