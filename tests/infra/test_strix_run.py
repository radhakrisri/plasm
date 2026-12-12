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
# stub @@TOOL@@: log argv one-per-line, then env-var-driven exit code
printf '%s\\n' "$@" >> "$STUB_LOG_DIR/@@TOOL@@-argv"
exit "${STUB_@@TOOL_UPPER@@_EXIT:-0}"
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
            p.write_text(STUB_TEMPLATE
                         .replace("@@TOOL_UPPER@@", tool.upper())
                         .replace("@@TOOL@@", tool))
            p.chmod(p.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        self.logdir = self.root / "log"
        self.logdir.mkdir()

    def _git(self, *args):
        # Strip hook-injected GIT_* env vars (GIT_DIR etc.): when this suite
        # runs inside a pre-push hook, an inherited GIT_DIR would point these
        # commands at the REAL repository instead of the temp one — which is
        # how the shared config got polluted with user.name=t in E1.
        env = {k: v for k, v in os.environ.items()
               if not k.startswith("GIT_")}
        subprocess.run(["git", *args], cwd=self.repo, check=True,
                       env=env, capture_output=True, text=True)

    def _run(self, *args, env_extra=None, expect_ok=True):
        env = {k: v for k, v in os.environ.items()
               if not k.startswith("GIT_")}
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
        norm = remote.replace("'", "").replace('"', "")  # quote noise -> logical command
        self.assertIn("PLASM_MODEL_DIR=/srv/plasm/models", norm)
        self.assertIn("cd -- $HOME/work/test-branch", norm)
        self.assertIn("make -j verify", norm)
        self.assertNotIn("flock", remote)

    def test_gpu_flag_wraps_in_flock(self):
        r = self._run("strix-2", "--gpu", "--", "echo", "hi there")
        self.assertEqual(r.returncode, 0, r.stderr)
        ssh = self._argv_log("ssh")
        remote = ssh[1]
        norm = remote.replace("'", "").replace('"', "")
        self.assertIn("flock /srv/plasm/gpu.lock", remote)
        self.assertIn("PLASM_MODEL_DIR=/srv/plasm/models", norm)
        self.assertIn("echo hi there", norm)
        # the flock wrap must come before the workdir cd chain
        self.assertTrue(remote.startswith("flock "), remote)

    def test_flock_wrapped_command_executes_correctly(self):
        # Take the exact --gpu remote command run.sh built and execute it
        # locally (stub flock, fake $HOME) to prove the quoting survives
        # remote-shell parsing with the right cwd, env and argv.
        r = self._run("strix-1", "--gpu", "--", "sh", "-c",
                      "pwd; echo $PLASM_MODEL_DIR; echo a b")
        self.assertEqual(r.returncode, 0, r.stderr)
        remote = self._argv_log("ssh")[1]
        self.assertTrue(remote.startswith("flock /srv/plasm/gpu.lock "))

        home = self.root / "home"
        workdir = home / "work" / "test-branch"
        workdir.mkdir(parents=True)
        flock_stub = self.stubdir / "flock"
        flock_stub.write_text('#!/bin/sh\nshift\nexec "$@"\n')  # drop lockfile arg
        flock_stub.chmod(flock_stub.stat().st_mode | stat.S_IXUSR)
        env = {k: v for k, v in os.environ.items()
               if not k.startswith("GIT_")}
        env["PATH"] = f"{self.stubdir}:{env['PATH']}"
        env["HOME"] = str(home)
        out = subprocess.run(["bash", "-c", remote], env=env,
                             capture_output=True, text=True)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(out.stdout.splitlines(),
                         [str(workdir), "/srv/plasm/models", "a b"])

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