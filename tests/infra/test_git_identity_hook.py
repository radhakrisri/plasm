#!/usr/bin/env python3
"""Unit tests for the git-identity guardrail hook (task F0.6, milestone 3).

`hooks/pre-commit` + `scripts/ci/check_git_identity.py` reject commits whose
author or committer is not a repo-owner identity — the mechanical fix for the
test-polluted `user.name=t` commits seen during the E1 evaluation.

Test isolation: every test that runs git uses a temporary repository with
HOME, GIT_CONFIG_GLOBAL and GIT_CONFIG_NOSYSTEM set in the subprocess env.
These tests never touch this repository's config or the global config.

Run:  python3 -m unittest tests.infra.test_git_identity_hook -v
"""

import os
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))
sys.path.insert(0, os.path.join(REPO_ROOT, "tests", "infra"))

from test_watchdog import SandboxRepoMixin, run_git, sandbox_env  # noqa: E402

CHECK_IDENTITY = os.path.join(REPO_ROOT, "scripts", "ci", "check_git_identity.py")
HOOKS_DIR = os.path.join(REPO_ROOT, "hooks")
OWNER_EMAIL = "125212515+radhakrisri@users.noreply.github.com"


def identity_env(name, email, date="2020-09-13T12:26:40Z"):
    return {
        "GIT_AUTHOR_NAME": name, "GIT_AUTHOR_EMAIL": email,
        "GIT_COMMITTER_NAME": name, "GIT_COMMITTER_EMAIL": email,
        "GIT_AUTHOR_DATE": date, "GIT_COMMITTER_DATE": date,
    }


class CheckIdentityScriptTests(SandboxRepoMixin, unittest.TestCase):
    """The pure check: author/committer emails must be in the allowlist."""

    def run_check(self, repo, env_extra):
        env = sandbox_env(os.path.join(os.path.dirname(repo), "home"))
        env.update(env_extra)
        proc = subprocess.run(
            [sys.executable, CHECK_IDENTITY, "--repo", repo],
            capture_output=True, text=True, env=env, cwd=repo)
        return proc

    def test_owner_identity_passes(self):
        repo, _env = self.make_repo()
        proc = self.run_check(repo, identity_env("Radha", OWNER_EMAIL))
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)

    def test_polluted_identity_fails(self):
        repo, _env = self.make_repo()
        proc = self.run_check(repo, identity_env("t", "t@localhost"))
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("t@localhost", proc.stdout + proc.stderr)

    def test_committer_pollution_also_fails(self):
        repo, _env = self.make_repo()
        env = identity_env("Radha", OWNER_EMAIL)
        env["GIT_COMMITTER_EMAIL"] = "t@localhost"
        proc = self.run_check(repo, env)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("committer", (proc.stdout + proc.stderr).lower())

    def test_env_allowlist_override(self):
        repo, _env = self.make_repo()
        env = identity_env("Test", "test@example.invalid")
        env["PLASM_GIT_ALLOWED_EMAILS"] = "test@example.invalid"
        proc = self.run_check(repo, env)
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)

    def test_tracked_allowlist_has_only_public_noreply(self):
        # The repo is public: personal emails must not live in tracked files.
        with open(os.path.join(HOOKS_DIR, "allowed_emails")) as f:
            entries = [l.split("#", 1)[0].strip() for l in f]
        entries = [e for e in entries if e]
        self.assertTrue(entries)
        for e in entries:
            self.assertTrue(e.endswith("@users.noreply.github.com"), e)

    def test_local_untracked_allowlist(self):
        # Extra identities come from <git-common-dir>/info/allowed_emails.
        repo, env = self.make_repo()
        info = os.path.join(repo, ".git", "info")
        os.makedirs(info, exist_ok=True)
        with open(os.path.join(info, "allowed_emails"), "w") as f:
            f.write("# local\nlocal@example.invalid\n")
        proc = self.run_check(repo, identity_env("L", "local@example.invalid"))
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        # the tracked owner identity is still allowed alongside it
        proc = self.run_check(repo, identity_env("R", OWNER_EMAIL))
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)

    def test_missing_identity_fails(self):
        repo, _env = self.make_repo()
        env = sandbox_env(os.path.join(os.path.dirname(repo), "home"))
        env.pop("HOME", None)
        env["HOME"] = os.path.join(os.path.dirname(repo), "empty-home")
        os.mkdir(env["HOME"])
        proc = subprocess.run(
            [sys.executable, CHECK_IDENTITY, "--repo", repo],
            capture_output=True, text=True, env=env, cwd=repo)
        self.assertNotEqual(proc.returncode, 0)


class HookEndToEndTests(SandboxRepoMixin, unittest.TestCase):
    """Through a real `git commit` with core.hooksPath=<repo>/hooks."""

    def commit_with_hooks(self, repo, env_base, identity):
        run_git(["config", "--local", "core.hooksPath", HOOKS_DIR], repo, env_base)
        with open(os.path.join(repo, "change.txt"), "w") as f:
            f.write("change\n")
        run_git(["add", "change.txt"], repo, env_base)
        env = dict(env_base, **identity)
        return subprocess.run(["git", "commit", "-q", "-m", "x"],
                              cwd=repo, env=env, capture_output=True, text=True)

    def test_hook_blocks_polluted_config_commit(self):
        repo, env = self.make_repo()
        # The exact pollution the guardrail exists for: a test left
        # user.name=t in the repo's local config.
        run_git(["config", "--local", "user.name", "t"], repo, env)
        run_git(["config", "--local", "user.email", "t@localhost"], repo, env)
        proc = self.commit_with_hooks(repo, env, {})
        self.assertNotEqual(proc.returncode, 0,
                            "hook must reject a commit authored as t@localhost")
        self.assertIn("identity", (proc.stdout + proc.stderr).lower())

    def test_hook_allows_owner_identity_despite_polluted_config(self):
        repo, env = self.make_repo()
        run_git(["config", "--local", "user.name", "t"], repo, env)
        run_git(["config", "--local", "user.email", "t@localhost"], repo, env)
        # An explicit, allowed identity in the env wins over the config.
        proc = self.commit_with_hooks(
            repo, env, identity_env("Radha", OWNER_EMAIL))
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        log = run_git(["log", "-1", "--format=%ae"], repo, env).strip()
        self.assertEqual(log, OWNER_EMAIL)


if __name__ == "__main__":
    unittest.main()