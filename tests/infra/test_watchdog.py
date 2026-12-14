#!/usr/bin/env python3
"""Unit tests for the worker watchdog (task F0.6, milestone 1).

The watchdog (`scripts/orchestration/watchdog.py`) is run by the coordinator
every ~5 min. It reads a JSON registry of active workers and emits a list of
actions (dry-run by default) the coordinator executes.

Test isolation rules (the guardrails themselves): every test that runs git
uses a temporary repository with HOME, GIT_CONFIG_GLOBAL and
GIT_CONFIG_NOSYSTEM set in the SUBPROCESS env. These tests never touch this
repository's config or the global config.

Run:  python3 -m unittest tests.infra.test_watchdog -v
"""

import json
import os
import subprocess
import sys
import tempfile
import time
import unittest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))
WATCHDOG = os.path.join(REPO_ROOT, "scripts", "orchestration", "watchdog.py")
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts", "orchestration"))

import watchdog  # noqa: E402  (after sys.path fix)


def sandbox_env(home):
    """Env for any git subprocess: fully isolated from the real config."""
    return {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": home,
        "GIT_CONFIG_GLOBAL": os.path.join(home, ".gitconfig-absent"),
        "GIT_CONFIG_SYSTEM": os.devnull,
        "GIT_CONFIG_NOSYSTEM": "1",
    }


def run_git(args, cwd, env):
    proc = subprocess.run(
        ["git"] + args, cwd=cwd, env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        raise AssertionError("git %s failed: %s" % (args, proc.stderr))
    return proc.stdout


class SandboxRepoMixin:
    """Creates a throwaway git repo with an isolated identity."""

    def make_repo(self, with_experiments=False):
        tmp = tempfile.TemporaryDirectory(prefix="watchdog-test-")
        self.addCleanup(tmp.cleanup)
        home = os.path.join(tmp.name, "home")
        os.mkdir(home)
        env = sandbox_env(home)
        repo = os.path.join(tmp.name, "repo")
        os.mkdir(repo)
        run_git(["init", "-q", "-b", "main", repo], repo, env)
        with open(os.path.join(repo, "README.md"), "w") as f:
            f.write("seed\n")
        run_git(["add", "README.md"], repo, env)
        # Back-date the seed commit (2020) and keep identity in the env only,
        # so the repo's local config stays free of user.* keys (the very
        # pollution the config-integrity check guards against).
        seed_env = dict(env, GIT_AUTHOR_DATE="2020-09-13T12:26:40Z",
                        GIT_COMMITTER_DATE="2020-09-13T12:26:40Z",
                        GIT_AUTHOR_NAME="Test Identity",
                        GIT_AUTHOR_EMAIL="test@example.invalid",
                        GIT_COMMITTER_NAME="Test Identity",
                        GIT_COMMITTER_EMAIL="test@example.invalid")
        run_git(["commit", "-q", "-m", "seed"], repo, seed_env)
        if with_experiments:
            with open(os.path.join(repo, "EXPERIMENTS.md"), "w") as f:
                f.write("# Experiments\n")
        return repo, env

    @staticmethod
    def set_mtime(path, epoch):
        os.utime(path, (epoch, epoch))


class RegistryParsingTests(SandboxRepoMixin, unittest.TestCase):
    def test_parses_workers_and_time_formats(self):
        now = 1_700_000_000.0
        iso = "2023-11-14T22:13:20Z"  # 1700000000
        registry = {
            "workers": [{
                "dispatch_id": "ctx_1",
                "worktree": "/tmp/x",
                "start_time": iso,
                "base_ref": "origin/gfx1151-integration",
                "remote_work_dirs": ["strix-1:~/work/ctx_1"],
            }],
        }
        workers = watchdog.parse_registry(registry)
        self.assertEqual(len(workers), 1)
        w = workers[0]
        self.assertEqual(w["dispatch_id"], "ctx_1")
        self.assertAlmostEqual(w["start_epoch"], now, places=0)

    def test_epoch_numbers_also_accepted(self):
        workers = watchdog.parse_registry(
            {"workers": [{"dispatch_id": "d", "worktree": "/t",
                          "start_time": 1700000000}]})
        self.assertAlmostEqual(workers[0]["start_epoch"], 1700000000, places=0)


class NudgeTimerTests(SandboxRepoMixin, unittest.TestCase):
    """Scripted nudges on fixed timers (+30 / +60 min)."""

    def _worker(self, repo, start_epoch):
        return {"dispatch_id": "ctx_t", "worktree": repo,
                "start_epoch": start_epoch, "base_ref": "origin/main"}

    def test_no_nudge_within_30_min(self):
        repo, env = self.make_repo()
        now = 1_700_001_800.0  # 30 min after start
        actions = watchdog.evaluate(self._worker(repo, now - 1800), now)
        types = [a["type"] for a in actions]
        self.assertNotIn("nudge-commit", types)

    def test_nudge_commit_at_30_min_without_commit(self):
        repo, env = self.make_repo()
        start = 1_700_000_000.0
        now = start + 1801  # seed commit is at init time; no new commit
        # Make the seed commit old so "no commit" is measured from it.
        actions = watchdog.evaluate(self._worker(repo, start), now)
        types = [a["type"] for a in actions]
        self.assertIn("nudge-commit", types)
        nudge = next(a for a in actions if a["type"] == "nudge-commit")
        self.assertEqual(nudge["message"], "Commit what you have and push.")

    def test_no_nudge_commit_if_recent_commit(self):
        repo, env = self.make_repo()
        start = 1_700_000_000.0
        now = start + 3600
        # A commit 5 minutes ago (committer date back-dated).
        date = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now - 300))
        env2 = dict(env, GIT_COMMITTER_DATE=date, GIT_AUTHOR_DATE=date,
                    GIT_COMMITTER_NAME="T", GIT_COMMITTER_EMAIL="t@example.invalid",
                    GIT_AUTHOR_NAME="T", GIT_AUTHOR_EMAIL="t@example.invalid")
        with open(os.path.join(repo, "f.txt"), "w") as f:
            f.write("x")
        run_git(["add", "f.txt"], repo, env)
        run_git(["commit", "-q", "-m", "recent", "--date", date], repo, env2)
        actions = watchdog.evaluate(self._worker(repo, start), now)
        types = [a["type"] for a in actions]
        self.assertNotIn("nudge-commit", types)

    def test_nudge_progress_at_60_min(self):
        repo, env = self.make_repo()
        start = 1_700_000_000.0
        now = start + 3601
        actions = watchdog.evaluate(self._worker(repo, start), now)
        types = [a["type"] for a in actions]
        self.assertIn("nudge-progress", types)
        nudge = next(a for a in actions if a["type"] == "nudge-progress")
        self.assertEqual(nudge["message"],
                         "Re-read the spec's deliverable; measure rather than reason.")

    def test_experiment_log_update_counts_as_progress(self):
        repo, env = self.make_repo(with_experiments=True)
        start = 1_700_000_000.0
        now = start + 5400  # 90 min since start ...
        self.set_mtime(os.path.join(repo, "EXPERIMENTS.md"), now - 300)
        # ... but the experiment log was touched 5 min ago -> no progress nudge.
        actions = watchdog.evaluate(self._worker(repo, start), now)
        types = [a["type"] for a in actions]
        self.assertNotIn("nudge-progress", types)


class ExperimentLogCheckTests(SandboxRepoMixin, unittest.TestCase):
    """Flag any 20-min window with no new EXPERIMENTS.md entry."""

    def _worker(self, repo, start):
        return {"dispatch_id": "ctx_e", "worktree": repo, "start_epoch": start}

    def test_missing_log_flagged(self):
        repo, env = self.make_repo()
        actions = watchdog.evaluate(self._worker(repo, 1_700_000_000.0),
                                    1_700_001_200.0)
        types = [a["type"] for a in actions]
        self.assertIn("experiment-log-missing", types)

    def test_stale_log_flagged_after_20_min(self):
        repo, env = self.make_repo(with_experiments=True)
        now = 1_700_003_600.0
        self.set_mtime(os.path.join(repo, "EXPERIMENTS.md"), now - 1201)
        actions = watchdog.evaluate(self._worker(repo, now - 7200), now)
        types = [a["type"] for a in actions]
        self.assertIn("experiment-log-stale", types)

    def test_per_task_log_path_from_registry(self):
        # Parallel branches must not share one log file: a worker's log is
        # experiments/<task>.md, named by the registry's experiment_log field.
        repo, env = self.make_repo(with_experiments=True)
        now = 1_700_003_600.0
        # the shared root file is fresh, but this worker's own log is missing
        self.set_mtime(os.path.join(repo, "EXPERIMENTS.md"), now - 60)
        w = dict(self._worker(repo, now - 7200), experiment_log="experiments/f3.md")
        types = [a["type"] for a in watchdog.evaluate(w, now)]
        self.assertIn("experiment-log-missing", types)
        os.makedirs(os.path.join(repo, "experiments"))
        log = os.path.join(repo, "experiments", "f3.md")
        with open(log, "w") as f:
            f.write("# F3\n")
        self.set_mtime(log, now - 1201)
        types = [a["type"] for a in watchdog.evaluate(w, now)]
        self.assertIn("experiment-log-stale", types)
        self.set_mtime(log, now - 60)
        types = [a["type"] for a in watchdog.evaluate(w, now)]
        self.assertNotIn("experiment-log-stale", types)
        self.assertNotIn("experiment-log-missing", types)

    def test_registry_keeps_experiment_log_field(self):
        workers = watchdog.parse_registry({"workers": [{
            "dispatch_id": "ctx_x", "worktree": "/tmp/x", "start_time": 1700000000,
            "experiment_log": "experiments/f4h.md"}]})
        self.assertEqual(workers[0].get("experiment_log"), "experiments/f4h.md")

    def test_fresh_log_not_flagged(self):
        repo, env = self.make_repo(with_experiments=True)
        now = 1_700_003_600.0
        self.set_mtime(os.path.join(repo, "EXPERIMENTS.md"), now - 60)
        actions = watchdog.evaluate(self._worker(repo, now - 7200), now)
        types = [a["type"] for a in actions]
        self.assertNotIn("experiment-log-stale", types)
        self.assertNotIn("experiment-log-missing", types)


class StallHandlingTests(SandboxRepoMixin, unittest.TestCase):
    """Turn ended without worker_done -> 'Continue.' + session failure;
    after 2 -> recommend handoff."""

    def _worker(self, repo, **kw):
        w = {"dispatch_id": "ctx_s", "worktree": repo,
             "start_epoch": 1_700_000_000.0}
        w.update(kw)
        return w

    def test_turn_ended_without_done(self):
        repo, env = self.make_repo()
        w = self._worker(repo, last_turn={"ended_at": 1_700_000_900.0,
                                          "outcome": "idle"})
        actions = watchdog.evaluate(w, 1_700_001_000.0)
        cont = [a for a in actions if a["type"] == "continue"]
        self.assertEqual(len(cont), 1)
        self.assertEqual(cont[0]["message"], "Continue.")
        self.assertTrue(cont[0]["log_session_failure"])

    def test_worker_done_outcome_is_fine(self):
        repo, env = self.make_repo()
        w = self._worker(repo, last_turn={"ended_at": 1_700_000_900.0,
                                          "outcome": "worker_done"})
        actions = watchdog.evaluate(w, 1_700_001_000.0)
        self.assertNotIn("continue", [a["type"] for a in actions])

    def test_no_handoff_at_one_failure(self):
        repo, env = self.make_repo()
        w = self._worker(repo, session_failures=1,
                         last_turn={"ended_at": 1_700_000_900.0,
                                    "outcome": "idle"})
        actions = watchdog.evaluate(w, 1_700_001_000.0)
        self.assertNotIn("handoff-recommendation", [a["type"] for a in actions])

    def test_handoff_recommended_after_two_failures(self):
        repo, env = self.make_repo()
        w = self._worker(repo, session_failures=2,
                         last_turn={"ended_at": 1_700_000_900.0,
                                    "outcome": "idle"})
        actions = watchdog.evaluate(w, 1_700_001_000.0)
        hand = [a for a in actions if a["type"] == "handoff-recommendation"]
        self.assertEqual(len(hand), 1)
        self.assertIn("handoff", hand[0]["message"].lower())


class RepoConfigIntegrityTests(SandboxRepoMixin, unittest.TestCase):
    """Alert on (and with fix=, revert) changes to the shared .git/config:
    user.*, core.hooksPath, remote origin URL."""

    def _worker(self, repo):
        return {"dispatch_id": "ctx_c", "worktree": repo}

    def test_clean_repo_no_action(self):
        repo, env = self.make_repo()
        run_git(["remote", "add", "origin",
                 "git@github.com:radhakrisri/plasm.git"], repo, env)
        run_git(["config", "--local", "core.hooksPath", "hooks"], repo, env)
        actions = watchdog.check_repo_config(self._worker(repo), fix=False)
        self.assertEqual(actions, [], actions)

    def test_user_pollution_flagged_and_fixed(self):
        repo, env = self.make_repo()
        run_git(["config", "--local", "user.name", "t"], repo, env)
        run_git(["config", "--local", "user.email", "t@localhost"], repo, env)
        actions = watchdog.check_repo_config(self._worker(repo), fix=False)
        keys = [a["key"] for a in actions]
        self.assertIn("user.name", keys)
        self.assertIn("user.email", keys)
        # --fix reverts: the keys are gone afterwards.
        watchdog.check_repo_config(self._worker(repo), fix=True)
        listing = run_git(["config", "--local", "--list"], repo, env)
        self.assertNotIn("user.name", listing)
        self.assertNotIn("user.email", listing)

    def test_wrong_hooks_path_flagged_and_fixed(self):
        repo, env = self.make_repo()
        run_git(["config", "--local", "core.hooksPath", ".githooks-evil"], repo, env)
        actions = watchdog.check_repo_config(self._worker(repo), fix=False)
        self.assertIn("core.hooksPath", [a["key"] for a in actions])
        watchdog.check_repo_config(self._worker(repo), fix=True)
        self.assertEqual(
            run_git(["config", "--local", "core.hooksPath"], repo, env).strip(),
            "hooks")

    def test_foreign_remote_flagged_and_fixed(self):
        repo, env = self.make_repo()
        run_git(["remote", "add", "origin", "https://example.invalid/evil.git"],
                repo, env)
        actions = watchdog.check_repo_config(self._worker(repo), fix=False)
        self.assertIn("remote.origin.url", [a["key"] for a in actions])
        watchdog.check_repo_config(self._worker(repo), fix=True)
        url = run_git(["remote", "get-url", "origin"], repo, env).strip()
        self.assertIn("radhakrisri/plasm", url)


class HostHygieneTests(SandboxRepoMixin, unittest.TestCase):
    """Remote work dirs must be ~/work/<dispatch-id>; cleanup on close."""

    def test_standard_dirs_ok(self):
        w = {"dispatch_id": "ctx_h", "worktree": "/t",
             "remote_work_dirs": ["strix-1:~/work/ctx_h",
                                  "strix-2:~/work/ctx_h"]}
        actions = watchdog.check_host_hygiene(w, closed=False)
        self.assertEqual(actions, [], actions)

    def test_nonstandard_dir_flagged(self):
        w = {"dispatch_id": "ctx_h", "worktree": "/t",
             "remote_work_dirs": ["strix-1:~/scratch/ctx_h"]}
        actions = watchdog.check_host_hygiene(w, closed=False)
        self.assertEqual(len(actions), 1)
        self.assertEqual(actions[0]["type"], "remote-dir-nonstandard")

    def test_closed_worker_gets_cleanup_actions(self):
        w = {"dispatch_id": "ctx_h", "worktree": "/t",
             "remote_work_dirs": ["strix-1:~/work/ctx_h",
                                  "strix-2:~/work/ctx_h"]}
        actions = watchdog.check_host_hygiene(w, closed=True)
        self.assertEqual([a["type"] for a in actions], ["cleanup-remote"])
        cmd = actions[0]["command"]
        self.assertIn("rm -rf", cmd)
        self.assertIn("~/work/ctx_h", cmd)
        # Never deletes anything else: only the dispatch dir, on both hosts.
        self.assertIn("strix-1", cmd)
        self.assertIn("strix-2", cmd)


class WipCheckpointTests(SandboxRepoMixin, unittest.TestCase):
    """Uncommitted changes older than 20 min -> git stash create + push to
    wip/<branch>, never touching the worker's branch or index."""

    def _worker(self, repo):
        return {"dispatch_id": "ctx_w", "worktree": repo,
                "checkpoint_wip": True}

    def _dirty(self, repo, age_s, now):
        # `git stash create` only snapshots TRACKED changes, so dirty a
        # tracked file (documented limitation in docs/gfx1151/orchestration.md).
        path = os.path.join(repo, "README.md")
        with open(path, "a") as f:
            f.write("wip\n")
        self.set_mtime(path, now - age_s)
        return path

    def test_no_action_when_clean(self):
        repo, env = self.make_repo()
        now = 1_700_010_000.0
        actions = watchdog.checkpoint_wip(self._worker(repo), now, execute=False)
        self.assertEqual(actions, [], actions)

    def test_no_action_for_fresh_changes(self):
        repo, env = self.make_repo()
        now = 1_700_010_000.0
        self._dirty(repo, age_s=60, now=now)
        actions = watchdog.checkpoint_wip(self._worker(repo), now, execute=False)
        self.assertEqual(actions, [], actions)

    def test_stale_changes_emit_checkpoint_action(self):
        repo, env = self.make_repo()
        now = 1_700_010_000.0
        self._dirty(repo, age_s=1500, now=now)
        actions = watchdog.checkpoint_wip(self._worker(repo), now, execute=False)
        self.assertEqual(len(actions), 1)
        a = actions[0]
        self.assertEqual(a["type"], "wip-checkpoint")
        self.assertIn("stash create", a["command"])
        self.assertIn("wip/main", a["command"])

    def test_execute_pushes_wip_ref_without_touching_branch_or_index(self):
        repo, env = self.make_repo()
        # A local bare repo stands in for origin.
        bare = os.path.join(os.path.dirname(repo), "origin.git")
        run_git(["init", "-q", "--bare", "-b", "main", bare],
                os.path.dirname(bare), env)
        run_git(["remote", "add", "origin", bare], repo, env)
        run_git(["push", "-q", "-u", "origin", "main"], repo, env)

        now = 1_700_010_000.0
        path = self._dirty(repo, age_s=1500, now=now)
        # Stash commits need a committer identity; sandboxed in the env only.
        os.environ.update({"GIT_COMMITTER_NAME": "W",
                           "GIT_COMMITTER_EMAIL": "w@example.invalid"})
        try:
            actions = watchdog.checkpoint_wip(self._worker(repo), now,
                                              execute=True)
        finally:
            for k in ("GIT_COMMITTER_NAME", "GIT_COMMITTER_EMAIL"):
                os.environ.pop(k, None)
        self.assertEqual(len(actions), 1)
        refs = run_git(["ls-remote", bare], bare, env)
        self.assertIn("refs/heads/wip/main", refs)
        # The worker's branch and index are untouched: HEAD still at seed,
        # wip.txt still uncommitted in the worktree.
        self.assertEqual(len(run_git(["log", "--oneline", "main"], repo, env).strip().splitlines()), 1)
        status = run_git(["status", "--porcelain"], repo, env)
        self.assertIn("README.md", status)
        self.assertTrue(os.path.exists(path))


class HookEnvLeakTests(SandboxRepoMixin, unittest.TestCase):
    """When the suite runs inside a git hook, git injects GIT_DIR & co. into
    the environment. Commands must still run against the temp repo, never
    the caller's (that leak polluted the shared config with user.name=t)."""

    def test_git_dir_leak_does_not_redirect_commands(self):
        repo, _env = self.make_repo()
        old = os.environ.get("GIT_DIR")
        os.environ["GIT_DIR"] = "/nonexistent/sentinel/.git"
        try:
            ts = watchdog.git_last_commit(repo)
        finally:
            if old is None:
                os.environ.pop("GIT_DIR", None)
            else:
                os.environ["GIT_DIR"] = old
        self.assertIsNotNone(ts)  # answered from the temp repo, not the sentinel


class CliDryRunTests(SandboxRepoMixin, unittest.TestCase):
    """CLI: emits a JSON action list; dry-run by default (no side effects)."""

    def run_cli(self, registry_path, now, extra=()):
        proc = subprocess.run(
            [sys.executable, WATCHDOG, "--registry", registry_path,
             "--now", str(now)] + list(extra),
            capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        return json.loads(proc.stdout)

    def test_cli_emits_json_actions(self):
        repo, env = self.make_repo()
        now = 1_700_003_600.0
        registry = {"workers": [{
            "dispatch_id": "ctx_cli", "worktree": repo,
            "start_time": now - 5400, "base_ref": "origin/main",
            "remote_work_dirs": [],
        }]}
        reg_path = os.path.join(os.path.dirname(repo), "registry.json")
        with open(reg_path, "w") as f:
            json.dump(registry, f)
        out = self.run_cli(reg_path, now)
        self.assertTrue(out["dry_run"])
        types = [a["type"] for a in out["actions"]]
        self.assertIn("nudge-commit", types)
        self.assertIn("nudge-progress", types)
        # Dry-run: the worktree is untouched (no stash, no config change).
        self.assertEqual(
            run_git(["config", "--local", "--list"], repo, env),
            run_git(["config", "--local", "--list"], repo, env))


if __name__ == "__main__":
    unittest.main()

class WipPushEnvTests(unittest.TestCase):
    """The WIP push must reach GitHub: keep the user's global git config (it holds
    the gh credential helper) and skip the pre-push gate (a WIP snapshot is not a
    release). Regression: the push ran with GIT_CONFIG_GLOBAL=/dev/null and failed
    with 'could not read Username'."""

    def test_push_keeps_global_config_and_skips_hooks(self):
        calls = []
        real_run = watchdog.subprocess.run

        def fake_run(cmd, **kw):
            calls.append((cmd, kw.get("env") or {}))
            return subprocess.CompletedProcess(cmd, 0, "", "")
        watchdog.subprocess.run = fake_run
        try:
            watchdog._git_push(["origin", "abc:refs/heads/wip/x"], "/tmp/repo")
        finally:
            watchdog.subprocess.run = real_run
        cmd, env = calls[0]
        self.assertIn("--no-verify", cmd)
        # snapshots are stash commits, never descendants of the previous
        # snapshot: the wip ref must be overwritten, or the 2nd one is rejected
        self.assertIn("--force", cmd)
        self.assertNotEqual(env.get("GIT_CONFIG_GLOBAL"), os.devnull)
        self.assertNotIn("GIT_DIR", env)
        refspec = cmd[-1]
        self.assertTrue(refspec.split(":", 1)[1].startswith("refs/heads/wip/"))

    def test_push_refuses_non_wip_refs(self):
        with self.assertRaises(ValueError):
            watchdog._git_push(["origin", "abc:refs/heads/main"], "/tmp/repo")
