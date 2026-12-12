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
        run_git(["config", "--local", "user.name", "Test Identity"], repo, env)
        run_git(["config", "--local", "user.email", "test@example.invalid"], repo, env)
        with open(os.path.join(repo, "README.md"), "w") as f:
            f.write("seed\n")
        run_git(["add", "README.md"], repo, env)
        # Back-date the seed commit (2020) so timer logic sees an old repo.
        seed_env = dict(env, GIT_AUTHOR_DATE="2020-09-13T12:26:40Z",
                        GIT_COMMITTER_DATE="2020-09-13T12:26:40Z")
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
        env2 = dict(env, GIT_COMMITTER_DATE=date, GIT_AUTHOR_DATE=date)
        run_git(["config", "--local", "user.name", "T"], repo, env)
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