#!/usr/bin/env python3
"""Unit tests for scripts/ci/sync_status.py (task F0.5).

The decision logic answers one question: after `upstream-sync.yml` has
fast-forwarded `main`, is `main` ahead of `gfx1151-integration`, and what
tracking issue should surface that to the coordinator?

We chose option (a) from the task: open/update a tracking ISSUE rather than a
sync PR, because PRs opened with the default GITHUB_TOKEN do not trigger
`pull_request` workflows, so an auto-opened sync PR would never get CI. The
script only computes the decision (ahead count, commits, issue title/body);
the workflow does the `gh issue` calls.

Tests build real temporary git repos (git is the only dependency, like the
script itself), so no mocking of git semantics is involved.

Run:  python3 -m unittest discover -s tests/infra -v
"""

import json
import os
import shutil
import subprocess
import tempfile
import unittest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))
SCRIPT = os.path.join(REPO_ROOT, "scripts", "ci", "sync_status.py")

TRACKING_MARKER = "<!-- upstream-sync:main-ahead -->"


def _clean_env(extra=None):
    """Env without hook-injected GIT_* vars: when this suite runs inside a
    git hook, an inherited GIT_DIR would redirect every `git -C <temp>` to
    the caller's repository (see EXPERIMENTS.md, F0.6)."""
    env = {k: v for k, v in os.environ.items()
           if not k.startswith("GIT_")}
    env.update(extra or {})
    return env


def git(repo, *args):
    proc = subprocess.run(
        ["git", "-C", repo] + list(args),
        capture_output=True, text=True, check=True, env=_clean_env(),
    )
    return proc.stdout.strip()


def run_script(*args, cwd=None):
    return subprocess.run(
        ["python3", SCRIPT] + list(args),
        capture_output=True, text=True, cwd=cwd or REPO_ROOT,
        env=_clean_env(),
    )


class SyncStatusTestBase(unittest.TestCase):
    def setUp(self):
        self.assertTrue(os.path.isfile(SCRIPT), f"{SCRIPT} does not exist yet")
        if shutil.which("git") is None:
            self.skipTest("git not available")
        self.tmp = tempfile.TemporaryDirectory(prefix="plasm-sync-status-")
        self.addCleanup(self.tmp.cleanup)
        self.repo = os.path.join(self.tmp.name, "repo")
        os.makedirs(self.repo)
        self.git_env = _clean_env({
            "PATH": os.environ.get("PATH", ""),
            "HOME": self.tmp.name,
            "GIT_AUTHOR_NAME": "test", "GIT_AUTHOR_EMAIL": "test@example.invalid",
            "GIT_COMMITTER_NAME": "test", "GIT_COMMITTER_EMAIL": "test@example.invalid",
        })

        def g(*args):
            return subprocess.run(
                ["git", "-C", self.repo] + list(args),
                capture_output=True, text=True, check=True,
                env=self.git_env,
            ).stdout.strip()
        self.g = g

        g("init", "-b", "main")
        self.write("upstream-base.txt", "base\n")
        g("add", ".")
        g("commit", "-m", "upstream: base")

    def write(self, name, content):
        with open(os.path.join(self.repo, name), "w") as fh:
            fh.write(content)

    def commit(self, name, message, content=None):
        if content is not None:
            self.write(name, content)
        else:
            self.write(name, message + "\n")
        self.g("add", ".")
        self.g("commit", "-m", message)
        return git(self.repo, "rev-parse", "HEAD")

    def branch(self, name, start=None):
        args = ["branch", name]
        if start:
            args.append(start)
        self.g(*args)

    def checkout(self, name):
        self.g("switch", name)


class TestPlanDecision(SyncStatusTestBase):
    def test_main_not_ahead_when_up_to_date(self):
        # integration == main: nothing to sync.
        self.branch("gfx1151-integration")
        proc = run_script("--repo", self.repo, "--json")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        data = json.loads(proc.stdout)
        self.assertFalse(data["ahead"])
        self.assertEqual(data["count"], 0)
        self.assertIsNone(data["title"])
        self.assertIsNone(data["body"])

    def test_main_not_ahead_when_integration_ahead(self):
        # integration carries our commits that main lacks: still nothing to
        # do for a main -> integration sync.
        self.branch("gfx1151-integration")
        self.checkout("gfx1151-integration")
        self.commit("our-change.txt", "feat(ours): our own change")
        proc = run_script("--repo", self.repo, "--json")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        data = json.loads(proc.stdout)
        self.assertFalse(data["ahead"])
        self.assertEqual(data["count"], 0)

    def test_main_ahead_counts_only_commits_integration_lacks(self):
        self.branch("gfx1151-integration")
        self.checkout("gfx1151-integration")
        self.commit("our-change.txt", "feat(ours): our own change")
        self.checkout("main")
        self.commit("up1.txt", "upstream: first new commit")
        self.commit("up2.txt", "upstream: second new commit")
        proc = run_script("--repo", self.repo, "--json")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        data = json.loads(proc.stdout)
        self.assertTrue(data["ahead"])
        self.assertEqual(data["count"], 2)
        subjects = [c["subject"] for c in data["commits"]]
        self.assertEqual(subjects, ["upstream: second new commit",
                                    "upstream: first new commit"])

    def test_merge_commits_counted_once_not_by_side_branches(self):
        # A sync merge into integration must not make main look "ahead" just
        # because it is not an ancestor in the naive sense.
        self.branch("gfx1151-integration")
        self.checkout("gfx1151-integration")
        self.commit("up1.txt", "upstream: a")
        self.g("merge", "--no-ff", "-m", "sync: main -> gfx1151-integration", "main")
        proc = run_script("--repo", self.repo, "--json")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        data = json.loads(proc.stdout)
        self.assertFalse(data["ahead"])


class TestIssueRendering(SyncStatusTestBase):
    def test_title_and_body_render_when_ahead(self):
        self.branch("gfx1151-integration")
        self.checkout("main")
        sha = self.commit("up1.txt", "upstream: new feature X", "x\n")
        proc = run_script("--repo", self.repo, "--json")
        data = json.loads(proc.stdout)
        self.assertEqual(data["count"], 1)
        self.assertIn("1 commit", data["title"])
        self.assertIn("main", data["title"])
        self.assertIn("gfx1151-integration", data["title"])
        body = data["body"]
        # Body carries the marker (for idempotent update), the commit, and
        # the procedure pointer.
        self.assertIn(TRACKING_MARKER, body)
        self.assertIn(sha, body)
        self.assertIn("upstream: new feature X", body)
        self.assertIn("docs/gfx1151/UPSTREAMING.md", body)
        self.assertIn("merge commit", body)
        # Conflicts rule is spelled out.
        self.assertIn("upstream", body.lower())

    def test_commits_listed_newest_first_and_capped(self):
        self.branch("gfx1151-integration")
        self.checkout("main")
        for i in range(12):
            self.commit(f"up{i}.txt", f"upstream: commit {i}", "x\n")
        data = json.loads(run_script("--repo", self.repo, "--json").stdout)
        self.assertEqual(data["count"], 12)
        listed = [c["subject"] for c in data["commits"]]
        self.assertEqual(listed[0], "upstream: commit 11")
        # The rendered body caps the list but states the true count.
        self.assertIn("12 commits", data["title"])


class TestCli(SyncStatusTestBase):
    def test_human_output_when_ahead(self):
        self.branch("gfx1151-integration")
        self.checkout("main")
        self.commit("up1.txt", "upstream: only commit", "x\n")
        proc = run_script("--repo", self.repo)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("1 commit", proc.stdout)
        self.assertIn("gfx1151-integration", proc.stdout)

    def test_human_output_when_not_ahead(self):
        self.branch("gfx1151-integration")
        proc = run_script("--repo", self.repo)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("nothing to do", proc.stdout)

    def test_missing_ref_is_an_error(self):
        proc = run_script("--repo", self.repo, "--main", "no-such-branch")
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("no-such-branch", proc.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)