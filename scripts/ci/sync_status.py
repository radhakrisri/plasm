#!/usr/bin/env python3
"""Decide whether `main` is ahead of `gfx1151-integration` (task F0.5).

Used by `.github/workflows/upstream-sync.yml` after it fast-forwards `main`:
if `main` carries commits the integration branch does not have yet, a sync PR
(main -> gfx1151-integration, regular merge commit) is due.

We surface that via a tracking ISSUE, not an auto-opened PR: PRs opened with
the default `GITHUB_TOKEN` do NOT trigger `pull_request` workflows, so an
auto-opened sync PR would never get CI. The workflow creates/updates the
issue with `gh` (permission `issues: write`); this script only computes the
decision, so it is unit-testable against temporary git repos
(tests/infra/test_sync_status.py).

Usage:
  scripts/ci/sync_status.py [--repo DIR] [--main main]
                            [--integration gfx1151-integration] [--json]

Output (JSON mode): {"ahead": bool, "count": int, "commits": [...],
"main_sha": str, "integration_sha": str, "title": str|null, "body": str|null}
Exit code is always 0 for a well-formed comparison; a missing/ambiguous ref
is a hard error (exit 2), so the workflow fails loudly instead of silently
skipping the check.
"""

import argparse
import json
import subprocess
import sys

TRACKING_MARKER = "<!-- upstream-sync:main-ahead -->"
BODY_COMMIT_CAP = 50


def _git(repo, *args):
    """Run a git command in `repo`; return stripped stdout. Raises on error
    with git's own message on stderr (kept out of our stdout)."""
    proc = subprocess.run(
        ["git", "-C", repo] + list(args),
        capture_output=True, text=True,
    )
    if proc.returncode != 0:
        raise SystemExit(f"git {' '.join(args)} failed: {proc.stderr.strip()}")
    return proc.stdout.strip()


def resolve_ref(repo, ref):
    """Resolve a branch name (or any rev) to a full sha; error if unknown."""
    proc = subprocess.run(
        ["git", "-C", repo, "rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}"],
        capture_output=True, text=True,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        raise SystemExit(f"error: unknown ref {ref!r} in {repo}")
    return proc.stdout.strip()


def plan(repo, main_ref="main", integration_ref="gfx1151-integration"):
    """Return the decision dict. `ahead` is true when `main` has commits the
    integration branch does not have (git rev-list integration..main), which
    correctly stays false across sync merges that already carried main in."""
    main_sha = resolve_ref(repo, main_ref)
    integration_sha = resolve_ref(repo, integration_ref)
    rng = f"{integration_ref}..{main_ref}"
    count = int(_git(repo, "rev-list", "--count", rng) or "0")
    ahead = count > 0
    commits = []
    if ahead:
        log = _git(repo, "log", "--no-merges", "--pretty=%H%x09%s", rng)
        for line in log.splitlines():
            sha, _, subject = line.partition("\t")
            commits.append({"sha": sha, "subject": subject})
    return {
        "ahead": ahead,
        "count": count,
        "commits": commits,
        "main_sha": main_sha,
        "integration_sha": integration_sha,
        "title": issue_title(count) if ahead else None,
        "body": issue_body(count, main_sha, integration_sha, commits) if ahead else None,
    }


def issue_title(count):
    word = "commit" if count == 1 else "commits"
    return f"sync: main is {count} {word} ahead of gfx1151-integration; open a sync PR"


def issue_body(count, main_sha, integration_sha, commits):
    word = "commit" if count == 1 else "commits"
    lines = [
        TRACKING_MARKER,
        f"`upstream-sync` fast-forwarded `main` to {main_sha}; `gfx1151-integration`"
        f" ({integration_sha[:12]}) is {count} {word} behind.",
        "",
        "Open a **sync PR `main` -> `gfx1151-integration`** and merge it with a"
        " **regular merge commit** (the only PR type allowed to; feature PRs are"
        " squash-only). Before merging: update the branch from"
        " `gfx1151-integration`, wait for `ci-ok` (including `gpu`) green on the",
        "new head, then merge. Conflicts in changes we also carry: prefer",
        "upstream's version. Full procedure: `docs/gfx1151/UPSTREAMING.md`.",
        "",
        f"Commits on `main` missing from `gfx1151-integration` ({count} total):",
        "",
    ]
    shown = commits[:BODY_COMMIT_CAP]
    for c in shown:
        lines.append(f"- {c['sha'][:12]} {c['subject']}")
    if count > len(shown):
        lines.append(f"- ... and {count - len(shown)} more (see"
                     f" `git log gfx1151-integration..main`)")
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--repo", default=".", help="path to the git repository")
    ap.add_argument("--main", default="main")
    ap.add_argument("--integration", default="gfx1151-integration")
    ap.add_argument("--json", action="store_true", dest="as_json")
    args = ap.parse_args(argv)

    data = plan(args.repo, args.main, args.integration)

    if args.as_json:
        print(json.dumps(data, indent=2))
        return 0

    if data["ahead"]:
        word = "commit" if data["count"] == 1 else "commits"
        print(f"main is {data['count']} {word} ahead of {args.integration}:")
        for c in data["commits"][:BODY_COMMIT_CAP]:
            print(f"  {c['sha'][:12]} {c['subject']}")
        print(data["title"])
    else:
        print(f"nothing to do: {args.main} is not ahead of {args.integration}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())