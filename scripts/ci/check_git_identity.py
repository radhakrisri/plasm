#!/usr/bin/env python3
"""check_git_identity.py — reject commits not authored by a repo owner (F0.6).

Mechanical guardrail for the E1-evaluation lesson: tests that ran git without
sandboxing left `user.name=t` in the shared repo config, and workers then
committed under the polluted identity. `hooks/pre-commit` (enabled via
`git config core.hooksPath hooks`) calls this script; it fails the commit
unless BOTH the author and the committer identity are on the allowlist.

Allowlist sources:
  1. $PLASM_GIT_ALLOWED_EMAILS — comma-separated emails (test override;
     when set, it is the whole allowlist).
  2. Otherwise the union of hooks/allowed_emails (tracked; public GitHub
     noreply identities only — the repo is public) and
     <git-common-dir>/info/allowed_emails (untracked, per clone; put any
     personal commit email here).

Usage:
    check_git_identity.py [--repo PATH] [--allowed-file PATH]

Exit codes: 0 = allowed; 1 = identity not on the allowlist;
2 = misconfigured (no allowlist, or git identity missing).
"""

import argparse
import os
import re
import subprocess
import sys

REPO_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))
DEFAULT_ALLOWED_FILE = os.path.join(REPO_ROOT, "hooks", "allowed_emails")

EMAIL_RE = re.compile(r"<([^<>]*)>")


def _read_email_file(path, emails):
    if path and os.path.exists(path):
        with open(path) as f:
            for line in f:
                line = line.split("#", 1)[0].strip()
                if line:
                    emails.add(line.lower())


def local_allowed_file(repo=None):
    """<git-common-dir>/info/allowed_emails (shared by all worktrees), or None."""
    proc = subprocess.run(["git", "rev-parse", "--path-format=absolute",
                           "--git-common-dir"], cwd=repo or None,
                          capture_output=True, text=True)
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    return os.path.join(proc.stdout.strip(), "info", "allowed_emails")


def load_allowed_emails(path=DEFAULT_ALLOWED_FILE, env=None, repo=None):
    """Allowlist = env override if set, else tracked file + local untracked file."""
    env = os.environ if env is None else env
    override = env.get("PLASM_GIT_ALLOWED_EMAILS")
    emails = set()
    if override:
        emails.update(e.strip().lower() for e in override.split(",") if e.strip())
        return emails
    _read_email_file(path, emails)
    _read_email_file(local_allowed_file(repo), emails)
    return emails


def git_identity(repo, kind):
    """`git var GIT_<KIND>_IDENT` -> (name, email) or (None, None).

    kind is "AUTHOR" or "COMMITTER". Env identities (GIT_*_NAME/EMAIL) win
    over config, which is exactly what a guardrailed worker relies on.
    """
    env = dict(os.environ)
    env.update({"GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_SYSTEM": os.devnull})
    cwd = repo if repo else None
    proc = subprocess.run(["git", "var", "GIT_%s_IDENT" % kind],
                          cwd=cwd, env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        return None, None
    m = EMAIL_RE.search(proc.stdout)
    if not m:
        return None, None
    name = proc.stdout[:m.start()].strip()
    return name or None, m.group(1)


def check(repo=None, allowed_file=DEFAULT_ALLOWED_FILE, env=None):
    """Return a list of problem strings; empty list means the commit is OK."""
    allowed = load_allowed_emails(allowed_file, env, repo)
    if not allowed:
        return ["no allowed identities configured (set "
                "PLASM_GIT_ALLOWED_EMAILS or fill %s)" % allowed_file]
    problems = []
    for kind in ("AUTHOR", "COMMITTER"):
        name, email = git_identity(repo, kind)
        role = kind.lower()
        if email is None:
            problems.append("%s identity is not configured "
                            "(git var GIT_%s_IDENT failed)" % (role, kind))
            continue
        if email.lower() not in allowed:
            problems.append(
                "%s identity %s <%s> is not a repo-owner identity "
                "(allowed: %s)" % (role, name, email,
                                   ", ".join(sorted(allowed))))
    return problems


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--repo", default=None, help="repository to inspect")
    ap.add_argument("--allowed-file", default=DEFAULT_ALLOWED_FILE)
    args = ap.parse_args(argv)

    problems = check(repo=args.repo, allowed_file=args.allowed_file)
    if problems:
        print("git-identity guardrail: commit rejected", file=sys.stderr)
        for p in problems:
            print("  - " + p, file=sys.stderr)
        print("If you are a worker, commit with the repo-owner identity via "
              "GIT_AUTHOR_*/GIT_COMMITTER_* env; tests must sandbox git "
              "(temp repo + GIT_CONFIG_GLOBAL/GIT_CONFIG_NOSYSTEM).",
              file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())