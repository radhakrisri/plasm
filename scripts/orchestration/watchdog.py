#!/usr/bin/env python3
"""watchdog.py — coordinator-side worker guardrails (task F0.6, issue #41).

Run by the coordinator every ~5 minutes. It reads a JSON registry of active
workers and emits a list of ACTIONS as JSON (dry-run by default). The
coordinator executes the actions itself (`orca orchestration send`,
`orca orchestration worker-stop`); this script never messages a worker.

Registry format (JSON):

    {
      "workers": [
        {
          "dispatch_id": "ctx_...",            # required
          "worktree": "/abs/path/to/worktree", # required
          "start_time": 1700000000 | "ISO8601",# required
          "experiment_log": "experiments/<task>.md",# per-task log (optional)
          "base_ref": "origin/gfx1151-integration",
          "remote_work_dirs": ["strix-1:~/work/ctx_..."],
          "last_turn": {"ended_at": <epoch|iso>, "outcome": "idle"
                        | "worker_done" | ...},
          "session_failures": 0,
          "state": "active" | "closed"
        }
      ]
    }

Checks performed (milestone 1 here; milestone 2 adds config integrity, host
hygiene and the WIP checkpoint):

  * nudge-commit:  >30 min with no commit  -> "Commit what you have and push."
  * nudge-progress: >60 min with no progress (no commit AND no new
                   EXPERIMENTS.md entry)   -> "Re-read the spec's deliverable;
                   measure rather than reason."
  * continue: a turn ended without worker_done -> "Continue." (logged as a
    session failure); after 2 session failures -> handoff-recommendation.
  * experiment-log-missing / experiment-log-stale: no EXPERIMENTS.md entry
    for >=20 min (or the file does not exist).
  * config-violation: the shared .git/config gained user.* keys, a
    core.hooksPath other than `hooks`, or a foreign origin remote
    (--fix-config reverts them).
  * remote-dir-nonstandard: a worker's remote work dir is not
    ~/work/<dispatch-id>; closed workers get a cleanup-remote action.
  * wip-checkpoint: uncommitted changes older than 20 min -> `git stash
    create` + push to wip/<branch> (never touches the worker's branch or
    index).

Usage:
    watchdog.py --registry workers.json [--now EPOCH]
                [--fix-config] [--checkpoint-execute] [--cleanup-execute]
                [--close DISPATCH_ID] [--expected-origin URL]

Test isolation: this script only ever writes git config or pushes wip/* refs
when explicitly asked (--fix-config / --checkpoint-execute /
--cleanup-execute); the default is a pure dry-run. Tests use temporary repos
with HOME/GIT_CONFIG_GLOBAL/GIT_CONFIG_NOSYSTEM set in the subprocess env.
"""

import argparse
import json
import os
import subprocess
import sys
import time

# Fixed timers (minutes -> seconds), per issue #39's steering policy.
NUDGE_COMMIT_AFTER = 30 * 60
NUDGE_PROGRESS_AFTER = 60 * 60
EXPERIMENT_STALE_AFTER = 20 * 60
HANDOFF_AFTER_SESSION_FAILURES = 2
WIP_STALE_AFTER = 20 * 60
EXPECTED_ORIGIN = "https://github.com/radhakrisri/plasm"
EXPECTED_HOOKS_PATH = "hooks"


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

def parse_time(value):
    """Accept epoch numbers or ISO-8601 strings; return epoch float."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    try:
        return float(text)
    except ValueError:
        pass
    from datetime import datetime, timezone
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    return datetime.fromisoformat(text).timestamp()


# git sets these in hook environments (pre-push/pre-commit); if they leak
# into a subprocess, git commands run against the CALLER's repo, not the
# temp repo — which is how a worker once polluted the shared config with
# user.name=t. Always strip them before spawning git.
HOOK_ENV_KEYS = ("GIT_DIR", "GIT_INDEX_FILE", "GIT_WORK_TREE", "GIT_PREFIX",
                 "GIT_OBJECT_DIRECTORY", "GIT_ALTERNATE_OBJECT_DIRECTORIES",
                 "GIT_CONFIG_PARAMETERS", "GIT_NAMESPACE")


def _git(args, cwd):
    """Read-only git call, isolated from system/global config."""
    env = {k: v for k, v in os.environ.items() if k not in HOOK_ENV_KEYS}
    env.update({"GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_SYSTEM": os.devnull,
                "GIT_CONFIG_GLOBAL": os.devnull})
    proc = subprocess.run(["git", "-C", cwd] + args, env=env,
                          capture_output=True, text=True)
    return proc


def _git_push(args, cwd):
    """Push a wip/* ref. Unlike _git it keeps the global config (the gh
    credential helper lives there) and skips hooks: a WIP snapshot must not
    run the pre-push release gate. Refuses anything but refs/heads/wip/*."""
    refspec = args[-1]
    if not refspec.split(":", 1)[-1].startswith("refs/heads/wip/"):
        raise ValueError("watchdog only pushes refs/heads/wip/*: %r" % refspec)
    env = {k: v for k, v in os.environ.items() if k not in HOOK_ENV_KEYS}
    return subprocess.run(["git", "-C", cwd, "push", "--no-verify", "--force"] + args,
                          env=env, capture_output=True, text=True)


def git_last_commit(worktree):
    """Epoch of the worktree's HEAD commit, or None."""
    if not worktree or not os.path.isdir(worktree):
        return None
    proc = _git(["log", "-1", "--format=%ct"], worktree)
    if proc.returncode != 0:
        return None
    try:
        return float(proc.stdout.strip())
    except ValueError:
        return None


def experiment_log_path(worktree, rel=None):
    """The worker's own log: experiments/<task>.md via the registry's
    `experiment_log` field (parallel branches must not share one file);
    falls back to the legacy root EXPERIMENTS.md."""
    return os.path.join(worktree, rel or "EXPERIMENTS.md")


# --------------------------------------------------------------------------
# per-worker evaluation (pure: everything time-related comes from `now`)
# --------------------------------------------------------------------------

def evaluate(worker, now):
    """Return the list of actions owed by/for one worker registry entry."""
    actions = []
    worktree = worker.get("worktree")
    dispatch_id = worker.get("dispatch_id", "?")
    start = worker.get("start_epoch")
    if start is None:
        start = now

    def action(type_, message, severity="info", **extra):
        a = {"type": type_, "dispatch_id": dispatch_id, "severity": severity,
             "message": message}
        a.update(extra)
        actions.append(a)
        return a

    # --- progress reference points -------------------------------------
    last_commit = git_last_commit(worktree)
    exp_name = worker.get("experiment_log") or "EXPERIMENTS.md"
    exp_path = experiment_log_path(worktree, worker.get("experiment_log")) if worktree else None
    exp_mtime = None
    if exp_path and os.path.exists(exp_path):
        exp_mtime = os.path.getmtime(exp_path)

    commit_ref = max(t for t in (last_commit, start) if t is not None)
    progress_candidates = [commit_ref]
    if exp_mtime is not None and exp_mtime <= now:
        progress_candidates.append(exp_mtime)
    progress_ref = max(progress_candidates)

    # --- fixed-timer nudges --------------------------------------------
    if now - commit_ref > NUDGE_COMMIT_AFTER:
        action("nudge-commit", "Commit what you have and push.",
               severity="warn")
    if now - progress_ref > NUDGE_PROGRESS_AFTER:
        action("nudge-progress",
               "Re-read the spec's deliverable; measure rather than reason.",
               severity="warn")

    # --- experiment-log check ------------------------------------------
    if worktree and os.path.isdir(worktree):
        if exp_mtime is None:
            action("experiment-log-missing",
                   "No %s in the worktree; create one "
                   "(hypothesis -> command -> output -> conclusion)." % exp_name,
                   severity="warn")
        elif now - exp_mtime >= EXPERIMENT_STALE_AFTER:
            action("experiment-log-stale",
                   "No new %s entry for %d min; record what you "
                   "are measuring." % (exp_name, (now - exp_mtime) // 60),
                   severity="warn")

    # --- stall handling --------------------------------------------------
    last_turn = worker.get("last_turn") or {}
    outcome = last_turn.get("outcome")
    if outcome is not None and outcome != "worker_done" \
            and not last_turn.get("acknowledged"):
        cont = action("continue", "Continue.", severity="session-failure",
                      log_session_failure=True)
        if int(worker.get("session_failures", 0)) >= HANDOFF_AFTER_SESSION_FAILURES:
            action("handoff-recommendation",
                   "Session failed %d times; recommend handoff to a fresh "
                   "worker (worker-stop, then a new dispatch with a handoff "
                   "note)." % int(worker.get("session_failures", 0)),
                   severity="critical", coordinator_command="worker-stop + re-dispatch")
    return actions


# --------------------------------------------------------------------------
# milestone 2: repo-config integrity, host hygiene, WIP checkpoint
# --------------------------------------------------------------------------

def _local_config(worktree):
    """Parse `git config --local --list` into a dict; {} if unavailable."""
    if not worktree or not os.path.isdir(worktree):
        return {}
    proc = _git(["config", "--local", "--list"], worktree)
    if proc.returncode != 0:
        return {}
    cfg = {}
    for line in proc.stdout.splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            cfg[key] = value
    return cfg


def _same_repo_url(a, b):
    """True if two URLs name the same GitHub repo (https vs ssh, .git)."""
    def norm(url):
        url = url.strip().rstrip("/")
        if url.endswith(".git"):
            url = url[:-4]
        for prefix in ("https://github.com/", "http://github.com/",
                       "git@github.com:"):
            if url.startswith(prefix):
                return url[len(prefix):].lower()
        return url.lower()
    return norm(a) == norm(b)


def check_repo_config(worker, expected_origin=EXPECTED_ORIGIN, fix=False):
    """Alert on (and optionally revert) pollution of the shared .git/config.

    Violations: any user.* key (test-polluted identities), core.hooksPath
    other than `hooks`, and an origin remote that is not the fork.
    """
    dispatch_id = worker.get("dispatch_id", "?")
    worktree = worker.get("worktree")
    cfg = _local_config(worktree)
    actions = []

    def violation(key, message, fix_args=None):
        actions.append({
            "type": "config-violation", "dispatch_id": dispatch_id,
            "severity": "warn", "key": key, "message": message,
            "command": ("git -C %s config --local %s"
                        % (worktree, " ".join(fix_args))) if fix_args else None,
        })
        if fix and fix_args:
            _git(["config", "--local"] + fix_args, worktree)

    for key in sorted(cfg):
        if key.startswith("user."):
            violation(key, "shared config has %s=%r (test pollution?); "
                      "worker commits must use the repo owner identity"
                      % (key, cfg[key]),
                      ["--unset-all", key])
    hooks_path = cfg.get("core.hookspath")  # git --list lowercases keys
    if hooks_path is not None and hooks_path != EXPECTED_HOOKS_PATH:
        violation("core.hooksPath",
                  "core.hooksPath=%r; the guardrail hooks live in %s/"
                  % (hooks_path, EXPECTED_HOOKS_PATH),
                  ["core.hooksPath", EXPECTED_HOOKS_PATH])
    origin = cfg.get("remote.origin.url")
    if origin is None:
        violation("remote.origin.url", "origin remote is missing", None)
    elif not _same_repo_url(origin, expected_origin):
        violation("remote.origin.url",
                  "origin points at %r, expected the fork %r"
                  % (origin, expected_origin),
                  ["remote.origin.url", expected_origin])
    return actions


def check_host_hygiene(worker, closed=False):
    """Remote work dirs must be ~/work/<dispatch-id>; on close, emit the
    cleanup command (dry-run: the coordinator executes it)."""
    dispatch_id = worker.get("dispatch_id", "?")
    dirs = worker.get("remote_work_dirs") or []
    expected_path = "~/work/%s" % dispatch_id
    actions = []
    if not closed:
        for d in dirs:
            host, _, path = d.partition(":")
            if path != expected_path:
                actions.append({
                    "type": "remote-dir-nonstandard", "dispatch_id": dispatch_id,
                    "severity": "warn",
                    "message": "remote dir %s should be %s:%s"
                               % (d, host, expected_path),
                })
        return actions
    hosts = []
    for d in dirs:
        host = d.partition(":")[0]
        if host and host not in hosts:
            hosts.append(host)
    if not hosts:
        return []
    cmd = " ; ".join("ssh %s 'rm -rf %s'" % (h, expected_path) for h in hosts)
    actions.append({
        "type": "cleanup-remote", "dispatch_id": dispatch_id,
        "severity": "info", "command": cmd,
        "message": "task closed: delete remote work dirs on task close",
    })
    return actions


def _dirty_file_newest_mtime(worktree):
    """Newest mtime among the worktree's uncommitted changes (files)."""
    proc = _git(["status", "--porcelain"], worktree)
    if proc.returncode != 0:
        return None
    paths = []
    for line in proc.stdout.splitlines():
        entry = line[3:].strip()
        if " -> " in entry:  # rename: take the destination
            entry = entry.split(" -> ", 1)[1]
        entry = entry.strip('"')
        if entry:
            paths.append(os.path.join(worktree, entry))
    newest = None
    for p in paths:
        candidates = []
        if os.path.isdir(p) and not os.path.islink(p):
            for root, _dirs, files in os.walk(p):
                candidates.extend(os.path.join(root, f) for f in files)
        else:
            candidates.append(p)
        for c in candidates:
            try:
                m = os.path.getmtime(c)
            except OSError:
                continue
            if newest is None or m > newest:
                newest = m
    return newest


def checkpoint_wip(worker, now, execute=False):
    """If the worktree has uncommitted changes older than 20 min, checkpoint
    them: `git stash create` + push the stash commit to wip/<branch>. This
    never touches the worker's branch, index or working tree."""
    dispatch_id = worker.get("dispatch_id", "?")
    worktree = worker.get("worktree")
    if not worker.get("checkpoint_wip"):
        return []
    if not worktree or not os.path.isdir(worktree):
        return []
    newest = _dirty_file_newest_mtime(worktree)
    if newest is None or now - newest < WIP_STALE_AFTER:
        return []
    branch_proc = _git(["branch", "--show-current"], worktree)
    branch = branch_proc.stdout.strip() if branch_proc.returncode == 0 else ""
    if not branch:
        return []
    wip_ref = "refs/heads/wip/%s" % branch
    command = ('stash=$(git -C %s stash create) && [ -n "$stash" ] && '
               'git -C %s push --no-verify --force origin "$stash:%s"' % (worktree, worktree, wip_ref))
    action = {
        "type": "wip-checkpoint", "dispatch_id": dispatch_id,
        "severity": "info", "command": command,
        "message": "uncommitted changes older than %d min; checkpointing "
                   "to wip ref %s" % (WIP_STALE_AFTER // 60, wip_ref),
    }
    if execute:
        stash = _git(["stash", "create"], worktree)
        sha = stash.stdout.strip() if stash.returncode == 0 else ""
        if sha:
            push = _git_push(["origin", "%s:%s" % (sha, wip_ref)], worktree)
            action["executed"] = push.returncode == 0
            if push.returncode != 0:
                action["error"] = push.stderr.strip()
        else:
            action["executed"] = False
            action["error"] = "git stash create produced nothing"
    return [action]


# --------------------------------------------------------------------------
# registry + CLI
# --------------------------------------------------------------------------

def parse_registry(registry):
    """Validate the registry JSON and normalize time fields."""
    workers = []
    for entry in registry.get("workers", []):
        if not entry.get("worktree"):
            raise ValueError("worker entry missing 'worktree': %r" % (entry,))
        w = dict(entry)
        w["start_epoch"] = parse_time(entry.get("start_time"))
        if "last_turn" in w and isinstance(w["last_turn"], dict):
            if "ended_at" in w["last_turn"]:
                w["last_turn"] = dict(w["last_turn"],
                                      ended_at=parse_time(w["last_turn"]["ended_at"]))
        workers.append(w)
    return workers


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--registry", required=True, help="path to workers.json")
    ap.add_argument("--now", type=float, default=None,
                    help="override current epoch (for tests)")
    ap.add_argument("--fix-config", action="store_true",
                    help="revert shared-config violations instead of alerting")
    ap.add_argument("--checkpoint-execute", action="store_true",
                    help="actually run WIP checkpoints (stash create + push)")
    ap.add_argument("--cleanup-execute", action="store_true",
                    help="actually run remote-dir cleanup for closed workers")
    ap.add_argument("--close", action="append", default=[],
                    metavar="DISPATCH_ID",
                    help="treat this dispatch as closed (cleanup its remote dirs)")
    ap.add_argument("--expected-origin", default=EXPECTED_ORIGIN)
    args = ap.parse_args(argv)

    now = args.now if args.now is not None else time.time()
    with open(args.registry) as f:
        registry = json.load(f)

    actions = []
    closed = set(args.close)
    for worker in parse_registry(registry):
        dispatch_id = worker.get("dispatch_id")
        is_closed = worker.get("state") == "closed" or dispatch_id in closed
        hygiene = check_host_hygiene(worker, closed=is_closed)
        actions.extend(hygiene)
        if is_closed:
            if args.cleanup_execute:
                for a in hygiene:
                    if a["type"] == "cleanup-remote":
                        subprocess.run(a["command"], shell=True, check=False)
            continue
        actions.extend(check_repo_config(worker,
                                         expected_origin=args.expected_origin,
                                         fix=args.fix_config))
        actions.extend(checkpoint_wip(worker, now,
                                      execute=args.checkpoint_execute))
        actions.extend(evaluate(worker, now))

    json.dump({"generated_at": now,
               "dry_run": not (args.fix_config or args.checkpoint_execute
                               or args.cleanup_execute),
               "actions": actions},
              sys.stdout, indent=2)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())