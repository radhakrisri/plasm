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

Usage:
    watchdog.py --registry workers.json [--now EPOCH]

Test isolation: this script only ever READS worker worktrees; it never writes
git config. Tests use temporary repos with HOME/GIT_CONFIG_GLOBAL/
GIT_CONFIG_NOSYSTEM set in the subprocess env.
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


def _git(args, cwd):
    """Read-only git call, isolated from system/global config."""
    env = dict(os.environ)
    env.update({"GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_SYSTEM": os.devnull,
                "GIT_CONFIG_GLOBAL": os.devnull})
    proc = subprocess.run(["git", "-C", cwd] + args, env=env,
                          capture_output=True, text=True)
    return proc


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


def experiment_log_path(worktree):
    return os.path.join(worktree, "EXPERIMENTS.md")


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
    exp_path = experiment_log_path(worktree) if worktree else None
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
                   "No EXPERIMENTS.md in the worktree; create one "
                   "(hypothesis -> command -> output -> conclusion).",
                   severity="warn")
        elif now - exp_mtime >= EXPERIMENT_STALE_AFTER:
            action("experiment-log-stale",
                   "No new EXPERIMENTS.md entry for %d min; record what you "
                   "are measuring." % ((now - exp_mtime) // 60),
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
    args = ap.parse_args(argv)

    now = args.now if args.now is not None else time.time()
    with open(args.registry) as f:
        registry = json.load(f)

    actions = []
    for worker in parse_registry(registry):
        if worker.get("state") == "closed":
            continue
        actions.extend(evaluate(worker, now))

    json.dump({"generated_at": now, "dry_run": True, "actions": actions},
              sys.stdout, indent=2)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())