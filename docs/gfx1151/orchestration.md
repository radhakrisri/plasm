# Orchestration runbook: the worker watchdog (F0.6)

`scripts/orchestration/watchdog.py` is the coordinator-side guardrail from
issue #41. It turns the lessons of the E1 evaluation (#39) into mechanical
checks: fixed-timer nudges, stall handling, an experiment-log check,
shared-config integrity, host hygiene and WIP checkpointing. Stdlib only;
**dry-run by default** — it emits actions as JSON and the coordinator
executes them.

## Running it

Every ~5 minutes, from the coordinator session:

```sh
python3 scripts/orchestration/watchdog.py --registry /path/to/workers.json
```

The registry is a JSON file the coordinator maintains (add on dispatch,
update `last_turn`/`session_failures` when a worker's turn ends):

```json
{
  "workers": [
    {
      "dispatch_id": "ctx_3ef4...",
      "worktree": "/home/rks/orca/workspaces/plasm/f06-guardrails",
      "branch": "radhakrisri/f06-guardrails",
      "start_time": "2025-12-12T14:00:00Z",
      "base_ref": "origin/gfx1151-integration",
      "experiment_log": "experiments/f06.md",
      "remote_work_dirs": ["strix-1:~/work/ctx_3ef4...",
                           "strix-2:~/work/ctx_3ef4..."],
      "last_turn": {"ended_at": "2025-12-12T14:35:00Z", "outcome": "idle"},
      "session_failures": 0,
      "checkpoint_wip": true,
      "state": "active"
    }
  ]
}
```

`start_time` accepts epoch seconds or ISO-8601. `--now <epoch>` overrides the
clock (used by the tests).

## Actions and what the coordinator does with them

The output is `{"generated_at", "dry_run", "actions": [...]}`. Each action
has `type`, `dispatch_id`, `severity`, `message`, and sometimes a
`command`.

| Action | Trigger | Coordinator does |
|---|---|---|
| `nudge-commit` | > 30 min with no commit | `orca orchestration send --type message`: "Commit what you have and push." |
| `nudge-progress` | > 60 min with no commit **and** no new entry in the worker's `experiments/<task>.md` | send: "Re-read the spec's deliverable; measure rather than reason." |
| `continue` | a turn ended with `last_turn.outcome != "worker_done"` (not yet acknowledged) | send "Continue."; record a session failure (`session_failures += 1`), then set `last_turn.acknowledged: true` |
| `handoff-recommendation` | 2+ session failures | `orca orchestration worker-stop`, re-dispatch with a handoff note |
| `experiment-log-missing` / `experiment-log-stale` | no `experiments/<task>.md` (registry `experiment_log`), or no entry for ≥ 20 min | nudge the worker to log what it is measuring |
| `config-violation` | shared `.git/config` gained `user.*`, a `core.hooksPath` other than `hooks`, or a foreign origin | rerun with `--fix-config` to revert (the watchdog unsets the keys / restores the values) |
| `remote-dir-nonstandard` | a worker's remote dir is not `~/work/<dispatch-id>` | have the worker move it, or fix the registry |
| `cleanup-remote` | worker closed (`state: "closed"` or `--close <dispatch-id>`) | the action's `command` deletes `~/work/<dispatch-id>` on each host (`ssh <host> 'rm -rf ~/work/<dispatch-id>'`); run it with `--cleanup-execute` to let the watchdog do it |
| `wip-checkpoint` | `checkpoint_wip: true` and uncommitted changes older than 20 min | `git stash create` + push to `wip/<branch>`; run with `--checkpoint-execute`. **Never touches the worker's branch, index or working tree.** |

Flags: `--fix-config`, `--checkpoint-execute`, `--cleanup-execute`,
`--close <dispatch-id>` (repeatable), `--expected-origin <url>`. Without any
of the `*-execute`/`--fix-config` flags the run is a pure dry-run.

## Known limitations

- `git stash create` snapshots **tracked** changes only; untracked new files
  are not checkpointed (verified in `experiments/f06.md`, M2 entry). `stash
  create -u` is not an option because it would touch the working tree.
- The watchdog does not message workers itself: nudge actions carry the text,
  the coordinator runs `orca orchestration send`. This keeps all
  orchestration-side effects in one auditable place.
- "No progress" is measured by commits and experiment-log mtimes, not by
  terminal output — a worker that reasons for an hour without measuring gets
  nudged, which is the point.

## Related guardrails

- `hooks/pre-commit` + `scripts/ci/check_git_identity.py` — reject commits
  not authored by a repo owner (enable with `git config core.hooksPath
  hooks`; the pre-push gate is unchanged). The tracked `hooks/allowed_emails`
  holds public noreply identities only; add a personal commit email to the
  untracked `.git/info/allowed_emails` of your clone (shared by its worktrees).
- `scripts/ci/no_skip_gate.py` — any skipped test under `tests/gfx1151/`
  fails the CI offline job (LLVM_MC lesson; wired into `ci.yml`).
- `docs/gfx1151/worker-spec-template.md` — spec template v2: milestone-sized
  tasks, mandatory experiment log, test isolation, evidence-backed
  worker_done.