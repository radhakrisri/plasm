# EVAL_PLAN — Evaluation task A: pre-push hook that works on a toolchain-less workstation

Branch: `eval/qwen/a`. Time box: 60 min.

## Problem

`hooks/pre-push` runs the full `scripts/verify.sh`, which needs `nasm`,
`make`, `gcc` and LLVM (`llvm-objdump`, `llvm-mc`). The workstation has only
`python3`, so enabling the hook there blocks every push.

## Design

- New `scripts/ci/prepush.py`: all decision logic in one importable, unit-testable
  place. The hook becomes a thin `exec python3 …/prepush.py`.
  - Toolchain probe: `nasm`, `llvm-objdump`, `llvm-mc` via `$PATH`,
    `$LLVM_OBJDUMP` (for llvm-objdump) and the ROCm dir `/opt/rocm/llvm/bin`.
  - Modes (`decide_mode`):
    - `PLASM_PREPUSH_REMOTE=<host>` set → **remote**: full gate on the strix
      host via `scripts/strix/run.sh <host> -- scripts/verify.sh`.
    - any tool missing → **lite**: `python3 -m unittest discover tests` plus the
      workflow-YAML syntax check, then print a note that the full gate runs in
      CI and via `scripts/strix/run.sh strix-1 -- scripts/verify.sh`.
    - else → **full**: `scripts/verify.sh` locally (today's behaviour).
- Extract the YAML check from `scripts/verify.sh` into
  `scripts/ci/check_workflow_yaml.py` so the lite path and verify.sh share one
  implementation; add `scripts/verify-lite.sh` (unittest + YAML check) as the
  single definition of the toolchain-free gate.
- Update `docs/gfx1151/ci.md` §1 with the new hook behaviour and the env var.

## Tests (red → green)

New `tests/infra/test_push_gate.py`, stdlib-only, passes on this workstation
(no nasm/llvm) AND in CI's `ubuntu:26.04` container (nasm/llvm present) —
every probe takes explicit inputs or patched constants, never the ambient PATH:

1. `decide_mode`: missing tool + no env → lite; missing + `PLASM_PREPUSH_REMOTE`
   → remote (env wins); all present → full; all present + env → remote.
2. `find_tool`: `$PATH` hit; `$LLVM_OBJDUMP` override; ROCm-dir fallback
   (constant patched to a temp dir); nothing → `None`.
3. `missing_tools`: reports exactly the absent tools.
4. Command builders: remote command contains host + `scripts/verify.sh`;
   lite command list = unittest discover + `check_workflow_yaml.py`.
5. `main()` end-to-end with an injected recorder runner: lite prints the note
   (mentions CI and `scripts/strix/run.sh strix-1 -- scripts/verify.sh`) and
   runs the two lite commands; full runs verify.sh; remote runs run.sh with the
   host; failures propagate (non-zero exit).
6. `check_workflow_yaml.py` exits 0 on the repo's own workflows (runs
   everywhere python3-yaml is available — CI installs it).

## Steps

1. Commit this plan.
2. Write `tests/infra/test_push_gate.py`; run it; show RED (module missing).
3. Implement `scripts/ci/prepush.py`, `scripts/ci/check_workflow_yaml.py`,
   `scripts/verify-lite.sh`; rewire `hooks/pre-push` and `scripts/verify.sh`;
   run tests; show GREEN.
4. Full local sanity: `python3 -m unittest discover tests` green; hook in lite
   mode on this workstation exits 0 with the note.
5. Update `docs/gfx1151/ci.md`.
6. Commit (`ci(...)`), push `HEAD:eval/qwen/a`, report.