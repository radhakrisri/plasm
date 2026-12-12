# Eval A — pre-push hook that works on a toolchain-less workstation

Task: `hooks/pre-push` currently execs `scripts/verify.sh` unconditionally, which
needs nasm + LLVM. On a workstation with neither, enabling the hook blocks every
push.

## Plan

1. Extract the workflow-YAML syntax check from `scripts/verify.sh` into
   `scripts/check-workflow-yaml.py` (identical logic, single source of truth).
   `verify.sh` calls it as one of its steps; behavior in CI is unchanged.
2. Add `scripts/pre-push.sh` with the decision logic:
   - If `PLASM_PREPUSH_REMOTE=<host>` is set → run the **full gate on the host**:
     `exec scripts/strix/run.sh <host> -- scripts/verify.sh` (remote
     delegation; no toolchain needed locally).
   - Else if local toolchain is present (`nasm`, `llvm-mc` on PATH;
     `llvm-objdump` via `$LLVM_OBJDUMP`, `llvm-objdump` on PATH, or
     `/opt/rocm/llvm/bin/llvm-objdump`) → `exec scripts/verify.sh`.
   - Else → toolchain-free path: `python3 -m unittest discover tests` +
     `python3 scripts/check-workflow-yaml.py`, with a clear note that the full
     gate runs in CI and via
     `scripts/strix/run.sh strix-1 -- scripts/verify.sh`. Any failing step exits
     non-zero.
3. `hooks/pre-push` becomes a thin shim exec'ing `scripts/pre-push.sh`.
4. Unit-test the decision logic in `tests/infra/test_pre_push.py` (subprocess,
   stubbed PATH/callees, following the `test_strix_run.py` pattern):
   - red first: the script does not exist → tests fail;
   - remote env var set → remote full gate invoked;
   - full local toolchain → `scripts/verify.sh` invoked (not the toolchain-free
     path);
   - missing toolchain → toolchain-free path (unittest + YAML check) + note
     printed;
   - `LLVM_OBJDUMP` pointing at a non-executable → toolchain-free;
   - `LLVM_OBJDUMP` pointing at an executable → full gate;
   - objdump via PATH (no `LLVM_OBJDUMP`) → full gate;
   - failing unittest step → non-zero exit.
5. Update `docs/gfx1151/ci.md` section 1 with the new behaviour, the env var,
   and the note.
6. Push branch `eval/inkling/a`.

Tests run with stdlib only, no toolchain, no network — they must pass in CI's
Ubuntu 26.04 container too (same stdlib + git assumptions as existing infra
tests; no new dependencies).
