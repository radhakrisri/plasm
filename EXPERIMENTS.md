# EXPERIMENTS.md — plasm

Hypothesis → exact command → real output → conclusion. One entry per thing
verified by running it (not by reasoning). Append; do not rewrite history.

---

## M1: watchdog nudges fire on the fixed timers (F0.6)

- **Hypothesis:** `scripts/orchestration/watchdog.py` emits `nudge-commit`
  only past 30 min without a commit and `nudge-progress` only past 60 min
  without progress; a fresh `EXPERIMENTS.md` counts as progress.
- **Command:** `python3 -m unittest tests.infra.test_watchdog -v`
  (tests build temp repos with `HOME`, `GIT_CONFIG_GLOBAL`,
  `GIT_CONFIG_NOSYSTEM=1` in the subprocess env; never touch this repo's
  config).
- **Output:** red first — `Ran 1 test ... FAILED (errors=1)` (module did not
  exist). After implementing `scripts/orchestration/watchdog.py`:
  `Ran 15 tests in 0.259s — OK`.
- **Conclusion:** timer, stall and experiment-log logic verified on a
  back-dated seed commit + injected `--now`; boundary at exactly 30 min does
  not nudge (strict `>`), 30 min + 1 s does.
## M2: `git stash create` does not snapshot untracked files (F0.6)

- **Hypothesis:** the WIP auto-checkpoint (`git stash create` + push to
  `wip/<branch>`) captures any uncommitted change, including new untracked
  files.
- **Command:** sandboxed temp repo (bare origin, `HOME`/`GIT_CONFIG_GLOBAL`/
  `GIT_CONFIG_NOSYSTEM=1` env), dirty an *untracked* `wip.txt`, run
  `checkpoint_wip(..., execute=True)`.
- **Output:** red — `refs/heads/wip/main` never appeared on origin;
  `git stash create` printed nothing because untracked files are not
  stashed. Re-run dirtying the *tracked* `README.md`: push succeeded,
  `refs/heads/wip/main` present, worker branch and index untouched.
- **Conclusion:** the checkpoint only covers modifications to tracked files
  (documented in `docs/gfx1151/orchestration.md`); adding `-u` is not an
  option for `stash create` because it would touch the working tree.

## M4: the no-skip gate catches the LLVM_MC situation on a toolchain-less host (F0.6)

- **Hypothesis:** `scripts/ci/no_skip_gate.py` fails (exit 1) on this
  workstation, where llvm-mc is absent and the gfx1151 golden tests skip.
- **Command:** `python3 scripts/ci/no_skip_gate.py --package tests/gfx1151`
- **Output:** `NO-SKIP GATE: package=tests/gfx1151 ran=24 skipped=14
  failures=0 errors=0` + `NO-SKIP GATE: FAIL` listing all 14 skipped test
  names; exit code 1.
- **Conclusion:** the gate turns the E1 "green CI, zero verification"
  failure mode into a red job; the CI offline job (which installs llvm and
  exports LLVM_MC) runs the same tests without skips, so the gate passes
  there and fails only when something silently skips.

## M4+: hook env leaks GIT_DIR into the test suite and pollutes the repo (F0.6)

- **Hypothesis:** the pre-push failure on `git push` came from my new tests.
- **Command:** `git push -u origin <branch>` with a stub pre-push hook that
  dumps `env | grep ^GIT_`; then `git log` afterwards.
- **Output:** the hook env contains
  `GIT_DIR=/home/rks/.../plasm/.git/worktrees/f06-guardrails`. The
  pre-existing `tests/infra/test_strix_run.py` ran `git init`/`git commit`
  in a temp dir while inheriting that `GIT_DIR`: it committed `init` onto
  this worktree's branch and left `f.txt` deleted. Recovered with
  `git reset --hard 999bb0b`.
- **Conclusion:** every git-spawning test/helper must strip hook-injected
  `GIT_*` env vars (`GIT_DIR`, `GIT_INDEX_FILE`, ...). Fixed in
  `watchdog._git` (HOOK_ENV_KEYS) and `test_strix_run.py`; regression test
  `HookEnvLeakTests` proves commands still answer from the temp repo when
  `GIT_DIR` points at a sentinel. This is the exact mechanism behind the
  `user.name=t` pollution the identity hook now blocks.

## M0: post-merge red parity re-run on strix-1 (F3)

- **Hypothesis:** after merging `origin/gfx1151-integration` (F0.6 guardrails
  `15da29c`, GGUF u64 fix `c6952d4`) into `radhakrisri/f3-gemv-moe`, the
  k_gemv_q8 parity test is still RED on strix-1 for the intended reason
  (kernel blob missing), and the harness itself still builds.
- **Command:** `git merge origin/gfx1151-integration` (merge commit
  `16323c6`); rsync to strix-1:~/work/ctx_27463f60e962;
  `make -C kernels/gfx1151/qwen4 all`; then
  `PLASM_MODEL_DIR=/srv/plasm/models flock /srv/plasm/gpu.lock python3 -m
  unittest tests.gfx1151.test_gemv_q8_parity -v` on strix-1.
- **Output:** build OK (kfd.o + k_run). Test:
  `AssertionError: k_gemv_q8.bin not built (.../build/k_gemv_q8.bin); run
  make -C kernels/gfx1151/qwen4 kernels` — `Ran 0 tests ... FAILED
  (errors=1)` (intentional loud RED, setUpClass).
- **Conclusion:** integration merge is clean, harness builds and the TDD red
  state survives the merge on real hardware. Next: write
  kernels/gfx1151/qwen4/kernels/k_gemv_q8.asm per the settled resume-notes
  design to drive it green.
