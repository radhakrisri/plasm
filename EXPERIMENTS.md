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