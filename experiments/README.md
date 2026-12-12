# Experiment logs

One file per task: `experiments/<task>.md` (e.g. `experiments/f3.md`). Parallel
branches each append to their own file, so merges never conflict and no task
overwrites another's history. Never edit another task's file.

Each entry: **hypothesis** → exact **command** → real **output** (red first,
then green) → **conclusion**. One entry per thing verified by running it, not
by reasoning. Append; don't rewrite history.

The coordinator's watchdog (`scripts/orchestration/watchdog.py`) reads the
worker's file from the registry's `experiment_log` field and flags any 20-min
window without a new entry.
