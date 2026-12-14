# Experiments log

Dated experiment records for the repo. One file per task under
`experiments/` (e.g. `experiments/f3.md`); each entry records hypothesis,
command, measured output, and conclusion. Newest task section appended at
the bottom of its file.

## Index

- `experiments/f3.md` — F3: Q5_K expert GEMV kernel for gfx1151
  (golden fixtures → ref decoder → hardware parity → bandwidth bench).
  Contains the F5 Q4_K bisection history and the F3 Q5_K run.

## Conventions

- Hardware measurements run on a strix host under
  `flock /srv/plasm/gpu.lock`; model at `/srv/plasm/models/qwen4-35b-a3b`
  (read-only).
- Every "green" claim is backed by a pasted test/bench output in the log,
  never by reasoning alone.
- Golden fixture bytes are committed (`tests/gfx1151/fixtures/**/*.bin`)
  with sha256 pins in each fixture's `manifest.json`.