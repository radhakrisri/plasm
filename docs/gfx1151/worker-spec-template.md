# Worker spec template v2 (gfx1151 port)

Derived from the E1 worker-model evaluation (#39): Pi + Qwen4-35B-A3B followed
most instructions, but its failures were things **nothing enforced**. This
template turns those lessons into structure: milestone-sized tasks, a
mandatory experiment log, sandboxed tests, and evidence-backed completion.
Copy the block below into a backlog issue and fill every field.

---

## Task <ID>: <title>

Backlog issue: <link>. **Read it first; it is the spec.** Evaluation context:
<link to the evaluation issue, if any>.

### Goal

<one paragraph: what exists after this task, and how it is verified>

### Deliverables

<numbered list. Each deliverable must be checkable by running something —
a test, a script, a CI job — not by reading prose.>

### Milestones (each ≤ 90 min, each red→green and committed)

<Break the work into milestones. Every milestone ends with: failing test
first (red), implementation (green), a commit. A milestone that cannot be
finished in 90 min is two milestones.>

- [ ] M1: <what> + tests
- [ ] M2: <what> + tests
- [ ] M3: ...

### Extra rules for this task

- **Test isolation (mandatory):** any test that runs git must use a temporary
  repository with `HOME`, `GIT_CONFIG_GLOBAL=/dev/null` (or a temp file) and
  `GIT_CONFIG_NOSYSTEM=1` set **in the subprocess env**. Never run
  `git config` against this repository or the global config from tests.
  Before every commit, check that `git config --local --list` shows no
  `user.*` keys (the E1 evaluation had a worker leave `user.name=t` in the
  shared config; `hooks/pre-commit` now rejects such commits, and
  `scripts/orchestration/watchdog.py --fix-config` reverts them).
- **Experiment log (mandatory):** keep `experiments/<task>.md` (one file per task; see `experiments/README.md`; never edit another task's file) —
  one entry per thing verified by running it:
  - **hypothesis** — what you believe will happen,
  - **command** — the exact command line,
  - **output** — the real output (red first, then green),
  - **conclusion** — what you learned, including surprises.
  The watchdog flags any 20-min window with no new entry.
- **Commit discipline:** commit within 20 min of starting, then at least
  every 30 min. Conventional-commit messages via `git commit -F <file>`.

### Ground rules

<The standard ground rules block: repo/branch policy, TDD, Strix Halo hosts,
GPU lock, secrets.>

### Completion evidence (worker_done must include)

- **Commit SHAs** of every milestone commit.
- **Test summary with skip count** — e.g. `Ran 244 tests ... OK (skipped=14)`
  — plus, for anything touching `tests/gfx1151/` (toolchain/golden, gated by
  the offline job) or `tests/gfx1151_hw/` (hardware: /dev/kfd and/or the
  model, gated by the CI gpu job under `flock /srv/plasm/gpu.lock`), the
  output of `scripts/ci/no_skip_gate.py` for **both** packages showing
  `skipped=0` (skips there are CI failures by design; the LLVM_MC lesson).
- **CI run link** for the PR head (green, including `ci-ok`), or an explicit
  statement of why CI could not run.
- **Measurements**, if the task is a benchmark or roofline: the numbers, the
  exact commands, and the host.

---

## Checklist for the coordinator before dispatching

- [ ] Milestones are ≤ 90 min each and independently testable.
- [ ] Every deliverable has a named test or command that proves it.
- [ ] The task says which host(s) it runs on and whether it needs the GPU
      lock (`flock /srv/plasm/gpu.lock`).
- [ ] The known-correct answer (if any) is recorded, so scoring is objective.
- [ ] The experiment log path (`experiments/<task>.md`) and test-isolation rules are in the task text (workers
      drift without them; the watchdog enforces the log, not the reasoning).