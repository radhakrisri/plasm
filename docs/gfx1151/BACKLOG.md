# gfx1151 port backlog

The backlog is tracked as GitHub issues. The ordered list is in the pinned
tracking issue **#15** ("gfx1151 port: backlog & tracking").

- Each item is one issue titled `[ID] …`: `F*` features, `S*` time-boxed spikes, plus infra items.
- Status is the issue's `status:*` label: `todo`, `in-progress`, `blocked`, `paused` or `done`.
  The latest comment names the agent and branch working on it.
- **Pause:** set `status:paused` and comment the reason and where work stopped (branch, last
  commit). **Resume:** flip back to `status:todo` or `status:in-progress`.
- Every item follows: plan → failing test first (TDD) → implement → PR against
  `gfx1151-integration` → squash-merge on green `ci-ok`.
- Spikes end in a doc under `docs/gfx1151/` and may spawn new issues; new work is added to #15's checklist in order.
