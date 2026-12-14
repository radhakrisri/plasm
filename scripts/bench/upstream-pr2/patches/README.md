# Upstream PR #2 patch series (F5c)

Tracked patches against upstream PR powderluv/plasm#2
(johnlockejrr/plasm `gfx1151-port`, MIT) at the **pinned SHA**
`0f3fe70f302f164a11ec9111557cd2838665f95f`. Their source is never committed
into this repo; the series is applied at image build by
`scripts/bench/upstream-pr2/Containerfile.f5c` (variant tag
`localhost/s7-pr2-bench:f5c`, engine binary `/opt/bin/qwen4_kfd_f5c`).
Nothing is ever posted upstream.

Rules:

- File names are `NNNN-<slug>.patch`, applied in numeric order with
  `git apply` from the root of their tree (plain `git diff` output).
- `tests/bench/test_f5c_patches.py` proves the whole series applies cleanly
  to the pinned SHA (offline, no GPU; uses `$PLASM_PR2_SRC` when set, else a
  shallow fetch). Run it after adding or editing any patch.
- Rebase = re-create the patch on a fresh clone at the pinned SHA; never
  drift from the SHA without updating `PR2_SHA` in the test and the docs.

## Series

| patch | what | why |
|---|---|---|
| 0001-f5c-decode-trace | one `F5C STEP <n> POS <p> TOKS <t0 d1..d3> K <k>` line per MTP verify step in the qwen4 decode loop | determinism instrument: their "100% Exact Greedy" engine is already non-reproducible run-to-run (experiments/f5c.md E0), so there is no sampler to pin; the trace gives a per-step comparison surface (draft tokens, accepted prefix, verified argmax tokens) for baseline-vs-variant runs and kernel swaps, and is the hook M2 timing rides on |