# CI and the local gate (gfx1151 port)

How the gates around this repo work, and how to run them yourself.

## The gates

### 1. Local: `scripts/verify.sh` + pre-push hook

`scripts/verify.sh` is the full offline gate. It runs, in order, and prints
which step failed:

1. `python3 -m unittest discover tests` (stdlib only, no third-party deps)
2. `make -C kernels/gfx1201 verify` (k_smoke + kfd_smoke)
3. `make -C kernels/gfx1201/qwen4 -j verify`
4. `make -C kernels/gfx1201/qwen4-dflash2 -f Makefile_e2e -j all cpu verify`
5. `make -C kernels/gfx1201/qwen4-exl3 -f Makefile_exl3 -j all cpu verify`
6. `make -C baremetal verify-q4-kernels verify-df-kernels verify-exl3-kernels verify-exl3-b16-kernels`
7. YAML syntax check of `.github/workflows/*.yml` (needs `python3-yaml`)

Everything works **without a GPU**. It needs `nasm`, `make`, `gcc`, `binutils`
(`ld`, `readelf`, `objcopy`) and an `llvm-objdump` that knows gfx1201 (and
gfx1151 once gfx1151 code lands).

`toolchain/rdna.py` picks its objdump as: `--objdump` flag → `$LLVM_OBJDUMP`
env → `/opt/rocm/llvm/bin/llvm-objdump` (ROCm). On hosts with ROCm you need
nothing; elsewhere export `LLVM_OBJDUMP` (CI does).

Enable the pre-push hook once per clone (hooks live in `hooks/`, tracked):

```sh
git config core.hooksPath hooks
```

Every `git push` then runs the pre-push hook (`hooks/pre-push`, which execs
`scripts/pre-push.sh`). The hook picks one of three paths:

1. **Remote full gate** — if `PLASM_PREPUSH_REMOTE=<host>` is set
   (e.g. `PLASM_PREPUSH_REMOTE=strix-1`), the hook runs the full gate on that
   strix host via `scripts/strix/run.sh <host> -- scripts/verify.sh`. No local
   toolchain needed.
2. **Local full gate** — if this machine has the toolchain (`nasm` and
   `llvm-mc` on PATH, plus an executable `llvm-objdump` — `$LLVM_OBJDUMP`, then
   `llvm-objdump` on PATH, then `/opt/rocm/llvm/bin/llvm-objdump`), the hook
   runs `scripts/verify.sh` unconditionally.
3. **Toolchain-free checks** — otherwise (a workstation without nasm/LLVM),
   the hook runs only the toolchain-free checks — `python3 -m unittest discover
   tests` and the workflow-YAML syntax check (`scripts/check-workflow-yaml.py`)
   — and prints a note that the full gate runs in CI and via
   `scripts/strix/run.sh strix-1 -- scripts/verify.sh`. The hook exits non-zero
   if either check fails.

The toolchain-free note means the hook is green on a workstation, but the full
gate still runs in CI (and on strix hosts) — do not treat a green local push as
full-gate green. `scripts/verify.sh` is unchanged for CI: it still runs the full
gate, and its YAML syntax step now calls `scripts/check-workflow-yaml.py`
(single source of truth).

### 2. Pre-submit: `.github/workflows/ci.yml`

Triggers: `pull_request` and `push` on `gfx1151-integration`, plus manual
`workflow_dispatch`.

| Job | Runner | What | When |
|---|---|---|---|
| `offline` | `ubuntu-24.04` host, `ubuntu:26.04` container (same OS as the strix hosts) | apt nasm 3.01 + llvm-21 (knows gfx1201 **and** gfx1151; verified by assembling/disassembling `s_endpgm` per CPU), then `scripts/verify.sh` with `LLVM_OBJDUMP=/usr/bin/llvm-objdump` | always |
| `gpu` | `[self-hosted, gfx1151]` | `rocminfo \| grep gfx1151` sanity, then `flock /srv/plasm/gpu.lock make -C kernels/gfx1201 verify` | only if repo variable `GPU_CI == 'true'` AND (push OR same-repo PR). Fork PRs never reach the LAN runner. |
| `checkpoint` | `[self-hosted, gfx1151]` | writes `checkpoint.json` (sha, date, runner, results) and uploads artifact `checkpoint-<sha>`. Benchmarks plug in here later. | push events only, same `GPU_CI` gating, after `gpu` |
| `ci-ok` | `ubuntu-24.04` | `if: always()`; fails if any needed job **failed or was cancelled** (skipped is fine). This is the single required status check on `gfx1151-integration`. | always |

Concurrency: superseded runs are cancelled **for PRs only**; push runs never
get cancelled. Permissions are least-privilege: `contents: read` workflow-wide,
`actions: write` only on the job that uploads artifacts. Only GitHub-owned
actions are used (`actions/checkout`, `actions/upload-artifact`) per repo policy.

### 3. Enabling the GPU job

The self-hosted runner is task F0.2. Once it is registered with the labels
`self-hosted` + `gfx1151`, turn the gate on with a **repo variable** (not a
secret):

```sh
gh variable set GPU_CI -R radhakrisri/plasm -b true
```

Set it to anything else (or delete it) to keep `gpu`/`checkpoint` skipped.

### 4. Post-merge upstream sync: `.github/workflows/upstream-sync.yml`

Cron `17 */4 * * *` + manual dispatch. It fetches `powderluv/plasm` `main`
(read-only), and if this repo's `main` is strictly behind, moves `main`
forward with `git merge --ff-only` and pushes **only `main`**. If upstream has
diverged it fails loudly and never force-pushes; no other branch is ever
touched. `main` is a mirror of upstream and is never edited by hand.

After fast-forwarding, a follow-up step (`scripts/ci/sync_status.py`, unit-
tested) checks whether `main` is now ahead of `gfx1151-integration` and opens
or updates a **tracking issue** (label `upstream-sync`) when it is — an auto-
opened sync PR would get no CI, because PRs opened with the default
`GITHUB_TOKEN` do not trigger `pull_request` workflows. The sync PR itself is
opened by a human following `docs/gfx1151/UPSTREAMING.md`.

## Merge rules

These apply to **every** PR into `gfx1151-integration`:

1. **Update the branch from `gfx1151-integration`** (merge it in, don't
   rebase a PR branch), then **wait for `ci-ok` — including the `gpu` job —
   green on the new head** before merging. Repeat whenever the integration
   branch moves before the merge. The coordinator re-checks this too.
2. **Feature PRs are squash-merge only.** One feature = one squash commit on
   `gfx1151-integration`.
3. **Sync PRs `main` → `gfx1151-integration` use a regular merge commit** —
   the only PR type allowed to. This preserves upstream ancestry so later
   syncs stay clean. In a sync merge, conflicts in changes we also carry
   resolve in favour of **upstream's version**. Full procedure and the
   upstream-PR process (currently ON HOLD): `docs/gfx1151/UPSTREAMING.md`.
4. **Upstream PR branches start from `main`**, never from the integration
   branch, and are only opened when the repo owner allows it.

## Running the gate on a Strix Halo host

Host details (aliases, users, paths) live in `devenv.yaml` (untracked). Use
the harness:

```sh
# offline gate on strix-1 (no GPU needed):
scripts/strix/run.sh strix-1 -- scripts/verify.sh

# anything touching /dev/kfd or benchmarks — the lock is mandatory:
scripts/strix/run.sh strix-1 --gpu -- ./kernels/gfx1201/build/kfd_smoke
```

`run.sh` rsyncs the current tree (excluding `.git` and `build/`) to
`~/work/<current-branch>/` on the host and runs the command there with
`PLASM_MODEL_DIR=/srv/plasm/models` exported. With `--gpu` the command is
wrapped in `flock /srv/plasm/gpu.lock`. Exit codes propagate. Never put
secrets in the command line — pass them via mode-600 files on the host.