# Upstreaming and syncing (powderluv/plasm ↔ this fork)

How changes move between upstream `powderluv/plasm` and this fork.
Two directions, two very different processes:

| Direction | Direction of travel | Status |
|---|---|---|
| **Sync** | upstream → our `main` → `gfx1151-integration` | **active**, automated detection |
| **Upstreaming** | our changes → PRs against `powderluv/plasm:main` | **ON HOLD** (see below) |

## Branch model

- **`main`** — a read-only mirror of `powderluv/plasm:main`. Never edited by
  hand. `.github/workflows/upstream-sync.yml` fast-forwards it from upstream
  every 4 hours (`17 */4 * * *`, plus manual dispatch). It never
  force-pushes; if upstream has diverged it fails loudly.
- **`gfx1151-integration`** — our integration branch. Everything we build
  (gfx1151 kernels, CI, docs, bench tooling) lands here via feature PRs.
  It carries upstream's history plus our commits.
- **`upstream/<topic>`** — branches that will become upstream PRs. They are
  cut from **`main`**, never from the integration branch.

## Sync procedure: `main` → `gfx1151-integration`

### Automated part (upstream-sync workflow)

After each run of `upstream-sync.yml`, a follow-up step runs
`scripts/ci/sync_status.py` (unit-tested in `tests/infra/test_sync_status.py`).
If `main` has commits that `gfx1151-integration` lacks, it opens or updates a
**tracking issue** labelled `upstream-sync` ("sync: main is N commits ahead
of gfx1151-integration; open a sync PR") and closes it when the branch is
again up to date.

Why an issue and not an auto-opened PR: **PRs opened with the default
`GITHUB_TOKEN` do NOT trigger `pull_request` workflows**, so an auto-opened
sync PR would sit there with no CI — and a PR without green `ci-ok` must
never be merged. A tracking issue works with the token's `issues: write`
permission and keeps a human (the coordinator) in the loop for the merge,
which is exactly where the judgment about conflicts belongs. (Option (b), a
PAT or GitHub App that could open a CI-running PR, was rejected as
unnecessary: the merge itself needs a human anyway.)

### Manual part (the sync PR)

1. Branch off the integration branch:
   `git switch -c sync/main-into-integration origin/gfx1151-integration`
2. `git merge origin/main` — a **regular merge commit**, no squash, no rebase.
   Upstream ancestry is preserved so later syncs stay clean. This is the
   **only** PR type allowed to use a merge commit; feature PRs are squash-only.
3. Conflicts in changes we also carry (things we already upstreamed, or that
   upstream reworked): **prefer upstream's version** — our copy is already in
   upstream, so upstream's newer form wins.
4. Push, open a PR **against `gfx1151-integration`** (`gh pr create --base
   gfx1151-integration`), description ending with the Claude Code footer.
5. Update the branch from `gfx1151-integration` if integration moved, and wait
   for `ci-ok` (including `gpu`) green on the new head.
6. Merge with a merge commit. The coordinator does the merge; the tracking
   issue closes itself on the next upstream-sync run.

## Upstream-PR procedure — ON HOLD

**Upstream PRs are on hold** while upstream PR
[powderluv/plasm#2](https://github.com/powderluv/plasm/pull/2) (a full
gfx1151 port by @johnlockejrr) is in review: it may restructure exactly the
files our candidates touch, and the repo owner wants to see how it lands
first. The prepared branches below stay in the fork, **unopened**. Never post
anything to `powderluv/plasm` (no issues, PRs or comments) while the hold is
on; upstream is read-only for us.

When the hold is lifted, for each candidate:

1. Create `upstream/<topic>` **from `main`** (never from
   `gfx1151-integration`), re-applying only that one change — cherry-pick its
   squash commit or port the files.
2. Remove every local reference: Strix host names/IPs/users, `devenv.yaml`,
   gfx1151 integration-process docs, internal paths. The branch must look
   like it was written for upstream alone.
3. Keep it **small and atomic**: one change per PR, building and verifying
   with upstream's own Makefiles.
4. Open the PR against `powderluv/plasm:main`. The **repo owner approves or
   raises** each upstream PR; agents never open them on their own.

### Candidates

| Candidate | Source (our fork) | Upstream PR | Status |
|---|---|---|---|
| `MARCH ?= native` overridable in the dflash2 CPU drafter Makefile | branch `upstream/dflash2-cpu-march` (PR #20 / `8cb187a`) | — | prepared, **unopened** (hold) |
| `rdna.py` takes `llvm-objdump` from `$LLVM_OBJDUMP` | branch `upstream/rdna-llvm-objdump-env` (PR #17 / `6e92d62`) | — | prepared, **unopened** (hold) |

Later candidates (not yet prepared; see issue #26): `rdna.py --arch gfx1151`
(F1), `toolchain/rdna35_gfx11.inc` (F1, after F2), topology-derived
CWSR/ctl-stack sizes in `kfd.asm` (F2), `kernels/gfx1151` smoke (F2), and the
gfx1151 kernel families — one PR per family (F3–F7). Label them
`upstream-candidate` when picked up.

## Related docs

- Merge rules for every PR (sync or feature): `docs/gfx1151/ci.md` § "Merge rules".
- The sync workflow itself: `.github/workflows/upstream-sync.yml`.
- Decision logic + tests: `scripts/ci/sync_status.py`,
  `tests/infra/test_sync_status.py`.