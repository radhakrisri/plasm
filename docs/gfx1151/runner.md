# gfx1151 self-hosted CI runner (strix-2)

GitHub Actions jobs labelled `gfx1151` run on the Strix Halo GPU of `strix-2`
through a **self-hosted, rootless-Podman runner**.  Each job gets its own
**ephemeral container**: `run-one.sh` registers a just-in-time (JIT) runner, runs
one `podman run --rm` container that takes exactly one job and exits, and the
`systemd --user` unit starts the next cycle.

Everything here runs as the unprivileged `ghrunner` user.  No root is involved at
job time; the only root step is the one-time host prep (and PAT rotation) done by
the script in `docs/gfx1151/pre-checks.md` (Appendix A), which is owned by the
CI-foundation work (F0.1) and is **not** part of this directory.

## Architecture

```
 GitHub (radhakrisri/plasm)
   │  job labelled self-hosted+gfx1151
   ▼
 systemd --user unit  (ghrunner, linger)          loops run-one.sh
   │
   ▼
 ci/runner/run-one.sh
   ├── ci/runner/register.sh ──► POST /actions/runners/generate-jitconfig
   │        PAT (0600 file) ──► curl -H @<0600 header file>   (never argv)
   │        stdout: encoded_jit_config only
   │
   └── podman run --rm  (one container, one job)
         --device /dev/kfd --device /dev/dri --group-add keep-groups
         --env-file <0600>            PLASM_JITCONFIG=…   (never argv)
         --volume <real ROCm llvm>/opt/rocm/llvm:ro   (dereferenced)
         --volume <real ROCm bin> /opt/rocm/bin:ro
         --volume <real ROCm lib> /opt/rocm/lib:ro
         --volume /srv/plasm/models  :ro
         --volume /srv/plasm/gpu.lock  (same path, flock-able)
         sh -c 'exec ./run.sh --jitconfig "$PLASM_JITCONFIG"'
```

Files in `ci/runner/`:

| File | Role |
|---|---|
| `Containerfile` | Ubuntu 26.04 + build tools + the pinned GitHub Actions runner (version **and** sha256 pinned), running as a non-root `runner` user. |
| `register.sh` | Registers one ephemeral JIT runner and prints **only** the JIT config. The PAT is read from a 0600 file and passed to curl only through a 0600 header file (`curl -H @file`). |
| `run-one.sh` | One full cycle: register (with exponential backoff), then run one ephemeral container. |
| `plasm-runner.service` | `systemd --user` unit that loops `run-one.sh` (`Restart=always`, `RestartSec=10`). |
| `install.sh` / `uninstall.sh` | Idempotent install / removal, run as `ghrunner` over SSH. |

### Why the ROCm mounts are dereferenced

On the host, `/opt/rocm/llvm` is a symlink farm:
`/opt/rocm/llvm -> /etc/alternatives/rocm-llvm -> /opt/rocm/core-10.1/llvm -> lib/llvm`.
Mounting the host's `/etc/alternatives` over the container's would shadow the
container's own alternatives (`awk`, `editor`, `cc`, …) and couple the image to
the host.  Instead `run-one.sh` resolves each needed subdirectory to its **real**
directory on the host (`readlink -f`) and mounts that, e.g.
`--volume /opt/rocm/core-10.1/lib/llvm:/opt/rocm/llvm:ro`.  The container then
sees a plain directory tree at `/opt/rocm/llvm` with no dangling symlinks.

### Why the JIT config, not the PAT, reaches the container

`generate-jitconfig` returns a short-lived, single-runner registration token
(the JIT config).  JIT runners are inherently ephemeral — they take exactly one
job and then deregister — so the container only ever needs `./run.sh --jitconfig
<config>`; no PAT and no `config.sh` step are required.  The long-lived PAT
stays on the host and is used only by `register.sh`, only through a 0600 header
file.

## Install / uninstall

Run as `ghrunner` over SSH (the scripts are idempotent):

```sh
# from the repository root, on the workstation:
rsync -a --delete --exclude .git --exclude build ./ci/runner/ strix-2-runner:~/work/gpu-runner/ci/runner/
ssh strix-2-runner 'bash -s' < ci/runner/install.sh
```

`install.sh`:
1. builds `plasm-runner:<version>` from `Containerfile` (version read from the
   `ARG RUNNER_VERSION` line);
2. copies `register.sh` / `run-one.sh` to `~/.config/plasm-runner/` and the unit
   to `~/.config/systemd/user/plasm-runner.service`;
3. `systemctl --user daemon-reload && enable && restart`.

Verify:

```sh
ssh strix-2-runner 'systemctl --user status plasm-runner.service'
gh api repos/radhakrisri/plasm/actions/runners --jq '.runners[].name'   # online, label gfx1151
```

Remove:

```sh
ssh strix-2-runner 'bash -s' < ci/runner/uninstall.sh
```

`uninstall.sh` stops/disables the unit, removes the unit file and the installed
scripts, and removes the image (best effort).  It deliberately leaves the PAT
file in place.

## Rotating the runner PAT

The PAT lives at `~ghrunner/.config/plasm-runner/github-token` (mode 600, raw
token, no trailing newline).  To rotate it:

1. Create/replace the fine-grained PAT (this repo only, *Administration:
   read/write*) and update its source on the host
   (`~/.config/environment.d/99-plasm-ci-runner.conf`, mode 600).
2. Re-run the root prep script from `docs/gfx1151/pre-checks.md` (Appendix A,
   `plasm-runner-prep.sh`) as root on the host.  It re-copies the PAT into
   `~ghrunner/.config/plasm-runner/github-token` with mode 600 and fixes
   ownership/permissions of `/srv/plasm`.
3. Restart the runner so the next registration uses the new PAT:
   `ssh strix-2-runner 'systemctl --user restart plasm-runner.service'`.

Never put the PAT on a command line (visible via `ps`); the prep script and
`register.sh` both keep it in 0600 files and pass it to curl with `-H @file`.

## Security model

- **The PAT never appears in argv, logs, or the container.**  `register.sh`
  reads it from a 0600 file into a second 0600 header file and invokes
  `curl -H @<file>`; both temp files are removed by an EXIT trap.  The container
  only ever receives the JIT config.
- **The JIT config is short-lived and single-runner.**  It is handed to the
  container through a 0600 `--env-file` (not argv, not a home mount) and is
  invalidated as soon as the one job completes.
- **No home-directory mounts.**  The container mounts only the dereferenced ROCm
  subdirectories, the read-only model weights, and the GPU lock file.
- **Fork PRs require approval.**  Repository settings require approval for all
  external contributors, so untrusted fork code never reaches the GPU runner
  automatically.
- **GPU jobs only for same-repo branches.**  Only branches of `radhakrisri/plasm`
  are scheduled on this runner; combined with fork-PR approval this keeps the
  GPU dedicated to trusted code.
- **Known gap — LAN egress.**  Rootless Podman cannot block a container's
  network access to the local network without root (rootful firewall rules /
  network namespaces).  A malicious job could reach other LAN hosts.  The current
  guardrails are fork-PR approval + same-repo-only scheduling; closing this gap
  properly needs a root-owned rootless-network or host firewall step, tracked as
  follow-up work.

## Live verification

The `.github/workflows/runner-smoke.yml` workflow (this PR) runs on any PR that
touches `ci/runner/**` and on `workflow_dispatch`.  It asserts, from inside the
runner container: `/dev/kfd` is present, `gfx_target_version` is readable from
`/sys/class/kfd/kfd/topology/nodes/*/properties`, `flock /srv/plasm/gpu.lock`
succeeds, `/opt/rocm/llvm/bin/llvm-objdump --version` runs, and the model weights
are visible.  After the run, `podman ps -a` as `ghrunner` shows no leftover
container and the unit has re-registered a fresh runner.