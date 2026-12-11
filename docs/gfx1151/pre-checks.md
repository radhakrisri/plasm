# gfx1151 port — environment pre-checks

One-time setup done before porting plasm to gfx1151 (Strix Halo) began, written
down so it can be repeated on new hosts or a fresh fork. Completed and verified
2026-12-11.

Host addresses, user ids and file locations are **not** in this file (the repo
is public). They live in `devenv.yaml` at the repo root, which is never committed
(see §1). `<strix>` below means each host listed under `strix_halos.hosts`.

## 1. Workstation (the machine agents run from)

| Item | Setting | Check |
|---|---|---|
| `devenv.yaml` | Repo root; hosts, SSH user/key, model paths, HF env file. Excluded via `.git/info/exclude` (covers all worktrees) and `.gitignore`. | `git check-ignore -v devenv.yaml` |
| SSH | `~/.ssh/config` has one `Host strix-N` alias per host (`HostName`, `User`, `IdentityFile` = `strix_halos.ssh_key`, `IdentitiesOnly yes`). Key installed on hosts with `ssh-copy-id`. | `ssh -o BatchMode=yes strix-N hostname` |
| GitHub CLI | `gh` logged in as the fork owner with scopes `repo`, `workflow`. | `gh auth status` |

## 2. Strix Halo hosts (all of them)

Baseline: Ubuntu 26.04.1, kernel 7.0.0-48, ROCm 10.1 (`/opt/rocm` alternatives →
`core-10.1`), GPU `gfx1151` (`gfx_target_version 110501`, 80 SIMDs), 128 GB
unified memory, kernel cmdline `ttm.pages_limit=29360128 ttm.page_pool_size=29360128`.

| # | Setting | How | Check |
|---|---|---|---|
| 2.1 | SSH user in `video` and `render` groups (KFD access) | preinstalled | `id -nG` |
| 2.2 | Toolchain: `nasm` (3.01), `python3`, `make`, `gcc`, `git`; ROCm `llvm-objdump` at `/opt/rocm/llvm/bin` (used by `toolchain/rdna.py`) | `sudo apt install nasm` | `nasm -v; /opt/rocm/llvm/bin/llvm-objdump --version` |
| 2.3 | **Lemonade Server and FastFlowLM removed** so the GPU is dedicated to plasm | `sudo systemctl disable --now lemond; sudo apt-get purge -y lemonade-server fastflowlm; sudo rm -rf /var/lib/lemonade /var/cache/lemonade /etc/lemonade /etc/default/lemond /opt/fastflowlm /etc/sudoers.d/lemonade; rm -rf ~/.cache/lemonade ~/fastflowlm; sudo userdel lemonade` | `dpkg -l lemonade-server` → not installed |
| 2.4 | Hugging Face token in `~/.config/environment.d/10-hf.conf` (`HF_TOKEN=…`), mode **600**. The file must end in `.conf`, or systemd ignores it. Non-interactive SSH does **not** load `environment.d`, so scripts source it with `set -a; . <file>; set +a`. | manual | `stat -c %a <file>` → 600 |
| 2.5 | CI runner PAT in `~/.config/environment.d/99-plasm-ci-runner.conf` (`PLASM_CI_RUNNER_GH_PAT=…`), mode **600**. Fine-grained PAT, this repo only, *Administration: read/write*. | manual | `GET /repos/<owner>/plasm/actions/runners` → 200 |
| 2.6 | Model weights: `unsloth/Qwen4-35B-A3B-GGUF`, quant **UD-Q4_K_M** (2-part split, 23.7 + 11.5 GB) in `/srv/plasm/models/qwen4-35b-a3b/` (downloaded to `~/models`, then moved), with `SHA256SUMS` matching Hugging Face's LFS oids (`d37d1909…`, `419b9385…`). Lemonade's UD-Q4_K_XL copy was **not** reusable: plasm's loaders expect the per-tensor quant types of Q4_K_M. | `curl -H @<0600 header file>` download (see §4) | `cd <model_dir>/qwen4-35b-a3b && sha256sum -c SHA256SUMS` |
| 2.7 | `ghrunner` user for the self-hosted CI runner: groups `video`,`render`; exactly ONE subuid/subgid range (`165536:65536`); linger on | `sudo useradd -m -s /bin/bash -G render,video ghrunner; sudo loginctl enable-linger ghrunner` (no extra subuid/subgid ranges) | `id ghrunner; loginctl show-user ghrunner -p Linger; grep ghrunner /etc/subuid /etc/subgid` |
| 2.8 | Linger for the SSH user (user services survive logout) | `loginctl enable-linger` (no sudo needed) | `loginctl show-user $USER -p Linger` |
| 2.9 | Rootless Podman 5.7 (crun, overlay) can reach the GPU | preinstalled | `podman run --rm --device /dev/kfd --device /dev/dri --group-add keep-groups ubuntu:24.04 sh -c 'exec 3<>/dev/kfd && echo ok'` |
| 2.10 | Shared tree `/srv/plasm` (rks rw, others r): `models/` holds the weights, and `gpu.lock` is the host lock. `ghrunner` gets its own PAT copy at `~ghrunner/.config/plasm-runner/github-token` (600). Re-run the script after rotating the PAT. | `sudo bash plasm-runner-prep.sh` (script in Appendix A) | `sudo -u ghrunner test -r /srv/plasm/models/qwen4-35b-a3b/SHA256SUMS` |

## 3. GitHub repository settings (fork)

| Setting | Value | How |
|---|---|---|
| Default branch | `gfx1151-integration` (`main` mirrors upstream `powderluv/plasm` and is never edited) | repo settings |
| Actions permissions | Enabled; allowed actions = **selected**, GitHub-owned actions allowed, no other patterns | Settings → Actions → General |
| Fork-PR workflow approval | **Require approval for all external contributors** (protects the self-hosted GPU runner on the LAN) | Settings → Actions → General |
| Merge methods | **Squash only** (merge commits and rebase off); squash commit = PR title + PR body; **delete branch on merge** | `gh api -X PATCH repos/<owner>/plasm -F allow_squash_merge=true -F allow_merge_commit=false -F allow_rebase_merge=false -F delete_branch_on_merge=true -f squash_merge_commit_title=PR_TITLE -f squash_merge_commit_message=PR_BODY` |
| `gfx1151-integration` protection | PR required (0 approvals: a sole owner cannot approve their own PR), **enforced for admins**, linear history, no force push, no deletion, conversations resolved | `gh api -X PUT repos/<owner>/plasm/branches/gfx1151-integration/protection --input prot.json` (body below) |
| Required status check | `ci-ok`, **added after the CI PR first creates it** (requiring it earlier would block every merge) | same endpoint, `required_status_checks: {"strict": true, "contexts": ["ci-ok"]}` |

`prot.json`:

```json
{
  "required_status_checks": null,
  "enforce_admins": true,
  "required_pull_request_reviews": {"required_approving_review_count": 0},
  "restrictions": null,
  "required_linear_history": true,
  "allow_force_pushes": false,
  "allow_deletions": false,
  "required_conversation_resolution": true
}
```

## 4. Rules adopted during setup

- **Secrets never go in argv.** Pass tokens to `curl` through a mode-0600 header file
  (`-H @file`) or `-K` config, never `-H "Authorization: …"` on the command line,
  which anyone on the host can read with `ps`. (The first weights download broke
  this rule on strix-1 for ~4 minutes; the HF token was rotated afterwards.)
- **Secret files are mode 600.**
- **One GPU user at a time per host:** CI jobs and agent benchmarks take the same host lock.

## 5. Notes carried into the runner setup task

- Rootless Podman can't stop containers reaching the LAN without root
  firewall rules. Fork-PR approval plus same-repo-only GPU jobs are the guardrails.
- **`ghrunner` must have exactly ONE subuid/subgid range, fixed at `165536:65536`**
  (i.e. `165536-231071`). `useradd` already assigns one; adding a second, overlapping
  range (e.g. `200000:65536`) breaks every rootless Podman call with
  `newuidmap: write to uid_map failed: Invalid argument`.
  Gotcha: `usermod --del-subuids 200000-265535 ghrunner` does NOT restore the
  original range — shadow-utils *splits* the remaining range, leaving
  `165536-199999` (plus an empty remainder), which is also wrong. The fix is to
  remove the split remnant and re-add the canonical range:
  `sudo usermod --del-subuids 165536-199999 --del-subgids 165536-199999 ghrunner`
  then `sudo usermod --add-subuids 165536-231071 --add-subgids 165536-231071 ghrunner`.
  Verify with `grep ghrunner /etc/subuid /etc/subgid`: both must show exactly
  `ghrunner:165536:65536`. (Row 2.7 no longer adds a range.)

## Appendix A: `plasm-runner-prep.sh`

```bash
#!/bin/bash
# plasm-runner-prep.sh — one-time root prep for the self-hosted CI runner.
# Run on EACH strix host as:  sudo bash ~/plasm-runner-prep.sh
# Idempotent: safe to re-run (e.g. after rotating the runner PAT).
set -euo pipefail

OWNER=rks                     # SSH user that owns the weights and the PAT file
RUNNER=ghrunner
SRV=/srv/plasm
PAT_SRC=/home/$OWNER/.config/environment.d/99-plasm-ci-runner.conf
PAT_DST_DIR=/home/$RUNNER/.config/plasm-runner
PAT_DST=$PAT_DST_DIR/github-token

[ "$(id -u)" -eq 0 ] || { echo "run with sudo"; exit 1; }
id "$RUNNER" >/dev/null || { echo "user $RUNNER missing"; exit 1; }

# 1. Shared tree: OWNER writes, RUNNER (and everyone) reads.
install -d -o "$OWNER" -g "$OWNER" -m 755 "$SRV" "$SRV/models"
# 2. GPU host lock, shared by agents (OWNER) and CI (RUNNER) via flock.
#    flock works on a read-only fd, so 644 is enough.
[ -e "$SRV/gpu.lock" ] || install -o "$OWNER" -g "$OWNER" -m 644 /dev/null "$SRV/gpu.lock"

# 3. Runner's own copy of the PAT (value only, mode 600). Never echoed.
install -d -o "$RUNNER" -g "$RUNNER" -m 700 "/home/$RUNNER/.config" "$PAT_DST_DIR"
pat=$(sed -nE 's/^PLASM_CI_RUNNER_GH_PAT=//p' "$PAT_SRC" | tr -d '"'"'"'\r\n')
[ -n "$pat" ] || { echo "PLASM_CI_RUNNER_GH_PAT not found in $PAT_SRC"; exit 1; }
umask 077
printf '%s' "$pat" > "$PAT_DST.tmp"
chown "$RUNNER:$RUNNER" "$PAT_DST.tmp"; chmod 600 "$PAT_DST.tmp"; mv -f "$PAT_DST.tmp" "$PAT_DST"
unset pat

# 4. Report (no secret values).
ls -ld "$SRV" "$SRV/models" "$SRV/gpu.lock"
stat -c '%a %U %n' "$PAT_DST"
sudo -u "$RUNNER" test -r "$SRV/models" && echo "OK: $RUNNER can read $SRV/models"
sudo -u "$RUNNER" test -r "$PAT_DST"     && echo "OK: $RUNNER can read its PAT"
echo "done on $(hostname)"
```
