#!/usr/bin/env bash
# run.sh — sync this tree to a Strix Halo host and run a command there.
#
# Usage:
#   scripts/strix/run.sh <host> [--gpu] -- <cmd…>
#
# - rsyncs the current working tree (excluding .git and build/) to
#   ~/work/<current-branch>/ on <host>, then runs <cmd> there.
# - --gpu wraps the command in `flock /srv/plasm/gpu.lock` so GPU work on the
#   shared Strix Halo hosts is serialized (mandatory for anything touching
#   /dev/kfd or benchmarks).
# - Exports PLASM_MODEL_DIR=/srv/plasm/models in the remote shell.
# - Propagates the remote exit code.
# - Never puts secrets in argv: pass credentials via files (mode 600), not
#   command lines.
set -euo pipefail

usage() {
    echo "usage: $0 <host> [--gpu] -- <cmd…>" >&2
    exit 2
}

[ $# -ge 1 ] || usage
host="$1"; shift
gpu=0
if [ "${1:-}" = "--gpu" ]; then
    gpu=1
    shift
fi
[ "${1:-}" = "--" ] || usage
shift
[ $# -ge 1 ] || usage

repo_root="$(git rev-parse --show-toplevel)"
branch="$(git -C "$repo_root" rev-parse --abbrev-ref HEAD)"
[ "$branch" != "HEAD" ] || { echo "run.sh: detached HEAD; check out a branch" >&2; exit 2; }
dest="~/work/${branch//\//-}"
# Remote path: unquoted $HOME so tilde-free expansion always works inside
# the (possibly nested, single-quoted) remote command.
dest_remote="\$HOME/work/${branch//\//-}"

# Build the remote command. shlex.quote keeps arguments with spaces safe
# through both the remote shell and the inner `bash -c`.
shq() { python3 -c 'import shlex,sys; print(shlex.quote(sys.argv[1]), end="")' "$1"; }
cmd=""
for a in "$@"; do cmd+="$(shq "$a") "; done
cmd="${cmd% }"
remote="cd -- ${dest_remote} && export PLASM_MODEL_DIR=/srv/plasm/models && ${cmd}"
if [ "$gpu" -eq 1 ]; then
    remote="flock /srv/plasm/gpu.lock bash -c $(shq "$remote")"
fi

echo "run.sh: rsync -> ${host}:${dest}/ (branch ${branch})" >&2
rsync -a --delete --exclude .git --exclude build \
    "${repo_root}/" "${host}:${dest}/"

echo "run.sh: ssh ${host}: ${remote}" >&2
ssh "$host" "$remote"