#!/usr/bin/env bash
# register.sh — register one ephemeral GitHub Actions runner for plasm and
# print its JIT config to stdout.  Run on the host as the runner user
# (ghrunner); never inside the container.
#
# Security model:
#   * The PAT is read from a 0600 file and is ONLY handed to curl through a
#     second 0600 header file (`curl -H @file`).  It never appears in any
#     argv, environment variable that outlives this script, or log.
#   * Only the JIT config (a short-lived, single-runner registration token)
#     is emitted, on stdout; diagnostics go to stderr.
#
# Environment overrides (mostly for tests):
#   PLASM_RUNNER_TOKEN_FILE  PAT file        (default $HOME/.config/plasm-runner/github-token)
#   PLASM_RUNNER_REPO        owner/repo      (default radhakrisri/plasm)
#   PLASM_RUNNER_NAME_PREFIX runner name     (default strix2-gfx1151)
#   PLASM_RUNNER_GROUP_ID    runner group    (default 1)
#   PLASM_RUNNER_LABELS      comma list      (default self-hosted,linux,x64,gfx1151)
#   PLASM_RUNNER_API         API base URL    (default https://api.github.com)
set -euo pipefail

REPO="${PLASM_RUNNER_REPO:-radhakrisri/plasm}"
TOKEN_FILE="${PLASM_RUNNER_TOKEN_FILE:-$HOME/.config/plasm-runner/github-token}"
NAME_PREFIX="${PLASM_RUNNER_NAME_PREFIX:-strix2-gfx1151}"
GROUP_ID="${PLASM_RUNNER_GROUP_ID:-1}"
LABELS="${PLASM_RUNNER_LABELS:-self-hosted,linux,x64,gfx1151}"
API="${PLASM_RUNNER_API:-https://api.github.com}"

log() { printf '%s\n' "register: $*" >&2; }

if [ ! -r "$TOKEN_FILE" ]; then
    log "error: cannot read PAT file: $TOKEN_FILE"
    exit 1
fi

umask 077
header_file="$(mktemp "${TMPDIR:-/tmp}/plasm-runner-header.XXXXXX")"
payload_file="$(mktemp "${TMPDIR:-/tmp}/plasm-runner-payload.XXXXXX")"
cleanup() { rm -f "$header_file" "$payload_file"; }
trap cleanup EXIT

# The PAT goes into a 0600 header file; curl reads it with `-H @file`.
# Command substitution keeps the value out of argv (ps-visible).  Only the
# secret line lives in the file; public headers are passed inline below.
printf 'Authorization: Bearer %s\n' "$(cat "$TOKEN_FILE")" > "$header_file"

# 8 hex chars of randomness from /dev/urandom (od reads a fixed count, so no
# SIGPIPE under `set -o pipefail`, unlike `tr | head`).
runner_name="${NAME_PREFIX}-$(od -An -tx1 -N4 /dev/urandom | tr -d ' \n')"

# Build the JSON payload (labels split into an array).  jq keeps this robust.
if ! command -v jq >/dev/null 2>&1; then
    log "error: jq is required on the host"
    exit 1
fi
jq -n \
    --arg name "$runner_name" \
    --argjson group_id "$GROUP_ID" \
    --arg labels "$LABELS" \
    '{name: $name,
      labels: ($labels | split(",")),
      runner_group_id: $group_id,
      work_folder: "_work"}' > "$payload_file"

log "requesting JIT config for runner '$runner_name' (repo $REPO)"

response="$(curl -sS -X POST \
    -H 'Accept: application/vnd.github+json' \
    -H 'X-GitHub-Api-Version: 2022-11-28' \
    -H "@$header_file" \
    --data "@$payload_file" \
    "$API/repos/$REPO/actions/runners/generate-jitconfig")"

jitconfig="$(printf '%s' "$response" | jq -r '.encoded_jit_config // empty')"
if [ -z "$jitconfig" ]; then
    message="$(printf '%s' "$response" | jq -r '.message // "unknown error"')"
    log "error: generate-jitconfig failed: $message"
    exit 1
fi

log "registered runner '$runner_name'"

# Only the JIT config goes to stdout; the trap removes both temp files.
printf '%s\n' "$jitconfig"