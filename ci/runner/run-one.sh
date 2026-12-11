#!/usr/bin/env bash
# run-one.sh — one full runner cycle on the host (as ghrunner):
#   1. register an ephemeral runner (register.sh), retrying with backoff;
#   2. run ONE ephemeral Podman container that takes a single GitHub job and
#      exits;
#   3. exit, so the systemd --user unit can start the next cycle.
#
# Security model:
#   * The PAT never leaves register.sh's 0600 header file; this script only
#     ever sees the JIT config (a short-lived, single-runner registration
#     token).
#   * The JIT config reaches the container through a 0600 env file
#     (`podman run --env-file=...`), never through host argv or a home mount.
#   * The container gets the GPU devices, read-only ROCm/model mounts and the
#     shared GPU lock — nothing from any home directory.
#   * ROCm on these hosts is a symlink farm (/opt/rocm/llvm ->
#     /etc/alternatives/rocm-llvm -> core-10.1/lib/llvm).  Mounting the host's
#     /etc/alternatives would shadow the container's own, so we resolve the
#     real core tree on the host and mount THAT at /opt/rocm; its internal
#     relative symlinks and the tools' relative RPATHs then resolve.
#
# Environment overrides (mostly for tests):
#   PLASM_RUNNER_IMAGE        image:tag            (default plasm-runner:2.339.0)
#   PLASM_ROCM_DIR            host ROCm tree       (default /opt/rocm)
#   PLASM_MODELS_DIR          model weights        (default /srv/plasm/models)
#   PLASM_GPU_LOCK            GPU lock file        (default /srv/plasm/gpu.lock)
#   PLASM_RUNNER_REGISTER_ATTEMPTS  0 = retry forever (default 0)
#   PLASM_RUNNER_BACKOFF_BASE / _MAX   registration backoff seconds (5 / 300)
set -euo pipefail

SCRIPT_DIR="$(cd -P "$(dirname "$(readlink -f "$0")")" && pwd)"

IMAGE="${PLASM_RUNNER_IMAGE:-plasm-runner:2.339.0}"
ROCM_DIR="${PLASM_ROCM_DIR:-/opt/rocm}"
MODELS_DIR="${PLASM_MODELS_DIR:-/srv/plasm/models}"
GPU_LOCK="${PLASM_GPU_LOCK:-/srv/plasm/gpu.lock}"

REGISTER_ATTEMPTS="${PLASM_RUNNER_REGISTER_ATTEMPTS:-0}"   # 0 = forever
BACKOFF_BASE="${PLASM_RUNNER_BACKOFF_BASE:-5}"
BACKOFF_MAX="${PLASM_RUNNER_BACKOFF_MAX:-300}"

log() { printf '%s\n' "run-one: $*" >&2; }

# --- 0. sanity checks ------------------------------------------------------
for f in "$ROCM_DIR" "$MODELS_DIR" "$GPU_LOCK"; do
    if [ ! -e "$f" ]; then
        log "error: required host path missing: $f"
        exit 1
    fi
done

# Resolve the real ROCm core tree.  /opt/rocm/{llvm,bin,lib,...} are symlinks
# into /etc/alternatives, which point into /opt/rocm/core-<ver>/.  We mount the
# real core tree at /opt/rocm so the tree's internal relative symlinks
# (llvm -> lib/llvm) and the ROCm tools' relative RPATHs (llvm-objdump needs
# $ORIGIN/../../rocm_sysdeps/lib) resolve — without mounting the host's
# /etc/alternatives over the container's.
rocm_llvm_real="$(readlink -f "$ROCM_DIR/llvm" 2>/dev/null || true)"
if [ -z "$rocm_llvm_real" ] || [ ! -d "$rocm_llvm_real" ]; then
    log "error: cannot resolve ROCm llvm dir under $ROCM_DIR"
    exit 1
fi
# .../core-<ver>/lib/llvm  ->  .../core-<ver>
ROCM_CORE="$(dirname "$(dirname "$rocm_llvm_real")")"
if [ ! -d "$ROCM_CORE" ]; then
    log "error: ROCm core dir not found: $ROCM_CORE"
    exit 1
fi

# --- 1. register (with exponential backoff) -------------------------------
jitconfig=""
attempt=0
while true; do
    attempt=$((attempt + 1))
    if jitconfig="$("$SCRIPT_DIR/register.sh")"; then
        break
    fi
    if [ "$REGISTER_ATTEMPTS" -gt 0 ] && [ "$attempt" -ge "$REGISTER_ATTEMPTS" ]; then
        log "error: registration failed $attempt time(s); giving up"
        exit 1
    fi
    if [ "$BACKOFF_BASE" -gt 0 ]; then
        delay="$BACKOFF_BASE"
        # delay = BASE * 2^(attempt-1), capped at BACKOFF_MAX
        for ((i = 1; i < attempt; i++)); do
            delay=$((delay * 2))
            if [ "$BACKOFF_MAX" -gt 0 ] && [ "$delay" -gt "$BACKOFF_MAX" ]; then
                delay="$BACKOFF_MAX"
            fi
        done
        log "registration failed (attempt $attempt); retrying in ${delay}s"
        sleep "$delay"
    fi
done

# --- 2. run one ephemeral container ---------------------------------------
umask 077
env_file="$(mktemp "${TMPDIR:-/tmp}/plasm-runner-env.XXXXXX")"
cleanup() { rm -f "$env_file"; }
trap cleanup EXIT

# The JIT config is handed to the container as an environment variable via a
# 0600 env file.  It must not appear in this script's argv (ps-visible) nor in
# any file mounted somewhere the container user could read it.
printf 'PLASM_JITCONFIG=%s\n' "$jitconfig" > "$env_file"

log "starting one-shot runner container ($IMAGE)"

# NB: no `exec` here — we want the EXIT trap above to run (removing the 0600
# env file) after podman exits, and we want podman's exit code to propagate.
# shellcheck disable=SC2086  # $PLASM_RUNNER_PODMAN_EXTRA_OPTS is word-split on purpose
podman run --rm \
    ${PLASM_RUNNER_PODMAN_EXTRA_OPTS:-} \
    --device /dev/kfd \
    --device /dev/dri \
    --group-add keep-groups \
    --env-file "$env_file" \
    --volume "$ROCM_CORE:$ROCM_DIR:ro" \
    --volume "$MODELS_DIR:$MODELS_DIR:ro" \
    --volume "$GPU_LOCK:$GPU_LOCK" \
    --workdir /home/runner \
    "$IMAGE" \
    sh -c 'exec ./run.sh --jitconfig "$PLASM_JITCONFIG"'