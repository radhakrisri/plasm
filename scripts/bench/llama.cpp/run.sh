#!/usr/bin/env bash
# run.sh — build (once) and run the pinned llama.cpp baseline on strix-2.
#
# Usage (from the workstation):
#   scripts/bench/llama.cpp/run.sh
#   HOST=strix-1 scripts/bench/llama.cpp/run.sh
#   FORCE_BUILD=1 scripts/bench/llama.cpp/run.sh   # rebuild the image
#
# What it does:
#   1. rsyncs this tree to ~/work/eval-inkling-b on the host (excluding .git/build)
#   2. builds the eval-inkling-llama image from scripts/bench/llama.cpp/Containerfile
#      (skipped when the image already exists; FORCE_BUILD=1 forces it)
#   3. runs llama-bench under `flock /srv/plasm/gpu.lock`:
#      -p 512 (pp512: prompt processing) and -n 128 -- -r 3 reps each (tg128),
#      with the model mounted read-only and the ROCm devices passed through
#
# The model itself is read-only at /srv/plasm/models (never modified here).
# No secrets are read or passed; llama.cpp needs no HF token for a local model.
set -euo pipefail

HOST="${HOST:-strix-2}"
IMAGE="eval-inkling-llama"
MODEL_REL="qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
MODEL="/srv/plasm/models/${MODEL_REL}"
REPO_ROOT="$(git rev-parse --show-toplevel)"
DEST="~/work/eval-inkling-b"

echo "run.sh: rsync ${REPO_ROOT} -> ${HOST}:${DEST}/" >&2
rsync -a --delete --exclude .git --exclude build "${REPO_ROOT}/" "${HOST}:${DEST}/"

echo "run.sh: ssh ${HOST}: build+bench" >&2
ssh "$HOST" env \
    HOST="$HOST" \
    IMAGE="$IMAGE" \
    MODEL="$MODEL" \
    PLASM_MODEL_DIR=/srv/plasm/models \
    FORCE_BUILD="${FORCE_BUILD:-0}" \
    bash -s <<'REMOTE'
set -euo pipefail
cd "$HOME/work/eval-inkling-b"
export PLASM_MODEL_DIR

if [ "$FORCE_BUILD" = "1" ] || ! podman image exists "$IMAGE"; then
    echo "run.sh: building $IMAGE (this takes ~10-20 min on strix-2)" >&2
    podman build -t "$IMAGE" -f scripts/bench/llama.cpp/Containerfile .
fi

echo "run.sh: flock /srv/plasm/gpu.lock -> podman run $IMAGE llama-bench" >&2
flock /srv/plasm/gpu.lock podman run --rm \
    --device /dev/kfd --device /dev/dri --group-add keep-groups \
    -v /srv/plasm/models:/srv/plasm/models:ro \
    "$IMAGE" \
    /app/build/bin/llama-bench \
        -m "$MODEL" \
        -ngl 999 -p 512 -n 128 -r 3
REMOTE
