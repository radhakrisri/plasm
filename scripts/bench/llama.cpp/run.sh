#!/usr/bin/env bash
# Run llama-bench from the pinned S3 baseline container, serialized on the
# GPU lock shared with the CI GPU runner. All GPU work must go through
# `flock /srv/plasm/gpu.lock` (see docs/gfx1151/ci.md).
#
# Usage:
#   scripts/bench/llama.cpp/run.sh -m /models/<model>.gguf -p 512 -n 128 -r 3
#
# The image is built by scripts/bench/llama.cpp/Containerfile; override the
# image with S3_LLAMA_IMAGE if it was tagged differently.
set -euo pipefail

IMAGE="${S3_LLAMA_IMAGE:-localhost/s3-llama-bench:latest}"

exec flock /srv/plasm/gpu.lock podman run --rm \
    --device /dev/kfd \
    --device /dev/dri \
    --group-add keep-groups \
    -v /srv/plasm/models:/models:ro \
    "$IMAGE" "$@"