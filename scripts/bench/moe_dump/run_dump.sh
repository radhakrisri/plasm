#!/usr/bin/env bash
# Run scripts/bench/moe_dump/moe_dump.cpp inside the S6 llama.cpp container
# (S3-pinned image + llama-eval-callback target), serialized on the GPU lock
# shared with the CI GPU runner. All GPU work must go through
# `flock /srv/plasm/gpu.lock` (see docs/gfx1151/ci.md).
#
# The tool links against the UNMODIFIED llama.cpp libraries in the image; it
# registers llama.cpp's own ggml eval callback and records every
# `ffn_moe_topk-<layer>` tensor (top-8 expert selection per token) as JSONL.
#
# Usage (on a strix host, from a synced repo copy):
#   scripts/bench/moe_dump/run_dump.sh -m /models/<model>.gguf \
#       -p "prompt text" -o /w/dumps/prompt1.jsonl -n 256
#
# Env:
#   S6_LLAMA_IMAGE  container image (default localhost/s6-llama-evalcb:latest)
#   PLASM_WORKDIR   repo copy mounted at /w (default ~/work/<branch>)
set -euo pipefail

IMAGE="${S6_LLAMA_IMAGE:-localhost/s6-llama-evalcb:latest}"
WORKDIR="${PLASM_WORKDIR:-$HOME/work/radhakrisri-s6-overlap}"

exec flock /srv/plasm/gpu.lock podman run --rm \
    --device /dev/kfd \
    --device /dev/dri \
    --group-add keep-groups \
    -v /srv/plasm/models:/models:ro \
    -v "$WORKDIR":/w \
    --entrypoint bash "$IMAGE" -c '
        set -euo pipefail
        g++ -O2 -std=c++17 \
            -I/opt/llama.cpp/include -I/opt/llama.cpp/common \
            -I/opt/llama.cpp/ggml/include \
            /w/scripts/bench/moe_dump/moe_dump.cpp -o /tmp/moe_dump \
            -L/opt/llama.cpp/build/bin \
            -Wl,-rpath,/opt/llama.cpp/build/bin \
            -llama -llama-common -lggml
        exec /tmp/moe_dump "$@"
    ' -- "$@"