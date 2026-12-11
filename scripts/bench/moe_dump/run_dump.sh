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
#       -f prompts/code.txt -o /w/dumps/code.jsonl -n 256
#
# Env:
#   S6_LLAMA_IMAGE  container image (default localhost/s6-llama-evalcb:latest)
#   PLASM_WORKDIR   repo copy mounted at /w (default ~/work/<branch>)
#   MOE_DUMP_BUILD  binary path inside the container (default: build under /w,
#                   cached between runs; set to "force" to rebuild)
set -euo pipefail

IMAGE="${S6_LLAMA_IMAGE:-localhost/s6-llama-evalcb:latest}"
WORKDIR="${PLASM_WORKDIR:-$HOME/work/radhakrisri-s6-overlap}"
BUILD="${MOE_DUMP_BUILD:-$HOME/work/radhakrisri-s6-overlap/build/moe_dump}"

cd "$(dirname "$0")/../../.."

exec flock /srv/plasm/gpu.lock podman run --rm \
    --device /dev/kfd \
    --device /dev/dri \
    --group-add keep-groups \
    -v /srv/plasm/models:/models:ro \
    -v "$WORKDIR":/w \
    --entrypoint bash "$IMAGE" -c '
        set -euo pipefail
        bin=/w/build/moe_dump
        if [ "${MOE_DUMP_BUILD:-}" != "force" ] && [ ! -x "$bin" ]; then
            # NOTE: link by full path - the ld.bfd in this image ignores -L
            # for the build/bin symlink farm inside rootless podman.
            # /tmp is not persistent across podman run --rm, so the binary
            # goes to the mounted workdir.
            mkdir -p /w/build
            g++ -O2 -std=c++17 \
                -I/opt/llama.cpp/include -I/opt/llama.cpp/common \
                -I/opt/llama.cpp/ggml/include \
                /w/scripts/bench/moe_dump/moe_dump.cpp -o "$bin" \
                -Wl,-rpath,/opt/llama.cpp/build/bin \
                /opt/llama.cpp/build/bin/libllama.so \
                /opt/llama.cpp/build/bin/libllama-common.so \
                /opt/llama.cpp/build/bin/libggml.so \
                /opt/llama.cpp/build/bin/libggml-base.so
        fi
        exec "$bin" "$@"
    ' -- "$@"