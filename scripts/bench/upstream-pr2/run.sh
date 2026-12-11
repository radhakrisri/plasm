#!/usr/bin/env bash
# Run commands from the pinned upstream PR #2 gfx1151 build container
# (scripts/bench/upstream-pr2/Containerfile), serialized on the GPU lock
# shared with the CI GPU runner. Every command that touches /dev/kfd MUST go
# through `flock /srv/plasm/gpu.lock` (see docs/gfx1151/ci.md); keep each
# locked run under 10 minutes.
#
# Usage:
#   scripts/bench/upstream-pr2/run.sh <command...>
#   cat myscript.sh | scripts/bench/upstream-pr2/run.sh   # script via stdin
#
# Examples (workdir inside the container is /opt/plasm/kernels/gfx1151):
#   scripts/bench/upstream-pr2/run.sh ./build/kfd_smoke
#   scripts/bench/upstream-pr2/run.sh make -C dense test
#   scripts/bench/upstream-pr2/run.sh /opt/bin/qwen4_kfd_mtp3 \
#       --model-dir /models "Explain in two sentences what a GPU does."
#
# Model weights come from the read-only host mount /srv/plasm/models at
# /models; PLASM_MODEL_DIR is preset so the engines find the GGUF shards
# without --model-dir. Override the image with S7_PR2_IMAGE if it was tagged
# differently.
set -euo pipefail

IMAGE="${S7_PR2_IMAGE:-localhost/s7-pr2-bench:latest}"

# With no command, read a script from stdin (the image ENTRYPOINT is
# `bash -c`, which needs a command string; `exec bash` then consumes stdin).
if [ $# -eq 0 ]; then
    set -- 'exec bash'
fi

exec flock /srv/plasm/gpu.lock podman run --rm -i \
    --device /dev/kfd \
    --device /dev/dri \
    --group-add keep-groups \
    -v /srv/plasm/models:/models:ro \
    -e PLASM_MODEL_DIR=/models \
    "$IMAGE" "$@"