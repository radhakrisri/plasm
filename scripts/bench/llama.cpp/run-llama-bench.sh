#!/usr/bin/env bash
# llama-bench baseline runner for Strix Halo (gfx1151), evaluation task B.
#
# Run this ON a Strix Halo host (strix-2) as user rks, from a synced checkout:
#   rsync -a --delete --exclude .git --exclude build ./ strix-2:~/work/eval-qwen-b/
#   ssh strix-2 'cd ~/work/eval-qwen-b && scripts/bench/llama.cpp/run-llama-bench.sh'
#
# The image must be built first (see Containerfile header). Every command that
# touches /dev/kfd MUST hold the GPU lock; other agents share the hosts.
set -euo pipefail

IMAGE=eval-qwen-llama:latest
MODEL_DIR="${PLASM_MODEL_DIR:-/srv/plasm/models}"
# Split GGUF: llama.cpp loads shard 2 automatically from shard 1's metadata.
MODEL_GGUF="$MODEL_DIR/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
MODEL_GGUF_SHARD2="$MODEL_DIR/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf"

[ -f "$MODEL_GGUF" ] || { echo "missing model shard 1: $MODEL_GGUF" >&2; exit 1; }
[ -f "$MODEL_GGUF_SHARD2" ] || { echo "missing model shard 2: $MODEL_GGUF_SHARD2" >&2; exit 1; }

# pp512  = prompt processing,  512-token prompt, tokens/s
# tg128 = token generation,   128 tokens decoded, tokens/s
# -r 3  = 3 repetitions per test
# -ngl 99 = offload all layers to the gfx1151 GPU
flock /srv/plasm/gpu.lock podman run --rm \
  --device /dev/kfd \
  --device /dev/dri \
  --group-add keep-groups \
  -v "$MODEL_DIR":/models:ro \
  "$IMAGE" \
  -m "/models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf" \
  -ngl 99 \
  -p 512 -n 128 -r 3 \
  -fa 1 \
  -t 16 \
  -o csv \
  | tee /tmp/llama-bench-gfx1151-$(date -u +%Y%m%dT%H%M%SZ).csv