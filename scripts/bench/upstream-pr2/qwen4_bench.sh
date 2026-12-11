#!/usr/bin/env bash
# Drive the upstream PR #2 qwen4 engine over fixed prompts x reps (S7).
# Usage inside the container: bash /path/this.sh [bin ...]
set -u
BINS=("${@:-/opt/bin/qwen4_kfd_mtp3}")
PROMPTS=(
  "Explain in two sentences what a GPU does."
  "The capital of France is"
  "List three prime numbers and explain why each is prime."
)
for BIN in "${BINS[@]}"; do
  for pi in 0 1 2; do
    for r in 1 2 3; do
      echo "===== RUN bin=$BIN prompt=$((pi+1)) rep=$r ====="
      "$BIN" "${PROMPTS[$pi]}" || echo "RUN FAILED bin=$BIN prompt=$((pi+1)) rep=$r"
    done
  done
done
