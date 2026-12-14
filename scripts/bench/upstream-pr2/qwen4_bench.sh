#!/usr/bin/env bash
# Drive the upstream PR #2 qwen4 engine over fixed prompts x reps (S7).
# Usage inside the container: bash /path/this.sh [bin ...]
# Reps: REPS=<n> env (default 3, the S7 spike; F5c uses REPS=6 for the
# >=18-run statistics rule: 3 prompts x 6 reps).
# PI_FROM/PI_TO (1-based, default 1..3) restrict the prompt subset so each
# locked container run stays under the 10-minute GPU-lock guideline.
set -u
BINS=("${@:-/opt/bin/qwen4_kfd_mtp3}")
REPS="${REPS:-3}"
PI_FROM="${PI_FROM:-1}"
PI_TO="${PI_TO:-3}"
PROMPTS=(
  "Explain in two sentences what a GPU does."
  "The capital of France is"
  "List three prime numbers and explain why each is prime."
)
for BIN in "${BINS[@]}"; do
  for pi in 0 1 2; do
    [ $((pi+1)) -lt "$PI_FROM" ] && continue
    [ $((pi+1)) -gt "$PI_TO" ] && continue
    for r in $(seq 1 "$REPS"); do
      echo "===== RUN bin=$BIN prompt=$((pi+1)) rep=$r ====="
      "$BIN" "${PROMPTS[$pi]}" || echo "RUN FAILED bin=$BIN prompt=$((pi+1)) rep=$r"
    done
  done
done
