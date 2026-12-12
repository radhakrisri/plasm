#!/usr/bin/env bash
# Static checker for the llama.cpp gfx1151 baseline deliverables
# (evaluation task B). Runs anywhere; no GPU or podman required.
set -u
cd "$(dirname "$0")/../.."
fail=0
err() { echo "FAIL: $*"; fail=1; }

CF=scripts/bench/llama.cpp/Containerfile
RUN=scripts/bench/llama.cpp/run-llama-bench.sh
DOC=docs/gfx1151/baseline.md

# --- Containerfile ---
if [ -f "$CF" ]; then
  grep -Eq '^FROM docker\.io/rocm/dev-ubuntu-[0-9.]+:[0-9][^ ]*$' "$CF" \
    || err "Containerfile: missing FROM of a pinned AMD ROCm dev image (docker.io/rocm/dev-ubuntu-*:<tag>)"
  grep -q 'gfx1151' "$CF" || err "Containerfile: no gfx1151 build target"
  grep -q 'GGML_HIP=ON' "$CF" || err "Containerfile: no -DGGML_HIP=ON"
  grep -Eq 'ARG LLAMA_TAG=v[0-9]' "$CF" \
    || err "Containerfile: llama.cpp tag not pinned via ARG LLAMA_TAG=vX.Y.Z"
  grep -q 'llama-bench' "$CF" || err "Containerfile: llama-bench target not built"
else
  err "missing $CF"
fi

# --- Run script ---
if [ -f "$RUN" ]; then
  [ -x "$RUN" ] || err "$RUN is not executable"
  grep -q 'flock /srv/plasm/gpu.lock' "$RUN" || err "run script: GPU run not wrapped in flock /srv/plasm/gpu.lock"
  grep -q 'eval-qwen-llama' "$RUN" || err "run script: image not named eval-qwen-llama"
  grep -Eq -- '-p[= ]512' "$RUN" || err "run script: no pp512 (-p 512)"
  grep -Eq -- '-n[= ]128' "$RUN" || err "run script: no tg128 (-n 128)"
  grep -Eq -- '-r[= ]3' "$RUN" || err "run script: no 3 repetitions (-r 3)"
  grep -q '00001-of-00002' "$RUN" && grep -q '00002-of-00002' "$RUN" \
    || err "run script: both model shards referenced"
else
  err "missing $RUN"
fi

# --- Baseline doc ---
if [ -f "$DOC" ]; then
  for pat in 'eval-qwen-llama' 'llama\.cpp' 'pp512' 'tg128' 'flock' 'v1\.'; do
    grep -Eq -- "$pat" "$DOC" || err "baseline.md: missing pattern '$pat'"
  done
  grep -Eq '[0-9a-f]{12,64}' "$DOC" || err "baseline.md: no image digest/ID found"
  # actual measured numbers: pp512 and tg128 rows with values
  grep -Eq 'pp512.*[0-9]+\.[0-9]+' "$DOC" || err "baseline.md: no pp512 number"
  grep -Eq 'tg128.*[0-9]+\.[0-9]+' "$DOC" || err "baseline.md: no tg128 number"
else
  err "missing $DOC"
fi

if [ "$fail" -eq 0 ]; then
  echo "OK: all llama.cpp gfx1151 baseline deliverables present"
else
  echo "baseline check failed" >&2
fi
exit "$fail"