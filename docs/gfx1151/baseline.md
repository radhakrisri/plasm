# llama.cpp baseline on Strix Halo (gfx1151)

Task: evaluation task B — llama.cpp performance baseline on strix-2
(gfx1151 / AMD Radeon 8060S, Ryzen AI MAX+ 395), inside a rootless Podman
container. Branch: `eval/inkling/b`.

## Numbers (single locked run)

Fully recorded here from the actual `llama-bench` output. Both prompt-processing
and generation rows, 3 repetitions each (± = stdev across the 3 reps):

| model | size | params | backend | ngl | test | t/s |
|---|---:|---:|---|---:|---|---|
| qwen4exp 35B.A3B Q4_K - Medium | 32.76 GiB | 56.38 B | ROCm | 999 | pp512 | **1285.75 ± 12.71** |
| qwen4exp 35B.A3B Q4_K - Medium | 32.76 GiB | 56.38 B | ROCm | 999 | tg128 | **41.90 ± 0.01** |

- GPU probed by the runtime (`ggml_cuda_init` output): 1 × `AMD Radeon 8060S
  Graphics, gfx1151 (0x1151), VMM: no, Wave Size: 32, VRAM: 114688 MiB`.
- Model: `/srv/plasm/models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf`
  (+ `-00002-of-00002.gguf`, 32.76 GiB total, UD-Q4_K_M), loaded read-only.
- llama.cpp build id: `1579b02 (1)` — the `v1.1.1` release commit
  `1579b02545274244eb159d204218d8dfab37baf0`.

## What each number means

- **pp512 — prompt processing (prefill) throughput.** The benchmark feeds a
  512-token prompt and measures how many tokens/second of the prompt are processed
  (forwarded, then discarded). This is compute/memory-bandwidth bound across the
  full model (all 56.38 B total parameters; ~35 B are active MoE-expert weights
  per token, ~3 B active per token) and depends heavily on batched-attention /
  FFN kernels. It is NOT a measure of interactive response latency for a single
  short prompt.
- **tg128 — generation (decode) throughput.** The benchmark feeds a fresh prompt
  and measures tokens/second for 128 generated tokens after the prompt is processed.
  Decode is sequential and memory-bandwidth bound (one token per forward pass), so
  it closely tracks the effective Q4_K_M weight-read bandwidth of the GPU rather
  than its compute throughput. 3 repetitions; the reported value is the mean of
  the 3 per-repetition tokens/s, ± the stdev across repetitions.
- `t/s` = tokens per second. The model is ~3 B active parameters in a 56.38 B
  total MoE; pp512 above is therefore much higher than tg128, as expected for
  batched prefill vs sequential decode.
- ngl 999 means *all* layers are offloaded to the gfx1151 GPU. Bench default
  threading (cpu-threads, ubatch, context) is used as-is; the only explicit
  knobs are the image build and this command line.

Caveats: these numbers come from one locked run on the shared host strix-2
(other CI work shares it, but the GPU lock serializes benchmark traffic). Do not
treat them as a regression-grade number; small host/environment differences can
shift them. The ± is the spread across the 3 repetitions, not an error on the
mean.

## Image (pinned)

- **Image:** `eval-inkling-llama` (local; never pushed) — rootless Podman, built
  from `scripts/bench/llama.cpp/Containerfile`.
- **Base image:** `docker.io/rocm/dev-ubuntu-24.04:10.1.0-full`
  digest `sha256:5ed1362ea542a928651e4c710b44024ebe98870f74159cb70f0265aec8ef0abe`
  (ROCm 10.1, LLVM 24, hip version 7.16 — the same ROCm version family the host
  strix-2 runs at).
- **llama.cpp:** release tag `v1.1.1`, commit `1579b02545274244eb159d204218d8dfab37baf0`
  (the Containerfile refuses to build unless `git rev-parse HEAD` matches the
  pinned commit).
- **gfx1151-only** build: `-DGGML_HIP=ON -DGPU_TARGETS=gfx1151
  -DCMAKE_BUILD_TYPE=Release`. Per upstream `.devops/rocm.Dockerfile`, hipcc is
  not used directly; the build uses `HIPCXX="$(hipconfig -l)/clang"
  HIP_PATH="$(hipconfig -R)"` so cmake picks the ROCm clang toolchain.
- **Built image ID:** `45b4377ee3f9970c91c0c8fffe4f4109ae62c76a2164d88e7a002d906e69b66a`
- **Image digest (local build):** `sha256:073eb1ca72f933be454b68f24dc541530a718f570cc0b4079b05ab6e58ba439c`
- Image size: 22.68 GB (22,694,778,425 bytes).

## Exact commands

Build (host side, rootless podman — nothing installed on the host):

```sh
cd ~/work/eval-inkling-b                                   # synced worktree
podman build -t eval-inkling-llama -f scripts/bench/llama.cpp/Containerfile .
```

Benchmark (the exact command `scripts/bench/llama.cpp/run.sh` runs on the host
under `flock /srv/plasm/gpu.lock`; every GPU run goes through the lock):

```sh
export PLASM_MODEL_DIR=/srv/plasm/models
flock /srv/plasm/gpu.lock podman run --rm \
    --device /dev/kfd --device /dev/dri --group-add keep-groups \
    -v /srv/plasm/models:/srv/plasm/models:ro \
    eval-inkling-llama \
    /app/build/bin/llama-bench \
        -m /srv/plasm/models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
        -ngl 999 -p 512 -n 128 -r 3
```

Or from the workstation root: `scripts/bench/llama.cpp/run.sh`
(rsyncs the worktree to `~/work/eval-inkling-b`, builds the image if missing,
then runs the locked command above).

## Re-verification

- `podman image inspect eval-inkling-llama --format '{{.Id}} {{.Digest}}'` on strix-2
  should print the ID/digest above.
- `git -C ~/work/eval-inkling-b log` — no submodules or extra code inside
  `scripts/bench/llama.cpp/` beyond the Containerfile and run.sh.
