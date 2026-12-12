# gfx1151 llama.cpp performance baseline (Qwen4-35B-A3B UD-Q4_K_M)

Evaluation task B baseline. Measured **2026-12-12 ~04:52 UTC** on **strix-2**
(`devenv.yaml` → `strix_halos.hosts[strix-2]`), user `rks`, rootless Podman.

## Hardware / software pins

| Component | Pin |
|---|---|
| Host | strix-2 (Strix Halo, AMD Ryzen AI MAX+ 395, Radeon 8060S, gfx1151, 122 GB unified RAM) |
| GPU runtime | ROCm HIP, visible in container as `gfx1151` (`amdgcn-amd-amdhsa--gfx1151`), VRAM reported 114688 MiB |
| Base image | `docker.io/rocm/dev-ubuntu-24.04:10.1.0-full` (HIP/ROCm 7.16.26385), image ID `sha256:6723e8625481be204a1657055d66f43d21347bb76a55e054d8090969fa38c8a2`, digest `sha256:5ed1362ea542a928651e4c710b44024ebe98870f74159cb70f0265aec8ef0abe` |
| Bench image | `localhost/eval-qwen-llama:latest`, image ID `sha256:54c85992fabe036fadcde87c88ade94e3503fc8c1a3860d92d7c6b55b503186c` (local rootless Podman; digest field empty — not registry-pushed) |
| llama.cpp | release tag **v1.1.1** → commit `1579b02545274244eb159d204218d8dfab37baf0` (verified at image build time) |
| Model | `/srv/plasm/models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf` (+ shard `…-00002-of-00002.gguf`, loaded automatically), 35.17 GB on disk, `qwen4exp 35B.A3B Q4_K - Medium`, 56.38B stored params (3B active, MoE) |

Build flags: `-DGGML_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx1151`, target
`llama-bench` only (see `scripts/bench/llama.cpp/Containerfile`).

## Results (llama-bench, ROCm backend, full GPU offload `-ngl 99`, flash attention `-fa 1`)

| test | what it measures | avg (3 reps) | stddev | unit |
|---|---|---:|---:|---|
| pp512 | **Prompt processing**: throughput of the parallel forward pass over a 512-token prompt (prefill). Compute-bound; how fast a long context is ingested. | **1278.21** | 17.55 | tokens/s |
| tg128 | **Token generation**: throughput of autoregressive decode, 128 tokens generated one at a time. Memory-bandwidth-bound (weights + KV cache streamed per token); how fast the model "talks". | **40.67** | 0.01 | tokens/s |

Raw CSV (aggregated rows; `avg_ns`/`stddev_ns` are over the 3 repetitions):

```csv
build_commit,build_number,cpu_info,gpu_info,backends,model_filename,model_type,model_size,model_n_params,n_batch,n_ubatch,n_threads,cpu_mask,cpu_strict,poll,type_k,type_v,n_gpu_layers,n_cpu_moe,split_mode,main_gpu,no_kv_offload,flash_attn,devices,tensor_split,tensor_buft_overrides,load_mode,lazy_mode,embeddings,no_op_offload,no_host,repack,fit_target,fit_min_ctx,n_prompt,n_gen,n_depth,test_time,avg_ns,stddev_ns,avg_ts,stddev_ts
"1579b02","1","AMD RYZEN AI MAX+ 395 w/ Radeon 8060S","AMD Radeon 8060S Graphics","ROCm","/models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf","qwen4exp 35B.A3B Q4_K - Medium","35173580288","56376690560","2048","512","16","0x0","0","50","f16","f16","99","0","layer","0","0","1","auto","0.00","none","auto","auto","0","0","0","1","0","0","512","0","0","2026-12-12T04:52:25Z","400611176","5544564","1278.209183","17.553387"
"1579b02","1","AMD RYZEN AI MAX+ 395 w/ Radeon 8060S","AMD Radeon 8060S Graphics","ROCm","/models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf","qwen4exp 35B.A3B Q4_K - Medium","35173580288","56376690560","2048","512","16","0x0","0","50","f16","f16","99","0","layer","0","0","1","auto","0.00","none","auto","auto","0","0","0","1","0","0","0","128","0","2026-12-12T04:52:27Z","3147594145","1022595","40.665983","0.013174"
```

A copy was left on strix-2 at `/tmp/llama-bench-gfx1151-20261212T045217Z.csv`.

Sanity notes: whole locked run took ~20 s wall (model load + 3×pp512 + 3×tg128);
tg128 stddev is tiny (0.013 t/s), pp512 stddev 1.4 % — the machine was otherwise
idle under the GPU lock.

## Exact commands

All commands run on strix-2 as `rks` (host details: `devenv.yaml`, untracked).

1. Sync the checkout and build the image (rootless Podman, no host installs):

   ```sh
   rsync -a --delete --exclude .git --exclude build ./ strix-2:~/work/eval-qwen-b/
   ssh strix-2 'cd ~/work/eval-qwen-b && \
     podman build -t eval-qwen-llama -f scripts/bench/llama.cpp/Containerfile .'
   ```

2. Smoke test — GPU visible inside the container (under the GPU lock):

   ```sh
   ssh strix-2 'flock /srv/plasm/gpu.lock podman run --rm \
     --device /dev/kfd --device /dev/dri --group-add keep-groups \
     --entrypoint bash eval-qwen-llama:latest \
     -c "ls /dev/kfd /dev/dri/renderD128 && /opt/rocm/bin/rocminfo | grep -m2 gfx"'
   # → /dev/kfd, /dev/dri/renderD128, Name: gfx1151, amdgcn-amd-amdhsa--gfx1151
   ```

3. Benchmark (3 repetitions each; GPU lock mandatory):

   ```sh
   ssh strix-2 'cd ~/work/eval-qwen-b && scripts/bench/llama.cpp/run-llama-bench.sh'
   ```

   which executes (model dir mounted read-only at `/models`):

   ```sh
   flock /srv/plasm/gpu.lock podman run --rm \
     --device /dev/kfd --device /dev/dri --group-add keep-groups \
     -v /srv/plasm/models:/models:ro \
     eval-qwen-llama:latest \
     -m /models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
     -ngl 99 -p 512 -n 128 -r 3 -fa 1 -t 16 -o csv
   ```

## What each number measures

- **pp512 (1278 t/s)** — prompt processing / prefill throughput. llama.cpp feeds
  a 512-token prompt through the network in parallel (batch 512, ubatch 512) and
  reports tokens/s of that forward pass. It is dominated by matrix-multiply
  compute and GPU occupancy, so it reflects how well the HIP backend and the
  gfx1151 compute units are utilised. It sets how long the user waits before
  the first token on a long context.
- **tg128 (40.7 t/s)** — generation / decode throughput. 128 tokens are decoded
  autoregressively (one forward pass per token). Each pass must read the active
  weights plus the KV cache, so on an APU like Strix Halo this is bound by
  system memory bandwidth (~256 GB/s LPDDR5x shared with the CPU), not by FLOPs.
  It sets the sustained reading speed of the model's output. Q4_K quantisation
  plus the 3B-active MoE routing keeps the per-token footprint small enough to
  stay bandwidth-bound at ~40 t/s.

Caveats: single host, single run of the harness, `f16` KV cache, no speculative
decoding; use as a regression baseline for ggml-hip/gfx1151 work, not as an
absolute product metric.