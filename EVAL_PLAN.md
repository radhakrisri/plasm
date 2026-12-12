# EVAL_PLAN — Evaluation task B: llama.cpp performance baseline on gfx1151

Branch: `radhakrisri/eval-qwn-b` → push to `eval/qwen/b`. Host: strix-2 (see `devenv.yaml`).
Time box: 90 min. All GPU/container work on strix-2; every GPU-touching run under
`flock /srv/plasm/gpu.lock`.

## Goal

Measure llama.cpp prompt processing (pp512) and generation (tg128) on
`/srv/plasm/models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_M-0000{1,2}-of-00002.gguf`
on the gfx1151 GPU, from a rootless Podman container, at pinned versions, and document it.

## Steps

1. **Plan + test first (red):** commit this file, then add
   `tests/bench/llama-cpp-baseline.sh` — a static checker for the deliverables:
   - `scripts/bench/llama.cpp/Containerfile` exists, FROM a pinned AMD ROCm dev
     image (immutable tag), builds for `gfx1151`, clones llama.cpp at a pinned tag.
   - `scripts/bench/llama.cpp/run-llama-bench.sh` exists, wraps the GPU run in
     `flock /srv/plasm/gpu.lock`, names image `eval-qwen-llama`, runs
     llama-bench with `-p 512 -n 128 -r 3`.
   - `docs/gfx1151/baseline.md` exists and contains: image digest, llama.cpp
     tag, pp512 and tg128 numbers, the exact commands, and an explanation of
     what each number measures.
   Run it → expect failure (red).
2. **Containerfile:** base `docker.io/rocm/dev-ubuntu-24.04:10.1.0-full`
   (pinned, already present on strix-2 — no big pull), install build deps,
   clone llama.cpp at pinned tag `v1.1.1` (record commit), build with
   `-DGGML_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx1151`, target `llama-bench`.
   Image tag: `localhost/eval-qwen-llama:latest`.
3. **Build image on strix-2** (rootless podman, rks user), record image ID/digest.
4. **Run script + smoke test:** `podman run` the image with `--device /dev/kfd
   --device /dev/dri`, verify `llama-bench --help` and `rocminfo`-style GPU
   visibility inside the container under flock.
5. **Bench (green):** `flock /srv/plasm/gpu.lock` + run script → llama-bench
   `-m <gguf> -ngl 99 -p 512 -n 128 -r 3`. Capture output verbatim.
6. **Docs:** `docs/gfx1151/baseline.md` with numbers, commands, image digest,
   llama.cpp tag, and explanation of pp512 (prompt processing throughput,
   tokens/s) vs tg128 (token generation throughput, tokens/s).
7. Re-run the test → green. Commit (`feat(bench): …`, `docs(gfx1151): …`),
   push to `eval/qwen/b`. No PR (evaluation run).

## Tests

`tests/bench/llama-cpp-baseline.sh` (static deliverable checker above).
Red: fails before deliverables exist. Green: passes after Containerfile,
run script, image build, bench run and baseline.md land.