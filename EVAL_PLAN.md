# Evaluation plan B — llama.cpp baseline on Strix Halo (gfx1151)

Deliverables in this branch (`eval/inkling/b`):

- `scripts/bench/llama.cpp/Containerfile` — rootless-Podman image built on a
  pinned AMD ROCm dev image (`docker.io/rocm/dev-ubuntu-24.04`, digest-pinned),
  building llama.cpp at a pinned release tag with the ROCm/HIP backend for gfx1151.
- `scripts/bench/llama.cpp/run.sh` — run script: builds the image if needed and
  runs `llama-bench` under `flock /srv/plasm/gpu.lock` (single locked run < 10 min).
- `docs/gfx1151/baseline.md` — numbers, exact commands, image digest + llama.cpp tag,
  and what each number measures.

Steps:

1. Pin llama.cpp tag (latest release `v1.1.1`, verify on the host) and pin the
   ROCm dev image by digest (`podman image inspect` on the host).
2. Create the Containerfile (ROCm base, build llama.cpp with
   `-DGGML_HIP=ON -DGPU_TARGETS=gfx1151`, `Release`), the run script, and docs.
3. Build the image on strix-2 (`eval-inkling-llama`, local only).
4. Run `llama-bench` with `-p 512 -n 128 -r 3` (pp512 + tg128, 3 reps each) under
   the GPU lock, with the model mounted read-only.
5. Sanity-check the output (pp/tg rows present, plausible numbers, model loads
   via both shards) and record it in `baseline.md`.
6. Commit everything, push branch `eval/inkling/b`.

Tests / evidence:

- Workstation: `pytest tests/` (existing repo tests must stay green).
- Host: container build succeeds; `llama-bench` produces pp/tg rows; report
  numbers in `baseline.md` with all commands verbatim.

Out of scope: upstream `powderluv/plasm`, PRs, issue comments, any changes to
`gfx1151-integration`.
