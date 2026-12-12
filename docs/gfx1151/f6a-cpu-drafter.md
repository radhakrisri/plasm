# F6a — DFlash2 CPU drafter on Strix Halo (Zen 5)

Backlog: [#12](https://github.com/radhakrisri/plasm/issues/12). Branch
`radhakrisri/f6a-cpu-drafter`. Host: **strix-1** (Ryzen AI Max+ 395, 16C/32T
Zen 5, 64 MiB L3 = 2×32 MiB, LPDDR5X shared with the gfx1151 GPU). CPU-only
task; benchmarks still ran under `flock /srv/plasm/gpu.lock` per host policy.

## Result

The upstream `kernels/gfx1201/qwen4-dflash2/cpu_drafter/` (plain C, AVX-512
VNNI/BF16, no gfx dependency) **builds and passes parity unchanged** with
`MARCH=znver5` on gcc 15.2. No gfx1151-specific copy of the tree is needed.

- **Parity (gate: cos ≥ 0.995 vs the BF16 golden):** met.
  `x_final` cos = 0.998271, `hp` cos = 0.998434 (L_ctx=16, B=8, 16 threads).
  vs the numpy Q8_0 reference: 0.999064 / 0.999253 (the kernel is not
  bit-identical to numpy Q8 dequant; test gate 0.998).
- **ABI:** `test_df_cpu_bridge` passes on Zen 5.
- **Test:** `tests/dflash2/test_cpu_drafter_parity.py` (stdlib-only, opt-in
  via `PLASM_DF_CPU_TEST=1`, outside `tests/gfx1151` by design).

## Build (strix-1)

```sh
make -C kernels/gfx1201/qwen4-dflash2/cpu_drafter MARCH=znver5 -j8
```

`DF_CCD_COUNT` (barrier grouping, was hardcoded 12 for the 9995WX) is now
`#ifndef`-overridable and the Makefile accepts `EXTRA_CFLAGS`, e.g.
`make MARCH=znver5 EXTRA_CFLAGS=-DDF_CCD_COUNT=2` for Strix Halo's 2 CCDs.
Thread pinning already degrades gracefully: the 9995WX 12-CCD stripe mapping
only engages at ≥ 96 online CPUs; on strix-1 it pins identity `tid % 32`.

**Measured CCD impact (E5):** the 2-CCD build is within noise of the default
12 grouping for all `draft_b8` configs (only `absorb(8)` at 16T is ~6 % faster,
131 vs 139 µs). Parity bit-identical between builds. The 12 default is kept.

## Pack + goldens (pinned container, no host installs)

Host and CI python3 have no numpy; everything runs in the local image
`docker.io/kyuz0/vllm-therock-gfx1151:rocm10.0.0-torch2.11.0-vllm0.33.0`
(ID `dd9e470e60e8`, numpy 2.3.5). Artifacts live under the dispatch workdir,
never `/srv/plasm/models`:

```sh
podman run --rm --security-opt label=disable \
  -v $HOME/work/<dispatch-id>:/work -v /srv/plasm/models:/models:ro dd9e470e60e8 sh -c "
  python3 /work/kernels/gfx1201/qwen4-dflash2/pack_dflash2.py \
    --input /models/qwen4-dflash2/model.safetensors \
    --out /work/packed/dflash2_q8_0.bin --quant q8_0 \
    --codebooks /work/packed/dflash2_codebooks.bin &&
  python3 /work/kernels/gfx1201/qwen4-dflash2/verify_dflash2_ref.py \
    --safetensors /models/qwen4-dflash2/model.safetensors \
    --q8 /work/packed/dflash2_q8_0.bin --dump-dir /work/refs"
```

- `dflash2_q8_0.bin` 285.09 MB, sha256
  `4ec70ee8bb69a33666a7389d94f921dc5d765f89fca50cb5dd85877c01ff0e68`
  (deterministic: re-pack produced the identical hash).
- `dflash2_codebooks.bin` 254.28 MB, sha256
  `53ac5b789222c4351d94a53b2f818f896df57422c1d8614c7f85a7fc2db5c107`.
- `verify_dflash2_ref.py --dump-dir` was extended (F6a M2, `df_refdump.py`)
  so the golden set (`taps_ctx.f32`, `emb_block.f32`, `ref_{xf,hp}_bf16.f32`,
  `ref_{xf,hp}_q8.f32`) is written **independent of q4** — previously the dump
  only happened inside the `if q4 exists` branch and lacked the hp/q8 refs.

## Latency (medians, µs; `--warmup 15 --iters 60`, `nice -n 5`, ccd12 build)

| threads | absorb(8 tok) | draft_b8 L=64 | draft_b8 L=512 | draft_b8 L=2048 |
|--------:|--------------:|--------------:|---------------:|----------------:|
| 8  | 221.5 | 5072.5 | 5439.4 | 6652.6 |
| 16 | 139.0 | 4878.5 | 4954.0 | 5653.7 |
| 24 | 105.0 | 3258.3 | 3352.7 | 3913.5 |
| 32 |  81.2 | 2269.8 | 2427.4 | 2879.8 |

`select_tokens` (7×16×256 bigram walk): ~0.73 µs regardless of threads.

Reading: the 272 MiB Q8_0 weight stream ≫ 64 MiB L3, so the drafter is
LPDDR5X-bandwidth-bound; 32 threads (SMT on) give 2.3× over 8 threads
(6.65 → 2.86 ms at L=2048) but saturate well below 32×. One draft block of 8
tokens costs ≈ 2.9 ms (32T) to ≈ 6.7 ms (8T) — the budget the F6 CPU-draft ∥
GPU-verify overlap has to fit under the target model's verify time, and on
Strix Halo that DRAM traffic is **shared with the GPU**, so the overlap story
must account for it (unlike the 9995WX reference box).

## Window / ring semantics (F6 requirement)

The RadixArk DFlash2 drafter is natively windowed (all 5 layers
`sliding_attention`, `sliding_window: 2048`) and the CPU drafter implements
this as `DF_CPU_WINDOW_SIZE 2048` with a K/V ring: KV reads stay O(2048), not
O(context). This is preserved untouched here and **must** be preserved in the
gfx1151 port (matters more on Strix Halo's shared 224 GB/s LPDDR5X than on
MI355). See the design note on #12 (ReWiND comparison).

## Repro

```sh
rsync -a --delete --exclude .git --exclude build --exclude packed --exclude refs \
  ./ strix-1:~/work/<dispatch-id>/
ssh strix-1 'cd ~/work/<dispatch-id> && \
  flock /srv/plasm/gpu.lock env PLASM_DF_CPU_TEST=1 \
    PLASM_DF_Q8=$PWD/packed/dflash2_q8_0.bin \
    PLASM_DF_CB=$PWD/packed/dflash2_codebooks.bin \
    PLASM_DF_REF_DIR=$PWD/refs \
    python3 -m unittest tests.dflash2.test_cpu_drafter_parity -v'
```

Full experiment log with red→green evidence: [`experiments/f6a.md`](../../experiments/f6a.md)
(E1–E5).

## Open problems / follow-ups

- `bench_dflash2_cpu` still prints "9995WX CPU DFlash2" headers and defaults
  to the 9995WX thread list {32,48,64,96}; cosmetic, left untouched (upstream
  tree).
- A Strix-aware default (`DF_CCD_COUNT=2`, threads 16/32) could be added to
  the Makefile, but measurements say it buys ~nothing; not done.
- The 2-CCD absorb gain at 16T (~6 %) suggests a Strix-specific barrier
  topology study is possible but low-value; backlog candidate only.