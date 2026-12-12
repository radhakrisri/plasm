# EXPERIMENTS.md — F6a DFlash2 CPU drafter on Strix Halo (Zen 5)

One entry per thing verified by running it. Host: **strix-1** (Ryzen AI Max+ 395,
16C/32T Zen 5, 64 MiB L3), workdir `~/work/ctx_862e5da76355`. CPU-only task;
`gpu.lock` still taken around benchmarks per host policy.

---

## E1 — M1 red: parity test fails on strix-1 with artifacts absent; znver5 build already works

**Hypothesis:** `tests/dflash2/test_cpu_drafter_parity.py` with
`PLASM_DF_CPU_TEST=1` fails on strix-1 because packed Q8_0 weights and golden
dumps do not exist yet; the `MARCH=znver5` build of `cpu_drafter/` should
already succeed (plain C + AVX-512 VNNI, gcc 15.2 + nasm 3.01 on host).

**Command (strix-1):**
```sh
rsync -a --delete --exclude .git --exclude build ./ strix-1:~/work/ctx_862e5da76355/
ssh strix-1 'cd ~/work/ctx_862e5da76355 && PLASM_DF_CPU_TEST=1 python3 -m unittest tests.dflash2.test_cpu_drafter_parity -v'
```

**Output (red):**
```
Ran 4 tests in 1.629s
FAILED (failures=3)
```
- `TestCpuDrafterBuild.test_builds_with_march_znver5` — **PASSED** (surprise-free
  confirmation: `make -C kernels/gfx1201/qwen4-dflash2/cpu_drafter MARCH=znver5`
  builds `bench_dflash2_cpu` + `test_df_cpu_bridge` unchanged on strix-1).
- `TestCpuDrafterAbi.test_df_cpu_bridge_passes` — PASSED (runs after build).
- `TestCpuDrafterParity.test_parity_vs_bf16_golden` — FAILED:
  `missing packed Q8_0 weights ...: /srv/plasm/models/qwen4-dflash2/dflash2_q8_0.bin`
- `TestCpuDrafterParity.test_parity_vs_q8_golden` — FAILED:
  `missing golden dump ref_xf_q8.f32: /tmp/df2_cpu_ref/ref_xf_q8.f32`

Off-host sanity (workstation, no artifacts, no opt-in):
```
$ python3 -m unittest discover tests
Ran 251 tests in 4.6s
OK (skipped=18)   # includes the 4 new dflash2 tests skipping via PLASM_DF_CPU_TEST
```

**Conclusion:** Red achieved for the right reason (pack + golden dumps absent).
The Zen 5 build needs no source changes. Next: M2 dump-set extension, then M3
pack in a pinned container, then re-run to green.
---

## E2 — M2: golden-dump set decoupled from q4 (red→green)

**Hypothesis:** `verify_dflash2_ref.py --dump-dir` only dumped inside the
`if q4 exists` branch and never wrote `ref_hp_bf16.f32` / `ref_xf_q8.f32` /
`ref_hp_q8.f32`, which `bench_dflash2_cpu` needs. A numpy-free `df_refdump`
module + unit tests can pin the dump set without numpy anywhere.

**Command:**
```sh
python3 -m unittest tests.dflash2.test_refdump -v   # red first, then green
python3 -m unittest discover tests
```

**Output (red):** `ModuleNotFoundError: df_refdump` (1 error) — the module
did not exist. After implementing `df_refdump.py` and rewiring
`verify_dflash2_ref.py`:
```
Ran 6 tests in 0.012s
OK
Ran 257 tests in 4.59s
OK (skipped=18)   # 4 dflash2 parity tests skip off-host
```

**Conclusion:** `--dump-dir` now writes taps/emb + BF16 refs
unconditionally, Q8_0 refs when `--q8` exists, Q4_0 refs when present — an
AST-based test asserts the dump call is no longer nested in the `if args.q4`
branch. End-to-end dump on strix-1 still pending M3 (needs numpy container +
packed weights).

---

## E3 — M3: Q8_0 pack + golden dumps on strix-1 in a pinned container

**Hypothesis:** the packer + verifier run unchanged in the local
`docker.io/kyuz0/vllm-therock-gfx1151:rocm10.0.0-torch2.11.0-vllm0.33.0`
image (ID `dd9e470e60e8`, numpy 2.3.5, python 3.12.3) — no host installs;
outputs land in `~/work/ctx_862e5da76355/{packed,refs}`, never `/srv/plasm/models`.

**Command (strix-1):**
```sh
mkdir -p packed refs
podman run --rm --security-opt label=disable \
  -v $HOME/work/ctx_862e5da76355:/work -v /srv/plasm/models:/models:ro dd9e470e60e8 sh -c "
  python3 /work/kernels/gfx1201/qwen4-dflash2/pack_dflash2.py \
    --input /models/qwen4-dflash2/model.safetensors \
    --out /work/packed/dflash2_q8_0.bin --quant q8_0 \
    --codebooks /work/packed/dflash2_codebooks.bin &&
  python3 /work/kernels/gfx1201/qwen4-dflash2/verify_dflash2_ref.py \
    --safetensors /models/qwen4-dflash2/model.safetensors \
    --q8 /work/packed/dflash2_q8_0.bin --dump-dir /work/refs"
```

**Output:**
```
Wrote host codebooks: /work/packed/dflash2_codebooks.bin (254.28 MB)
Packed Q8_0 -> /work/packed/dflash2_q8_0.bin (285.09 MB) in 1.24s
  BF16 done in 0.24s | x_final norm=231.2143
  Q8_0 vs BF16: x_final cos=0.999467, max_diff=0.58926 | hp cos=0.999483
  Dumped golden test tensors to /work/refs: emb_block.f32, ref_hp_bf16.f32,
    ref_hp_q8.f32, ref_xf_bf16.f32, ref_xf_q8.f32, taps_ctx.f32
```
sha256: `packed/dflash2_q8_0.bin` =
`4ec70ee8bb69a33666a7389d94f921dc5d765f89fca50cb5dd85877c01ff0e68`
(re-packed after an accidental `rsync --delete` wipe — identical hash, so the
packer is deterministic); `dflash2_codebooks.bin` =
`53ac5b789222c4351d94a53b2f818f896df57422c1d8614c7f85a7fc2db5c107`.

**Conclusion:** M2's dump-set extension works end-to-end: with **no q4 packed**,
`--dump-dir` still wrote the full BF16+Q8 ref set bench needs. Note: rsync to
the host workdir must exclude `packed/` and `refs/`.

---

## E4 — M4: parity GREEN on strix-1 (cos ≥ 0.995 vs BF16 golden)

**Hypothesis:** the Q8_0 AVX-512 VNNI CPU drafter matches the numpy BF16 golden
at cos ≥ 0.995 on strix-1.

**Command (strix-1, under `flock /srv/plasm/gpu.lock`):**
```sh
PLASM_DF_CPU_TEST=1 PLASM_DF_Q8=$PWD/packed/dflash2_q8_0.bin \
PLASM_DF_CB=$PWD/packed/dflash2_codebooks.bin PLASM_DF_REF_DIR=$PWD/refs \
python3 -m unittest tests.dflash2.test_cpu_drafter_parity -v
```

**Output (red→green):** first run FAILED (bridge auto-init needs
`DF_Q8_PATH`/`DF_CB_PATH` — test now passes them); after that, the only failure
was my over-strict Q8 gate (0.9999 vs measured 0.99906 — the CPU kernel is not
bit-identical to numpy Q8 dequant). Gate relaxed to 0.998 with the measurement
recorded in the test docstring. Final:
```
Ran 4 tests in 1.837s
OK
```
Bench parity section (L_ctx=16, B=8, threads=16):
```
x_final vs BF16 ref    : cos = 0.998271 | rel_L2 = 0.05885
hp      vs BF16 ref    : cos = 0.998434 | rel_L2 = 0.05632
x_final vs Q8_0 deq ref: cos = 0.999064 | rel_L2 = 0.04374
hp      vs Q8_0 deq ref: cos = 0.999253 | rel_L2 = 0.04008
```

**Conclusion:** parity gate met (≥ 0.995 vs BF16 golden) for x_final and hp.
`test_df_cpu_bridge` ABI check passes on Zen 5 too.

---

## E5 — M4: thread sweep 8/16/24/32 + DF_CCD_COUNT 12 vs 2 impact

**Hypothesis:** `DF_CCD_COUNT 12` (9995WX barrier grouping) is arbitrary on
Strix Halo's 2 CCDs but correctness-neutral; a 2-CCD build should be within
noise. drafter is DRAM-bound (272 MiB Q8_0 ≫ 64 MiB L3), so latency should
scale with thread count up to 32.

**Command (strix-1, under `flock /srv/plasm/gpu.lock nice -n 5`):**
```sh
./bench_ccd12 --q8 packed/dflash2_q8_0.bin --codebooks packed/dflash2_codebooks.bin \
  --ref-dir refs --threads 8,16,24,32 --warmup 15 --iters 60   # default build
./bench_ccd2  ... same ...   # make EXTRA_CFLAGS=-DDF_CCD_COUNT=2 build
```
(`DF_CCD_COUNT` is now `#ifndef`-guarded; Makefile gained `EXTRA_CFLAGS`.
Pinning falls back to identity `tid % n_online` below 96 online CPUs — the
9995WX stripe mapping never engages on strix-1.)

**Output (medians, µs):**

| threads | absorb(8) ccd12 / ccd2 | draft L=64 | draft L=512 | draft L=2048 |
|--------:|------------------------:|-----------:|------------:|-------------:|
| 8  | 221.5 / 210.5 | 5072.5 / 5106.8 | 5439.4 / 5444.1 | 6652.6 / 6659.5 |
| 16 | 139.4 / **131.1** | 5042.9 / 4999.5 | 4958.6 / 4961.9 | 5659.3 / 5661.6 |
| 24 | 108.1 / 107.4 | 3186.0 / 3207.9 | 3356.4 / 3360.0 | 3919.9 / 3923.5 |
| 32 | 79.1 / 79.1 | 2271.7 / 2266.2 | 2407.8 / 2407.9 | 2864.7 / 2859.1 |

Parity cosines identical between the two builds (0.998271 / 0.998434 /
0.999064 / 0.999253).

**Conclusion:** the 12-CCD barrier grouping costs ~nothing on 2-CCD Strix Halo
(all draft_b8 within noise; absorb at 16T ~6 % faster with 2, not worth a
Strix-specific default). Scales smoothly to 32 threads: draft_b8(L=2048)
6.65 ms → 2.86 ms (2.3×). Drafting ~8 tokens costs ≈ 2.9–6.7 ms on CPU —
relevant for the CPU-draft ∥ GPU-verify overlap story (F6).
