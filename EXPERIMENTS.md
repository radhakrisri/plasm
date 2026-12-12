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
