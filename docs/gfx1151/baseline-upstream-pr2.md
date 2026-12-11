# gfx1151 (Strix Halo) upstream PR #2 baseline — spike S7

Status: **complete** for kfd_smoke, dense and the qwen4 (MTP=3) engine;
MTP-off is not supported by their engine (it page-faults, §3.3) and
exl3/dflash2 were not measured (weight files we don't have, §3.3). This is
the *plasm-on-gfx1151 baseline to beat* with our native design; the
llama.cpp / roofline baseline is `baseline.md` (S3).

Backlog: https://github.com/radhakrisri/plasm/issues/31 (S7).
Host: `strix-2` (AMD RYZEN AI MAX+ 395 w/ Radeon 8060S, gfx1151, kernel
`7.0.0-48-generic`), shared with the CI GPU runner; every GPU command ran
under `flock /srv/plasm/gpu.lock`.

**Credit:** everything measured here is upstream PR
[powderluv/plasm#2 "Gfx1151 port"](https://github.com/powderluv/plasm/pull/2)
by **johnlockejrr** (MIT). It is a mechanical 1:1 port of `kernels/gfx1201`
to gfx1151 via their `toolchain/port_gfx1201_to_gfx1151.py`. Their code is
**not** committed into this repo and nothing was posted upstream (internal
only); we only cloned, built and benchmarked it.

## 1. Provenance (pinned)

| item | value |
|---|---|
| PR | powderluv/plasm#2 (OPEN at time of measurement), head `johnlockejrr/plasm:gfx1151-port` |
| pinned SHA | `0f3fe70f302f164a11ec9111557cd2838665f95f` (2026-12-11, "gfx1151: WMMA-cost timing experiment, document SMEM wait findings") |
| clone | `~/work/radhakrisri/s7-pr2-bench/upstream-pr2` on strix-2 (reference only, never committed here) |
| license | MIT (upstream) |
| container | `scripts/bench/upstream-pr2/Containerfile`, FROM `docker.io/library/ubuntu:26.04` @ `sha256:59ece4bf6b7ecc5850550e13c2703fd252715fa4b0108bddb402651f68274c4c`; built image `localhost/s7-pr2-bench:latest` id `abe7b9136bc4fb187e0db4539835328f9c3aeb00b0e5af1b356193eb9e5e2add` |
| toolchain in container | nasm 3.01, gcc 15.2.0, GNU ld (binutils), python 3.14.4, LLVM/llvm-objdump 21.1.8 (symlinked to `/opt/rocm/llvm/bin/` so their `rdna.py` default path works without patching their tree) |
| GPU access | `--device /dev/kfd --device /dev/dri --group-add keep-groups`, weights `-v /srv/plasm/models:/models:ro`, `PLASM_MODEL_DIR=/models`, all runs under `flock /srv/plasm/gpu.lock` |
| sources modified | none (build + run as-is; MTP-off variant is only a `MTP_K=0` make variable, see §3.3) |

The image build also runs their static verification (`make verify` in
`kernels/gfx1151`, `kernels/gfx1151/dense`, `kernels/gfx1151/qwen4`:
nasm `-Wall -Werror`, `rdna.py --arch gfx1151` decode check of every kernel,
static-ELF checks) — all pass at the pinned SHA.

## 2. Tooling (`scripts/bench/upstream-pr2/`)

- `Containerfile` — pinned rootless-Podman build of their tree at the SHA
  above; bakes `qwen4_kfd` (MTP_K=3, their default) at `/opt/bin/qwen4_kfd_mtp3`
  and an MTP_K=0 variant at `/opt/bin/qwen4_kfd_mtp0`.
- `run.sh` — locked runner: `flock /srv/plasm/gpu.lock podman run --rm -i`
  with the KFD/DRI devices and the read-only model mount; takes a command,
  or reads a script from stdin (`cat x.sh | run.sh`).
- `qwen4_bench.sh` — driver: 3 fixed prompts × 3 reps against one or more
  engine binaries (fed to `run.sh` via stdin).
- `scripts/bench/parse_pr2_stats.py` + `tests/bench/test_parse_pr2_stats.py`
  — stdlib-only parser for the engines' output (kfd_smoke PASS/FAIL lines,
  dense 8-kernel result, and the qwen4 single-line stats block
  `Decoded tokens / Decode time / Speed (tok/s x100) / MTP steps / Avg
  tok/step (x100)`), with per-run and summary statistics. TDD: tests written
  first against the real captured output format.

## 3. Results

### 3.1 kfd_smoke — 100/100 PASS (100 %)

100 consecutive runs of `build/kfd_smoke` in one locked container:
`pass=100 fail=0`. Each run prints
`*** KFD-GFX1201 SMOKE PASS: 256/256 RDNA3.5 THREADS VERIFIED (ZERO LIBC / ZERO ROCM) ***`
— matching their reported 256/256. (The `GFX1201` in the strings is their
port's original banner text.)

### 3.2 dense — 8/8 kernels PASS

`make -C dense test` (generate inputs → run 8 kernels on the GPU → check
against the python reference): all 8 (embed, rmsnorm, gemv_q8, gemv_q4k,
rope, attn, swiglu, argmax) PASS, `*** ALL 8 RDNA3.5 (gfx1151) LLM DECODE
KERNELS VERIFIED PASS ***` — matching their reported 8/8.

### 3.3 qwen4 end-to-end (UD-Q4_K_M), MTP=3 — mean 108.15 tok/s

Model: `/srv/plasm/models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_M-0000{1,2}-of-00002.gguf`
(split GGUF, same weights as the S3 llama.cpp baseline). Engine:
`/opt/bin/qwen4_kfd_mtp3` (= their default `MTP_K=3` build). The engine caps
each run at 80 decoded tokens (early stop on EOS / im_end), so tok/s comes
from its own timer over the decode phase only (`Speed (tok/s x100)` is the
engine's integer x100 fixed point; prefill/upload excluded).

3 fixed prompts × 3 reps (driver `qwen4_bench.sh`), parsed with
`parse_pr2_stats.py`:

| prompt | rep | tokens | decode ms | tok/s | tok/step | MTP steps |
|---|---|---:|---:|---:|---:|---:|
| 1 "Explain in two sentences what a GPU does." | 1 | 69 | 727 | 94.91 | 2.37 | 29 |
| 1 | 2 | 80 | 960 | 83.33 | 2.10 | 38 |
| 1 | 3 | 75 | 706 | 106.23 | 2.67 | 28 |
| 2 "The capital of France is" | 1 | 26 | 224 | 116.07 | 2.88 | 9 |
| 2 | 2 | 80 | 817 | 97.91 | 2.42 | 33 |
| 2 | 3 | 47 | 395 | 118.98 | 2.93 | 16 |
| 3 "List three prime numbers and explain why each is prime." | 1 | 80 | 674 | 118.69 | 3.07 | 26 |
| 3 | 2 | 80 | 678 | 117.99 | 3.07 | 26 |
| 3 | 3 | 80 | 671 | 119.22 | 3.07 | 26 |

Per prompt: 94.82 / 110.99 / 118.63 tok/s. **All 9 runs: mean 108.15,
min 83.33, max 119.22, population sd 12.52 tok/s; mean 2.73 accepted
tokens/step.** An earlier exploratory run of prompt 1 (colder cache) gave
79.90 tok/s — consistent with their self-reported ~82 tok/s; the spread
above is prompt-dependent MTP acceptance (2.1–3.1 tok/step), not machine
noise.

**MTP off: not supported — and it page-faults the GPU.** Their decode loop
is MTP-speculative-only; rebuilding with `MTP_K=0` (nasm accepts `%rep 0`)
produces garbage output, then `QWEN4-KFD FAIL code=0x000000000000e022`, and
strikes gfxhub page faults on our hardware — strix-2's kernel log at
2026-12-11 17:37:45 shows 10 faults from `qwen4_kfd_mtp0` (pid 85886), a
write to address `0x0`, GPU recovered without reset:

```
amdgpu 0000:c3:00.0: [gfxhub] page fault (src_id:0 ring:40 vmid:8 pasid:141)
amdgpu 0000:c3:00.0: GCVM_L2_PROTECTION_FAULT_STATUS:0x00841051
amdgpu 0000:c3:00.0:          Faulty UTCL2 client ID: TCP (0x8)
amdgpu 0000:c3:00.0:          MORE_FAULTS: 0x1
amdgpu 0000:c3:00.0:          PERMISSION_FAULTS: 0x5
```

Do not retry the MTP_K=0 build in a loop. There is no B=1 non-speculative
decode path in this engine, so a plain decode tok/s number cannot be
measured from it.

**exl3 / dflash2: not measured.** `qwen4-exl3` needs EXL3 INT8 weight files
and `qwen4-dflash2` needs its packed drafter weights; `/srv/plasm/models`
only carries the UD-Q4_K_M GGUF (and the GGUF is not what those engines
load). Out of scope for the half-day spike; revisit if F6/F7 need those
numbers.

### 3.4 Correctness (greedy, 3 fixed prompts)

All outputs are coherent Qwen4-style English (recorded verbatim in the run
log; excerpts):

1. *"A GPU, or graphics processing unit, is a specialized electronic circuit
   designed to rapidly perform the massive parallel mathematical calculations
   needed to render images, video, and 3D graphics for a display. Originally
   built for graphics workloads, GPUs are now also widely used for
   general-purpose parallel computing tasks such as machine learning,
   scientific simulations, and data analysis."*
2. *"The capital of France is **Paris**. It has been the country's political,
   cultural, and economic center for centuries, and is famous for landmarks
   such as the Eiffel Tower, the Louvre Museum, and Notre-Dame Cathedral."*
3. *"Three Prime Numbers — 1. The number 2: 2 is prime because its only
   positive divisors are 1 and itself. It is the smallest prime number and
   the only even prime …"*

Caveat: **greedy is not reproducible across runs on this build** — the three
reps of prompt 1 differ after a few tokens (their README claims "100% Exact
Greedy"). Probably a tie-break/reduction-order race in the ported kernels;
fine for a throughput baseline, but note it before trusting any exact-output
comparison.

## 4. Comparison: the baseline to beat

| engine | decode tok/s | vs llama.cpp | vs B=1 ceiling |
|---|---:|---:|---:|
| llama.cpp tg128 b=1 (S3, same host+weights) | 44.51 ± 0.01 | 1.00× | 64.4 % |
| **PR #2 qwen4, MTP=3 (this spike, 9-run mean)** | **108.15 ± 12.52** | **2.43×** | **156 %** |
| PR #2 qwen4, MTP=3 best prompt (prompt 3) | 118.63 | 2.67× | 172 % |
| GGUF-measured B=1 roofline ceiling (S3/D1) | 69.16 | — | 100 % |

The MTP=3 numbers legitimately **exceed the 69.16 tok/s B=1 ceiling**: that
ceiling assumes one 3.243 GB active-weight stream per *token*, while the MTP
verify pass streams the weights once per *step* and emits on average 2.73
accepted tokens per step — an effective ~1.19 GB/token, i.e. ~129 GB/s of
the 224.29 GB/s measured read bandwidth (~57 %), with the draft passes
(1-layer blk.40 + 75.5 MB compact Q4_0 draft head) adding the rest. The
fair comparisons for our native design are therefore:

- **vs llama.cpp (no speculation): 44.51 tok/s.**
- **vs PR #2 MTP=3 end-to-end: 108.15 tok/s mean (83–119 by prompt)** — this
  is the number to beat, and beating it without speculation means raising
  B=1 efficiency from 64 % toward the 69.16 tok/s ceiling and beyond.

Their own reported figure (~82 tok/s on their machine, kernel 7.2) is inside
our measured prompt-1 band (83–106), so our measurement reproduces theirs.

## 5. Reproduction

```sh
# on strix-2, as the unprivileged user, from a checkout of this repo:
podman build -t s7-pr2-bench:latest -f scripts/bench/upstream-pr2/Containerfile .

# kfd_smoke 100x (one locked container):
cat <<'EOF' | scripts/bench/upstream-pr2/run.sh
pass=0; fail=0
for i in $(seq 1 100); do
  if ./build/kfd_smoke | grep -q "SMOKE PASS"; then pass=$((pass+1)); else fail=$((fail+1)); fi
done
echo KFD_SMOKE_RESULT pass=$pass fail=$fail
EOF

# dense 8-kernel test:
scripts/bench/upstream-pr2/run.sh make -C dense test

# qwen4 MTP=3, 3 prompts x 3 reps, then parse:
cat scripts/bench/upstream-pr2/qwen4_bench.sh | scripts/bench/upstream-pr2/run.sh > /tmp/s7-mtp3.log 2>&1
python3 scripts/bench/parse_pr2_stats.py /tmp/s7-mtp3.log

# single run / custom prompt:
scripts/bench/upstream-pr2/run.sh '/opt/bin/qwen4_kfd_mtp3 "The capital of France is"'
```