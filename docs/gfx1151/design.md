# gfx1151 (Strix Halo) native kernel design for plasm's Qwen4 path

Backlog: [S5 / #21](https://github.com/radhakrisri/plasm/issues/21). Spike deliverable,
docs-only + measurement scripts. Branch `radhakrisri/s5-design`.

**Hard rule honoured:** this is *not* a 1:1 gfx12→gfx11 instruction mapping. Section 2
extracts *why* upstream built each gfx12 kernel family the way it did; Sections 4–5
re-derive what the best design is on RDNA 3.5 hardware, keeping the philosophy and
replacing the mechanisms where the hardware differs. S1's
[`isa-delta.md`](isa-delta.md) is used only as the encoding/resource inventory it is.

---

## 0. Decisions (TL;DR)

1. **The bottleneck does not change on Strix Halo — it gets *worse*.** Qwen4 decode on
   upstream R9700 is weight-stream bound (640 GB/s GDDR6). Strix Halo measures
   **224.29 GB/s** (this spike, `scripts/gfx1151/bw_probe.hip`, §3.2) — 2.85× less.
   The B=1 roofline ceiling drops to **~125 tok/s**. Everything downstream follows
   from amortising that one weight stream (speculative B=8 verify) and never
   re-reading weights.
1b. **Speculation is not free on an MoE model.** The B=8 ceiling is *not* 8×B=1:
   with independent routing, 8 verified tokens touch an expected 57.4 distinct
   experts (64 draws from 256), so a B=8 step reads ~9.18 B params instead of
   2.96 B — the ceiling is **~320 tok/s under independent routing, ~1000 tok/s
   under full expert overlap** (§4). Real draft tokens are correlated, so the
   truth is in that band; **MoE expert-union/dedup efficiency is therefore a
   first-class design topic** (§5, §7-F5), and S3 must measure the real overlap
   across consecutive tokens (§8).
2. **Keep the entire DP4A/GEMV + fused-epilogue + barrier-elimination philosophy.**
   It is bandwidth/latency engineering, not ISA engineering: DP4A (`v_dot4_i32_i8`),
   DPP reductions, VOPD, VGPR-resident attention all exist on gfx1151 (S1 §4).
3. **Drop every FP8-dependent path** (dflash2 FP8 WMMA draft, `dflash-fp4`): gfx1151
   has no FP8 WMMA and no FP8 converts (S1 §4.9–4.10). Replace with the **CPU
   drafter first** (it was already the fastest upstream: 441.98 vs 418.84 tok/s),
   and only then consider an iu8-WMMA GPU draft.
4. **Exploit what gfx1151 has that gfx12 doesn't:** `v_wmma_i32_16x16x16_iu4`
   (2-VGPR fragments) for the 2-bit/4-bit head screen — a capability gfx1201 lacks.
5. **The waitcnt/barrier/global-memory deltas are real redesign pressure, not just
   re-encoding** (S1 §4.2–4.4): gfx12's split counters let kernels overlap VMEM and
   LDS waits; gfx11's single `s_waitcnt vmcnt/lgkmcnt` and single `s_barrier` remove
   that lever. Kernels that leaned on it (dflash2 producer/consumer pipelining,
   exl3 LDS staging) get restructured; kernels that were already 0-LDS/0-barrier
   (qwen4 fast paths) port with mechanical wait remaps.
6. **Implementation order** (§7): toolchain → smoke → GEMV/MoE core (the bandwidth-
   bound 80%) → fused attention/GDN → head screen → DFlash2 (CPU drafter) → EXL3.
   Highest value-per-effort first; each step gated by a CPU-reference parity test
   or a bench against the §4 roofline targets. F5 carries the expert-union work
   (dedup tuning + overlap calibration); F6's DFlash2 target is derived from the
   corrected MoE-aware ceilings.

---

## 1. Method and inputs

- Upstream design: `kernels/gfx1201/**` (quotes in §2), `docs/ARCHITECTURE.md`,
  `docs/SELF_EVOLUTION_RFC.md`, README benchmark tables.
- gfx1151 facts: [`isa-delta.md`](isa-delta.md) §4–§5 (S1, merged), S2
  `docs/gfx1151/kfd-bringup.md` (branch `radhakrisri/s2-kfd`, PR #22: queue creation
  fixed, PM4 dispatch WIP), this spike's measurements (§3.2).
- Measurement scripts (this PR, TDD): `scripts/gfx1151/bw_probe.hip` +
  `scripts/gfx1151/roofline.py`, tests in `tests/gfx1151/test_roofline.py`.
  Red→green evidence in the PR description.
- Hardware: strix-1 (Strix Halo, Ryzen AI Max+ PRO 395, gfx1151, 40 CU, 128 GB
  LPDDR5X unified). All GPU commands under `flock /srv/plasm/gpu.lock`.

---

## 2. Upstream design philosophy, per kernel family (Q1)

The common thesis, stated once: **decode at B=1..8 is a weight-streaming problem.**
Every mechanism below exists to (a) read each weight byte from DRAM exactly once,
coalesced, (b) do the arithmetic in registers (VGPR/DPP/DS-avoiding), and (c) remove
dispatch/barrier overhead so the GPU never waits on the host between kernels.
Speculative decoding (MTP=3, DFlash2 B=8) exists solely to amortise (a) over more
tokens per weight read.

### 2.1 GEMV / MoE dequant (`qwen4/k_gemv_*`, `k_moe_gu_*_r4`, `k_moe_dn_*`)

- **Bottleneck:** DRAM weight bandwidth + L1 texture/cache-path (TCP) duplication.
  At B=1 an output row needs the whole weight row; arithmetic intensity is ~0.5
  MAC/byte, so anything that re-reads weights or duplicates them across lanes costs
  directly in tok/s.
- **Mechanisms (quotes):**
  - *4 rows per wave32, x shared in registers, zero LDS:*
    `k_gemv_q4_0.asm`: "Computes 4 output rows/Wave32 sharing x_q8_1 in registers
    + Zero-LDS DPP!" — `Q4_0_DP4A8` macro is pure `v_dot4_i32_i8` + DPP/FMAC on
    VGPRs.
  - *Scalar loads for headers (zero vector traffic):*
    `k_moe_gu_q4k_r4.asm`: "Headers loaded via s_load_b128 (Scalar L0 K-cache ->
    0 Vector TCP traffic!) … Weights qs loaded via global_load_b128 (1.0x
    coalesced, ZERO duplication!) … Double-buffered staggered s_wait_loadcnt 1
    across G0,U0,G1,U1,G2,U2,G3,U3 … 40 VGPRs (16 waves/SIMD max occupancy, 0 LDS)".
  - *Batch-row reuse:* `R=4/R=6` row tiles and `_b128` variants exist to keep the
    same weight bytes serving up to 6 tokens (MTP=3 + 1) — the amortisation lever.
  - *DP4A sign handling:* `v_dot4_i32_i8` with neg bits (S1 §4.7 flags the gfx11
    neg-bit contract change — a *mechanism* dependency, not just an encoding one).
- **Expected bound:** DRAM bandwidth. This is the 80%-of-runtime family.

### 2.2 Attention / GQA (`qwen4/k_gqa_gate_fast`, `k_qk_norm_rope`)

- **Bottleneck:** KV-cache latency at short contexts (10 GQA layers × 2 KV heads ×
  256 dims — tiny bytes, so it is *latency*, not bandwidth) and Q reload traffic.
- **Mechanisms (quotes):** `k_gqa_gate_fast.asm`: "VGPR-Resident b128 GQA Decode +
  Sigmoid Output Gate (36 VGPRs, 0 B LDS!) … Q[0..255] loaded ONCE before .t_loop
  … O[0..255] kept 100% in VGPRs v16..v23 (0 B LDS!) … V[t] issued via 2x
  global_load_b128 BEFORE softmax/DPP/O*=alpha so V memory latency is completely
  hidden behind softmax math!"
  The philosophy: **one workgroup per (token, head), everything in VGPRs, software
  prefetch across the softmax**, no LDS, no barriers, `global_load_b128`/
  `global_store_b128` to minimise instruction count.
- **Expected bound:** memory latency + VALU (DPP reductions); bandwidth negligible.

### 2.3 GDN / Gated DeltaNet recurrence (`qwen4/k_delta128_b4_fast`, `k_gdn_norm_gate_q8`)

- **Bottleneck:** the 30 GDN layers' state recurrence — a serial scan over
  32×128×128 state that must still fill the GPU and hide S_in/S_out traffic.
- **Mechanisms (quotes):** `k_delta128_b4_fast.asm`: "256 WGs … -> 100% of all
  64 CUs active (4 WGs/CU) vs 50% idle GPU … 0 B LDS & 0 s_barrier (pure Wave32
  DPP quad-broadcast + cross-lane sum) … 16x global_load_b128 + 16x
  global_store_b128/tok (8x fewer mem ops) … VOPD dual-issue (v_dual_mul_f32 +
  v_dual_fmac_f32) … 96 VGPRs (vs 168 VGPRs -> 2x occupancy)".
  Philosophy: **shape the grid to the CU count, do the scan in VGPRs with DPP +
  `ds_bpermute` for cross-lane sums, dual-issue the FMA streams, trade VGPRs for
  occupancy**, and fuse the epilogue (norm+gate+quant) into `k_gdn_norm_gate_q8`.
- **Expected bound:** VALU (dual-FMA) + S-state DRAM traffic (~5 MB/layer read +
  write at 32×128×128 f32 → small vs weights, but serial).

### 2.4 Norms / RoPE / HC fusion (`qwen4/k_hc_comb_norm`, `k_qk_norm_rope`, `k_swiglu`)

- **Bottleneck:** *dispatch and barrier overhead*, not math. Each unfused op is an
  AQL packet + a VRAM round-trip.
- **Mechanisms (quotes):** `k_hc_comb_norm.asm`: "Fused HC Combine + Next Grouped
  RMSNorm + Inline Wave32 Q8_1 Quantizer! … Eliminates 79 serial AQL barriers +
  79 x 128 KiB VRAM roundtrips per step! Keeps all 8 updated res_hc values/thread
  in VGPRs v24..v31 across RMSNorm!" `main.asm`: "Fused Post-Attention HC Combine
  + Pre-FFN HC Norm + Q8_1 (eliminates 40 barriers!)".
  Philosophy: **fuse producer→consumer chains into one kernel so intermediate
  tensors never leave VGPRs/registers, and count barriers as a cost line item.**
- **Expected bound:** launch/barrier overhead (that's what fusion removes).

### 2.5 Router / top-k (`qwen4/k_moe_router`, `k_moe_dedup_b4`, exl3 `k_router_dedup_b16`)

- **Bottleneck:** serial top-8-of-256 selection latency per token; dedup across
  B tokens so shared experts are read once.
- **Mechanisms:** single 256-thread WG, 3 KiB LDS for prob/val/idx, iterative
  pick-and-invalidate (`k_moe_router.asm`: "picked slots set to -1.0f"); dedup
  kernels collapse the B×8 expert list so the GEMV sees `n_uniq` experts —
  directly protecting §2.1's "read each weight once" invariant under speculation.
- **Expected bound:** latency (one WG); irrelevant to tok/s except through dedup.

### 2.6 LM-head 2-bit screen (`exl3/k_head_screen_2bit_b8{,_wmma}`, `qwen4/k_lmhead_q4_0_*`)

- **Bottleneck:** 248 320-vocab logits: reading exact Q4_0/K=8 head weights for
  every token is the single largest non-MoE weight stream (~135 MB at 2-bit vs
  ~600 MB exact).
- **Mechanisms (quotes):** `k_head_screen_2bit_b8_wmma.asm`: "Hardware INT8 WMMA
  2-Bit Lloyd-Max LM Head Screen … Zero-shuffle 2-bit -> WMMA B-fragment unpack
  (4 VALU ops per 16x16 tile!) … Group-factored -1.5*sum(s_x) folded ONCE per
  128-elem group". `k_lmhead_q4_0_b1_r128.asm`: "64 lanes x 1 Q4_0 block = ALL
  K=2048 elems, ZERO K-loop! … Software-pipelined row r+1 load behind row r's DPP
  reduction (ZERO barriers inside loop!)".
  Philosophy: **screen the vocabulary in 2-bit with the cheapest tensor op
  available, verify only top-256 exactly; chunk rows so one WG covers all of K
  and pipeline loads across rows.** WMMA is used *only* where B≥8 makes the
  16×16 tile worthwhile; the B=1 path is pure DP4A/DPP.
- **Expected bound:** weight bandwidth (2-bit screen bytes) at B≥1; VALU at B=8.

### 2.7 DFlash2 draft path (`qwen4-dflash2/k_df_*`, CPU drafter)

- **Bottleneck:** drafting 7–8 tokens must not add serial GPU dispatch latency;
  the draft model is tiny (Q8_0, 272 MiB) so it is latency/dispatch bound.
- **Mechanisms:** GEMM-shaped draft kernels reusing weights across the B block
  (`k_df_gemv_q4_0_b8.asm`: "Reads every Q4_0 weight ONCE for all 8 block tokens
  (two 4-token passes per weight load)!"), FP8-WMMA GEMM for the FP4 draft
  (`k_df_wmma_fp4_b8.asm`: hardware `v_wmma_f32_16x16x16_fp8_fp8` + branchless
  `v_perm_b32` E2M1→FP8 unpack), a staged top-16 pipeline (`k_df_topk16_s1/s2`),
  and — critically — a **CPU/GPU split with a stable C ABI**
  (`DRAFTER_ABI.md`: `df_cpu_draft_b8()`; README: AVX-512 CPU drafter 441.98 tok/s
  *beats* pure-GPU 418.84 tok/s because the drafter fits in Zen 5 L3).
- **Expected bound:** dispatch latency + draft VALU; the CPU variant exists because
  on an L3-rich host the CPU is *faster* for a 272 MiB model.

### 2.8 EXL3 INT8 path (`qwen4-exl3/k_exl3_fwht_q8_b8`, `k_exl3_i8_*_preq`, split-K/U)

- **Bottleneck:** trellis dequant ALU cost per weight byte; at 4.01 bpw the format
  needs Hadamard rotation + INT8 math that would dominate a scalar path.
- **Mechanisms (quotes):** `k_exl3_fwht_q8_b8.asm`: "Batched Pre-Transform
  FWHT128(x_f32 * suh_fp16) -> INT8 WMMA A-fragment Layout + FP32 amax! …
  Eliminates 16x-64x redundant FWHT128 + amax + INT8 quantization across dense
  workgroups AND eliminates all inner-loop s_barriers!" `k_exl3_i8_k4_b8_preq.asm`:
  "Consumes pre-transformed L2-resident x_q8 + x_amax … ZERO LDS writes & ZERO
  s_barrier inside .kb_loop! Scalar s_load_b256 for amax + L1$-broadcast
  global_load_b64 for x_q8".
  Philosophy: **hoist the activation-side transform out of the weight-loop into a
  tiny L2-resident pre-pass, so the inner loop is pure WMMA + weight streaming;
  split-K/U + reduce kernels restore determinism.** The A-fragment layout is
  *baked into the packer* (`pack_exl3_int8.py`) — layout is a co-design surface,
  not an afterthought. This matters for §5.3: gfx1151's different iu8 fragment
  layout is a *packer* change plus LDS-staging relayout, not a kernel rewrite.

### 2.9 Cross-cutting: dispatch structure (`kfd.asm`, `main.asm`)

Zero-libc x86-64 driver; Direct PM4 into a 512 KiB GTT ring with SH-register
caching and doorbell kicks; three barrier levels (`barrier_flag` 0/1/2: none /
BAR acquire / mid-batch SYS flush) so the host only pays for coherence when the
CPU actually touches buffers; "single-kick batched PM4 dispatches" (ARCHITECTURE.md:
1 137 dispatches per B=4 step in bare-metal); AQL queue warmed with an empty
BARRIER_AND to avoid cold-MES wakeup. **This structure is ISA-independent and
ports unchanged** (only the PM4 packet *format* changes — soc15 vs gfx12 — which is
S2's scope, not this design's).

---

## 3. gfx1151 hardware model (Q2)

### 3.1 Resources (rocminfo/KFD on strix-1; S1 §5.3; this spike's `hipDeviceProp` probe)

| resource | gfx1151 (strix-1) | design consequence |
|---|---|---|
| CU / SIMD | 40 CU, 2 SIMD/CU, 80 SIMD | grid shapes sized for 40 CU (upstream kernels assume 64) |
| wavefront | **32 only** (KFD `Wavefront Size: 32`) | wave32 design ports directly (S1 §1.3) |
| clock | 2 900 MHz max | VALU budget ≈ 2.32× upstream R9700 clock-rate ratio below |
| LDS | **64 KiB** per workgroup (`sharedMemPerBlock=65536`, measured) | exl3 staging tiles (≤4 KiB) fit with huge margin |
| VRF | `regsPerBlock=196608` (measured); LLVM: gfx1151 "not all VGPRs can be used" (S1 open Q5) | all design kernels ≤96 VGPRs → non-binding |
| L1 / L2 / LLC | 32 KiB / 2 MiB / 32 MiB | LLC ≥ whole Q4_K_M trunk hot set slice; exl3 "L2-resident" pre-pass still valid (16–48 KiB) |
| memory | **unified LPDDR5X via GTT**; 512 MiB VRAM carve-out only; ~112 GiB GTT cap (S2 §3) | no VRAM/GTT split to optimise for; CPU and GPU share one stream — see §3.3 |
| workgroup | 1024 threads max, 32 fbarriers | unchanged |

### 3.2 Measured memory bandwidth (this spike)

`scripts/gfx1151/bw_probe.hip` (2 GiB working set ≫ 32 MiB LLC, 256-thread WGs,
16 waves/CU, 32 timed iterations, HIP events; run on strix-1 under
`flock /srv/plasm/gpu.lock`, ROCm 10.1 hipcc):

```
BW_PROBE read_gbps=224.29 read_gbps_best=224.89
BW_PROBE write_gbps=198.60
BW_PROBE copy_gbps=193.26
```

**224.29 GB/s = 87.6 % of the LPDDR5X-8000 256-bit theoretical 256 GB/s**
(Strix Halo platform spec, §10). The reported `memoryClockRate=1000000` kHz is an
idle/UMC-clock artefact; the measured rate is the load-time truth. S2 did not
measure bandwidth (its doc lists it as TODO), so this is the number the roofline
and every F-step target in §7 uses. GTT-vs-carve-out is a non-question on this
APU: there is no fast local VRAM to prefer (§3.1).

### 3.3 Instruction-set deltas that shape the design (from S1, re-derived)

- **waitcnt:** single `s_waitcnt vmcnt(n) lgkmcnt(n)` (S1 §4.2). K+MC share
  lgkmcnt. Consequence: a kernel cannot wait on LDS completion without also
  ordering scalar/KDCache ops. Kernels whose inner loops interleave global and LDS
  streams (exl3 staging) must order conservatively; 0-LDS kernels lose nothing.
- **barrier:** single `s_barrier` (S1 §4.3); no signal/wait split. Any producer/
  consumer pipelining that relied on `s_barrier_signal`/`s_barrier_wait`
  asymmetry (dflash2) must be restructured, not substituted.
- **global memory:** 64-bit V_MUBUF (`global_load/store_b32/b64/b128` exist, no
  `saddr` fast path — S1 §4.4). b128 still exists, so the b128-centric VGPR-
  resident kernels keep their instruction economy; only encodings and the missing
  scalar-address operand change.
- **WMMA:** no FP8 (types *and* converts absent); `v_wmma_i32_16x16x16_iu8` exists
  but with **4-VGPR A/B fragments** (gfx12: 2); **`v_wmma_i32_16x16x16_iu4` exists
  only here** (2-VGPR fragments); f16/bf16 WMMA rejected on gfx1151 in S1's probes
  (S1 §4.9). Consequence: every FP8-WMMA mechanism is dead; every i8-WMMA kernel
  needs a fragment relayout; the 2-bit screen gains a new native option.
- **VOPD:** `v_dual_fmac_f32`/`v_dual_mul_f32` encodings unchanged (S1 §4.1) —
  the GDN dual-issue mechanism ports at the encoding level.
- **DP4A:** `v_dot4_i32_i8`/`_iu8` present, but the repo macro's neg-bit contract
  decodes differently (S1 §4.7) — mechanism kept, operand contract re-verified.
- **min/max:** classic `v_min_f32`/`v_max_f32` with different NaN semantics than
  gfx12's NUM variants (S1 §4.8) — audit the ~100 clamp sites; where NUM semantics
  are load-bearing, add an explicit select.

---

## 4. Roofline for Qwen4-35B-A3B decode on Strix Halo (Q3)

Model: `scripts/gfx1151/roofline.py` (unit-tested; dims mirrored from
`qwen4_consts.inc`). Per decoded token the active parameter count is
**2.961 B** (40 layers × (8+1)×3×2048×512 expert params = 1.132 B; 30 GDN layers
≈ 33.6 M each; 10 GQA layers ≈ 27.3 M each; 508 M tied embedding/LM-head).
At UD-Q4_K_M ≈ 4.85 bpw that is **1.795 GB of weights per token** (KV/SSM-state
traffic <1 % at seq ≤ 2048, excluded).

**The MoE batch model.** A B-token verify step reads every weight once — *except*
the routed experts, which differ per token. With independent routing over
`Q4_N_EXPERT=256` experts and `Q4_N_EXPERT_USED=8`, the expected distinct expert
count is `E(B) = 256·(1 − (1 − 8/256)^B)`: **E(8) ≈ 57.4** — 7.18× the routed
bytes of a single token's expert set. Splitting the 2.961 B into non-expert +
shared expert (1.954 B, read once per step regardless of routing) and routed
experts (0.126 B each):

- **Full-overlap bound** (every verified token routes identically — what the flat
  "8×B=1" model implicitly assumes): 2.961 B params/step.
- **Independent-routing bound** (`roofline.py: step_params(8, overlap=1.0)`):
  1.954 + 57.4×0.126 = **9.18 B params/step** (~5.57 GB @ 4.85 bpw).
- Real draft tokens come from one draft model continuing one prompt, so their
  routing is correlated: the truth lies between the two bounds. The upstream
  `k_moe_dedup_b4` / `k_router_dedup_b16` kernels exist precisely to harvest that
  overlap, so **expert-union efficiency is a first-class design topic** (§5,
  §7-F5), and S3 must measure the real overlap (§8).

```
$ python3 scripts/gfx1151/roofline.py --moe --measured 224.29 --measured 640
step params: B=1 2.961 B | B=8 indep 9.179 B | B=8 overlap 2.961 B (E(8)=57.4 distinct experts)

  bandwidth (GB/s)  source                     B=1   B=8 indep  B=8 overlap
            256.00  LPDDR5X-8000 theoretical   142.6      368.0       1141.0
            224.29  bw_probe strix-1 measured  125.0      322.4        999.6
            640.00  R9700 GDDR6                356.6      920.0       2852.4
```

Reading of the table vs upstream (README, R9700 @ 640 GB/s):

| engine | R9700 measured | vs indep bound (920) | vs overlap bound (2852) |
|---|---:|---:|---:|
| `qwen4_kfd` MTP=3 (B=4) | 213.33 tok/s | — (B=4 bounds: 574 / 1594) | — |
| `qwen4_dflash2_kfd` B=8 | 418.84 tok/s | 45.5 % | 14.7 % |
| `qwen4_dflash2_kfd_cpu` B=8 | 441.98 tok/s | 48.0 % | 15.5 % |

**Corrected efficiency conclusion.** An earlier draft of this doc quoted "~15 %
of the bandwidth ceiling" for upstream's speculative paths; that was computed
against the *full-overlap* bound, the optimistic end of the band. Against the
independent-routing bound — the pessimistic end, and the right planning number
while overlap is unmeasured — upstream's B=8 engines run at **~46–48 %**. The
truth is between: **15–48 %**, set by the expert overlap across consecutive
verified tokens, which nobody has measured yet (§8). Two things survive the
correction:

1. Upstream's speculative paths are **not** bandwidth-saturated under either
   bound, so on Strix Halo the same kernels would be slowed mainly by the
   CU/VALU ratio (40 CU × 2.9 GHz RDNA3.5 vs 64 CU × ~2.6 GHz RDNA4 with 2×
   DP4A/WMMA rates — roughly 2–2.5× compute deficit), not by 2.85×.
2. But the Strix Halo B=8 planning band is **~300–1000 tok/s** (296 tok/s even
   at zero expert reuse — 64 distinct experts is the hard maximum of 64 draws),
   not the flat ~1000 the old model implied. Every redundant expert read and
   every ms of non-bandwidth-bound step time costs 2.85× more here.

**Targets.** B=1 non-spec **≥ 100 tok/s** (80 % of the 125 ceiling). DFlash2
B=8 **≥ 180 tok/s** target, stretch **≥ 250 tok/s**: 180 is upstream's
*relative* efficiency (~56 % of the independent bound) plus the Strix-specific
zero-copy drafter advantage; 250 (~78 % of the independent bound) additionally
requires the dedup path to harvest real overlap. If S3 measures high
consecutive-token expert overlap, the ceiling rises toward 1000 and these
targets are revisited upward. The old stretch of 350 sat above the independent
bound and is withdrawn.

---

## 5. Per-family verdict (Q4)

| family | verdict | gfx1151-native mechanism | expected bound | target |
|---|---|---|---|---|
| GEMV/MoE dequant (DP4A) | **keep** | same DP4A/DPP/s_load-header design; 64-bit MUBUF encodings; `s_waitcnt vmcnt` remap; grid retuned 64→40 CU; DP4A neg-bit contract re-verified | DRAM BW | ≥ 100 tok/s B=1 (§4) |
| attention/GQA | **keep** | VGPR-resident design ports whole (b128 loads exist); V-prefetch-before-softmax unchanged | latency | parity with gfx12 per-step |
| GDN recurrence | **keep** | VOPD + DPP + `ds_bpermute` all unchanged; single `s_barrier` only where the epilogue already barriers; 256→160 WG retune (4/CU × 40) | VALU + S-state BW | parity per-step |
| norms/RoPE/HC fusion | **keep** | fusion is ISA-independent; barrier *count* target unchanged (0 inside fused kernels) | launch overhead | parity |
| router/top-k/dedup | **keep + promote** | unchanged mechanism (1 WG, 3 KiB LDS), but under independent routing this family *is* the expert-union lever: `k_moe_dedup_*` harvests the overlap that pulls a B=8 step from the 9.18 B-param independent bound toward 2.96 B (§4). Retune dedup width for B=8 and calibrate against S3's measured overlap | latency | union amortisation: ≤ 48 effective distinct experts/step at B=8 (§4 target) |
| LM-head 2-bit screen | **redesign** | B=1: keep DP4A screen. B≥8: **prefer gfx1151-only `v_wmma_i32_16x16x16_iu4`** (2-VGPR fragments, native 4-bit) over relaid-out iu8; packer emits iu4-mapped Lloyd-Max codes; fall back to iu8-with-new-layout if iu4 numerics force a residual correction | BW (2-bit stream) / VALU at B=8 | 0.47 ms-equivalent screen at B=8 |
| DFlash2 draft (GPU FP8) | **drop (FP8), replace** | no FP8 WMMA/converts on gfx1151. Phase 1: **CPU drafter** (`df_cpu_draft_b8` ABI ports unchanged; Zen 5 + 128 GB unified memory makes taps zero-copy). Phase 2 (optional, F5): iu8/iu4-WMMA GPU draft with software quantisation. Draft quality matters doubly here: correlated draft tokens raise expert overlap and shrink the 9.18 B-param step (§4) | dispatch latency + expert overlap | **≥ 180 tok/s** e2e (stretch 250; 441.98 R9700 parity is unreachable — above the Strix independent bound) |
| dflash-fp4 (OpenCL) | **drop** | FP8-dependent end to end; the Q8_0 CPU drafter already beat it upstream | — | — |
| EXL3 INT8 + 2-bit head | **redesign (deferred, F7)** | iu8 WMMA with gfx11 4-VGPR fragments: **packer-side relayout** (fragment order is a packer contract, §2.8) + LDS staging rewrite under the combined `lgkmcnt`; FWHT pre-pass ports as-is (scalar DP4A-era ops all identical) | BW (4.01 bpw stream) | ~1.2× §4 B=1 ceiling at 4.01 bpw |
| dense (reference) | **keep** | mechanical port; serves as the F2 smoke | — | verify parity |
| kfd driver / PM4 structure | **keep (S2 owns)** | soc15 PM4 format, gfx11 descriptor fields (S1 §5.1); barrier levels, SH caching, single-kick batching all unchanged | — | kfd_smoke green |

Notes on the two "redesign" rows:

- **Why iu4 for the head screen:** the screen's weights are already 2-bit
  Lloyd-Max codes; iu4 consumes them with zero repack ambiguity (2 codes/byte is
  the natural iu4 packing), fragments are 2 VGPRs like gfx12's iu8 (so the
  zero-shuffle unpack macro survives with an encoding swap), and it removes the
  entire iu8-fragment-relayout problem from F5/F7's critical path. Numerics risk
  (iu4 is signed; Lloyd-Max levels must map into [-8,7]) is a packer test, listed
  in §7-F5.
- **Why EXL3 waits for F7:** it is the highest-risk family (S1 §6: LDS staging
  rewrite + packer contract change) and its value proposition (4.01 vs 4.85 bpw =
  1.2× ceiling) does not gate the main Qwen4 path. The pre-transform kernel and
  split-K/U reducers port mechanically and can land early as a freebie inside F7.

---

## 6. What the gfx11 toolchain (F1) must cover (Q5)

From the kept/redesigned designs above, `toolchain/rdna35_gfx11.inc` needs
**exactly** (per S1 §4 classification):

1. **Copy-promote unchanged (93 macros):** SOPP branches, SOP1/2/3 math, VOP1/2/3
   ALU incl. `v_dot4_i32_i8/iu8`, `v_bfe`, `v_alignbit`, `v_perm`, DPP ops, all DS
   ops, VOPD (`v_dual_fmac_f32`, `v_dual_mul_f32`), `s_setpc_b64`, `s_endpgm`.
2. **New gfx11 encodings:**
   - `s_waitcnt vmcnt(n)`, `lgkmcnt(n)`, and the combined
     `s_waitcnt vmcnt(n) lgkmcnt(n)` (replaces the five gfx12 split-counter
     macros; K+MC shared — document the ordering rule in the include header);
   - `s_barrier` (single instruction);
   - 64-bit V_MUBUF `global_load_u8/i8/u16/b32/b64/b128`,
     `global_store_b32/b64/b128` (no `saddr` operand — macro arity changes, so
     call sites must be touched; that is intended);
   - SMEM `s_load_b64/b128/b256` re-encodings (`b32` unchanged; no `b96`);
   - `v_wmma_i32_16x16x16_iu8` with **4-VGPR fragments**, and
     `v_wmma_i32_16x16x16_iu4` with 2-VGPR fragments;
   - `v_min_f32`/`v_max_f32` (classic) — plus a documented NaN-semantics note.
3. **Operand-contract fixes (not new encodings):** `R4_V_DOT4_I32_I8` neg-bit
   bits re-derived for gfx11 (S1 §4.7); DP4A `iu8` variant re-verified.
4. **`rdna.py --arch gfx1151`:** `e_flags 0x4A`, `llvm-objdump -d --mcpu=gfx1151`
   verification path (S1 §1.2).
5. **Explicitly out of scope:** FP8 WMMA, FP8 converts, f16/bf16 WMMA,
   `s_barrier_signal/wait`, gfx12 split waitcnts, saddr globals, `v_min_num/max_num`,
   `s_load_b96`. If a kernel needs one of these, the kernel design is wrong for
   this target (§5), not the toolchain incomplete.

---

## 7. Ordered implementation plan F1–F7 (Q6)

Value-per-effort order; each step is independently mergeable and gated.
Dependencies: F2 needs S2's PM4 path green; F3–F7 need F1.

| # | issue | step | proving test | target |
|---|---|---|---|---|
| 1 | **F1** #7 | `toolchain/rdna35_gfx11.inc` (§6 scope) + `rdna.py --arch gfx1151` | existing `tests/isa/encdiff.py` harness run against the new include: every macro re-instantiated, disassembled with `llvm-objdump --mcpu=gfx1151`, zero invalid encodings; new unit tests for the waitcnt/barrier/MUBUF/WMMA encodings against `llvm-mc -show-encoding` golden bytes | 100 % of §6 macros verified |
| 2 | **F2** #8 | `kernels/gfx1151/` kfd_smoke: soc15 PM4 + gfx11 descriptor (S1 §5.1 fields, S2 findings) | `tests/kfd/run_smoke.sh` on strix-1 under `flock`: kernel writes a known pattern, host verifies; wave32 lane-count assertion closes S1 open Q1 | smoke green, wave32 confirmed end-to-end |
| 3 | **F3** #9 | Port the GEMV/MoE core (qwen4 `k_gemv_*`, `k_moe_*`, router, dedup — §2.1/2.5) with waitcnt/MUBUF/neg-bit rework; retune grids to 40 CU | `qwen4/verify_unit.py` CPU-reference parity on every ported kernel (existing harness); then a GEMV-only DRAM bandwidth bench vs §4 | GEMV family ≥ 80 % of 224 GB/s on a K=2048 sweep |
| 4 | **F4** #10 | Port fused attention/GDN/norms/RoPE/HC kernels (§2.2–2.4) + qwen4 baseline e2e (GGUF UD-Q4_K_M, MTP=3) | e2e greedy-parity vs gfx12 golden logits (existing verify flow); tok/s bench | **≥ 100 tok/s** B=1-equivalent decode (§4) |
| 5 | **F5** #11 | Strix Halo optimisation: **expert-union efficiency** — measure real consecutive-token expert overlap, tune `k_moe_dedup_*` width and dedup placement for B=8 (§4/§5); 2-bit head screen on **iu4 WMMA** (§5); MoE scheduling under unified memory | overlap-measurement harness output feeding `roofline.py --moe` as the calibrated `overlap` factor; dedup unit test (identical expert sets → 1× reads); packer round-trip unit test (Lloyd-Max → iu4 → dequant exact); screen parity: 100 % top-256 recall vs exact-Q4_0 | ≤ 48 effective distinct experts/step at B=8; screen ≤ 0.6 ms B=8 |
| 6 | **F6** #12 | DFlash2 path: CPU drafter first (`df_cpu_draft_b8` ABI unchanged), then optional GPU i8 draft | `verify_dflash2_ref.py` acceptance-parity vs CPU reference; e2e tok/s bench against the §4 MoE-aware band | **≥ 180 tok/s** (stretch 250; independent bound 322, overlap bound 1000) |
| 7 | **F7** #13 | EXL3 INT8: FWHT pre-pass + split-K/U port (mechanical), then iu8-WMMA relayout (packer + LDS staging, §5) | `pack_exl3_int8.py` golden-vector fragment test per layout; `verify` parity vs CPU EXL3 decoder; bench | ≥ 1.2× §4 B=1 ceiling at 4.01 bpw |

Steps 3→4 are the critical path to a usable engine; 5/6 are the speed story;
7 is the density story. F2 is hard-gated on S2 merging its PM4 conversion.
Given §4's corrected band, **F5's expert-union measurement is a dependency of
F6's target**: F6's ≥180 tok/s assumes the dedup path harvests whatever overlap
S3 measures, so the overlap harness should land at the start of F5 (or fold into
S3, §8 item 0).

---

## 8. What S3 (#6) should measure

S3 has no data yet; this spike already produced its headline number (§3.2).
Proposed S3 scope, in order:

0. **Real expert overlap across consecutive tokens** — the input the §4 band and
   every F5/F6 target depend on. Log the router's top-8 expert ids per token
   over real prompts (llama.cpp router logging, or a small instrumented run),
   compute the distinct-expert count per consecutive-token window of size 1/4/8,
   feed the amortisation factor into `roofline.py --moe`, and re-issue §4/§5
   targets against the calibrated overlap. Also per-layer: overlap is expected
   to differ between GDN and GQA layers.
1. **Adopt §3.2** as the baseline read-BW row; re-run `bw_probe.hip` on strix-2
   and under load (CPU drafter active) to quantify CPU/GPU contention on the
   unified stream — the one Strix-Halo-specific risk with no gfx12 analogue.
2. **Per-CU LDS and WMMA throughput** (S1 open Q4): microbench `v_wmma_i32_..._iu8`
   and `_iu4` ops/cycle/SIMD; confirm 64 KiB LDS/workgroup headroom for exl3
   staging.
3. **VGPR restriction** (S1 open Q5): which VGPR numbers LLVM refuses on gfx1151
   and whether a hand-built 48-VGPR descriptor kernel is affected.
4. **LLC behaviour for weight streaming**: hit-rate of the 32 MiB LLC against a
   21.7 GiB Q4_K_M trunk at B=1 vs B=8 (does speculation raise LLC reuse enough
   to beat the naive roofline?).
5. **Sustained clocks under decode load** (`amd-smi`): the 2.9 GHz max vs
   throttled steady state, for honest VALU-bound targets in §5.
6. **Dramatise the barrier delta**: measure the per-`s_barrier` and per-dispatch
   overhead on gfx1151 vs the gfx12 numbers upstream fused around, to calibrate
   how hard F4 must fuse.

---

## 9. Open problems / risks

- **S2 dispatch not green yet** — F2–F7 all sit behind it. This design assumes
  nothing beyond "soc15 PM4 works as S2 documents".
- **iu4 numerics** for the Lloyd-Max screen are unproven (signed-range mapping);
  F5's packer test decides iu4 vs iu8-relayout.
- **`v_min_f32`/`v_max_f32` NaN audit** (S1 open Q7): ~100 clamp sites; expected
  mechanical, but must be a checklist item in F3/F4 reviews.
- **Expert overlap is unmeasured** — the §4 band (300–1000 tok/s at B=8) and the
  F5/F6 targets are provisional until S3 item 0 calibrates the overlap factor.
- **Roofline model granularity**: `roofline.py` counts weight-matrix params; HC
  combiners/norms approximated at 1 M/layer. ±5 % on the ceiling — enough for
  targets, not for claims.
- **bw_probe measures HIP/GTT-allocated memory**, which is the same LPDDR5X the
  zero-libc path uses on an APU, but not bit-identical page attributes; treat
  224 GB/s as ±3 %.

## 10. Sources

- AMD RDNA3 ISA reference guide (gfx11-class encodings, `s_waitcnt`, V_MUBUF,
  WMMA): https://www.amd.com/content/dam/amd/en/documents/developer-docs/other/76A_RDNA3_Instructions_Set_Architecture_Reference_Guide.pdf
- LLVM AMDGPU usage (targets, e_flags 0x4A, kernel descriptor RSRC fields,
  gfx1151 "not all VGPRs" note, wave32 defaults):
  https://llvm.org/docs/AMDGPUUsage.html
- LLVM AMDGPUEnums (RSRC enums):
  https://github.com/llvm/llvm-project/blob/main/llvm/lib/Target/AMDGPU/AMDGPUEnums.td
- AMD Ryzen AI Max (Strix Halo) product specifications (LPDDR5X-8000, 256-bit,
  256 GB/s theoretical): https://www.amd.com/en/products/processors/laptop/ryzen/ai-max-series/amd-ryzen-ai-max-395.html
- This repo: `docs/gfx1151/isa-delta.md` (S1), `docs/gfx1151/kfd-bringup.md`
  (S2, branch `radhakrisri/s2-kfd`), `kernels/gfx1201/**` (quotes in §2),
  README benchmark tables (R9700 numbers in §4).
- Measurements: `scripts/gfx1151/bw_probe.hip` + `scripts/gfx1151/roofline.py`
  (this PR); strix-1, ROCm 10.1, under `flock /srv/plasm/gpu.lock`.