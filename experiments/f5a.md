# F5a experiment log (task ctx_12314d0cf0d8)

Is the per-token dispatch overhead real? F4-host (experiments/f4h.md E6)
measured a stub dispatch graph of one decode step at 27.8 ms/token
("workgroup-launch bound", ~27.5 ns/WG) on strix-2, but upstream PR #2 runs
the real model on this same chip class at ~108 tok/s. This log records the
re-measurement on **strix-1** with the same tools, plus stub variants and
real-kernel timings. One entry per thing verified by running it.

---

## E0 — worktree base: already current, no reset needed

**Hypothesis (coordinator's message):** the worktree is on a stale base
(c6952d4) and needs `git reset --hard origin/gfx1151-integration`.

**Command (workstation):**

    git fetch origin && git merge origin/gfx1151-integration
    git log --oneline -1
    ls kernels/gfx1151/qwen4/engine/graph.py kernels/gfx1151/qwen4/kernels/k_gemv_q8.asm

**Output:**

    From github.com:radhakrisri/plasm
       327da48..2ea917a  gfx1151-integration -> origin/gfx1151-integration
    2ea917a F4-kernels: k_rmsnorm + k_qk_norm_rope (parity green) + toolchain gaps + k_run pread fix (#47)
    kernels/gfx1151/qwen4/engine/graph.py   (exists)
    kernels/gfx1151/qwen4/kernels/k_gemv_q8.asm   (exists)

The merge fast-forwarded the branch onto `origin/gfx1151-integration` head
`2ea917a`; graph.py, stub_runner.c, k_touch.asm, k_run, k_gemv_q8, k_rmsnorm
and k_qk_norm_rope are all present. No reset required.

**Conclusion:** branch `radhakrisri/f5a-dispatch` is current with integration
(F0.6 hooks, no-skip gate, spec template v2 included). Proceeding to M1.
---

## E1 — M1 reproduced on strix-1: 27.8 ms/token is real and host-independent

**Hypothesis:** the F4-host stub-graph number (27.8 ms/token, measured on
strix-2) reproduces on strix-1 with the same command, i.e. it is a property
of the chip/dispatch path, not of one host's state.

**Commands (strix-1):**

    rsync -a --delete --exclude .git --exclude build ./ strix-1:~/work/ctx_12314d0cf0d8/
    cd ~/work/ctx_11514d0cf0d8/kernels/gfx1151/qwen4 && make stub
    cd ~/work/ctx_12314d0cf0d8 && python3 -m kernels.gfx1151.qwen4.engine.graph \
        --bin kernels/gfx1151/qwen4/build/graph.bin
    cd kernels/gfx1151/qwen4 && flock /srv/plasm/gpu.lock timeout 300 \
        ./build/stub_runner build/graph.bin build/k_touch.bin 64

**Output (strix-1):**

    total dispatches/token: 1157
      prologue 1, ple 7, layer_pre 200, gdn 150, attn 70, layer_post 720, epilogue 9
    F4H_STUB sites=1157 steps=64 dispatches=74048 us_per_token_median=27837
        us_per_dispatch=24 total_ms=1777 verify=OK

(F4-host on strix-2: `us_per_token_median=27823` — within 0.05 %.)

**Conclusion:** the 27.8 ms/token stub-graph overhead reproduces on strix-1
(27837 µs vs 27823 µs). The measurement is real; what is in doubt is whether
it is the right model of a real decode step (k_touch does one scratch store
in WG 0 only, and real kernels overlap compute with the next dispatches).

## E2 — M1 histogram: where do the 1.01M workgroups/token go?

**Hypothesis:** the WG count is dominated by a few big GEMV/MoE sites (the
LM head), so "fewer/larger WGs" could cut most of the launch cost.

**Command (workstation, no GPU):**

    python3 -m kernels.gfx1151.qwen4.engine.wg_histogram

**Output:**

    sites/token:        1157
    workgroups/token:   1010098
    threads/token:      33722112
    avg WGs/site:       873.0

    top 10 sites by workgroups:
      seq kernel                   phase        il    grid_x block_x      WGs   %WGs
     1154 GEMV_Q4_0                epilogue     -1   1986560      32    62080   6.1%
        1 GEMV_BF16                ple           1    262144      32     8192   0.8%
       11 GEMV_Q8                  layer_pre     0    131072      32     4096   0.4%
       22 GEMV_Q8                  layer_post    0    131072      32     4096   0.4%
       30 MOE_Q4K                  layer_post    0    131072      32     4096   0.4%
       31 MOE_Q4K                  layer_post    0    131072      32     4096   0.4%
       39 GEMV_Q8                  layer_pre     1    131072      32     4096   0.4%
       50 GEMV_Q8                  layer_post    1    131072      32     4096   0.4%
       58 MOE_Q4K                  layer_post    1    131072      32     4096   0.4%
       59 MOE_Q4K                  layer_post    1    131072      32     4096   0.4%

**Conclusion:** 1,010,098 WGs/token across 1157 sites (avg 873 WGs/site).
The distribution is flat-ish: the single largest site (LM-head GEMV_Q4_0,
62080 WGs) is only 6.1 % of all WGs; the ~9000 GEMV/MoE sites at 4096 WGs
each dominate in aggregate. Cutting per-site WG count means changing block
sizes for thousands of sites, not just the LM head.

**Red → green (workstation):**

    # red (no wg_histogram module yet):
    $ python3 -m unittest tests.gfx1151.test_wg_histogram
    Ran 1 test ... FAILED (errors=1)   # ModuleNotFoundError: engine.wg_histogram

    # green:
    $ python3 -m unittest tests.gfx1151.test_wg_histogram
    Ran 11 tests in 0.043s
    OK
    $ python3 -m unittest tests.gfx1151.test_qwen4_engine
    Ran 24 tests in 0.078s
    OK

---

## E3 — M2a/M2c: the 27.8 ms is NOT launch cost — an empty kernel runs the same graph 28x faster

**Hypothesis:** if F4-host's "workgroup-launch bound" reading is right, a
kernel that does *nothing* (`s_endpgm` only) should cost about the same as
`k_touch` (~27.8 ms/token), since both launch the same 1.01M workgroups.
If instead most of the 27.8 ms is per-workgroup *work* (kernarg loads +
WG-0 store), the empty kernel will be far faster. Also: does the arena's
CPU-cacheability matter? (uncached vs cached GTT.)

**New code (this commit):** `kernels/k_empty.asm` (descriptor + `s_endpgm`),
`kernels/k_load.asm` (k_touch's two scalar kernarg loads + `s_waitcnt`, no
store — splits load latency from store cost), `stub_runner` flags
`nocheck` (skip verify; for storing nothing) and `cached` (arena without
`KFD_MEM_UNCACHED`, 0xE4000002), plus `engine/scale_graph.py` for the M2b
sweep (unit-tested, red: ModuleNotFoundError → green: 7 tests OK).

**Commands (strix-1, all under `flock /srv/plasm/gpu.lock`, 64 steps):**

    cd ~/work/ctx_12314d0cf0d8/kernels/gfx1151/qwen4
    ./build/stub_runner build/graph.bin build/k_touch.bin 64
    ./build/stub_runner build/graph.bin build/k_empty.bin 64 nocheck
    ./build/stub_runner build/graph.bin build/k_touch.bin 64 cached
    ./build/stub_runner build/graph.bin build/k_empty.bin 64 nocheck,cached

**Output:**

    baseline k_touch  uncached: us_per_token_median=27785 verify=OK
    k_empty           uncached: us_per_token_median=  985 verify=SKIP
    k_touch           cached:   us_per_token_median=27826 verify=OK arena=cached
    k_empty           cached:   us_per_token_median=  984 verify=SKIP arena=cached

**Conclusion:** the empty kernel runs the full 1157-dispatch / 1.01M-WG graph
in **985 µs/token — 28x faster** than k_touch. Workgroup *launch* therefore
costs ≈1 ns/WG (985 µs / 1.01M WG, upper bound), not the 27.5 ns/WG F4-host
inferred. F4-host's two-point decomposition was invalid: it differed the
*k_touch* graph at two geometries, attributing k_touch's per-WG **memory
work** (two uncached-GTT scalar kernarg loads per WG + WG-0 store) to
launch. CPU-cacheability of the arena is irrelevant (±0.2 %). The 27.8
ms/token "dispatch overhead floor" is an artifact of the stub kernel, not a
ceiling on real decode.

## E4 — M2a cont.: kernarg loads are cheap; the WG-0 store path costs 25.8 ns per WG *graph-wide*

**Hypothesis:** k_touch's extra cost vs k_empty is its two GTT kernarg loads
(per-WG). If so, `k_load` (same loads, no store) should be ≈27 ms/token.

**Command (strix-1):**

    python3 ../../../toolchain/rdna.py --arch gfx1151 --skip-desc 256 build/k_load.bin
    flock /srv/plasm/gpu.lock ./build/stub_runner build/graph.bin build/k_load.bin 64 nocheck

**Output:**

    RDNA VERIFY PASS: k_load.bin (24 bytes, 0 invalid instructions on gfx1151)
    F4H_STUB sites=1157 steps=64 dispatches=74048 us_per_token_median=1149
        us_per_dispatch=0 total_ms=77 verify=SKIP

**Conclusion:** k_load = 1149 µs/token vs k_touch 27785 µs — the two scalar
kernarg loads cost only ~164 µs/token (0.16 ns/WG). The remaining 26.6 ms
(25.8 ns/WG graph-wide) comes from the part of k_touch that only workgroup 0
executes (tgid read + branch + scratch store), yet it scales with the TOTAL
workgroup count — counter-intuitive; isolated further in E5 (k_nostore) and
the M2b sweep (E6).

## E5 — M2b sweep: launch ≈ flat; k_touch explodes super-linearly only above ~74K WGs; the store is the culprit

**Hypothesis:** with the dispatch count fixed at 1157 and workgroups per site
swept (block_x=256), T(token) = 1157·D + total_WG·W fits a line for a
store-free kernel (k_empty/k_load/k_nostore), isolating D (ns/dispatch) and
W (ns/WG). k_touch should show the same slope *if* F4-host's launch-bound
reading were right.

**Command (strix-1):**

    for W in 1 4 16 64 256 1024; do
      python3 -m kernels.gfx1151.qwen4.engine.scale_graph --wgs $W --bin .../graph_s$W.bin
      for K in k_empty k_load k_nostore k_touch; do
        flock /srv/plasm/gpu.lock ./build/stub_runner build/graph_s$W.bin build/$K.bin 32 [nocheck]
      done
    done

**Output (us_per_token_median; total WGs/token = 1157·W; 32 steps, median):**

    W      WGs/tok   k_empty  k_load  k_nostore  k_touch
    1        1 157      444      709        687      826
    4        4 628      528      877        898     1026
    16      18 512      836     1614       1014     1592
    64      74 048      925     1758       1112     2354
    256    296 192     1015     1787       1264     8903
    1024  1184 768     2115     2450       2362    33836
    real  1010 098 (mixed block) 985     1149       n/a    27785

**Conclusion:**

1. **Store-free kernels are launch-dominated and nearly flat:** k_empty
   goes 444 → 2115 µs over a 1024x WG sweep (≈1.4 ns/WG marginal,
   intercept ≈ 440 µs = 1157 dispatch packets ≈ 380 ns/dispatch incl. the
   measurement loop). k_load/k_nostore add ≤0.4 µs/token at 1.18M WGs.
   **Workgroup launch + dispatch packet cost is ~1–2 µs per 1000 WGs, not
   27.5 ns/WG.** F4-host's "36M wg/s CP retirement rate" is off by ~25x.
2. **k_touch (the F4-host stub) is pathological:** flat until ~74K WGs, then
   super-linear — 8.9 ms at 296K WGs, 33.8 ms at 1.18M WGs, 27.8 ms at the
   real 1.01M-WG geometry. The only difference vs k_nostore is the WG-0
   `global_store` to a per-dispatch 1 KiB uncached-GTT scratch region. The
   store's cost scales with the *total* workgroup count, which points at a
   resource shared by all WGs (queue occupancy / wave residency held by the
   storing wave, or page-spread of the scratch targets), not at the store
   count (1157/token in every row).
3. F4-host's two-point fit differenced k_touch at two geometries and
   attributed the stub's own memory-behaviour artifact to the hardware
   launch path.

**Follow-up (E6):** `onescr` runner flag — all dispatches share one scratch
region — discriminates "scratch page spread / TLB" from "store latency
holds the wave/CU slot".

## E6 — M2 cont.: `onescr` changes nothing — not page spread

**Hypothesis:** if k_touch's super-linear cost comes from its 1157 WG-0
stores hitting 1157 distinct 1 KiB uncached-GTT pages (TLB/page-walk), then
pointing every dispatch's scratch_ptr at the SAME region (`onescr` flag)
should collapse the cost.

**Command (strix-1):**

    ./build/stub_runner build/graph.bin build/k_touch.bin 64 onescr
    ./build/stub_runner build/graph_s1024.bin build/k_touch.bin 32 onescr

**Output:**

    real geometry onescr: us_per_token_median=27488 verify=SKIP onescr
    W=1024         onescr: us_per_token_median=32037 verify=SKIP onescr
    (spread baseline W=1024: 33933)

**Conclusion:** not page spread — shared scratch is within 6 % of per-
dispatch scratch. The store cost tracks the NUMBER OF STORING WAVES, not
the addresses. (Throughput check: k_touch stores 33.7M×4 B = 135 MB in
27.8 ms ≈ 4.9 GB/s; at W=1024, 1.2 GB in 33.8 ms ≈ 36 GB/s — consistent
with scattered 4-B stores, saturating with bigger blocks.)

## E7 — M2 decisive: k_touch's WG-0 guard never worked — it stores from ALL 33.7M threads/token

**Hypothesis:** k_touch reads `S_TTMP9` for workgroup_id_x *after* loading
the scratch pointer into s[0:1]. But on gfx1151 workgroup_id_x arrives in
**s2** (isa-delta.md §5.1, measured in F4; F3 measured `ttmp9 = 0` on
strix-1, experiments/f3.md), and s2 is clobbered by that very load. So the
guard `s3 == 0` compares 0 == 0 in every workgroup: **every** WG stores,
and the scratch verify passes only vacuously (all writers write the same
tag — idempotent, as k_touch.asm's own header admits). A fixed guard that
reads s2 into s3 BEFORE the clobbering load should (a) still pass verify —
now non-vacuously — and (b) run ~18x faster, because only 1157 WGs store.

**Command (strix-1):** new `kernels/k_touch_fixed.asm` (s3 = s2 first, then
loads; everything else identical), then:

    python3 ../../../toolchain/rdna.py --arch gfx1151 --skip-desc 256 build/k_touch_fixed.bin
    flock /srv/plasm/gpu.lock ./build/stub_runner build/graph.bin build/k_touch_fixed.bin 64
    flock /srv/plasm/gpu.lock ./build/stub_runner build/graph_s1024.bin build/k_touch_fixed.bin 32

**Output:**

    RDNA VERIFY PASS: k_touch_fixed.bin (64 bytes, 0 invalid instructions)
    real geometry: us_per_token_median=1527 us_per_dispatch=1 total_ms=98 verify=OK
    W=1024:        us_per_token_median=2488 us_per_dispatch=2 total_ms=80 verify=OK

**Conclusion — the F4-host number is explained and refuted as a ceiling:**

| stub variant (real geometry, 1157 dispatches, 1.01M WGs) | µs/token |
|---|---|
| k_empty (s_endpgm) | 985 |
| k_load (+2 kernarg loads) | 1149 |
| **k_touch_fixed (working WG-0 guard, real stores+verify)** | **1527** |
| k_touch (broken guard → 33.7M stores/token) | 27 785 |

The dispatch graph with a kernel that does what it claims costs **1.5 ms/
token, not 27.8 ms** — an upper bound of ~650 tok/s for the dispatch path
alone, not ~36 tok/s. F4-host's E6 differenced two k_touch geometries and
attributed the stub's own (buggy) store volume to workgroup launch. The
"~27.5 ns/WG launch cost" is really ~4.9 GB/s of scattered 4-B uncached-GTT
stores from a guard that never guarded. k_touch_fixed passes the same
verify with the guard actually excluding WGs 1..N (non-vacuous).

**Action items:** fix k_touch.asm itself (read s2 before clobbering) — filed
as a recommendation in the F5 report; F4-host's E6 conclusion should be
annotated.

## E8 — M3: real kernels at the graph's real geometries — 85 GB/s on the big GEMV, µs-scale floors elsewhere

**Hypothesis:** if dispatch overhead is not the ceiling, real kernels at the
graph's real geometries should be memory-bandwidth bound (tens of GB/s),
with only the small sites showing a µs-scale fixed cost.

**Command (strix-1):** new `parity/bench_f5.py` (k_run bench containers,
ndisp repeats, wall-clock ns/dispatch incl. one kfd_sync per window;
pure math unit-tested in `tests/gfx1151/test_bench_f5.py`, red→green):

    flock /srv/plasm/gpu.lock python3 -m kernels.gfx1151.qwen4.parity.bench_f5

Geometries from `build_graph()`: GEMV_Q8 largest = grid 131072/block 32
(4096 WGs, M=8192, K=HC_DIM=8192, Q8_0 weights 71.3 MB); GEMV_Q8 smallest
grid 1024 (32 WGs, M=64); HC_NORM grid 1024/block 256/lds 1024 (4 WGs,
dim=2048); QK_NORM_ROPE grid 4608/block 256/lds 1024 (18 WGs).

**Output:**

    empty_g131072    ndisp=50   ns_per_dispatch=3316      (4096 WGs, floor)
    gemv_q8_small    ndisp=50   ns_per_dispatch=20590     27.55 GB/s
    gemv_q8_big      ndisp=20   ns_per_dispatch=834942    85.41 GB/s
    rmsnorm_g4       ndisp=50   ns_per_dispatch=8928      11.01 GB/s
    qk_norm_rope     ndisp=50   ns_per_dispatch=4212      17.99 GB/s

**Conclusion:**

1. The harness floor for a 4096-WG empty dispatch is **3.3 µs (0.81 ns/WG)**
   — matching the stub sweep's ~1 ns/WG. Launch is never the limit.
2. The big GEMV_Q8 (the graph's dominant class: 192 sites, 343K WGs) runs
   at **85.4 GB/s** — memory-bound, healthy for uncached GTT reads on
   LPDDR5X. A token's decode time is set by weight bytes ÷ this bandwidth.
3. Small-site fixed costs are µs-scale: rmsnorm 8.9 µs, qk_norm_rope
   4.2 µs, small GEMV 20.6 µs (32 WGs — latency, not launch, bound). Even
   summed over all 1157 sites at their measured floors this is « 1 ms,
   consistent with k_touch_fixed's 1.5 ms/token.
4. Two bench-driver bugs found and fixed en route (Q8_0 rows are 34 B/32
   weights, not 32 B; rmsnorm w spans ((n_groups-1)&3)+1 groups) — both
   were out-of-bounds reads caught by kfd_sync, not silent corruption.

**Verdict input:** dispatch path ceiling ≈ 650 tok/s (1.5 ms/token, E7);
real per-token cost = weight traffic at 27–85 GB/s. The F4-host "36 tok/s
workgroup-launch ceiling" is refuted; it was k_touch's broken guard.

## E9 — wrap-up: gates + CI green, PR opened

- `no_skip_gate --package tests/gfx1151` on strix-1: ran=81 **skipped=0** PASS
- `no_skip_gate --package tests/gfx1151_hw` on strix-1: ran=8 **skipped=0** PASS
- tests/infra: 94 OK; tests/gfx1151 local: 81 OK (21 env skips locally, 0 on host)
- PR https://github.com/radhakrisri/plasm/pull/50 → ci-ok PASS, gpu PASS,
  offline PASS (run 49298767703). Issue #11 commented with the PR link.

## E10 — E8 fault audit: per-case page-fault attribution + gemv_q8_big output check

**Hypothesis (coordinator):** strix-1's kernel log shows `k_run` GPU page
faults at 13:28:31 (pid 202082, VA 0x1001787000) and 13:31:16 (pid 202276,
VA 0x1001717000) — VAs just past the arena — during the E8 window. A kernel
that reads out of bounds still returns a plausible timing, so E8's numbers
alone cannot rule faults out.

**Command** (strix-1, under the GPU lock; new driver
`kernels/gfx1151/qwen4/parity/audit_f5a_e10.py` re-runs each bench_f5 case
in isolation and counts `journalctl -k` fault lines inside each case's
window, then checks gemv_q8_big's OUTPUT against parity.ref):

```
flock /srv/plasm/gpu.lock python3 -m kernels.gfx1151.qwen4.parity.audit_f5a_e10
```

**Result — timings fault-free:**

```
[empty_g131072] OK faults=0   ns_per_dispatch=3278
[gemv_q8_small] OK faults=0   ns_per_dispatch=20011   28.35 GB/s
[gemv_q8_big]   OK faults=0   ns_per_dispatch=882087  80.85 GB/s
[rmsnorm_g4]    OK faults=0   ns_per_dispatch=8966    10.96 GB/s
[qk_norm_rope]  OK faults=0   ns_per_dispatch=4576    16.56 GB/s
TOTAL faults=0
```

All five cases re-measure within noise of E8 (80.9–85.4 GB/s on the big
GEMV across runs). **No bench_f5 geometry faults.** The 13:28/13:31 k_run
faults do not reproduce from any bench case; the E8 numbers stand and the
verdict doc needs no change.

**Finding — synthesized W exposes a real kernel/reference divergence:**
the output check first ran with `os.urandom` weights (invalid: random 16-bit
f16 scales are often NaN — caught, check discarded). With VALID synthesized
Q8_0 weights (f16 scale 0.01 + random i8 per 32-block) the kernel returns
**NaN for essentially every row while parity.ref returns finite values on
the same buffers**:

```
M=64   K=2048: nan_rows=64/64      (parity-test geometry!)
M=64   K=8192: nan_rows=64/64
M=8192 K=2048: nan_rows=4666/8192
M=8192 K=8192: nan_rows=7520/8192
```

Yet the parity suite (real GGUF Q8_0 tensor, same kernel, same
`gemv_q8_case` path) passes at 1e-3 (E9 gate: 8/8 PASS). So k_gemv_q8 and
parity.ref **disagree on data the real tensor never exercises** — the
synthetic-vs-real W difference is the finding: either the kernel mis-handles
some Q8_0 byte pattern (e.g. scale/qs edge values) or it reads beyond the
row and real weights mask the over-read with plausible adjacent bytes.
Follow-up (separate from F5a's measurement mission): bisect k_gemv_q8.asm
addressing against ref.dequant_q8_0_block. Not a decode-throughput issue —
timing is unaffected — but it means bench timings on synthetic weights are
the only trustworthy E8 artifact, and gemv_q8_big's OUTPUT is NOT yet
parity-verified at M=K=8192.

**Also logged (coordinator question):** the 14:05–14:07 stub_runner faults
(pids 207419/207421/207558/207561) are NOT intended probes — they were my
intermediate sentinel implementation loading `s[4:5]` from **kernarg+1024**
(s_load offsets apply to the kernarg base, not the loaded pointer), giving
a garbage sentinel address whose store faulted just past the arena. Fixed
in 91e2030 by moving the +1024 displacement into the store's 13-bit off
field; post-fix runs are fault-free (E11 below).
