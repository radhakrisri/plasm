# F5 — Is per-token dispatch overhead a real ceiling on decode throughput?

Status: **complete** — measured on strix-1 (Strix Halo gfx1151), issue
radhakrisri/plasm#11, log: [`experiments/f5a.md`](../../experiments/f5a.md)
(entries E0–E8).

## TL;DR verdict

**No.** The "27.8 ms/token workgroup-launch bound" from F4-host (#46,
`experiments/f4h.md` E6) is a **stub artifact, not a hardware ceiling**.
The stub's WG-0 guard never worked: it read `ttmp9` for workgroup_id_x
*after* the scratch-pointer load clobbered `s2` (where gfx1151 actually
delivers workgroup_id_x — isa-delta.md §5.1), and F3 measured `ttmp9 = 0`
on this silicon. So `k_touch` stored from **all 33.7M threads per token**
instead of 1157, and its verify passed only vacuously (idempotent tags).

With the guard fixed, the same 1157-dispatch / 1,010,098-workgroup graph
runs in **1.53 ms/token** (verify OK, non-vacuous) — a dispatch-path
ceiling of **~650 tok/s**, not ~36 tok/s. Real kernels at the graph's real
geometries are memory-bandwidth bound (big GEMV: **85.4 GB/s**), so decode
cost is weight bytes ÷ bandwidth — which is exactly what upstream PR #2
achieves 108 tok/s with MTP on the same chip class.

## The claim under test

| source | number | implied cap |
|---|---|---|
| F4-host #46 E6 (k_touch stub, 1157 dispatches) | 27.8 ms/token, fitted "27.5 ns/WG" | ~36 tok/s |
| upstream PR #2 (real model, MTP=3, this repo) | 25 ms/step, 2.73 tok/step | 108.15 ± 12.52 tok/s |

Both cannot be right if the stub measured launch cost. Reproduced first
(E1), then dissected (E3–E7), then grounded in real kernels (E8).

## Measurements

### 1. Reproduction (E1, strix-1)

`stub_runner build/graph.bin build/k_touch.bin 64` → **27,837 µs/token**
(strix-2 original: 27,823 µs). The number is real; the attribution to
launch is not.

### 2. What the graph actually is (E2)

`engine/wg_histogram.py` over `build_graph()`: 1157 dispatches,
**1,010,098 workgroups**, 33,722,112 threads per token; avg 873 WG/site;
largest single site 62,080 WG (6.1%); GEMV_Q8/MOE_Q4K/Q4_0 classes
dominate the aggregate.

### 3. Stub dissection (E3–E7, real geometry: 1157 dispatches, 1.01M WGs)

| variant | what it does | µs/token |
|---|---|---|
| `k_empty` | `s_endpgm` only | **985** |
| `k_load` | + 2 scalar kernarg loads (GTT) | **1,149** |
| `k_touch_fixed` | working WG-0 guard, 1157 real stores, verify OK | **1,527** |
| `k_touch` | broken guard → 33.7M stores/token | **27,785** |

Supporting experiments:

- **WG sweep** (E5): WGs/site 1→1024 at fixed 1157 dispatches.
  Store-free stubs scale at **≈1.4 ns/WG** with a ~440 µs intercept;
  `k_touch` is flat below ~74K WGs then explodes super-linearly (33.8 ms
  at 1.18M WGs) — the signature of store volume, not launch.
- **`onescr`** (E6): all dispatches sharing one scratch region changes
  nothing (−1%) — not TLB/page-spread. `k_touch`'s cost tracks the number
  of *storing waves* (33.7M × 4 B ≈ 135 MB at ~4.9 GB/s scattered 4-B
  uncached-GTT stores; 36 GB/s when blocks are 256 threads wide).
- **Guard fix** (E7): `k_touch_fixed.asm` moves `s3 = s2` (workgroup_id_x)
  *before* the clobbering load. Same graph, same verify — now non-vacuous
  (only WG 0 stores) — 18.2× faster.

Arena cacheability (uncached vs `KFD_MEM_UNCACHED`-cleared GTT) is
irrelevant to all of this: ±0.2% (E3).

### 4. Real kernels at real geometries (E8, `parity/bench_f5.py`, k_run)

| case | geometry | ns/dispatch | achieved |
|---|---|---|---|
| `k_empty` | grid 131072 (4096 WG) | 3,316 | **0.81 ns/WG floor** |
| `k_gemv_q8` M=8192 K=8192 | grid 131072 (4096 WG), 71.3 MB | 834,942 | **85.4 GB/s** |
| `k_gemv_q8` M=64 K=8192 | grid 1024 (32 WG), 0.57 MB | 20,590 | 27.6 GB/s (latency-bound) |
| `k_rmsnorm` g=4 dim=2048 | grid 1024 (4 WG), lds 1024 | 8,928 | 11.0 GB/s |
| `k_qk_norm_rope` | grid 4608 (18 WG), lds 1024 | 4,212 | 18.0 GB/s |

### 5. Cost model that fits all of the above

    T(token) ≈ 1157 × ~0.38 µs/dispatch + 1.01M × ~0.8–1.4 ns/WG
               + weight_bytes / 27–85 GB/s

Launch+dispatch for the whole token graph: **≤1.5 ms**. The weight-traffic
term dominates any realistic per-token budget (Q4_K_M active weights are
hundreds of MB/token → single-digit to tens of ms), and MTP batching
(PR #2) amortises it further. Dispatch overhead is 1–2 orders of magnitude
below the memory term.

## Why PR #2 and F4-host agreed on nothing

F4-host E6 differenced `k_touch` at two geometries and attributed the
delta to workgroup retirement. The delta was `k_touch`'s own store volume
(a bug), so the fit measured the stub, not the CP. PR #2 never hit this
because it runs real kernels with real (few, large) stores. **Action for
future work: annotate `experiments/f4h.md` E6 as superseded by this doc;
do not cite its 27.5 ns/WG.**

## Recommendations for F5 (ranked)

1. **Fix `k_touch.asm`** — one-instruction move (`s3 = s2` before the
   kernarg loads; see `k_touch_fixed.asm`). Restores a meaningful verify
   and makes the stub 18× faster; every future dispatch measurement built
   on it inherits the fix. (Left unfixed in this PR deliberately: F5a is
   measurement-only, and `k_touch` is F4-host's artifact.)
2. **Do not invest in persistent kernels for dispatch reasons.** The
   measured ceiling of the dispatch path is ~650 tok/s; the memory system
   is the ceiling. Persistent-kernel work only pays off if profiling later
   shows the ~0.38 µs/dispatch × 1157 intercept matters at target batch —
   it is 1.5 ms/token today.
3. **Spend F5 effort on bandwidth, not dispatch:**
   a. weight-arena placement/caching for the GEMV classes (85 GB/s measured
      on uncached GTT; cached/executable arena and VRAM residency are
      untested levers),
   b. MTP-style batching to turn latency-bound small GEMVs (20.6 µs at
      32 WG) into bandwidth-bound ones,
   c. fusing the many tiny sites (rmsnorm/qk_norm_rope/HC_* at 4–20 µs
      each) is worth at most a few hundred µs/token — real, but second
      order.

## Repro

All on strix-1 under `flock /srv/plasm/gpu.lock`, tree synced to
`~/work/ctx_12314d0cf0d8`:

    make -C kernels/gfx1151/qwen4 all kernels stub
    ./build/stub_runner build/graph.bin build/k_touch_fixed.bin 64     # E7
    ./build/stub_runner build/graph.bin build/k_empty.bin 64 nocheck   # E3
    python3 -m kernels.gfx1151.qwen4.parity.bench_f5                   # E8
    python3 -m kernels.gfx1151.qwen4.engine.wg_histogram --top 10      # E2