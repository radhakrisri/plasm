# MoE expert overlap across consecutive tokens — measured (S6)

Backlog: [S6 / #28](https://github.com/radhakrisri/plasm/issues/28). Spike
deliverable: measurement tool + calibrated `overlap` factor for
[`roofline.py`](../../scripts/bench/roofline.py). Branch
`radhakrisri/s6-overlap`. Model **Qwen4-35B-A3B UD-Q4_K_M** (256 routed
experts, top-8, 40 MoE layers), host **strix-2** (gfx1151, 224.29 GB/s
measured, §3.2 of [`design.md`](design.md)).

## 0. TL;DR

- Consecutive generated tokens share experts **much more than independent
  routing predicts**: at B=8 the router touches **E ≈ 31.0** distinct experts
  (avg over 4 prompts × 40 layers), vs **57.4** under independent routing —
  **54 %** of the independent count.
- Calibrated overlap factor (roofline convention, 1.0 = independent):
  **`overlap ≈ 0.47` at B=8** (0.59 / 0.53 / 0.47 / 0.41 at B = 2/4/8/16 —
  correlation strengthens with window size).
- **Calibrated B=8 bandwidth ceiling ≈ 353 tok/s** (interpolating the §4 step
  bytes 3.243 → 7.206 GB at overlap 0.47), i.e. the realistic planning point
  sits at **~34 % into the 249–553 tok/s band**, not at the independent bound.
- The §5-F5 dedup target "≤ 48 effective distinct experts/step at B=8" is
  **already satisfied by natural routing** (measured 31.0): the dedup kernels
  should be tuned against **~31**, and the §4 target sentence should quote the
  calibrated ceiling. DFlash2 targets (≥ 140, stretch ≥ 195 tok/s) remain
  unchanged — they are 40 % / 55 % of the calibrated ceiling.

## 1. Method

**No llama.cpp source patches** (owner rule). `scripts/bench/moe_dump/`
builds a small standalone tool against the unmodified S3 container libs
(`-DLLAMA_BUILD_EXAMPLES=ON` is a build flag, not a patch) that registers
`params.cb_eval` and records the **`ffn_moe_topk-<layer>`** tensor — the
top-8 expert selection produced by `llm_graph_context::build_moe_ffn`
(`src/llama-graph.cpp`), type I32, shape `[8, n_tokens]`. Because
`sched->callback_eval` forces node-by-node graph evaluation, the callback
fires deterministically per layer; each record is one JSONL line:

    {"step": -1, "tensor": "ffn_moe_topk-12", "n_expert": 8,
     "n_tokens": 57, "ids": [...]}

`step −1` is the prompt batch, `step ≥ 0` generated tokens (greedy, seed
1234, 256 tokens, `-c 4096`, full GPU offload, both GGUF shards). Two
implementation facts worth keeping (both cost a debugging session, §6):

- The host copy must be sized with **`ggml_nbytes()`** and indexed with the
  tensor's `nb[]` strides — `ffn_moe_topk` rows are padded (`nb[1] = 1024`
  for `n_expert = 8` I32), so element-count arithmetic under-sizes the
  buffer and the HIP backend DMA overflows it.
- The eval-callback init path needs `postprocess_cpu_params()` (the
  `common_params_parse` post-step); otherwise `n_threads` stays −1 and the
  threadpool aborts.

`scripts/bench/expert_overlap.py` (stdlib-only, unit-tested) parses dumps
and computes, per layer and averaged, the **mean number of distinct experts
per sliding window of B consecutive tokens**, B ∈ {1, 2, 4, 8, 16}, then
calibrates

    overlap = (E_measured(B) − K) / (E_indep(B) − K),
    E_indep(B) = N·(1 − (1 − K/N)^B),   N = 256, K = 8,

clamped to [0, 1], so that `roofline.step_active_bytes(info, B,
overlap=overlap)` reproduces the measured distinct count.

**Caveat (matters for interpretation).** These are *consecutive generated
tokens from greedy decode*, which only **approximate** a speculative verify
batch: a real B=8 step verifies draft continuations of one prompt (also
correlated, possibly more so for a good drafter, less so at accepted-token
boundaries), and prompt tokens are consecutive text, not drafts. The numbers
below are therefore a *lower bound on overlap* for MTP-style drafting from
the same context, and an *upper bound* for drafting from diverse prompts.

## 2. Prompts

Four fixtures in `scripts/bench/moe_dump/prompts/` (one per domain), each
run for 256 generated tokens:

| fixture | tokens (prompt) | domain |
|---|---:|---|
| `code.txt`   | 57  | Python code with comments |
| `prose.txt`  | 106 | narrative prose |
| `chat.txt`   | 39  | multi-turn-style assistant chat |
| `tech.txt`   | 63  | technical explanation (memory hierarchy) |

Dumps: 10 280 records each = 40 layers × (1 prompt + 256 generated);
all expert ids in [0, 256). One quirk: the **last layer's prompt-batch
top-k records only 1 token** (prefill quirk of `blk.39`'s MoE path); its
decode records are complete, so only layer-39 prompt-window stats are
under-sampled.

## 3. Results — E[distinct experts | B], averaged over layers

| prompt | B=1 | B=2 | B=4 | B=8 | B=16 |
|---|---:|---:|---:|---:|---:|
| code  | 8.00 | 12.70 | 20.29 | 31.58 | 46.68 |
| prose | 8.00 | 12.35 | 19.22 | 29.31 | 43.00 |
| chat  | 8.00 | 12.56 | 19.79 | 31.08 | 46.90 |
| tech  | 8.00 | 12.74 | 20.43 | 32.04 | 47.84 |
| **avg** | **8.00** | **12.59** | **19.93** | **31.00** | **46.11** |
| *E_indep(B)* | *8* | *15.75* | *30.53* | *57.42* | *101.96* |
| *measured / indep* | *1.00* | *0.80* | *0.65* | *0.54* | *0.45* |
| **overlap (roofline convention)** | — | **0.59** | **0.53** | **0.47** | **0.41** |

Prompt choice moves B=8 by only ±1.5 experts (prose lowest, tech highest) —
overlap is a property of the router + local text correlation, not of the
domain. Overlap **grows with window size** (0.59 → 0.41), i.e. routing
correlation is persistent over tens of tokens, which is exactly what makes
speculative verify steps cheaper than the independent bound.

**Per-layer spread is large** (design.md §8 item 0 predicted GDN/GQA
differences; the data shows strong layer structure instead): at B=8, layer 0
runs 46.6–49.3 distinct while layers 19–20 run 17.7–24.0 — a 2.6× spread.
Early and late layers are "hot" (near-independent routing); mid layers
collapse onto a small expert pool. Any per-layer dedup budgeting should use
the per-layer table (`expert_overlap.py DUMP --json` →
`batches.8.per_layer`), not the average.

## 4. Calibrated B=8 ceiling

Interpolating design.md §4's step bytes (3.243 GB full-overlap → 7.206 GB
independent) at the measured overlap 0.47:

    step bytes = 3.243 + 0.465 × (7.206 − 3.243) = 5.088 GB per 8-token step
    ceiling    = 224.29 GB/s × 8 / 5.088 GB      ≈ 353 tok/s

| prompt | E(B=8) | overlap | step bytes | ceiling @224.29 GB/s |
|---|---:|---:|---:|---:|
| code  | 31.58 | 0.477 | 5.134 GB | 349 tok/s |
| prose | 29.31 | 0.431 | 4.952 GB | 362 tok/s |
| chat  | 31.08 | 0.467 | 5.094 GB | 352 tok/s |
| tech  | 32.04 | 0.486 | 5.171 GB | 347 tok/s |

So the realistic B=8 planning point is **~350 tok/s** (347–362 across
prompts), inside the 249–553 band at ~34 % of the way from the independent
to the full-overlap bound. To use it directly:

    python3 scripts/bench/roofline.py --gguf <shards> --batch 8 --overlap 0.47

## 5. Consequences for design.md (§4, §5-F5/F6)

1. **§4 band**: the calibrated ceiling is ~353 tok/s, not 249; the sentence
   "the truth is between, set by the expert overlap … which nobody has
   measured yet" now has its number. Targets are **not** revisited upward:
   DFlash2 ≥ 140 (stretch ≥ 195) is 40 % / 55 % of the calibrated ceiling —
   still consistent with upstream's ~59–62 %-of-independent-bound relative
   efficiency (which at overlap 0.47 maps to ~147–155 tok/s equivalent).
2. **F5 dedup target**: "≤ 48 effective distinct experts/step at B=8" is
   beaten by natural routing (31.0 measured average; the *average* is what
   dedup must harvest, and hot mid-layers need only ~20 slots). Retune the
   dedup width budget against **~31 average / ~49 worst-layer**, not 48-flat.
3. **§8 item 0** is done for the overlap part; its per-layer expectation is
   confirmed (large spread, but structured by layer index rather than
   cleanly by GDN vs GQA — worth a follow-up cross-check against the layer
   map when F5 budgets per-layer slot counts).

## 6. Reproduction

    # on strix-2, under the GPU lock (each run < 10 min)
    scripts/bench/moe_dump/run_dump.sh \
      -m /srv/plasm/models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
      -f /w/scripts/bench/moe_dump/prompts/code.txt \
      -o /w/dumps/code.jsonl -n 256 -c 4096 -s 1234
    # (repeat for prose/chat/tech; container mounts the work dir at /w)

    python3 scripts/bench/expert_overlap.py dumps/code.jsonl          # table
    python3 scripts/bench/expert_overlap.py dumps/*.jsonl --json      # machine-readable
    python3 -m unittest tests.bench.test_expert_overlap -v            # 11 tests

The dumper's two debugging landmines are recorded here so they are not
re-found: (a) size callback copies with `ggml_nbytes()` + `nb[]` strides —
`nelems × sizeof(type)` under-sizes padded rows and the HIP DtoH memcpy
overflows the host buffer (ASan: heap-buffer-overflow in `hipMemcpyAsync`);
(b) an eval-callback model load must run the `common_params_parse`
post-processing (`postprocess_cpu_params`, `llama_numa_init`) or the
threadpool dies on a 2^44-byte allocation.

## 7. Sources

- Dumps: `dumps/{code,prose,chat,tech}.jsonl` on the S6 work dir (strix-2),
  10 280 records each; regenerate per §6.
- Tool: `scripts/bench/moe_dump/{moe_dump.cpp,run_dump.sh,prompts/}`;
  analysis: `scripts/bench/expert_overlap.py` +
  `tests/bench/test_expert_overlap.py`.
- Byte counts / bounds: S3 GGUF-measured via
  [`baseline.md`](baseline.md) §4.1, roofline [`design.md`](design.md) §4.