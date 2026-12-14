# F5c — per-kernel profile of upstream PR #2 decode + swap-in scaffold

Task: F5c (backlog issue radhakrisri/plasm#11). Host: **strix-2**
(Strix Halo gfx1151). Remote dir: `~/work/ctx_1d8e1f5ae1db`.
Upstream PR #2 pinned SHA `0f3fe70f302f164a11ec9111557cd2838665f95f`
(johnlockejrr/plasm `gfx1151-port`, MIT). PR #2 code never enters our tree;
all changes live in `scripts/bench/upstream-pr2/patches/` applied at image
build (variant tag `localhost/s7-pr2-bench:f5c`).

Baseline to match (coordinator re-check on #11, 2026-12-14, same pinned
container): **~88-90 tok/s, MTP=3, 2.57-2.69 accepted tok/step** (18-run mean
89.47, token-weighted 87.6). S7's 108.15 was optimistic (9 runs).

---

## E0 — greedy is NOT reproducible run-to-run (red for "deterministic decoding")

Hypothesis: the engine claims "100% Exact Greedy" (main.asm decode loop is
pure argmax, no sampler/RNG), so two identical runs should print identical
tokens. If not, patch 0001 ("deterministic decoding") has no knob to turn —
the non-determinism is inside their kernels/state.

Command (strix-2, GPU lock):

```sh
for i in 1 2; do
  flock /srv/plasm/gpu.lock podman run --rm -i \
    --device /dev/kfd --device /dev/dri --group-add keep-groups \
    -v /srv/plasm/models:/models:ro -e PLASM_MODEL_DIR=/models \
    localhost/s7-pr2-bench:latest \
    /opt/bin/qwen4_kfd_mtp3 "The capital of France is" > run$i.txt 2>&1
done
diff run1.txt run2.txt
```

Output (abridged):

```
run1: ... render images and video for display on a screen. Today, GPUs are also widely used ...
      Decoded tokens: 60  Decode time (ms): 597  Speed (tok/s x100): 10050  MTP steps: 22  Avg tok/step (x100): 272
run2: ... render images and video for display screens. Modern GPUs are also widely used ...
      Decoded tokens: 57  Decode time (ms): 649  Speed (tok/s x100):  8782  MTP steps: 24  Avg tok/step (x100): 237
DIFFER (divergence at ~token 30)
```

Conclusion: **red** — same prompt, same binary, different tokens (~30 tokens
in). Matches S7 §3.4 and the coordinator's note that the engine's outputs
differ run to run. There is no sampler to fix: the race/uninitialised read is
inside their ported kernels or state handling. Full bit-determinism would
mean debugging their gfx1151 port — out of scope; instead F5c will (a) measure
run-to-run divergence as the noise floor, and (b) give the swap check a
per-step trace (drafts, accepted-k, verify argmax values) to compare
baseline vs swapped kernel beyond exact tokens.

## E1 — engine structure survey (read-only, informs M1/M2 design)

Findings from `~/work/ctx_1d8e1f5ae1db/upstream-pr2` @ pinned SHA:

- The whole engine is **pure nasm, zero-libc** (`kernels/gfx1151/qwen4/`,
  ~17.4k lines incl. kernels/). Kernels are INCBIN'd from `build/*.bin` into
  the engine binary via `LOAD_K KSLOT_*, bk_*` — a kernel swap = replacing a
  `.bin` + rebuild, no host-code change.
- `kfd_dispatch` (kfd.asm:1064) = `kfd_enqueue` + `kfd_sync`: **every dispatch
  is blocking** (RELEASE_MEM writes a 64-bit seq to a polled va_sig). So host
  timestamps around `kfd_dispatch` already capture full GPU time per kernel;
  sync/poll overhead is the only distortion (F5a: ~0.38 µs/dispatch).
- Decode loop (main.asm:2735+): draft d1..d3 via `qwen4_mtp_step` (B=1,
  blk.40 MTP head), verify all 4 tokens in ONE `qwen4_forward_batch4`
  (B_VERIFY=4 batched trunk pass), accept-prefix compare of
  KSLOT_HOST_ARGMAX[1..3] vs drafts. Checkpoint ring of state slots
  (g_b4_slots/g_b4_bases), O(1) commit per accepted k.
- Stats line printed at end: tokens / decode ms / tok/s x100 / MTP steps /
  avg tok/step x100 (parsed by scripts/bench/parse_pr2_stats.py).

Conclusion: per-kernel timing can ride the existing blocking dispatch
(host clock) and/or PM4 event writes between dispatches; per-step trace is a
small, local patch to `.dec_lp`.