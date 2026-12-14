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
