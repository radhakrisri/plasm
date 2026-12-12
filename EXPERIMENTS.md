# EXPERIMENTS.md — F4-host verification log

One entry per thing verified **by running it**: hypothesis → exact command →
real output (red first, then green) → conclusion. Hosts: workstation
(offline tests) and **strix-2** (GPU / real model, always under
`flock /srv/plasm/gpu.lock`).

---

## E1 — M1 placement plan: red (test fails before implementation)

**Hypothesis:** a placement planner over the two UD-Q4_K_M shards can give
every tensor a 256-B-aligned GTT offset with arena total == summed aligned
tensor bytes. The test must fail first because `engine/placement.py` does
not exist yet.

**Command (workstation):**

    python3 -m unittest tests.gfx1151.test_qwen4_engine -v

**Output (red):**

    $ python3 -m unittest tests.gfx1151.test_qwen4_engine -v
    ...
    ModuleNotFoundError: No module named 'kernels.gfx1151.qwen4.engine'
    ...
    Ran 4 tests in 0.002s
    FAILED (errors=4)

**Conclusion:** test harness imports the (not-yet-existing) engine package
and fails for the right reason. Implementation next; green output appended
below once it passes.