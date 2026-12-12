#!/usr/bin/env python3
"""F4-host qwen4 host engine (gfx1151 / Strix Halo).

Host-side driver pieces, mirroring the upstream gfx1201 host
(kernels/gfx1201/qwen4/) but keeping only what the APU bring-up needs:

  * placement.py - GTT placement plan for all tensors of both GGUF shards;
  * buffers.py   - state/activation buffer plan from qwen4_consts.inc;
  * tokenizer.py - pure-python BPE over the GGUF tokenizer metadata;
  * graph.py     - one decode step's dispatch graph (stub kernels);
  * driver.py    - CLI tying it together (plan dumps, round-trips).

GPU execution reuses the production zero-libc KFD layer in
kernels/gfx1151/kfd.asm (see engine_runner.c) and runs only on a strix
host under `flock /srv/plasm/gpu.lock`.
"""