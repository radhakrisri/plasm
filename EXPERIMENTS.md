# EXPERIMENTS.md — F4-kernels (gfx1151 RMSNorm + non-GEMV decode kernels)

One entry per thing verified by running it: hypothesis → command → real
output (red first, then green) → conclusion. Host: **strix-2** unless stated.
All GPU work under `flock /srv/plasm/gpu.lock`. Remote workdir:
`~/work/ctx_7e5f5f517866`.

---

## M0.1 — merge integration + harness self-test after F0.6 hooks landed

- **hypothesis:** merging `origin/gfx1151-integration` (F0.6 guardrails,
  no-skip gate, spec template; latest = `15da29c`) into
  `radhakrisri/f4-kernels` @ `a994b92` is trivial, and the F3 parity harness
  still self-tests and passes its offline tests on strix-2.
- **command:**
  ```
  git fetch origin && git merge origin/gfx1151-integration   # -> 74512d1
  rsync -a --delete --exclude .git --exclude build ./ strix-2:~/work/ctx_7e5f5f517866/
  ssh strix-2 'cd ~/work/ctx_7e5f5f517866 && make -C kernels/gfx1151/qwen4 all'
  ssh strix-2 'cd ~/work/ctx_7e5f5f517866 && flock /srv/plasm/gpu.lock \
    python3 -m kernels.gfx1151.qwen4.parity.run_case --selftest'
  ```
- **output (real):** merge clean (no conflicts); `k_run` built;
  `selftest OK`. `python3 -m unittest discover -s tests/gfx1151` on strix-2:
  all pre-existing tests pass (see M1.1 output for the full count).
- **conclusion:** M0 done. Harness (incl. the u64 GGUF-dims fix `a994b92`)
  is healthy on strix-2 post-merge.

## M0.2 — take F3's R11_KERNEL_DESC + saddr-form globals instead of writing a second one

- **hypothesis:** F3's toolchain commit `a941ac5` (on
  `origin/radhakrisri/f3-gemv-moe`, not yet in integration) adds exactly the
  pieces the RMSNorm port needs: `R11_KERNEL_DESC` (64-byte HSA descriptor,
  layout proven by hardware-verified k_smoke) and
  `R11_GLOBAL_{LOAD,STORE}_*_SADDR` (classic MUBUF saddr form, the form
  k_smoke's hardware-verified store uses). Cherry-picking it avoids a second
  descriptor definition.
- **command:** `git cherry-pick a941ac5` → `d57c8fd`; then on strix-2:
  `python3 -m unittest discover -s tests/gfx1151 -v` (includes F3's new
  golden tests `test_global_saddr_form`,
  `test_global_store_saddr_b32_matches_k_smoke_hardware_bytes`).
- **output (real):** cherry-pick applied clean. Golden tests pass on strix-2
  against ROCm LLVM (see M1.1: 26 tests, only failure is the not-yet-built
  k_rmsnorm.bin).
- **conclusion:** taken from F3's branch per the task rule ("take it from
  integration or F3's branch rather than writing a second one, and say so").
  If F3's PR lands first, this cherry-pick merges as identical content.

## M1.1 — RED: test_rmsnorm_parity.py fails because k_rmsnorm.bin does not exist

- **hypothesis:** the new parity test (real `blk.0.hc_attn_norm.weight`
  F32[8192] as 4x2048 grouped RMSNorm, real `blk.0.ssm_norm.weight` F32[128],
  fused-Q8_1 epilogue check) fails loudly — not skips — while the kernel is
  missing.
- **command:**
  ```
  rsync -a --delete --exclude .git --exclude build ./ strix-2:~/work/ctx_7e5f5f517866/
  ssh strix-2 'cd ~/work/ctx_7e5f5f517866 && flock /srv/plasm/gpu.lock \
    python3 -m unittest discover -s tests/gfx1151 -v'
  ```
- **output (real, red):**
  ```
  setUpClass (test_rmsnorm_parity.TestRmsnormParity) ... ERROR
  AssertionError: k_rmsnorm.bin not built
    (/home/rks/work/ctx_7e5f5f517866/kernels/gfx1151/qwen4/build/k_rmsnorm.bin)
  Ran 26 tests in 0.522s
  FAILED (errors=1)
  ```
  All 25 pre-existing tests (encodings goldens, parity-harness offline,
  F3 saddr goldens) pass.
- **conclusion:** RED committed. M2 must make these 3 tests green.