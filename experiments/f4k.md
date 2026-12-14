# EXPERIMENTS.md — F4-kernels (gfx1151 RMSNorm + non-GEMV decode kernels)

Experiment log for task F4-kernels (per coordinator spec change, the shared
root EXPERIMENTS.md belongs to all branches; this file is F4's own log).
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
## M2.1 — WIP: k_rmsnorm hangs on strix-2 (stage 6 = kfd_sync timeout)

- **hypothesis:** the gfx1151 port of k_hc_norm (k_rmsnorm.asm) runs and
  passes the 3 parity tests.
- **commands:** `make -C kernels/gfx1151/qwen4 kernels` (assembles, and
  `make verify` passes: 860 bytes, 0 invalid instructions); then
  `flock /srv/plasm/gpu.lock python3 -m unittest discover -s tests/gfx1151`
  and a minimal repro `/tmp/rms_repro.py` (1 group, dim 128).
- **output (real, red):** all 3 rmsnorm tests fail with
  `k_run exited 1 ... FAIL stage=...06` = kfd_sync timeout (wave hung,
  same signature as the S2 issue).  A k_smoke-equivalent stub
  (k_dbg1: desc + s_load_b256/b64 + saddr store of tid) HANGS TOO, so the
  fault is in the container/dispatch parameters, not the kernel body.
  Measured: llvm-mc gfx1151 confirms the SOP2 inline-literal bytes the
  scalar prologue uses (s_lshl_b32 0x82, s_mul_i32 0xa8, s_cmp_eq 0x80,
  s_and 0x83 — all identical to macro output).
- **conclusion (open):** bisecting.  Prime suspects: (a) `R11_S_LOAD_B64`
  sdst field — k_smoke only ever proves sdst=0, macro writes `sdst<<6`
  (16<<6) but hardware may expect `sdst>>1` for pair loads; (b) desc
  kernarg_size=40 / lds=1024 / vgprs=24 vs k_smoke's 12/0/2; (c) barrier
  flag path.  Next step: stub that mirrors k_smoke exactly (kernarg 12B,
  lds 0, vgprs 2) and widen one parameter at a time.

## M2.2 — harness pipeline brought green end-to-end (b23313b)

- **E1:** F2 smoke path PASSES on strix-2 (single/multi/long, kicks=1,1,6);
  topo `node=1 gfx=110501 cu=40 waves=1280 cwsr=19185664`.
- **E2:** the same `k_smoke.bin` through the parity harness REPRODUCED the
  hang: `KRUN-GFX1151 FAIL stage=0000000000000006` (kfd_sync timeout) with
  `rptr=0, wptr=70, sig=0, exp=1` -> fault is in the harness/dispatch path,
  not the kernel body.
- **Bug A (17cb364, negative result):** `r10` left as `MAP_SHARED` (=1)
  after `kfd_init` made `pread64` read 1 byte shifted. Fixed; did NOT fix
  the hang. Committed to keep the audit trail.
- **E4-E7 (dbg runner, `kernels/gfx1151/qwen4/dbg/`, untracked):** fixed
  `print_hex64` missing `pop r8` (SIGSEGV si_addr=0x403021); hit a ~3.5 GB
  runaway dump of `3736353433323130` (LESSON: never redirect debug output
  unbounded - always `timeout` + `head`); fixed `kfd_print_str` clobbering
  `rsi` (contract: it clobbers rsi/rdx/rax/rcx, preserves only rdi).
- **E7 ROOT CAUSE of the hang (Bug 2):** `C_KA_OFF` (0x30) and `C_KCODE_OFF`
  (0x34) are ADJACENT u32s but were read with one 8-byte load -> VA
  `0x40000000200`. Fixed with two 32-bit loads. LESSON: never load adjacent
  u32 header fields as a qword.
- **E8-E16:** dbg runner exits 0 (arena 0x1001700000, rptr=70, sig=1,
  kicks=1); `h_smoke.py` then SIGSEGV'd in its report path. `ud2` probe
  proved `print_u64` entry = 0x401000. **E16 ROOT CAUSE:** `mov rax, rbx`
  at the top of `.start` re-seeded the dividend every iteration -> infinite
  digit loop (the hard-bound `loop_count` .bss counter, capped, turned a
  mysterious SIGSEGV at 0x403fff into an obvious diagnosis; LESSON: hard-
  bound every debug loop and print its counter). Also: nasm refuses
  `resq`/`resb` in `.rodata` (`-w+error=zeroing`) - scratch counters go in
  `.bss`. objdump greps must use the SOURCE label (`.start:`), and
  `clang -emit-llvm` output is bitcode -> `grep -a`.
- **E17/E18:** clean rewrite of `print_u64`, removed the stray pre-loop
  `dec r10` (was emitting NUL), full instrumentation strip. `k_run` prints
  `KRUN TIME_NS=... NDSP=1 KRUN-GFX1151 PASS`, EXIT=0, byte-clean.
- **Committed b23313b** (k_run u32 header loads + print_u64 digit loop).
- **E19:** `h_smoke.py` fully green: `mismatches: [] count: 0`,
  `timing: {'total_ns': 13997, 'ndisp': 1}`, EXIT=0.

## M2.3 — workgroup_id_x lives in s2 on gfx1151, not S_TTMP9 (ba49a1e)

- **E20:** parity tests RUN on strix-2 via stdlib unittest (pytest absent,
  unnecessary): ssm single group ok; `test_real_hc_attn_norm_4_groups` FAIL
  (rel err 1.0); `test_q8_epilogue_matches_f32_output` FAIL (0.0667 >
  0.0253 at index 0). k_rmsnorm.bin = 1116 bytes.
- **E21:** per-group diagnosis (`/tmp/diag4.py`): `nonzero per group:
  [2048, 0, 0, 0]` - group-0 values bit-correct -> EVERY workgroup computed
  group 0.
- **E22:** traced to `S_TTMP9`: `toolchain/rdna35_gfx11.inc:43/54/55` claim
  `S_TTMP9 0x75` is `workgroup_id_x`; that is a gfx12 fact. `docs/gfx1151/
  isa-delta.md:302` had it flagged as an S5 open question.
- **E23/E24 (LLVM ground truth, clang -mcpu=gfx1151):**
  `.amdhsa_system_sgpr_workgroup_id_x 1`, `USER_SGPR: 2`, `TGID_X_EN: 1`;
  BOTH structurally different real kernels open with `s_mov_b32 s3, s2`
  before zeroing s2 -> the corrected workgroup-id register is **s2**, not
  s12 (a narrow sed block extraction had suggested s12 - LESSON: verify
  register claims over the whole file, never a sliced function block).
- **E25-E29:** descriptor verified fine: `R11_KERNEL_DESC` RSRC2=0x84 matches
  LLVM's gfx1151 descriptor; `R4_S_MOV_B32` encoding re-dumped;
  `R11_S_LOAD_B256/B128/B64` do not touch s2 (kernel uses sbase=0 ->
  s[0:1]).
- **E27/E30 (fix + measurement):** deleted `R4_S_MOV_B32 2, S_TTMP9`; the CP
  supplies workgroup_id_x in s2 at wave launch. k_rmsnorm.bin = 1112 bytes.
  Parity: 2/3 green (4-groups and ssm-single ok), Q8 epilogue still red.
  **Committed ba49a1e.**

## M2.4 — Q8_1 epilogue: R11_V_MIN/MAX_F32_E32 src0 bit[8] (cc80be3)

- **E31-E35:** gfx1201 original comparison: port structure matches
  `WAVE32_QUANT_Q8_1 4, 2, 16, 9, 20`; `q8_1_inline.inc` vs `q8_1_inline_r11.inc`
  diff shows only the documented gfx11 deltas (waitcnt, NUM->classic
  min/max, gstore saddr form). No test anywhere covers the gfx1201 Q8_1
  path -> the original was never hardware-verified; `toolchain/golden/`
  empty.
- **E36/E37 (byte-level dump, `/tmp/q8diag*.py`):** per 40-byte block
  [f32 d, f32 s, i8 qs[32]]: **d is EXACT in all 4 blocks**; **s is garbage
  AND nondeterministic run-to-run** (block0 -3.26e+34 then -3.95e+34 vs
  s_exp 6.51); **qs mostly 0/-1** with 4-9 of 32 lanes correct. Packing
  theories A (`qs[4m+j]=q[m+j]`) and B both falsified as output explanations
  (0-2/32 and 4-9/32). Nondeterminism of s => uninitialized/sync bug, not
  an encoding slip in the deterministic path.
- **E38-E42 (encoding audit):** dumped every macro invoked by the Q8 path
  verbatim from both .inc files. Conventions confirmed: `R_IMM(n)=128+n`
  inline int const, `R_NEG(n)=192+n`, `R_VSRC(v)=256+v` VGPR; **bare number
  in a VOP3 src0 field = SGPR** (hardware-proven by k_rmsnorm's f32 loop
  `R4_V_CMP_GT_U32_E32 10, 2` = dim(s10) > elem(v2)); vsrc1 (bits[16:9])
  bare = VGPR. Packing math re-verified (shift by 4 -> byte offset
  (4k+j)*4). `R4_WAVE32_SUM_F32` (llvm-mc-verified) matches the macro's
  butterfly structure - bpermute/waitcnt ordering NOT the bug.
- **E43 (llvm-mc ground truth, the smoking gun):**
  `v_max_f32_e32 v1, v10, v3` -> src0 field 0x10A (bit8=1 -> VGPR);
  `v_min_f32_e32 v12, s22, v12` -> src0 field 0x016 (bit8=0 -> SGPR).
  **src0 bit[8] is the VGPR/SGPR selector.** The macro OR'd a constant
  `0x100` into src0 (comment claimed a "constant bit" distinguishing gfx12
  NUM encodings - false; the opcode 0x0F/0x10 vs 0x15/0x16 already
distinguishes them).
- **E44 (root cause + fix):** the Q8 clamp `R11_V_MIN/MAX_F32_E32 (v_t3),
  (s_t2/s_t3), (v_t3)` (min/max vs +/-127.0f in SGPRs) therefore read
  **uninitialized v22/v23** instead of s22/s23: d stayed right (amax
  butterfly passes R_VSRC, bit8 already set), s=d*sum(q) and qs became CWSR
  garbage - exactly the measured nondeterministic s + sparse qs. Fix: pass
  src0 through with `& 0x1FF`, drop the forced bit. Golden test updated:
  VGPR cases now use R_VSRC(...), plus NEW SGPR-src0 cases pinning the
  clamp pattern (the old cases passed only because the bug made bare numbers
  match VGPR references - that is why the suite never caught it).
- **measured (strix-2, flock+timeout):** `test_rdna35_encodings` 16/16 OK;
  `test_rmsnorm_parity` **3/3 OK** (`Ran 3 tests in 0.198s`), k_rmsnorm.bin
  1112 bytes. **M2 GREEN.** Committed cc80be3.

## M2.5 — final verification (282d0cd)

- Annotated `S_TTMP9` in `toolchain/rdna35_gfx11.inc` (scratch on gfx11;
  workgroup_id_x is **s2**, CP-supplied) and closed the isa-delta S5 open
  question Q2 with the measured answer; recorded the min/max src0 defect in
  isa-delta §4.8. Docs-only commit 282d0cd.
- **Measured (strix-2, flock+timeout):** `make verify` clean (rdna.py decode
  + readelf); `python3 -m unittest discover -s tests/gfx1151` →
  **Ran 29 tests, OK**; `scripts/ci/no_skip_gate.py --package tests/gfx1151`
  → **PASS (ran=29 skipped=0 failures=0 errors=0)**.
- **M2 COMPLETE.** Commits: 17cb364, b23313b, ba49a1e, cc80be3, 7bae224,
  282d0cd.

### Process lessons (this session)

- Measure, don't reason: every split above came from a run on strix-2, not
  from reading code.
- Always dump and verify actual macro encodings (grep BOTH .inc files);
  never assume from a name.
- Nondeterministic output field => uninitialized read / sync bug.
- Hard-bound debug loops; cap all output; scratch counters in .bss.
- Golden tests can pin bugs when the test author's mental model of the
  operand convention matches the bug; cross-check conventions against
  llvm-mc AND a second hardware-proven kernel.

## M3 — QK-norm + RoPE: toolchain-gap closure (83a2adf)

### Goal
Port `k_qk_norm_rope` (gfx1201, 183 lines) to gfx1151. Two suspected
toolchain gaps had to be measured before the port could even be written.

### E50–E54 — both suspected gfx1151 gaps measured CLOSED
- **Non-zero-offset saddr globals ARE encodable on gfx1151.** llvm-mc golden:
  `global_load_b32 v3, v1, s[8:9] offset:1024` → `[00 04 52 dc 01 00 08 03]`;
  `global_store_b32 v1, v13, s[4:5] offset:128` → `[80 00 6a dc 01 0d 04 00]`.
  The internal `_R11_GLOAD_SADDR`/`_R11_GSTORE_SADDR` already accepted `off`;
  only the PUBLIC wrappers hardcoded `off=0`. No new encoding needed.
- **The whole gfx12 inline-constant family 240..248 is byte-identical on
  gfx1151** (E54): every `v_mul_f32 v9, <c>, v9` for c in 240..248 encodes the
  constant directly (src0 = 0xf0..0xf8). `R_INV2PI = 248` is legal. The value
  is 1/(2π) = 0.15915494f = **0x3E22F983** (NOT 0x3F22F983 = 2/π) — measured
  with python3 struct before promoting.
- **`R4_V_ADD_F32_LIT` "opcode 4 vs 3" bug REFUTED (E53).** Assembled
  `R4_V_ADD_F32_LIT 7, 0x358637BD, 7` with `nasm -f bin` → dw0 `0x060E0EFF`
  = exactly llvm-mc's `v_add_f32` (opcode 3). The earlier claim was a
  hand-decode error; the macros were correct. LESSON (again): never call a
  macro buggy from a hand-decode — assemble and diff against llvm-mc.
- **SGPR-src0 VOP + VOPC forms verified exact on gfx1151 (E57–E58):**
  `v_mul_f32_e32 v9, s23, v9`=`[17 12 12 10]`; `v_cvt_f32_u32_e32 v10, s22`=
  `[16 0c 14 7e]`; `v_cmp_gt_u32_e32 s27, v0`=`0x7C98001B`;
  `v_cmp_gt_u32_e32 32, v0`=`0x7C9800A0`; `v_cmp_le_u32_e32 64, v0`=
  `0x7C9600C0`. VOPC SGPR-src0 is valid on gfx1151. ⇒ every `k_qk_norm_rope`
  instruction form is now verified byte-exact vs llvm-mc gfx1151.

### nasm defaultargs (the offset-wrapper API)
nasm 3.01 uses a **hyphenated range**: `%macro NAME 3-4 0` = 3 required args,
4th optional defaulting to 0. (`%macro NAME 3 4 0` is REJECTED: "too many
default macro parameters".) Verified: `A 1,2,3`→%4=0, `A 1,2,3,99`→%4=99.
Chosen over a separate `_OFF` macro because it keeps the 3-operand call sites
(k_rmsnorm, golden tests) byte-identical with one macro name.

### Changes (commit 83a2adf)
- `toolchain/rdna35_gfx11.inc`: added `R_F05..R_INV2PI` (240..248) %defines;
  `R11_GLOBAL_LOAD_SADDR_B32` / `R11_GLOBAL_STORE_SADDR_B32` → `3-4 0`
  (optional byte offset forwarded to the internal macro).
- `tests/gfx1151/test_rdna35_encodings.py`: +`test_inline_float_constants`
  (10 cases), +`test_v_f32_lit` (5 cases), +offset saddr cases in
  `test_global_saddr_form` (load off=1024/0/-16, store off=128/0). Both new
  macro families previously had ZERO golden coverage.

### Measured (strix-2)
- `python3 -m unittest tests.gfx1151.test_rdna35_encodings` → **Ran 18, OK**
  (was 16; +2).
- Full package `unittest discover -s tests/gfx1151` → **Ran 31 tests, OK**.
- `scripts/ci/no_skip_gate.py --package tests/gfx1151` → **PASS (ran=31
  skipped=0 failures=0 errors=0)**.
- `make -C kernels/gfx1151/qwen4 kernels` clean; `k_rmsnorm.bin` UNCHANGED
  (1112 B) — 3-arg saddr macros are backward-compatible.

## M3 — QK-norm + RoPE: kernel port GREEN (k_qk_norm_rope)

Ported `kernels/gfx1201/qwen4/kernels/k_qk_norm_rope.asm` (183 lines) to
`kernels/gfx1151/qwen4/kernels/k_qk_norm_rope.asm`. Blob = **816 bytes**,
assembles clean under `nasm -Wall -Werror`.

### Port method (measured, not assumed)
- **E88**: awk-extracted all 34 shared `R4_*` body macros from BOTH
  `rdna4_gfx12.inc` and `rdna35_gfx11.inc` → **0 differing/missing**. The port
  is therefore a pure mechanical rename; no per-instruction re-verification.
- **E89**: `R4_S_LOAD_B256/B128` and the gfx12 `s_load`/global macros carry the
  same 3/4-operand ordering as the gfx11 `R11_*` targets → operands unchanged.
- **E69/E70**: gfx12-vs-gfx11 global saddr operand semantics identical (both take
  the first register of the SGPR pair; `offset:1024`/`offset:128` fit gfx11's
  13-bit signed field), cross-checked with llvm-mc gfx1201.

### Rename map applied (all verified present in rdna35_gfx11.inc)
- `%include rdna4_gfx12.inc` → `rdna35_gfx11.inc`; `RDNA4_KERNEL_DESC` → `R11_KERNEL_DESC`.
- **Dropped `R4_S_MOV_B32 2, S_TTMP9`** — on gfx1151 `s2` already holds
  `workgroup_id_x` (USER_SGPR=2, TGID_X_EN=1); gfx11's ttmp9 is scratch.
- `R4_S_WAIT_KMCNT`/`R4_S_WAIT_DSCNT` → `R11_S_WAITCNT_LGKM` (gfx11 folds K/MC/DS
  into lgkmcnt); `R4_S_WAIT_LOADCNT` → `R11_S_WAITCNT_VM`.
- `R4_GLOBAL_{LOAD,STORE}_B32` → `R11_GLOBAL_{LOAD,STORE}_SADDR_B32` (4th `off`
  operand from `83a2adf`); `R4_S_BARRIER` → `R11_S_BARRIER`;
  `R4_S_LOAD_B256/B128` → `R11_S_LOAD_B256/B128`.

### Verification of the rename (local, no GPU)
Normalized both files (strip comments, collapse ws) and applied the rename map to
the original: **127 instruction lines each, diff = only the `%include` line**.
⇒ the port is byte-identical to the gfx1201 original modulo the verified renames.

### Kernel structure (faithful to the original)
18 workgroups (tgid 0..15 Q heads, 16..17 KV heads), 256 threads/wg. Shared
`.do_norm_rope`: 256-thread LDS tree reduction (s27 128→1, `v_cmp_gt_u32`
exec-masked), rsqrt via `v_mul_f32_lit 1/256` + `v_add_f32_lit 1e-6` +
`v_rsq_f32`, **second barrier** ("all waves must read LDS[0] before wave 0
overwrites LDS[0]"), normed[d] round-tripped through LDS so threads 0..31 read the
RoPE pair (d, d+32) at `ds_read offset:128`. Partial NeoX RoPE on dims 0..63:
`angle = pos * exp2((-d/32)*log2_theta)`, `× R_INV2PI` → turns, `v_cos/v_sin`,
`y0 = x0*cos - x1*sin`, `y1 = x0*sin + x1*cos` stored at offsets 0 / 128. Threads
64..255 pass normed[d] through untouched.

### Measured result (strix-2, flock + timeout)
- `k_qk_norm_rope.bin` = **816 bytes**, clean assemble.
- `python3 -m unittest tests.gfx1151.test_qk_norm_rope_parity -v` →
  **Ran 3 tests, OK** (FIRST-RUN GREEN):
  - `test_gate_and_v_are_exact_f32_copies` (bit-exact gate/V copies) ok
  - `test_pos0_rope_is_identity` (norm + gate split + cache store + indexing) ok
  - `test_pos5_real_rope` (real cos/sin RoPE path) ok
- Full package `discover -s tests/gfx1151` → **Ran 34 tests, OK**.
- `no_skip_gate.py --package tests/gfx1151` → **ran=34 skipped=0 failures=0
  errors=0 / PASS (0 skips)**.
- `k_rmsnorm.bin` UNCHANGED at 1112 bytes.

### Process lesson
Do NOT reconstruct a kernel body from memory/headers — the first draft (written
from the header + prologue alone) was substantially wrong (the real kernel uses a
shared `.do_norm_rope`, an LDS round-trip for the RoPE pair, and a second
barrier). Reading the original verbatim in bounded `sed` chunks before porting is
the only safe path.

## M0 (resume #2, dispatch ctx_68411a367f54) — merge integration, suite green, PR

- **E55:** `git merge origin/gfx1151-integration` (head `b8909d3`, F4-host #46)
  into `radhakrisri/f4-kernels` @ `72155dc` — CLEAN, no conflicts (merge commit
  `73ae2d5`). The 17cb364 k_run pread fix and k_run/run_case code are untouched.
- **E56:** deleted untracked scratch `kernels/gfx1151/qwen4/dbg/` (single file
  `k_dbg_run.asm`, header says "SCRATCH instrumented runner (untracked, not for
  merge)"; nothing needed it — all its findings were logged in M2.1–M2.3).
- **E57 (strix-2):** `python3 -m unittest discover -s tests` before building
  kernels → Ran 287, OK (skipped=6): the gfx1151 parity classes skip when
  `k_run`/`*.bin` are absent.
- **E58 (strix-2):** `make -C kernels/gfx1151/qwen4 all` then `make ... kernels`
  (nasm 3.01) → k_run + k_rmsnorm.bin + k_qk_norm_rope.bin built.
- **E59 (strix-2):** full suite `flock /srv/plasm/gpu.lock timeout 900
  python3 -m unittest discover -s tests` → **Ran 293 tests, OK
  (skipped=4)** — the 4 skips are outside tests/gfx1151.
- **E60 (strix-2):** `python3 scripts/ci/no_skip_gate.py --package tests/gfx1151`
  → **ran=58 skipped=0 failures=0 errors=0 / PASS (0 skips)**.
- **E61 (strix-2):** CI `offline` job failed: Makefile `verify` passed BOTH
  kernel bins to `rdna.py`, which takes ONE positional (`rdna.py: error:
  unrecognized arguments: build/k_rmsnorm.bin`). Latent since the second
  kernel landed; F4-host's `verify` step just exposed it. Fixed with a `for b
  in $(KERN_BIN)` loop; `PATH=/opt/rocm/llvm/bin:$PATH make -C
  kernels/gfx1151/qwen4 verify` → 3x "RDNA VERIFY PASS" (k_rmsnorm,
  k_qk_norm_rope, k_touch) + k_run/stub_runner readelf checks clean.
- **E62:** CI `offline` no-skip gate failed on the two parity classes: they
  skip when `/srv/plasm/models` is absent (hosted runner has no model dir).
  Coordinator decision: hardware tests (model and/or /dev/kfd) live in
  `tests/gfx1151_hw/`, gated by the CI **gpu** job; offline keeps the strict
  gate on `tests/gfx1151`. `git mv` both parity tests there (+`__init__.py`;
  `parents[2]` REPO_ROOT import still valid), doc reference updated in
  `docs/gfx1151/isa-delta.md`. strix-2: gate `tests/gfx1151` → ran=52
  skipped=0 PASS; gate `tests/gfx1151_hw` under flock → ran=6 skipped=0 PASS.
  ci.yml change is owned by F3 (PR #37), cherry-pick pending.
- **E63:** cherry-picked F3's CI commit `b738ea9` (gpu job now runs
  `no_skip_gate.py --package tests/gfx1151_hw` under flock with
  `PLASM_MODEL_DIR=/srv/plasm/models/qwen4-35b-a3b`); dropped its F3-owned
  files (`experiments/f3.md`, `test_gemv_q8_parity.py` — they land via #37).
  strix-2, exact CI recipe: `make -C kernels/gfx1151/qwen4 all kernels` +
  gate → **ran=6 skipped=0 failures=0 errors=0 / PASS**.

## M1 (branch radhakrisri/f4-gdn, stacked on f4-kernels 852ccf8) — GDN reference + RED k_delta128 test

- **E64:** merged origin/radhakrisri/f4-kernels (852ccf8, coordinator's F3
  merge resolution, RSRC1 0xE0AF0000) into the new stacked branch
  `radhakrisri/f4-gdn`. strix-2 gfx1151_hw gate after rebuild: rmsnorm +
  qk_norm_rope parity still GREEN with the new RSRC1 — but
  `Model.find` now returns a Tensor (F3 API), so the two `[1]` subscripts in
  test_rmsnorm_parity errored; fixed (b6b7f9c on f4-kernels, cherry-picked
  here). Gate: ran=8 skipped=0 PASS.
- **E65:** `ref.ref_gdn_step` added to kernels/gfx1151/qwen4/parity/ref.py —
  full 128x128 GDN step (decay g=exp(ssm_a*softplus(alpha+dt_bias)),
  b=sigmoid(beta), kv_mem, rank-1 update, qn readout, RMSNorm*sigmoid(z)
  epilogue), f64, mirroring the gfx1201 k_delta128 contract and the S=0
  math of gfx1201 verify_unit.py section 5.
- **E66 (red/green, local):** tests/gfx1151/test_gdn_ref.py — S=0 case vs
  verbatim verify_unit.py transcription: first run RED on the hand-computed
  test only (assumed kn[0]=1; actual 1/sqrt(1+eps), 1.5e-8 off) -> fixed the
  closed form -> 2/2 OK.
- **E67 (RED, strix-2):** tests/gfx1151_hw/test_delta128_parity.py (2 tests:
  zero-state + random-state, all 32 heads, real blk.0.ssm_norm.weight) ->
  `AssertionError: k_delta128.bin not built` — committed red per TDD.

## M2 — toolchain gap: DPP + VOPD macros (branch radhakrisri/f4-gdn)

- **E68 (probe, strix-2, llvm-mc 24.0.0git gfx1151):** inventory of the six
  gfx12 macros with no gfx11.inc equivalent:
  - `v_mov_b32_dpp` — SUPPORTED; `row_shr:1` -> `fa 02 .. 7e 10 11 01 ff`
    (ctrl 0x0111), `quad_perm:[1,0,3,2]` -> ctrl 0x00B1,
    `quad_perm:[2,3,0,1]` -> 0x004E, `row_xmask:4` -> 0x0164,
    `row_xmask:8` -> 0x0168. Byte-identical to the gfx12 macro formula.
  - `v_min/max_num_f32_e32` — ABSENT on gfx1151 (llvm-mc: "instruction not
    supported"); port maps NUM -> classic `R11_V_MIN/MAX_F32_E32` (already
    golden-pinned; isa-delta 4.8 NaN-semantics note applies).
  - `v_dual_mul_f32` / `v_dual_fmac_f32` (VOPD) — SUPPORTED but llvm-mc
    syntax is `v_dual_mul_f32 vX, s0, s1 :: v_dual_mul_f32 vY, s0, s1`
    (mnemonic repeated after `::`); 6-scalar-operand form is rejected.
    Encodings identical gfx1201 vs gfx1151 for the same operands.
- **E69 (finding):** VOPD src0 bit[8] = VGPR/SGPR selector (same convention
  as R11_V_MIN/MAX; srcX1/srcY1 are plain 8-bit). Macro bytes with
  R_VSRC operands match llvm-mc exactly, e.g.
  `(0, R_VSRC(2), 3, 1, R_VSRC(5), 6)` -> `02 07 c6 c8 05 0d 00 00`.
- **E70 (PORTING HAZARD):** llvm-mc gfx1151 rejects
  `v_dual_* v12, v7, v12 :: v_dual_* v13, v7, v13` — "src0 operands must
  use different VGPR banks" — while gfx1201's llvm-mc ACCEPTS it. gfx1201
  `k_delta128_b4_fast.asm` uses src0=v7 in both halves at 2 call sites;
  the gfx1151 port must move srcY0 to a different bank (or HW behaviour
  must be verified on-device; assembler rejects the same-bank form).
- **E71 (GREEN, strix-2):** added `R11_V_MOV_B32_DPP`, `R11_V_DUAL_MUL_F32`,
  `R11_V_DUAL_FMAC_F32` to toolchain/rdna35_gfx11.inc + 3 golden test
  methods (5+3+3 cases, ctrl-0x0000 pinned as literal — llvm-mc has no
  modifier name for row_shr:0) ->
  `LLVM_MC=... python3 -m unittest tests.gfx1151.test_rdna35_encodings`
  **Ran 24 tests OK**; no-skip gate tests/gfx1151: **ran=60 skipped=0 PASS**.

## M3 — k_delta128 port (branch radhakrisri/f4-gdn)

- **E72 (source inconsistency + arbiter):** gfx1201 k_delta128.asm header
  documents `gdn_out float[4096]` but its epilogue fuses WAVE32_QUANT_Q8_1
  (5120B Q8_1), and verify_unit.py compares raw f32 - mutually
  inconsistent, so verify_unit demonstrably does not gate this kernel.
  Second conflict: verify_unit uses `hk = hv >> 1`, kernel uses `hk = hv & 15`.
  Coordinator checked llama.cpp (pinned eval-qwen-llama container,
  ggml-cpu/ops.cpp ggml_compute_forward_gated_delta_net: `iq1 = iv1 % neq1`):
  **hv % H_k wins**. Port keeps the shipped Q8_1 epilogue; parity test
  dequantizes; ref.gdn_k_head_map(32, 16) + a pinning unit test now encode
  the mapping. Rule going forward: llama.cpp/ggml arbitrates ref-vs-kernel.
- **E73 (port, GREEN build):** kernels/gfx1151/qwen4/kernels/k_delta128.asm
  - s_wait_kmcnt/dscnt -> R11_S_WAITCNT_LGKM, loadcnt -> _VM, combined ->
    _VMLGKM; R4_S_BARRIER -> R11_S_BARRIER; R4_GLOBAL_*_B32 ->
    R11_GLOBAL_*_SADDR_B32; dropped `s_mov s2, s_ttmp9` (gfx1151 CP puts
    workgroup id in s2, k_rmsnorm convention).
  - **13-bit MUBUF offset limit:** the gfx12 `+8192` K load does not fit
    the gfx11 MUBUF 13-bit signed offset (_R11_GLOAD_SADDR masks &0x1FFF,
    silently truncating 8192 -> 0); fixed with a second SGPR pointer
    s[22:23] = q_ptr + 8192 (s22/s23 dead after the q load). All other
    offsets (512/1024/1536) fit.
  - nasm -Wall -Werror clean; build/k_delta128.bin 1896 B.
- **E74 (parity GREEN):** first hw failures were TEST bugs, not kernel
  bugs: (1) `bytearray(state)` on f64 list -> `container.f32_array`;
  (2) k_ptr rebuild initially added 8192 to qkv instead of q_ptr (dropped
  hk*512) - real kernel bug, fixed; (3) test dequantized the host-side
  zeroed buffer instead of returned `outs[0]`. After fixes: state parity
  max abs err **4.4e-8**, out Q8_1-normalized err **0.33** (= 0.5 LSB of
  the block scale, exactly the quantization floor) on ALL 32 heads.
  `no_skip_gate.py --package tests/gfx1151_hw`: ran=10 skipped=0 PASS.
- **E75 (MUBUF offset guard, coordinator directive 1):** llvm-mc gfx1151
  confirms the MUBUF offset field is 13-bit signed (offset:4095/-4096
  encode; 4096/-4097 -> "expected a 13-bit signed offset"). The four R11
  primitives (_R11_GLOAD/_R11_GSTORE/_R11_GLOAD_SADDR/_R11_GSTORE_SADDR)
  now %error at assemble time outside -4096..4095 instead of silently
  masking &0x1FFF (the E73 truncation). New TestR11MUBUFOffsetGuard:
  boundary offsets assemble, 4096/8192/-4097 fail with the guard message
  on load-SADDR, store-SADDR, and classic-load forms. 26 tests OK;
  no-skip gate ran=63 PASS; all 5 kernels still build (the "5 errors"
  scare was `-Werror` in the echoed nasm command line). Note: the first
  draft of the test inverted the helper contract (assertRaises around a
  helper that already raises on unexpected success) - fixed to call the
  helper directly and assert on its stderr.
- **E76 (Q8_1 epilogue vs ggml, coordinator directive 2):** pinned
  eval-qwen-llama container (podman on strix-2, --entrypoint sh)
  quantize_row_q8_1_ref (ggml/src/ggml-quants.c:299): d = amax/127,
  id = d?1/d:0, qs = roundf(v*id), s = sum(qs)*d, block = 36 B with f16
  d/s (ggml-common.h:258-269, QK8_1=32, s comment "d * sum(qs[i])").
  WAVE32_QUANT_Q8_1 matches on semantics (d = amax*(1/127) f32,
  inv_d = 127/amax gated on amax>0, q = clamp(rndne(v*inv_d), +-127),
  s = d*sum(q)). Deviations are deliberate plasm conventions: 40-byte
  blocks with f32 d/s (k_gemv_q8 consumes the 40-byte stride,
  R_IMM(40) at k_gemv_q8.asm:81) and an explicit clamp. The GEMV dot
  consumes d*qs only (dequant_x_q8_1 ignores s), so no representation
  difference changes GEMV results within plasm. Cited in ref.py.
- **E77 (PR #49 CI):** merge of origin/gfx1151-integration into f4-gdn
  resolved cleanly (ref.py/f4k.md: keep-ours; inc/test auto-merged as
  union incl. F3 RSRC1 0xE0AF0000). First gpu-job run failed
  ran=10 failures=1 in ~1.2 s with the failing name swallowed by
  no_skip_gate.py; identical tree re-verified twice on strix-2 (working
  dir + fresh checkout, 10/10 OK) and a --failed CI rerun was fully
  green -> transient (GPU contention window), not a code defect.
  PR #49 green: offline + gpu + ci-ok pass.

## M1 (dispatch ctx_bd854c60200f, branch radhakrisri/f4-b4fast) — b4_fast output-format answer + RED parity test

- **E78 (open question ANSWERED — b4_fast output format is FLOAT, not Q8_1):**
  the dispatch notes asked whether `k_delta128_b4_fast` has a fused Q8_1
  epilogue or emits float.  Read of the gfx1201 source settles it: **float
  (pre-norm) + 4 state checkpoints; the Q8_1 comes from a separate kernel.**
  Source lines:
  - `kernels/gfx1201/qwen4/kernels/k_delta128_b4_fast.asm:14-15` —
    `+0x08: u64 qkv_conv_base (stride 32768B per token; pre-norm out[t,hv,j]
    written in-place over v at +16384+hv*512+j*4)`;
  - same file `:22-25` — `+0x40..+0x58: S_out[0..3] (post-t0..t3 state)`;
  - `:264` — `Pass B: S[r] += k_norm[i] * delta; store S_out[t] (b128);
    out += S[r] * q_norm[i]`, stored at `:288`
    (`R4_GLOBAL_STORE_B128 1, (32+_r*4), 44, (_r*512)` = S_out) and `:300`
    (`R4_GLOBAL_STORE_B128 3, 24, 34, 0` = pre-norm out over v);
  - the Q8_1 is `kernels/gfx1201/qwen4/kernels/k_gdn_norm_gate_q8.asm:6-7` —
    `y[j] = RMSNorm(out, ssm_norm)[j] * sigmoid(z[t, hv, j])` and quantizes
    `4x32 floats -> Q8_1 at gdn_out_q8_base + t*5120`.
  Consequence: the b4_fast parity test expects pre-norm f32 output + 4
  `S_out` checkpoints, and pins `gdn_out` untouched (epilogue writes it).
- **E79 (register-usage question settled by grep — epilogue is v16..v27,
  NOT v32..v35):** `k_gdn_norm_gate_q8.asm:96-102` calls
  `WAVE32_QUANT_Q8_1 2, 15, 4, 16, 38` → `_vt=16` uses **v16..v27** (12
  temps) and `_st=38` uses **s38..s43** (6 temps); with v0..v15 live
  (lane/gid/y), max VGPR = v27, so the original `RDNA4_KERNEL_DESC 256, 96,
  0, 32, 0, 0x80` (`:16`) **is correct** — no desc bump needed on gfx1151.
  (b4_fast itself: 96 VGPRs per its header `:10`; WAVE32's 6 SGPRs must
  stay even-aligned per `q8_1_inline_r11.inc`.)
- **E80 (RED test written):** `tests/gfx1151_hw/test_delta128_b4_fast_parity.py`
  — 12-segment 96B-kernarg case (gdn_out 4x5120B, qkv 4x8192 f32, z
  4x12288 f32, ba 4x64 f32, S_in + 4x S_out 32*128*128 f32 each, dt_bias,
  ssm_a, real `blk.0.ssm_norm.weight`), `grid_x=8192, block_x=32, lds=0`;
  threads `ref.ref_gdn_step_prenorm` (new, f64) over 4 tokens x 32 heads and
  checks S_out[0..3] + in-place pre-norm out (abs tol 1e-4) + gdn_out stays
  zero.  `ref.py` refactor: `ref_gdn_step` now calls the new
  `ref_gdn_step_prenorm` (steps 1-4) + norm/gate (step 5) — semantics
  identical; offline check `python3 -m unittest tests.gfx1151.test_gdn_ref`
  → **Ran 3 tests, OK** (workstation).  RED run on strix-2 (kernel bin
  absent → loud AssertionError) appended below after execution.
- **E80b (RED verified, strix-2):** rsync to `~/work/ctx_bd854c60200f`,
  `make -C kernels/gfx1151/qwen4 all` (k_run built), then
  `python3 -m unittest tests.gfx1151_hw.test_delta128_b4_fast_parity -v`:
  ```
  AssertionError: k_delta128_b4_fast.bin not built
    (/home/rks/work/ctx_bd854c60200f/kernels/gfx1151/qwen4/build/
    k_delta128_b4_fast.bin); run make -C kernels/gfx1151/qwen4 kernels
  Ran 0 tests in 0.000s
  FAILED (errors=1)
  ```
  Loud red (not a skip).  Commits fa99d90 + fba6324.  M1 DONE.
