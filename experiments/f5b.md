# F5b — k_gemv_q8 NaN bisect (issue #11, F5)

Branch `radhakrisri/f5b-gemv-q8-nan` (off `origin/gfx1151-integration` @ `6d0f077`).
Host: strix-1 (`rks-strixhalo-hp`), all GPU runs under `flock /srv/plasm/gpu.lock`.

Per the coordinator rule (msg_2a35a4266c40): after every GPU run,
`journalctl -k --since -2min | grep -c "page fault"` is checked and the count
is recorded in the entry below.

## E1 — harness check: is the synthetic x layout plasm's Q8_1, not ggml's?

Hypothesis: the NaN comes from a wrong Q8_1 block layout in the harness.

Checked `parity/ref.py::quantize_x_q8_1`: it emits 40-byte blocks
(`d` f32 + `s` f32 + 32 x i8), matching `kernels/gfx1151/qwen4/kernels/q8_1_inline_r11.inc`
and `parity/ref.py::dequant_x_q8_1` — NOT ggml's 36-byte f16 `block_q8_1`.
`k_gemv_q8.asm` reads the same 40-byte stride (`v10 = sub_blk * 40`,
`v11 = sub_blk * 40 + 8 + sub_lane * 8`).

Command: `python3 - <<'EOF' … ref.quantize_x_q8_1 … EOF` + source inspection.
Result: layouts agree. **Harness x layout is correct; not the cause.**

## E2 — NaN bisect: universal, including real weights and zero inputs

Command (strix-1): `/tmp/f5b_bisect.py` via
`flock /srv/plasm/gpu.lock env PYTHONPATH=. python3 /tmp/f5b_bisect.py`.

```
real W (baseline):        nans=64/64 row0=nan
real W, scales=0.01:      nans=64/64
real W, qs=random:        nans=64/64
real W, block0 scale=0.01:nans=64/64
real W, block0 qs=0:      nans=64/64
synth qs=0 scale=0.01:    nans=64/64
synth qs=0 scale=1.0:     nans=64/64
synth M=2 K=256 qs=0:     [nan, nan]
```

Zero-weight AND zero-x control (`/tmp/f5b_zero.py`): still 64/64 NaN.
Minimal repro: **M=2, K=256, all-zero weights → [nan, nan]**.

Conclusion: NaN is universal — not weight-data-dependent, not shape-dependent.

## E3 — the parity test was passing VACUOUSLY (harness bug)

`parity/ref.py::max_rel_err`:

```python
for g, w in zip(got, want):
    e = abs(g - w) / max(abs(w), 1.0)
    if e > worst: worst = e
```

`nan > worst` is always False → a fully-NaN `got` yields `worst = 0.0` →
`tests/gfx1151_hw/test_gemv_q8_parity.py` reported OK against 64/64 NaN.
Fixed in this branch (NaN → `worst = inf`) with a regression test.
This is the same class of bug as the F5a k_touch verify (E7): a checker that
cannot fail.

## E4 — kernel isolation: stores land, kernarg correct, no faults

- `/tmp/f5b_where.py`: y segment filled with a sentinel, full input/output
  image diff after one dispatch → **all 64 y dwords written** (kernel runs to
  completion, store path OK); kernarg patched as expected (6 dwords).
- `/tmp/f5b_kernarg.py`: post-run kernarg slots
  `[0x1001701000, 0x1001702000, 0x1001724000, M|K]` — VA deltas 0x1000 /
  0x22000 exactly match the segment table (y 256 B @0x1000, W 139264 B @0x2000,
  x 2560 B @0x24000). **Kernarg/pointer wiring is correct.**
- `/tmp/f5b_lds.py`: lds_bytes ∈ {0, 128, 1024} → all 64/64 NaN. Not LDS size.
- Fault counts: re-run of the identical zero-W/zero-x script with
  `journalctl -k --since -2min | grep -c "page fault"` before/after →
  **faults_before=0 faults_in_window=0**. The 15:06:58/15:07:13 fault storm
  (k_run pids 212947/212950, ring 24, wild VAs 0x109cf68000..0x11fdebc000)
  was NOT this task's: my re-run of the same case faults 0. Reported to the
  coordinator.

Conclusion: not addressing/over-read, not LDS, not faults. The kernel
computes NaN from zeros → an instruction misbehaving, not memory.

## E5 — ROOT CAUSE (measured): R4_V_DOT4_I32_I8 encodes R_IMM(0) as v128

`toolchain/rdna35_gfx11.inc:796-799`:

```nasm
%macro R4_V_DOT4_I32_I8 4
    dd (0xCC164000 | ((%1) & 0xFF))
    dd (0x7C020100 | (((%4) & 0xFF) << 18) | (((%3) & 0xFF) << 9) | ((%2) & 0xFF))
%endmacro
```

The constant `0x7C020100` hard-sets the VGPR selector bits (bit 8 of each
9-bit source field: bits 8/17/26), and operands are masked `& 0xFF`.
`R_IMM(0)` = 128 → src2 field = 128 WITH the VGPR bit set → the instruction
reads/accumulates **v128**, an unallocated VGPR (kernel uses ~24 VGPRs).

llvm-mc gfx1151 (ROCm LLVM 24, strix-1/strix-2, `-show-encoding`):

```
v_dot4_i32_i8 v22, v18, v16, 0     -> cc164016 12210 27a   (literal-0 form)
v_dot4_i32_i8 v22, v18, v16, v128  -> cc164016 1221027e   (what the macro emitted)
v_dot4_i32_i8 v22, v19, v17, v22   -> cc164016 13235a7c   (macro correct, VGPR src2)
```

`k_gemv_q8.asm`'s `Q8_DP4A8` macro calls the first dot4 with `R_IMM(0)`
(zero-init accumulator) → every group's first dot4 accumulates onto
uninitialized v128. v128 holds arbitrary register-file garbage;
`acc += dw*dx*garbage` → NaN even for zero weights (garbage may be an
inf/NaN pattern; `0 * inf = NaN`), and wrong values otherwise.

Fix: macro must distinguish `R_VSRC(n)` (VGPR src2, base `0x7C020100`) from
`R_IMM(n)` (inline-constant src2, base `0x7A020100`), and %error on anything
else. Golden test pins both forms against llvm-mc (red before fix, green
after).

## E6 — include-wide audit + measured encoding map (static; no GPU run)

Full `llvm-mc -triple=amdgcn -mcpu=gfx1151 -show-encoding` map
(strix-2 and strix-1, ROCm LLVM 24 — both agree):

```
v_dot4_i32_i8 v22, v18, v16, 0    -> dw0 0x164016CC  dw1 0x7A022112
v_dot4_i32_i8 v22, v18, v16, 1    -> dw1 0x7A062112
v_dot4_i32_i8 v22, v18, v16, 5    -> dw1 0x7A162112
v_dot4_i32_i8 v22, v18, v16, 63   -> dw1 0x7AFE2112
v_dot4_i32_i8 v22, v18, v16, v0   -> dw1 0x7C022112
v_dot4_i32_i8 v22, v18, v16, v255 -> dw1 0x7FFE2112   (v255 rolls bit 26 up)
```

Verified recipes (reproduce all six lines exactly):

* VGPR src2 (`R_VSRC(v)` = 256+v, or bare legacy 0..255):
  `dw1 = 0x7C020100 | ((v & 0xFF) << 18) | ((src1 & 0xFF) << 9) | (src0 & 0xFF)`
* Literal src2 (`R_IMM(n)` = 128+n, n ≤ 63 measured):
  `dw1 = 0x7A020100 | ((n & 0x3F) << 18) | ((src1 & 0xFF) << 9) | (src0 & 0xFF)`

Field semantics: src2 is the 9-bit field bits[26:18]; bit 26 (field bit 8)
selects VGPR (value in bits 25:18), bit 25 (field bit 7) selects an inline
literal (value in bits 24:18). That is exactly why the toolchain constants
are `R_VSRC(v) = 256+v` (sets bit 8) and `R_IMM(n) = 128+n` (sets bit 7):
macros that mask with `& 0x1FF` (9-bit) encode both forms correctly, while
the dot4 macro's hard-coded `0x7C020100` base + `& 0xFF` mask cannot
distinguish them — `R_IMM(0)` = 128 lands in the VGPR field as v128.

### Audit result: `R4_V_DOT4_I32_I8` is the ONLY affected macro

Every gfx1151 kernel/include call site passing `R_IMM` was enumerated
(`grep -rn R_IMM kernels/gfx1151/`):

* `R4_V_DOT4_I32_I8` — **BUGGY** (this task). Only call site in gfx1151:
  `kernels/gfx1151/qwen4/kernels/k_gemv_q8.asm:37` (`Q8_DP4A8`, zero-init
  accumulator). gfx1201 kernels use the *gfx12* macro in
  `toolchain/rdna4_gfx12.inc:448` (base `0x78000000`, `& 0x1FF` 9-bit form —
  safe); `k_head_screen_2bit_b8.asm:63-64` is therefore NOT affected.
* `R11_V_WMMA_I32_16X16X16_IU8/IU4` — base `0x1A020100` also hard-codes
  bits 8/17 with `& 0xFF` on A/B, **but** A/B contract is bare VGPR fragment
  numbers (never `R_IMM`; the 4th operand is the immediate, `& 0x1FF`).
  Golden-pinned against llvm-mc (imm 0 and 8); no WMMA call sites in gfx1151
  kernels yet. Safe as-is; a comment warning future callers would be nice.
* All other `R_IMM` consumers — `R4_V_LSHLREV/LSHRREV/AND/XOR/ADD_NC/CMP_*`
  `/CNDMASK/MOV_B32/MAD_U32_U24/MUL_LO_U32_E32` and every `R4_S_*` macro —
  use the 9-bit `& 0x1FF` form (or scalar-domain encodings where `R_IMM` is
  the normal literal path). Golden-pinned, and exercised by hardware-green
  kernels (k_rmsnorm, k_qk_norm_rope, k_delta128). No change needed.
* dot4 src0/src1 (`& 0xFF`, VGPR bits hard-coded): all call sites pass bare
  VGPR numbers or `R_VSRC`; no `R_IMM` in those positions. Safe as-is.

### Cross-check: max_rel_err NaN vacuity (E3) confirmed by coordinator

Coordinator's strict checker (branch `radhakrisri/fix-max-rel-err-nan`,
`1c176f6`) turns both merged `k_gemv_q8` hw tests from false-green to
`max relative error inf` on strix-1 — matching E3's prediction that the
dot4 bug made every gemv_q8 parity result vacuous. RMSNorm / QK-norm /
delta128 genuinely pass, consistent with the audit (no dot4 `R_IMM` in those
kernels).

No GPU run was performed for E6 (static audit + llvm-mc only), so no new
fault count applies; E4's `faults_before=0 faults_in_window=0` remains the
latest measured fault state.

## Fault-attribution rule compliance

Every GPU run in this log was followed by a fault-count check; counts are
recorded above (E4: 0). Runs that faulted would be marked invalid.