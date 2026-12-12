# Eval plan — task F: new golden-tested gfx1151 macros (DPP + VOPD)

## Goal

Add the §6 (`docs/gfx1151/design.md`) instructions still missing from
`toolchain/rdna35_gfx11.inc`, golden-tested against `llvm-mc --mcpu=gfx1151`
in `tests/gfx1151/test_rdna35_encodings.py`:

1. **DPP row/quad-permute forms for wave32 reductions** — `R4_V_MOV_B32_DPP`
   (copy-promoted from the gfx12 kernels; 77 call sites use it; classified
   "same" by `docs/gfx1151/encdiff-generated.md`) plus named DPP modifier
   constants so the wave32 reduction path (`R4_WAVE32_SUM_F32`) can be written
   semantically (`quad_perm:[1,0,3,2]`, `row_xmask:4/8`, …) instead of magic
   ctrl words.
2. **VOPD dual-issue forms** — `R4_V_DUAL_FMAC_F32`, `R4_V_DUAL_MUL_F32`
   (named in design §6.1; classified "same" by encdiff; currently only defined
   kernel-locally in `kernels/gfx1201/qwen4/.../k_delta128_b4_fast.asm`).

Both are copy-promote-unchanged per `docs/gfx1151/isa-delta.md` §4.1
(byte-identical on gfx1151), so they keep their `R4_*` names.

## Method (TDD, batches of <=5 macros, each red -> green -> commit)

- **Batch 1 (DPP):** `R4_V_MOV_B32_DPP` + `%define` modifier constants
  `DPP_QUAD_PERM`, `DPP_ROW_XMASK`, `DPP_ROW_SHL`, `DPP_ROW_SHR`,
  `DPP_ROW_ROR`; refactor `R4_WAVE32_SUM_F32` to use them (output must be
  byte-identical). Golden tests: `v_mov_b32_dpp` quad_perm/row_xmask forms and
  the full wave32-sum sequence vs llvm-mc.
- **Batch 2 (VOPD):** `R4_V_DUAL_FMAC_F32`, `R4_V_DUAL_MUL_F32` copy-promoted.
  Golden tests with legal operand pairs (dst opposite parity; src0 different
  banks or scalar), including scalar-src0 and VGPR-src0 forms.

### Encoding facts established by probing llvm-mc (LLVM 21 and 24, identical)

- DPP ctrl16 (dw1[23:8]): `quad_perm:[p0,p1,p2,p3]` = `p0 | p1<<2 | p2<<4 |
  p3<<6`; row ops = `0x0100 | op<<4 | val` with op: shl=0, shr=1, ror=2,
  xmask=6 (val = 1..3, or the xmask value 1/2/4/8).
- Row/bank masks live in dw1[31:24] as `row_mask<<4 | bank_mask` (4-bit
  fields); the existing macros hardcode `0xFF` = row_mask:0xf bank_mask:0xf.
- llvm-mc only parses row_mask/bank_mask when a row modifier is present; it
  rejects row_mask values without one (LLVM 21 and 24 alike, gfx1151 and
  gfx1030 alike).
- VOPD: dw0 = opcode | srcX0[8:0] | vsrcX1[16:9]; dw1 = dstX[31:24] |
  (dstY>>1)[23:17] | srcY1[16:9] | srcY0[8:0]. src0 VGPRs encode as 256+n
  (callers pass `R_VSRC(n)`); scalars encode as the plain SGPR number.
  Hardware/assembler constraints: dstX and dstY must have opposite parity
  (hence the `>>1` field), and the two src0 operands must use different VGPR
  banks (odd+odd rejected; even+odd fine; scalar+scalar fine).

## LLVM 21 (CI) vs ROCm LLVM 24 (hosts)

Probed every new instruction/operand combination on both
(`/usr/bin/llvm-mc` = Ubuntu LLVM 21.1.8, `/opt/rocm/llvm/bin/llvm-mc` =
AMD LLVM 24.0.0git) and on gfx1030/gfx1151: **no byte disagreements found**,
so the new tests compare against llvm-mc directly (no pinning needed). The
pre-existing `v_dot4_i32_i8/iu8` divergence (LLVM 21 rejects the instruction;
ROCm 24 encodes it) stays handled by the existing byte-pinning tests. The
baseline suite (203 tests) passes under both llvm-mc versions on strix-1;
final verification re-runs the suite under both and, if the image is
available, in the ubuntu:26.04 podman container that matches CI.

## Out of scope

FP8/f16/bf16 WMMA, `s_barrier_signal/wait`, gfx12 split waitcnts, saddr
globals, `v_min_num/max_num`, `s_load_b96`, `v_max_num_f32_dpp` (absent on
gfx1151 per encdiff; design §6.5).

## Deliverable

Branch `eval/qwen/f` (pushed via `git push origin HEAD:eval/qwen/f`), one
commit per batch with red->green evidence in the report; no PR, no issue
edits (evaluation run).