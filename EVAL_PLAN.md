# Evaluation task F plan — new golden-tested gfx1151 macros

Branch: eval/inkling/f (pushed to origin; no PR).
Target: toolchain/rdna35_gfx11.inc + tests/gfx1151/test_rdna35_encodings.py.

Scope (design.md §6; isa-delta.md §4.1): the §6.1 copy-promoted instructions
still missing from the include —

1. DPP row/quad-permute forms for wave32 reductions:
   - R4_V_MOV_B32_DPP (v_mov_b32_dpp, vdst, vsrc0, dpp_ctrl16) — the
     quad-broadcast/row-permute form the GDN + attention kernels use for
     wave32 reductions (missing; only kernel-local copies exist today).
   - Named row/quad reduction forms: R4_V_ADD_F32_DPP is generic; add the
     four control words the wave32 reductions use (quad_perm xor 1/2,
     row_xmask 4/8) as named helpers so call sites read intent (the
     R4_WAVE32_SUM_F32 composite and the k_gemv_* / k_moe_* patterns).
2. VOPD dual-issue forms the design names (design §2.3/§6.1, isa-delta §4.1):
   - R4_V_DUAL_MUL_F32 (v_dual_mul_f32, 6 operands)
   - R4_V_DUAL_FMAC_F32 (v_dual_fmac_f32, 6 operands)
   (both are byte-identical copies of the gfx12-kernel-local 8-byte VOPPD32
   encoding, per isa-delta 4.1; not in toolchain/rdna35_gfx11.inc).

Process: TDD, batches of <=5 macros, each batch red→green and committed.
Verification: run tests on strix-1 (ROCm LLVM 24, golden) and in CI's
Ubuntu 26.04 container path (distro LLVM 21, LLVM_MC=/usr/bin/llvm-mc) —
tests must NOT skip there. Where ROCm LLVM 24 and LLVM 21 disagree on
bytes, pin the hardware/ROCm-24-verified bytes (like the DP4A case) and
document the delta in the test docstring.

Steps:
  1. EVAL_PLAN.md (this file) — committed first.
  2. Batch A (macros 1 core): R4_V_MOV_B32_DPP; golden tests.
  3. Batch B: row/quad DPP named forms (quad_perm xor1/xor2, row_xmask 4/8)
     as helpers + tests (incl. the R4_WAVE32_SUM_F32 composite sanity).
  4. Batch C: R4_V_DUAL_MUL_F32 + R4_V_DUAL_FMAC_F32 (2 macros) + tests.
  5. CI check on the branch head (ci-ok), fix skip/disagreement issues.
