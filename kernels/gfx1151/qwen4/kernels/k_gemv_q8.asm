; ============================================================================
; kernels/gfx1151/qwen4/kernels/k_gemv_q8.asm - RDNA 3.5 (gfx1151) dot4
; Q8_0 x Q8_1 GEMV (F3 / issue #9).
;
; Native gfx1151 design, NOT a 1:1 gfx12 blob port (gfx12 encodings fault on
; gfx1151).  Algorithm mirrors kernels/gfx1201/qwen4/kernels/k_gemv_q8.asm
; (hardware-verified there); arch-specific pieces:
;   * s2 = TGID_X measured on strix-1 with kernels/k_probe_tgid.asm
;     (gfx12 reads ttmp9; on this KFD path ttmp9 = 0 and s2 = workgroup id)
;   * R11_S_WAITCNT_LGKM: gfx11 has ONE combined s_waitcnt (vmcnt/lgkmcnt);
;     there is no split vmcnt/kmcnt (gfx12's R4_S_WAIT_KMCNT does not exist)
;   * R11_GLOBAL_LOAD_SADDR_* / R11_GLOBAL_STORE_SADDR_B32: classic saddr
;     form (64-bit base in an SGPR pair, per-lane offset in a VGPR)
;   * R4_WAVE32_SUM_F32: gfx11-adapted DPP + ds_bpermute wave reduction
;   * R4_V_DOT4_I32_I8: gfx11-native SIGNED v_dot4_i32_i8 (gfx12 fakes the
;     sign via iu8 + neg_lo)
;
; Kernarg (32 B): { u64 y, u64 W_q8_0, u64 x_q8_1, u32 M, u32 K }
;   Odd M is allowed: the harness rounds grid_x up to whole workgroups; the
;   last wave clamps the row1 W pointer to row0 (in-bounds reads) and skips
;   the y[row1] store.  K must be a multiple of 256.
; Launch: block_x = 32, grid_x = ceil(M/2) * 32 (num_wg = grid_x / 32).
;
; Each Wave32 computes TWO rows (row0 = TGID_X*2, row1 = row0+1):
; 32 lanes = 8 sub-blocks (lane>>2) x 4 sub-lanes (lane&3); each lane does
; 8 i8 MACs per row per iteration via two v_dot4_i32_i8, so one iteration
; covers 256 elements x 2 rows with 6 global loads (x shared by both rows).
; ============================================================================
bits 64
%include "../../../../toolchain/rdna35_gfx11.inc"

R11_KERNEL_DESC 256, 32, 0, 24, 0, 0x80
times (256 - 64) db 0

; acc += (f32(f16 dw) * dx) * f32(dot8_i8(qw, qx))  -- Q8_0 x Q8_1 dequant
%macro Q8_DP4A8 3                   ; acc_v, dw_v, qw_lo_v (qw_hi = qw_lo + 1)
    R4_V_DOT4_I32_I8     22, R_VSRC(%3),     R_VSRC(16), R_IMM(0)
    R4_V_DOT4_I32_I8     22, R_VSRC(%3 + 1), R_VSRC(17), R_VSRC(22)
    R4_V_CVT_F32_I32_E32 22, R_VSRC(22)
    R4_V_CVT_F32_F16_E32 %2, R_VSRC(%2)
    R4_V_MUL_F32_E32     %2, R_VSRC(%2), 14
    R4_V_FMAC_F32_E32    %1, R_VSRC(%2), 22
%endmacro

    R4_S_LSHL_B32        2, 2, R_IMM(1)             ; s2 = row0 = TGID_X * 2
    R4_S_ADD_CO_U32      20, 2, R_IMM(1)            ; s20 = row1 = row0 + 1
    R11_S_LOAD_B256      4, 0, 0                    ; s[4:5]=y s[6:7]=W s[8:9]=x s10=M s11=K
    R11_S_WAITCNT_LGKM   0

    R4_S_LSHR_B32        12, 11, R_IMM(5)           ; s12 = n_blocks = K / 32
    R4_S_MUL_I32         13, 12, R_IMM(34)          ; s13 = row_bytes = n_blocks * 34
    R4_S_LSHR_B32        12, 11, R_IMM(8)           ; s12 = n_iters = K / 256

    R4_S_MUL_I32         14, 2, 13                  ; s14 = row0 * row_bytes
    R4_S_ADD_CO_U32      6, 6, 14                   ; s[6:7] = W + row0*row_bytes
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      18, 6, 13                  ; s[18:19] = W row1 (row0+1)
    R4_S_ADD_CO_CI_U32   19, 7, R_IMM(0)

    ; Odd-M clamp: if row1 >= M, point the row1 W at row0 so every load stays
    ; in bounds (accB becomes garbage; its y store is skipped below).
    R4_S_CMP_LT_U32      20, 10                     ; SCC = (row1 < M)
    R4_S_CBRANCH_SCC1    .row1_ok
    R4_S_MOV_B32         18, 6
    R4_S_MOV_B32         19, 7
.row1_ok:

    R4_S_MOV_B32         15, R_IMM(0)               ; iter = 0
    R4_S_MOV_B32_LIT     16, 272                    ; W stride: 8 blocks * 34 B / row / iter
    R4_S_MOV_B32_LIT     17, 320                    ; x stride: 8 blocks * 40 B / iter

    R4_V_MOV_B32_E32     1, R_IMM(0)                ; accA = 0
    R4_V_MOV_B32_E32     2, R_IMM(0)                ; accB = 0

    ; Per-lane offsets: sub_blk = lane >> 2 (0..7), sub_lane = lane & 3 (0..3)
    ;   v10 = sub_blk * 40                       (dx f32 offset in x_q8_1)
    ;   v11 = sub_blk * 40 + 8 + sub_lane * 8    (qx b64 offset in x_q8_1)
    ;   v12 = sub_blk * 34                       (dw f16 offset in W_q8_0)
    ;   v13 = sub_blk * 34 + 2 + sub_lane * 8    (qw b64 offset in W_q8_0)
    R4_V_LSHRREV_B32_E32 3, R_IMM(2), 0             ; v3 = sub_blk
    R4_V_MUL_LO_U32      10, R_VSRC(3), R_IMM(40)
    R4_V_MUL_LO_U32      12, R_VSRC(3), R_IMM(34)
    R4_V_AND_B32_E32     6, R_IMM(3), 0             ; v6 = sub_lane
    R4_V_LSHLREV_B32_E32 6, R_IMM(3), 6             ; v6 = sub_lane * 8
    R4_V_ADD_NC_U32_E32  11, R_IMM(8), 6
    R4_V_ADD_NC_U32_E32  11, R_VSRC(10), 11
    R4_V_ADD_NC_U32_E32  13, R_IMM(2), 6
    R4_V_ADD_NC_U32_E32  13, R_VSRC(12), 13

.blk_loop:
    ; 6 loads for 256 elems x 2 rows (x is shared across the two rows)
    R11_GLOBAL_LOAD_SADDR_B32 14, 10, 8             ; v14 = dx    (f32)
    R11_GLOBAL_LOAD_SADDR_B64 16, 11, 8             ; v[16:17] = qx (8 x i8)
    R11_GLOBAL_LOAD_SADDR_U16 15, 12, 6             ; v15 = dw0   (f16)
    R11_GLOBAL_LOAD_SADDR_B64 18, 13, 6             ; v[18:19] = qw0
    R11_GLOBAL_LOAD_SADDR_U16 23, 12, 18            ; v23 = dw1   (f16)
    R11_GLOBAL_LOAD_SADDR_B64 20, 13, 18            ; v[20:21] = qw1
    R11_S_WAITCNT_VM     0                    ; global loads count on VMcnt, not LGKMcnt

    Q8_DP4A8             1, 15, 18                  ; accA += dw0*dx*dot8(qw0,qx)
    Q8_DP4A8             2, 23, 20                  ; accB += dw1*dx*dot8(qw1,qx)

    R4_S_ADD_CO_U32      6, 6, 16                   ; s[6:7] += 272 (W row0)
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      18, 18, 16                 ; s[18:19] += 272 (W row1)
    R4_S_ADD_CO_CI_U32   19, 19, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, 17                   ; s[8:9] += 320 (x)
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    R4_S_ADD_CO_U32      15, 15, R_IMM(1)
    R4_S_CMP_LT_U32      15, 12                     ; SCC = (iter < n_iters)
    R4_S_CBRANCH_SCC1    .blk_loop

    R4_WAVE32_SUM_F32    1, 7                       ; v1 = wave sum of accA
    R4_WAVE32_SUM_F32    2, 8                       ; v2 = wave sum of accB

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0                ; vcc.lo bit0 = (0 == v0)
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO              ; exec = lane 0
    R4_S_LSHL_B32        17, 2, R_IMM(2)            ; s17 = row0 * 4
    R4_S_ADD_CO_U32      4, 4, 17                   ; s[4:5] = &y[row0]
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_V_MOV_B32_E32     6, R_IMM(0)
    R11_GLOBAL_STORE_SADDR_B32 6, 1, 4              ; y[row0] = sumA
    R4_S_CMP_LT_U32      20, 10                     ; SCC = (row1 < M)
    R4_S_CBRANCH_SCC0    .no_store_b                ; odd M: skip y[row1]
    R4_V_MOV_B32_LIT     6, 4
    R11_GLOBAL_STORE_SADDR_B32 6, 2, 4              ; y[row1] = sumB
.no_store_b:
    R4_S_ENDPGM