; ============================================================================
; kernels/gfx1151/qwen4/kernels/k_probe_tgid.asm - F3 dispatch-mapping probe
;
; Purpose (measure, don't reason): settle on strix-1 hardware
;   * whether v0 at kernel entry is the LOCAL (0..block_x-1) or GLOBAL
;     (0..grid_x-1) workitem id, and
;   * which entry SGPR carries the workgroup id (TGID_X) for the F3 GEMV
;     2-row-per-wave mapping (harness launches grid_x = M*16, block_x = 32
;     -> num_wg = M/2 waves through kfd_enqueue's DISPATCH_DIRECT).
;
; Dispatched by kernels/gfx1151/qwen4/parity/probe_tgid.py with grid 64 /
; block 32 (2 workgroups x 1 wave).  Each thread stores 8 u32s:
;   arr0 = v0 (entry), arr1 = ttmp9, arr2..arr7 = s2..s7.
; ============================================================================
bits 64
%include "../../../toolchain/rdna35_gfx11.inc"

R11_KERNEL_DESC 256, 8, 0, 16, 0, 0x80
times (256 - 64) db 0

; s[0:1] = kernarg_segment_ptr -> { u64 out (8 x 64 u32 arrays) }
    R11_S_LOAD_B64       0, 0, 0                    ; s[0:1] = out ptr
    R11_S_WAITCNT_LGKM   0

    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 0             ; v1 = v0 * 4 (byte off)
    R4_V_MOV_B32_E32     2, S_TTMP9                 ; v2 = ttmp9
    R4_V_MOV_B32_E32     3, 2                       ; v3 = s2
    R4_V_MOV_B32_E32     4, 3                       ; v4 = s3
    R4_V_MOV_B32_E32     5, 4                       ; v5 = s4
    R4_V_MOV_B32_E32     10, 5                      ; v10 = s5
    R4_V_MOV_B32_E32     11, 6                      ; v11 = s6
    R4_V_MOV_B32_E32     12, 7                      ; v12 = s7

    R4_S_MOV_B32_LIT     13, 256                    ; s13 = array stride (B)
    R4_V_ADD_F32_E32     6, 13, R_VSRC(1)           ; v6  = v1 + 256
    R4_V_ADD_F32_E32     7, 13, R_VSRC(6)           ; v7  = v1 + 512
    R4_V_ADD_F32_E32     8, 13, R_VSRC(7)           ; v8  = v1 + 768
    R4_V_ADD_F32_E32     9, 13, R_VSRC(8)           ; v9  = v1 + 1024
    R4_V_ADD_F32_E32     14, 13, R_VSRC(9)          ; v14 = v1 + 1280
    R4_V_ADD_F32_E32     15, 13, R_VSRC(14)         ; v15 = v1 + 1536

    R11_GLOBAL_STORE_SADDR_B32 1, 0, 0              ; arr0[tid] = v0
    R11_GLOBAL_STORE_SADDR_B32 6, 2, 0              ; arr1[tid] = ttmp9
    R11_GLOBAL_STORE_SADDR_B32 7, 3, 0              ; arr2[tid] = s2
    R11_GLOBAL_STORE_SADDR_B32 8, 4, 0              ; arr3[tid] = s3
    R11_GLOBAL_STORE_SADDR_B32 9, 5, 0              ; arr4[tid] = s4
    R11_GLOBAL_STORE_SADDR_B32 14, 10, 0            ; arr5[tid] = s5
    R11_GLOBAL_STORE_SADDR_B32 15, 11, 0            ; arr6[tid] = s6
    ; arr7 (s7) needs v1 + 1792: one more add
    R4_V_ADD_F32_E32     14, 13, R_VSRC(15)         ; v14 = v15 + 256 = v1+1792
    R11_GLOBAL_STORE_SADDR_B32 14, 12, 0            ; arr7[tid] = s7

    R4_S_ENDPGM