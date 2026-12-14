; ============================================================================
; kernels/gfx1151/qwen4/kernels/k_nostore.asm - F5a M2 stub variant (gfx1151)
;
; k_touch minus the global_store: same two kernarg loads, same tgid read,
; same cmp + branch, same v_mad address arithmetic — every instruction of
; k_touch except the store itself (E5: attributes the 25.8 ns/WG between
; the branch path and the store).  Runs with stub_runner `nocheck`.
;
; Same layout as k_touch.asm:
;   +0x00 .. +0x3F : 64-byte HSA kernel_descriptor_t (entry_off = 256)
;   +0x100 ..      : gfx1151 machine code (Wave32)
; ============================================================================

bits 64
%include "../../../../toolchain/rdna35_gfx11.inc"

; --- 64-byte HSA kernel_descriptor_t ----------------------------------------
    dd 0                      ; +0x00 group_segment_fixed_size (LDS = 0)
    dd 0                      ; +0x04 private_segment_fixed_size
    dd 16                     ; +0x08 kernarg_size
    dd 0                      ; +0x0C reserved
    dq 256                    ; +0x10 kernel_code_entry_byte_offset
    times 20 db 0             ; +0x18 reserved
    dd 0x00000010             ; +0x2C compute_pgm_rsrc3
    dd 0xE00F0000             ; +0x30 compute_pgm_rsrc1 ((2-1)/8 = 0 -> 8 VGPRs)
    dd 0x00000084             ; +0x34 compute_pgm_rsrc2 (0x04 | 0x80)
    dw 0x0408                 ; +0x38 kernel_code_properties (kernarg + wave32)
    times 6 db 0              ; +0x3A reserved
times (256 - 64) db 0

; --- kernel entry (+0x100) ---------------------------------------------------
    R11_S_LOAD_B32 2, 0, 8            ; s_load_b32 s2, s[0:1], 0x8   (tag)
    R11_S_LOAD_B64 0, 0, 0            ; s_load_b64 s[0:1], s[0:1], 0 (scratch ptr)
    R4_S_MOV_B32 3, S_TTMP9           ; s3 = workgroup_id_x
    R11_S_WAITCNT_LGKM 0              ; s_waitcnt lgkmcnt(0)
    R4_S_CMP_EQ_U32 3, R_IMM(0)       ; s_cmp_eq_u32 s3, 0
    R4_S_CBRANCH_SCC0 .skip           ; s_cbranch_scc0 .skip
    ; address arithmetic exactly as k_touch, but no store
    R4_V_MAD_U32_U24 0, 0x100, R_IMM(4), 0   ; v0 = tid*4 + ptr_lo
    R4_V_MAD_U32_U24 1, 0x100, R_IMM(0), 1   ; v1 = ptr_hi
    R4_V_MOV_B32_E32 3, 2             ; v3 = tag
.skip:
    R4_S_ENDPGM                       ; s_endpgm