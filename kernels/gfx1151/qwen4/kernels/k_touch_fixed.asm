; ============================================================================
; kernels/gfx1151/qwen4/kernels/k_touch_fixed.asm - F5a M2: k_touch with the
; workgroup-0 guard that actually works (gfx1151)
;
; k_touch.asm's guard reads S_TTMP9 *after* s[0:1] (which carries the CP-
; supplied workgroup_id_x in s2 on gfx1151 — isa-delta.md §5.1, measured in
; F4; F3 measured ttmp9 = 0 on strix-1) has been overwritten with the
; scratch pointer.  The comparison s3 == 0 is therefore true for EVERY
; workgroup: k_touch has been storing from all 33.7M threads/token, and its
; scratch verify passes only because every writer writes the same tag
; (idempotent).  This variant reads s2 into s3 FIRST (the only register the
; guard needs), then does exactly what k_touch's header always claimed:
; only workgroup 0 stores.
;
; Runs under stub_runner's normal verify: with a working guard the expected
; pattern (tag in scratch[0:block_x), zeros beyond) is now non-vacuous.
;
; Layout identical to k_touch.asm:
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
    R4_S_MOV_B32 3, 2                 ; s3 = s2 = workgroup_id_x  (BEFORE the
                                      ; scratch-pointer load clobbers s[0:1])
    R11_S_LOAD_B32 2, 0, 8            ; s2 = tag
    R11_S_LOAD_B64 0, 0, 0            ; s[0:1] = scratch ptr
    R11_S_WAITCNT_LGKM 0              ; s_waitcnt lgkmcnt(0)
    R4_S_CMP_EQ_U32 3, R_IMM(0)       ; s_cmp_eq_u32 s3, 0
    R4_S_CBRANCH_SCC0 .skip           ; skip wg != 0 — now actually skips
    R4_V_MAD_U32_U24 0, 0x100, R_IMM(4), 0   ; v0 = tid*4 + ptr_lo
    R4_V_MAD_U32_U24 1, 0x100, R_IMM(0), 1   ; v1 = ptr_hi
    R4_V_MOV_B32_E32 3, 2             ; v3 = tag
    R11_GLOBAL_STORE_B32 0, 3, 0      ; scratch[tid] = tag (WG 0 only)
.skip:
    R4_S_ENDPGM                       ; s_endpgm