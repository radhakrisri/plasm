; ============================================================================
; kernels/gfx1151/qwen4/kernels/k_empty.asm - F5a M2 stub variant (gfx1151)
;
; The empty kernel: descriptor + s_endpgm, nothing else.  No kernarg read,
; no scratch store, no branch.  Paired with stub_runner's `nocheck` mode it
; isolates pure dispatch + workgroup-launch cost from k_touch's one scratch
; store per workgroup-0 thread (experiments/f5a.md M2a).
;
; Same layout as k_touch.asm:
;   +0x00 .. +0x3F : 64-byte HSA kernel_descriptor_t (entry_off = 256)
;   +0x100 ..      : gfx1151 machine code (Wave32) — s_endpgm only
; ============================================================================

bits 64
%include "../../../../toolchain/rdna35_gfx11.inc"

; --- 64-byte HSA kernel_descriptor_t ----------------------------------------
; Same descriptor as k_touch (kernarg_size 16 so the same kernarg slots work).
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
    R4_S_ENDPGM                       ; s_endpgm