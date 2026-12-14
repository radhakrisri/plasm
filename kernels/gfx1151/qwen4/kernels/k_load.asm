; ============================================================================
; kernels/gfx1151/qwen4/kernels/k_load.asm - F5a M2 stub variant (gfx1151)
;
; Isolates the kernarg-read cost of k_touch: performs exactly k_touch's two
; scalar loads (scratch pointer + tag) and s_waitcnt, then s_endpgm — no
; workgroup-id read, no branch, no store.  k_touch - k_load attributes the
; stub's per-workgroup cost between GTT kernarg-load latency and the
; workgroup-0 scratch store (experiments/f5a.md M2a).
;
; Same layout as k_touch.asm:
;   +0x00 .. +0x3F : 64-byte HSA kernel_descriptor_t (entry_off = 256)
;   +0x100 ..      : gfx1151 machine code (Wave32)
;
; Kernarg (16 bytes): +0x00 u64 scratch_ptr, +0x08 u32 tag (as k_touch).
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
    ; Same two loads, same order, as k_touch: tag first (s[0:1] is about to
    ; be overwritten by the scratch-pointer load).  s_waitcnt makes the
    ; latency part of the measured critical path.
    R11_S_LOAD_B32 2, 0, 8            ; s_load_b32 s2, s[0:1], 0x8   (tag)
    R11_S_LOAD_B64 0, 0, 0            ; s_load_b64 s[0:1], s[0:1], 0 (scratch ptr)
    R11_S_WAITCNT_LGKM 0              ; s_waitcnt lgkmcnt(0)
    R4_S_ENDPGM                       ; s_endpgm