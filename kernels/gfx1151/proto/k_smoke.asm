; ============================================================================
; kernels/gfx1151/proto/k_smoke.asm - Hand-Assembled RDNA 3.5 (gfx1151) Smoke Kernel
;
; Implements: out[tid] = tid * 3 + base (256 threads, Wave32)
; Layout:
;   +0x00 .. +0x3F : 64-byte HSA kernel_descriptor_t (entry_off = 256)
;   +0x100 ..      : 44-byte gfx1151 (RDNA 3.5) machine code
;
; S2 root cause (docs/gfx1151/kfd-bringup.md section 4): the original code
; below was gfx1201 (RDNA4) machine code - s_load_b96, s_wait_kmcnt and the
; gfx12 global-store encoding do not exist / fault on gfx1151, so the wave
; hung, RELEASE_MEM never ran, and the CP never wrote rptr back (queue never
; drained). The literal bytes below are golden-tested on strix-1: 256/256
; outputs, 20/20 runs, zero kernel-log faults.
;
; Assembled with:  llvm-mc -triple=amdgcn -mcpu=gfx1151 -show-encoding
; from:
;   s_load_b32 s2, s[0:1], 0x8        ; s2 = base (kernarg + 8)
;   s_load_b64 s[0:1], s[0:1], 0x0    ; s[0:1] = out_ptr
;   s_waitcnt lgkmcnt(0)              ; gfx11: KMCNT wait folds into lgkm
;   v_mad_u32_u24 v1, v0, 3, s2       ; v1 = v0 * 3 + s2
;   v_lshlrev_b32_e32 v0, 2, v0       ; v0 = v0 << 2 (byte offset)
;   global_store_b32 v0, v1, s[0:1]   ; *(u32*)(out_ptr + v0) = v1
;   s_endpgm
;
; TODO(F1): replace this literal blob with the toolchain/rdna35_gfx11.inc
; macros (R11_S_LOAD_B32 / R11_S_LOAD_B64 / R11_S_WAITCNT_LGKM /
; R4_V_MAD_U32_U24 / R4_V_LSHLREV_B32_E32 / R11_GLOBAL_STORE_B32 /
; R4_S_ENDPGM) once that branch lands on gfx1151-integration.
; ============================================================================

bits 64
%include "../../../toolchain/rdna4_gfx12.inc"

; 64-byte HSA kernel_descriptor_t (entry_off=256 REQUIRED for 256B COMPUTE_PGM alignment!)
; The descriptor fields are queue-level SH register values (PGM_RSRC1/2/3
; etc.) - identical semantics on gfx1151, verified working on strix-1.
RDNA4_KERNEL_DESC 256, 12, 0, 2, 0, 0x80
times (256 - 64) db 0

; Kernel entry (+0x100, 256-byte aligned):
;   s[0:1] = kernarg_segment_ptr -> { u64 out_ptr, u32 base }
;   v0     = workitem_id_x (0..255)
    db 0x80, 0x00, 0x00, 0xf4, 0x08, 0x00, 0x00, 0xf8  ; s_load_b32 s2, s[0:1], 0x8
    db 0x00, 0x00, 0x04, 0xf4, 0x00, 0x00, 0x00, 0xf8  ; s_load_b64 s[0:1], s[0:1], 0x0
    db 0x07, 0xfc, 0x89, 0xbf                           ; s_waitcnt lgkmcnt(0)
    db 0x01, 0x00, 0x0b, 0xd6, 0x00, 0x07, 0x09, 0x00  ; v_mad_u32_u24 v1, v0, 3, s2
    db 0x82, 0x00, 0x00, 0x30                           ; v_lshlrev_b32_e32 v0, 2, v0
    db 0x00, 0x00, 0x6a, 0xdc, 0x00, 0x01, 0x00, 0x00  ; global_store_b32 v0, v1, s[0:1]
    db 0x00, 0x00, 0xb0, 0xbf                           ; s_endpgm