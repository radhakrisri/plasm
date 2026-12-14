; ============================================================================
; kernels/gfx1151/qwen4/k_touch.asm - F4-host stub "touch" kernel (gfx1151)
; F5a E7/E11: workgroup-0 guard FIXED + non-vacuous sentinel store.
;
; Purpose (issue #10, M4): every dispatch site of the one-decode-step graph
; enqueues this kernel against real arena/kernarg addresses so queue mechanics
; and buffer addressing are checked end-to-end.  Workgroup 0 STORES one tag
; dword per thread:  scratch[tid] = tag  (tid = workitem_id_x, tag unique per
; dispatch), AND stores workgroup_id_x (== 0 for the only writer) into the
; sentinel dword at byte 1024 (dword 256, past any block_x <= 256 thread
; region).  The host pre-POISONS (0xDEADBEEF) the scratch region and verifies
; tag / poison / sentinel==0 after the per-token kfd_sync, so the verify is
; NON-VACUOUS: a guard that admits every workgroup leaves a nonzero id in the
; sentinel, a guard that admits none leaves poison (F5a E11,
; tests/gfx1151_hw/test_touch_guard.py).
;
; Workgroup guard (FIXED in F5a E7): only workgroup 0 stores.  On gfx1151 the
; CP delivers workgroup_id_x in s2 at kernel entry (docs/gfx1151/isa-delta.md
; §5.1, measured in F4; F3 measured ttmp9 = 0 on strix-1), so the guard MUST
; read s2 into s3 BEFORE the scratch-pointer load clobbers s[0:1].  The
; pre-F5a version read S_TTMP9 after the load instead, so s3 != 0 held for
; EVERY workgroup: all 33.7M threads/token stored (~135 MB of scattered
; 4-byte stores) and the old verify passed only vacuously (every writer
; stored the same tag).  That bug made the F4-host E6 stub measurement read
; 27.8 ms/token; the fixed kernel measures 1.5 ms/token (F5a E7).
;
; Layout (same shape as kernels/gfx1151/k_smoke.asm, hardware-golden):
;   +0x00 .. +0x3F : 64-byte HSA kernel_descriptor_t (entry_off = 256)
;   +0x100 ..      : gfx1151 machine code (Wave32)
;
; Kernarg (16 bytes, one kfd_enqueue kernarg slot per dispatch):
;   +0x00 : u64 scratch_ptr   (GPU VA of this dispatch's 2 KiB scratch region)
;   +0x08 : u32 tag           (unique per dispatch)
;   +0x0C : u32 pad
;
; Entry state: s[0:1] = kernarg ptr; v0 = workitem_id_x (0..block_x-1).
;
; Encoding provenance: every instruction is pinned against
;   llvm-mc -triple=amdgcn -mcpu=gfx1151 -show-encoding
; (ROCm LLVM on strix-2). Macros from toolchain/rdna35_gfx11.inc are used
; wherever they byte-match the golden encoding -- verified by assembling this
; exact sequence with nasm and diffing against the llvm-mc output.
;
; s_cbranch_scc0 offset convention (pinned via llvm-mc objdump, unambiguous
; layout): field = (target - (PC+4)) >> 2, i.e. a *dword* offset relative to
; the NEXT instruction.  R4_S_CBRANCH_SCC0 computes exactly
; ((target - ($+4)) >> 2), so the macro is golden and is used here.
; ============================================================================

bits 64
%include "../../../toolchain/rdna35_gfx11.inc"

; --- 64-byte HSA kernel_descriptor_t ----------------------------------------
; Literal expansion of RDNA4_KERNEL_DESC 256, 16, 0, 2, 0, 0x80
; (toolchain/rdna4_gfx12.inc). The macro is expanded here as literal bytes
; because rdna4_gfx12.inc cannot be included alongside rdna35_gfx11.inc
; (both define R_IMM / R4_S_ENDPGM / R4_S_MOV_B32*).
; entry_off = 256 is REQUIRED for 256-byte COMPUTE_PGM alignment.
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
    ; s3 = workgroup_id_x MUST be read before the scratch-pointer load
    ; clobbers s[0:1] (gfx1151 delivers workgroup_id_x in s2 -- E7).
    R4_S_MOV_B32 3, 2                 ; s3 = s2 = workgroup_id_x
    R11_S_LOAD_B32 2, 0, 8            ; s2 = tag (kernarg + 8)
    R11_S_LOAD_B64 0, 0, 0            ; s[0:1] = scratch ptr
    R11_S_WAITCNT_LGKM 0              ; s_waitcnt lgkmcnt(0)
    ; Only workgroup 0 stores. The branch is uniform per workgroup
    ; (workgroup_id_x is scalar/uniform), so control flow is consistent
    ; across the workgroup.
    R4_S_CMP_EQ_U32 3, R_IMM(0)       ; s_cmp_eq_u32 s3, 0 (R_IMM(0)=0x80 imm)
    R4_S_CBRANCH_SCC0 .skip           ; s_cbranch_scc0 .skip  (skip wg != 0)
    ; v[0:1] = scratch_ptr + tid*4  (S_NULL off-form MUBUF addressing)
    R4_V_MAD_U32_U24 0, 0x100, R_IMM(4), 0   ; v0 = v0*4 + s0 = tid*4 + ptr_lo
    R4_V_MAD_U32_U24 1, 0x100, R_IMM(0), 1   ; v1 = s1 = ptr_hi
    R4_V_MOV_B32_E32 3, 2             ; v3 = s2 = tag  (scalar -> VGPR move)
    R11_GLOBAL_STORE_B32 0, 3, 0      ; *(u32*)v[0:1] = v3 = tag  (store)
    ; Sentinel: scratch[256] = workgroup_id_x (0 -- this is workgroup 0).
    ; Makes "only workgroup 0 stored" observable to the host (E11).  The
    ; +1024 byte displacement rides the store's 13-bit off field -- s_load
    ; offsets apply to the KERNARG base, not to the loaded pointer (E11).
    R4_V_MAD_U32_U24 0, 0x100, R_IMM(0), 0   ; v0 = v0*0 + s0 = ptr_lo
    R4_V_MAD_U32_U24 1, 0x100, R_IMM(0), 1   ; v1 = v0*0 + s1 = ptr_hi
    R4_V_MOV_B32_E32 2, 3             ; v2 = s3 = workgroup_id_x
    R11_GLOBAL_STORE_B32 0, 2, 1024   ; *(u32*)(ptr+1024) = v2 = workgroup_id_x
.skip:
    R4_S_ENDPGM                       ; s_endpgm