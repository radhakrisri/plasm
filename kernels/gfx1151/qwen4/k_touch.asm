; ============================================================================
; kernels/gfx1151/qwen4/k_touch.asm - F4-host stub "touch" kernel (gfx1151)
;
; Purpose (issue #10, M4): every dispatch site of the one-decode-step graph
; enqueues this kernel against real arena/kernarg addresses so queue mechanics
; and buffer addressing are checked end-to-end. Each dispatch STORES one tag
; dword per thread of workgroup 0:   scratch[tid] = tag   (tid = workitem_id_x,
; tag unique per dispatch; the host pre-zeros the scratch region and verifies
; the value after the single per-token kfd_sync). A store (not an RMW) is used
; so the value is deterministic even if the workgroup guard below were ever
; bypassed: every writer writes the same tag, so the result is idempotent.
;
; Layout (same shape as kernels/gfx1151/k_smoke.asm, hardware-golden):
;   +0x00 .. +0x3F : 64-byte HSA kernel_descriptor_t (entry_off = 256)
;   +0x100 ..      : gfx1151 machine code (Wave32)
;
; Kernarg (16 bytes, one kfd_enqueue kernarg slot per dispatch):
;   +0x00 : u64 scratch_ptr   (GPU VA of this dispatch's 1 KiB scratch region)
;   +0x08 : u32 tag           (unique per dispatch)
;   +0x0C : u32 pad
;
; Entry state: s[0:1] = kernarg ptr; v0 = workitem_id_x (0..block_x-1).
;
; Workgroup guard: only workgroup 0 stores. ttmp9 (SGPR 117 = 0x75) is the
; architected workgroup_id_x on gfx11/gfx12 (toolchain/rdna35_gfx11.inc:43,55;
; the gfx1201 qwen4 kernels all read it as `R4_S_MOV_B32 n, S_TTMP9` -- e.g.
; k_moe_q4k.asm "s2 = tgid_x"). Reading a *register* (R4_S_MOV_B32, opcode
; byte 0x75) is required here; R4_S_MOV_B32_LIT would load the immediate 0x75
; instead (that was an earlier bug -- it compared a constant, so the guard
; never admitted workgroup 0 and the dispatch produced no store).
;
; Encoding provenance: every instruction is pinned against
;   llvm-mc -triple=amdgcn -mcpu=gfx1151 -show-encoding
; (ROCm LLVM on strix-2). Macros from toolchain/rdna35_gfx11.inc are used
; wherever they byte-match the golden encoding -- verified by assembling this
; exact sequence with nasm and diffing against the llvm-mc output.
;
; s_cbranch_scc0 offset convention (pinned via llvm-mc objdump, unambiguous
; layout): field = (target - (PC+4)) >> 2, i.e. a *dword* offset relative to
; the NEXT instruction.  Proof: `s_cbranch_scc0 .L` at 0x00 targeting 0x24
; encodes field 0x08, and (0x00+4) + 0x08*4 = 0x24.  R4_S_CBRANCH_SCC0
; computes exactly ((target - ($+4)) >> 2), so the macro is golden and is used
; here.  (An earlier hand-rolled literal `(.skip - $)` treated the field as a
; raw byte offset from the branch itself, which aimed the branch ~190 bytes
; past the end of the kernel and hung the wave -- the field is a dword offset.)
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
    times 6 db 0              ; +00x3A reserved
times (256 - 64) db 0

; --- kernel entry (+0x100) ---------------------------------------------------
    ; s2 = tag (kernarg + 8). Loaded BEFORE s[0:1] is overwritten by the
    ; scratch-pointer load (same order as the hardware-golden k_smoke).
    R11_S_LOAD_B32 2, 0, 8            ; s_load_b32 s2, s[0:1], 0x8
    R11_S_LOAD_B64 0, 0, 0            ; s_load_b64 s[0:1], s[0:1], 0x0
    R4_S_MOV_B32 3, S_TTMP9           ; s3 = workgroup_id_x (REGISTER read)
    R11_S_WAITCNT_LGKM 0              ; s_waitcnt lgkmcnt(0)
    ; Only workgroup 0 performs the store. The branch is uniform per
    ; workgroup (workgroup_id_x is scalar/uniform), so control flow is
    ; consistent across the workgroup.
    R4_S_CMP_EQ_U32 3, R_IMM(0)       ; s_cmp_eq_u32 s3, 0 (R_IMM(0)=0x80 imm)
    R4_S_CBRANCH_SCC0 .skip           ; s_cbranch_scc0 .skip  (skip wg != 0)
    ; v[0:1] = scratch_ptr + tid*4  (S_NULL off-form MUBUF addressing)
    R4_V_MAD_U32_U24 0, 0x100, R_IMM(4), 0   ; v0 = v0*4 + s0 = tid*4 + ptr_lo
    R4_V_MAD_U32_U24 1, 0x100, R_IMM(0), 1   ; v1 = s1 = ptr_hi
    R4_V_MOV_B32_E32 3, 2             ; v3 = s2 = tag  (scalar -> VGPR move)
    R11_GLOBAL_STORE_B32 0, 3, 0      ; *(u32*)v[0:1] = v3 = tag  (store)
.skip:
    R4_S_ENDPGM                       ; s_endpgm