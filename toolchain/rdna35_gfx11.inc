; ============================================================================
; toolchain/rdna35_gfx11.inc - Pure NASM AMD RDNA 3.5 (gfx1151) ISA
;
; Hand-assembled gfx1151 (Strix Halo / RDNA 3.5) instruction encoders.
; Every macro is golden-tested byte-for-byte against
;   `llvm-mc --triple=amdgcn-amd-amdhsa --mcpu=gfx1151 -show-encoding`
; in tests/gfx1151/test_rdna35_encodings.py, and end-to-end verified with
; toolchain/rdna.py (`--arch gfx1151`, llvm-objdump decode of a wrapped
; kernel image, zero invalid instructions).
;
; Scope: docs/gfx1151/design.md section 6 only - NOT a 1:1 port of
; toolchain/rdna4_gfx12.inc. Macros whose gfx12 encoding is byte-identical
; on gfx1151 are copy-promoted here under their original R4_* names (per
; docs/gfx1151/isa-delta.md section 4.1) so ported kernels keep one name
; set; genuinely new gfx11 encodings use the R11_* prefix.
;
; Out of scope by design (design.md section 6.5): FP8 WMMA/cvt, f16/bf16
; WMMA, s_barrier_signal/wait, gfx12 split waitcnts, saddr-as-optional-
; operand gfx12 globals, v_min/max_num, s_load_b96.
;
; --- s_waitcnt ordering rule (READ THIS) -----------------------------------
; gfx12 split the wait counters into five instructions; gfx11 has the
; classic single s_waitcnt with two counters:
;   * vmcnt(n)    - VMEM (global/flat/DS-buffer) outstanding-request waits;
;   * lgkmcnt(n)  - LDS (LGKM) waits. On gfx11 the K-cache and MC counters
;                   that gfx12 splits out SHARE lgkmcnt; a kernel that used
;                   R4_S_WAIT_KMCNT on gfx12 must fold that wait into the
;                   lgkmcnt budget here.
; The combined form `s_waitcnt vmcnt(a) lgkmcnt(b)` is ONE instruction that
; waits on both counters at once - prefer it over two single-counter waits.
; Note the encodings are NOT a linear composition (see the macro bodies):
; the vmcnt-only form sets bits [9:8]=0b11, the combined/lgkm-only forms
; leave them 0. The golden tests pin every legal operand range.
;
; --- Register operand encodings (GFX11 SOP sdst/sreg fields) ---------------
; Plain SGPRs s0..s105 encode as 0..105 and VGPRs v0..v255 as 0..255 in
; their instruction fields. Special registers encode DIFFERENTLY from
; gfx12 (verified on strix-1 with llvm-mc gfx1151 s_mov_b32 probes):
;
;   special        gfx11   gfx12
;   vcc_lo         0xEA    0x6A
;   vcc_hi         0xEB    0x6B
;   ttmpN          0xEC+N  0x75+N   (ttmp0..ttmp15)
;   null           0xFC    0x7C
;   m0             0xFD    0x7D
;   exec_lo        0xFE    0x7E
;   exec_hi        0xFF    0x7F
;
; Do NOT reuse the gfx12 numeric values on gfx11.
; ============================================================================

%define S_VCC_LO        0xEA
%define S_VCC_HI        0xEB
%define S_TTMP0         0xEC            ; ttmpN = 0xEC + N  (N = 0..15)
%define S_TTMP9         0xF5            ; GFX11 ttmp9 is NOT tgid_x here
%define S_NULL          0xFC
%define S_M0            0xFD
%define S_EXEC_LO       0xFE
%define S_EXEC_HI       0xFF

; ============================================================================
; SOP2/SOPP - identical on gfx1151, copy-promoted (isa-delta 4.1)
; ============================================================================

; s_endpgm - 0xBFB00000 (byte-identical to gfx12 R4_S_ENDPGM)
%macro R4_S_ENDPGM 0
    dd 0xBFB00000
%endmacro

; ============================================================================
; Barriers
; ============================================================================

; s_barrier - classic single-instruction workgroup barrier (0xBFBD0000;
; note isa-delta.md 4.3 quotes 0xBDBD0000 — a typo, llvm-mc is golden).
; gfx12's R4_S_BARRIER (s_barrier_signal + s_barrier_wait pair) does NOT
; exist on gfx11; do not substitute one for the other without re-validating
; the kernel's synchronisation structure (isa-delta 4.3).
%macro R11_S_BARRIER 0
    dd 0xBFBD0000
%endmacro

; ============================================================================
; s_waitcnt - single instruction, two counters (isa-delta 4.2)
; ============================================================================

; s_waitcnt vmcnt(n) - wait until <= n outstanding VMEM requests, n = 0..63.
; Encoded as 0xBF890000 | (n << 10) | 0x3F7.  (bits [9:8]=0b11 mark the
; vmcnt-only form; lgkmcnt defaults to 15 = no wait.)
%macro R11_S_WAITCNT_VM 1
    dd (0xBF890000 | (((%1) & 0x3F) << 10) | 0x3F7)
%endmacro

; s_waitcnt lgkmcnt(n) - wait until <= n outstanding LGKM (LDS/K/MC)
; requests, n = 0..15.  Encoded as 0xBF89FC07 | (n << 4).
; (vmcnt defaults to 63 = no wait.)
%macro R11_S_WAITCNT_LGKM 1
    dd (0xBF89FC07 | (((%1) & 0xF) << 4))
%endmacro

; s_waitcnt vmcnt(vm) lgkmcnt(lg) - ONE instruction waiting on both
; counters, vm = 0..63, lg = 0..15.
; Encoded as 0xBF890000 | (vm << 10) | (lg << 4) | 0x07.
%macro R11_S_WAITCNT_VMLGKM 2
    dd (0xBF890000 | (((%1) & 0x3F) << 10) | (((%2) & 0xF) << 4) | 0x07)
%endmacro

; ============================================================================
; Global memory - 64-bit V_MUBUF (isa-delta 4.4)
;
; gfx11 MUBUF operands (llvm-mc syntax, mirrored by the macros):
;   global_load_b32  vdst, vaddr, s[saddr:saddr+1] [, offset:off]
;   global_store_b32 vdata, vaddr, s[saddr:saddr+1] [, offset:off]
; The saddr operand is the SGPR-pair resource handle and is REQUIRED on
; gfx11 (unlike gfx12, where saddr is an optional fast-path extra operand).
; off is a 13-bit signed value: -4096..4095.
;
; Encoding (dword 0 is little-endian in the file):
;   dw0 = 0xDC520000 | (off & 0x1FFF)   (load)
;   dw0 = 0xDC6A0000 | (off & 0x1FFF)   (store)
;   dw1 = (vdst  << 24) | (saddr << 16) | vaddr          (load)
;   dw1 = (saddr << 16) | (vaddr <<  8) | vdata          (store)
; ============================================================================

; global_load_b32 vdst, vaddr, saddr, off
%macro R11_GLOBAL_LOAD_B32 4
    dd (0xDC520000 | ((%4) & 0x1FFF))
    dd ((((%1) & 0xFF) << 24) | (((%3) & 0xFF) << 16) | ((%2) & 0xFF))
%endmacro

; global_store_b32 vdata, vaddr, saddr, off
%macro R11_GLOBAL_STORE_B32 4
    dd (0xDC6A0000 | ((%4) & 0x1FFF))
    dd ((((%3) & 0xFF) << 16) | (((%2) & 0xFF) << 8) | ((%1) & 0xFF))
%endmacro