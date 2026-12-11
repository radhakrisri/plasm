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
; their instruction fields. Special registers (verified on strix-1 with
; llvm-mc gfx1151 s_mov_b32 probes) are IDENTICAL to gfx12:
;
;   special        gfx11/gfx12
;   vcc_lo         0x6A
;   vcc_hi         0x6B
;   ttmpN          0x6C+N   (ttmp0..ttmp15; ttmp9=0x75 is workgroup_id_x)
;   null           0x7C
;   m0             0x7D
;   exec_lo        0x7E
;   exec_hi        0x7F
;
; Note: the "off" global-memory form below encodes saddr = 0x7C (S_NULL).
; ============================================================================

%define S_VCC_LO        0x6A
%define S_VCC_HI        0x6B
%define S_TTMP0         0x6C            ; ttmpN = 0x6C + N  (N = 0..15)
%define S_TTMP9         0x75            ; workgroup_id_x (as on gfx12)
%define S_NULL          0x7C
%define S_M0            0x7D
%define S_EXEC_LO       0x7E
%define S_EXEC_HI       0x7F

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
; llvm-mc operand order (mirrored by the macros; confirmed against clang
; output for `p[i] = v` on gfx1151):
;   global_load_bXX   vdst,   vaddr, s[saddr:saddr+1] [, offset:off]
;   global_store_bXX  vaddr,  vdata, s[saddr:saddr+1] [, offset:off]
; NOTE: store takes the ADDRESS first, the DATA second (same order as the
; gfx12 R4_GLOBAL_STORE_B32 macro - ported kernels keep their call sites).
; The saddr operand is the SGPR-pair resource handle and is REQUIRED on
; gfx11 (unlike gfx12, where saddr is an optional fast-path extra operand).
; off is a 13-bit signed value: -4096..4095. Pair-register operands
; (v[5:6] etc.) are given by their base register.
;
; Encoding (dword 0 is little-endian in the file):
;   dw0 = 0xDC000000 | (opbase << 16) | (off & 0x1FFF)
;   dw1 = (vdst  << 24) | (saddr << 16) | vaddr          (load)
;   dw1 = (saddr << 16) | (vaddr <<  8) | vdata          (store)
; opbase: load u8=0x42 i8=0x46 u16=0x4A b32=0x52 b64=0x56 b128=0x5E;
;         store b32=0x6A b64=0x6E b128=0x76.
;
; The "off" form (what clang emits for pointer arithmetic without a
; resource descriptor) is the SAME encoding with saddr = S_NULL (0x7C)
; and a 64-bit VGPR-pair address v[addr:addr+1]; the vaddr field holds
; the pair base:
;   global_load_bXX   vdst, v[addr:addr+1], off [, offset:off]
;   global_store_bXX  v[addr:addr+1], vdata, off [, offset:off]
; ============================================================================

; internal: shared load/store cores (opbase passed as last argument)
%macro _R11_GLOAD 5            ; vdst, vaddr, saddr, off, opbase
    dd (0xDC000000 | ((%5) << 16) | ((%4) & 0x1FFF))
    dd ((((%1) & 0xFF) << 24) | (((%3) & 0xFF) << 16) | ((%2) & 0xFF))
%endmacro

%macro _R11_GSTORE 5           ; vaddr, vdata, saddr, off, opbase
    dd (0xDC000000 | ((%5) << 16) | ((%4) & 0x1FFF))
    dd ((((%3) & 0xFF) << 16) | (((%2) & 0xFF) << 8) | ((%1) & 0xFF))
%endmacro

; --- saddr form -------------------------------------------------------------
%macro R11_GLOBAL_LOAD_U8 4    ; vdst, vaddr, saddr, off
    _R11_GLOAD %1, %2, %3, %4, 0x42
%endmacro

%macro R11_GLOBAL_LOAD_I8 4    ; vdst, vaddr, saddr, off
    _R11_GLOAD %1, %2, %3, %4, 0x46
%endmacro

%macro R11_GLOBAL_LOAD_U16 4   ; vdst, vaddr, saddr, off
    _R11_GLOAD %1, %2, %3, %4, 0x4A
%endmacro

; global_load_b32 vdst, vaddr, saddr, off
%macro R11_GLOBAL_LOAD_B32 4
    _R11_GLOAD %1, %2, %3, %4, 0x52
%endmacro

%macro R11_GLOBAL_LOAD_B64 4   ; vdst = pair base (v[5:6] -> 5)
    _R11_GLOAD %1, %2, %3, %4, 0x56
%endmacro

%macro R11_GLOBAL_LOAD_B128 4  ; vdst = 4-reg group base
    _R11_GLOAD %1, %2, %3, %4, 0x5E
%endmacro

; global_store_b32 vaddr, vdata, saddr, off  (address FIRST, data second)
%macro R11_GLOBAL_STORE_B32 4
    _R11_GSTORE %1, %2, %3, %4, 0x6A
%endmacro

%macro R11_GLOBAL_STORE_B64 4  ; vaddr = pair base; vdata = 2-reg base
    _R11_GSTORE %1, %2, %3, %4, 0x6E
%endmacro

%macro R11_GLOBAL_STORE_B128 4 ; vaddr = pair base; vdata = 4-reg base
    _R11_GSTORE %1, %2, %3, %4, 0x76
%endmacro

; --- "off" form: 64-bit VGPR-pair address, S_NULL resource ------------------
; Same encoding as the saddr form with saddr = S_NULL; the vaddr operand
; is the base of an implicit 64-bit VGPR pair.
%macro R11_GLOBAL_LOAD_B32_OFF 3   ; vdst, vaddr_pair_base, off
    _R11_GLOAD %1, %2, S_NULL, %3, 0x52
%endmacro

%macro R11_GLOBAL_LOAD_B64_OFF 3   ; vdst = pair base, vaddr_pair_base, off
    _R11_GLOAD %1, %2, S_NULL, %3, 0x56
%endmacro

%macro R11_GLOBAL_LOAD_B128_OFF 3
    _R11_GLOAD %1, %2, S_NULL, %3, 0x5E
%endmacro

%macro R11_GLOBAL_STORE_B32_OFF 3  ; vaddr_pair_base, vdata, off
    _R11_GSTORE %1, %2, S_NULL, %3, 0x6A
%endmacro

%macro R11_GLOBAL_STORE_B64_OFF 3  ; vaddr_pair_base, vdata = 2-reg base, off
    _R11_GSTORE %1, %2, S_NULL, %3, 0x6E
%endmacro

%macro R11_GLOBAL_STORE_B128_OFF 3
    _R11_GSTORE %1, %2, S_NULL, %3, 0x76
%endmacro