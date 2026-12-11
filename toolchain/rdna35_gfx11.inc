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
; Global memory - 64-bit V_MUBUF, "off" form (isa-delta 4.4, design 6.2)
;
; Per design 6, the gfx1151 global macros take NO saddr operand: the address
; is a full 64-bit VGPR pair v[addr:addr+1] and the resource field is
; S_NULL (0x7C). This is the form clang emits for flat-pointer access on
; gfx1151 (ground truth: clang -mcpu=gfx1151 for `p[i] = v` emits
; `global_store_b32 v[addr:addr+1], vdata, off`). The gfx12
; saddr/resource-descriptor form is OUT OF SCOPE (design 6.5), so macro
; arity drops from gfx12's 4 to 3 and call sites must be updated - that is
; intended.
;
; llvm-mc syntax (mirrored by the macros):
;   global_load_bXX   vdst, v[addr:addr+1], off [, offset:off]
;   global_store_bXX  v[addr:addr+1], vdata, off [, offset:off]
; Store takes the ADDRESS first, the DATA second (matches clang and the
; gfx12 R4_GLOBAL_STORE_B32 call sites). off is a 13-bit signed value:
; -4096..4095. Pair-register operands are given by their base register
; (v[5:6] -> 5).
;
; Encoding (dword 0 is little-endian in the file):
;   dw0 = 0xDC000000 | (opbase << 16) | (off & 0x1FFF)
;   dw1 = (vdst  << 24) | (S_NULL << 16) | vaddr      (load)
;   dw1 = (S_NULL << 16) | (vdata <<  8) | vaddr      (store)
; opbase: load u8=0x42 i8=0x46 u16=0x4A b32=0x52 b64=0x56 b128=0x5E;
;         store b32=0x6A b64=0x6E b128=0x76.
; ============================================================================

; internal: shared load/store cores (off form: resource field = S_NULL)
%macro _R11_GLOAD 4            ; vdst, vaddr (pair base), off, opbase
    dd (0xDC000000 | ((%4) << 16) | ((%3) & 0x1FFF))
    dd ((((%1) & 0xFF) << 24) | (S_NULL << 16) | ((%2) & 0xFF))
%endmacro

%macro _R11_GSTORE 4           ; vaddr (pair base), vdata, off, opbase
    dd (0xDC000000 | ((%4) << 16) | ((%3) & 0x1FFF))
    dd ((S_NULL << 16) | (((%2) & 0xFF) << 8) | ((%1) & 0xFF))
%endmacro

; --- loads: (vdst, vaddr pair base, off) ------------------------------------
%macro R11_GLOBAL_LOAD_U8 3
    _R11_GLOAD %1, %2, %3, 0x42
%endmacro

%macro R11_GLOBAL_LOAD_I8 3
    _R11_GLOAD %1, %2, %3, 0x46
%endmacro

%macro R11_GLOBAL_LOAD_U16 3
    _R11_GLOAD %1, %2, %3, 0x4A
%endmacro

; global_load_b32 vdst, v[addr:addr+1], off
%macro R11_GLOBAL_LOAD_B32 3
    _R11_GLOAD %1, %2, %3, 0x52
%endmacro

%macro R11_GLOBAL_LOAD_B64 3   ; vdst = pair base (v[5:6] -> 5)
    _R11_GLOAD %1, %2, %3, 0x56
%endmacro

%macro R11_GLOBAL_LOAD_B128 3  ; vdst = 4-reg group base
    _R11_GLOAD %1, %2, %3, 0x5E
%endmacro

; --- stores: (vaddr pair base, vdata, off) - address FIRST, data second -----
%macro R11_GLOBAL_STORE_B32 3
    _R11_GSTORE %1, %2, %3, 0x6A
%endmacro

%macro R11_GLOBAL_STORE_B64 3  ; vaddr = pair base; vdata = 2-reg base
    _R11_GSTORE %1, %2, %3, 0x6E
%endmacro

%macro R11_GLOBAL_STORE_B128 3 ; vaddr = pair base; vdata = 4-reg base
    _R11_GSTORE %1, %2, %3, 0x76
%endmacro

; ============================================================================
; Scalar memory (SMEM) - classic SMECMD scalar loads (isa-delta 4.5)
;
; gfx1151 SMEM uses the classic (gfx6-11) SMECMD encoding, NOT the gfx12
; SMEM encoding (the gfx12 bytes decode as `s_load_b32 ... glc` garbage on
; gfx11). Two dwords:
;   dw0 = 0xF4000000 | (sdst << 6) | ((sbase >> 1) & 0x3F) | (width << 16)
;   dw1 = (S_NULL << 25) | (offset & 0x1FFFFF)
; sdst is the destination base register (single for b32, pair/group base
; for the wide loads); sbase is the EVEN source-pair base (the field holds
; sbase>>1). width sel: b32=0x00, b64=0x04, b128=0x08, b256=0x0C. There is
; no b96 on gfx1151 (design 6.5) - split it into a b64 + b32 load.
;
; The offset is a 21-bit SIGNED value in bits[20:0]: -0x100000..0xFFFFF.
; IMPORTANT (why b32 is NOT a gfx12 copy-promote): the gfx12 R4_S_LOAD_B32
; masks the offset 24-bit, so a negative offset sign-extends across bits
; [23:0] (gfx12 -16 -> dw1 0xF8FFFFF0), whereas gfx1151 keeps a 21-bit
; field with bits[23:21]=0 (gfx1151 -16 -> dw1 0xF81FFFF0). Positive
; offsets below 2^21 encode identically on both; negative offsets do not.
; llvm-mc is golden, so every gfx1151 SMEM macro uses the 21-bit mask.
;
; Call signature matches the gfx12 R4_S_LOAD_* macros (sdst, sbase, offset)
; so ported kernels keep their argument order.
; ============================================================================

%macro R11_S_LOAD_B32 3        ; sdst, sbase (even), ioffset (21-bit signed)
    dd (0xF4000000 | (((%1) & 0x7F) << 6) | (((%2) >> 1) & 0x3F))
    dd ((S_NULL << 25) | ((%3) & 0x001FFFFF))
%endmacro

%macro R11_S_LOAD_B64 3        ; sdst = pair base; sbase (even); ioffset
    dd (0xF4040000 | (((%1) & 0x7F) << 6) | (((%2) >> 1) & 0x3F))
    dd ((S_NULL << 25) | ((%3) & 0x001FFFFF))
%endmacro

%macro R11_S_LOAD_B128 3       ; sdst = 4-reg group base; sbase; ioffset
    dd (0xF4080000 | (((%1) & 0x7F) << 6) | (((%2) >> 1) & 0x3F))
    dd ((S_NULL << 25) | ((%3) & 0x001FFFFF))
%endmacro

%macro R11_S_LOAD_B256 3       ; sdst = 8-reg group base; sbase; ioffset
    dd (0xF40C0000 | (((%1) & 0x7F) << 6) | (((%2) >> 1) & 0x3F))
    dd ((S_NULL << 25) | ((%3) & 0x001FFFFF))
%endmacro