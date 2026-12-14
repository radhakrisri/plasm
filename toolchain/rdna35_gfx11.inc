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
;   ttmpN          0x6C+N   (ttmp0..ttmp15; NOT system regs on gfx1151 -
;                            see the workgroup_id_x note below)
;   null           0x7C
;   m0             0x7D
;   exec_lo        0x7E
;   exec_hi        0x7F
;
; Note: the "off" global-memory form below encodes saddr = 0x7C (S_NULL).
;
; --- workgroup_id_x on gfx1151 is s2, NOT ttmp9 -----------------------------
; The gfx12 table above is WRONG for gfx11: ttmp9 (0x75) is a plain scratch
; register here.  The compute processor places workgroup_id_x in USER SGPR
; s2 at wave launch (measured on strix-2, clang -mcpu=gfx1151: every real
; kernel opens `s_mov_b32 s3, s2` before zeroing s2; descriptor shows
; .amdhsa_system_sgpr_workgroup_id_x 1, USER_SGPR 2, TGID_X_EN 1).
; Reading ttmp9 for the group id made every workgroup compute group 0.
; ============================================================================

%define S_VCC_LO        0x6A
%define S_VCC_HI        0x6B
%define S_TTMP0         0x6C            ; ttmpN = 0x6C + N  (N = 0..15)
%define S_TTMP9         0x75            ; scratch on gfx1151 (NOT workgroup_id_x - that is s2)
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
%if ((%3) < -4096) | ((%3) > 4095)
%error "R11 MUBUF offset %3 out of signed 13-bit range (-4096..4095); split the access or use a second SGPR pointer"
%endif
    dd (0xDC000000 | ((%4) << 16) | ((%3) & 0x1FFF))
    dd ((((%1) & 0xFF) << 24) | (S_NULL << 16) | ((%2) & 0xFF))
%endmacro

%macro _R11_GSTORE 4           ; vaddr (pair base), vdata, off, opbase
%if ((%3) < -4096) | ((%3) > 4095)
%error "R11 MUBUF offset %3 out of signed 13-bit range (-4096..4095); split the access or use a second SGPR pointer"
%endif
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
; Global memory - classic MUBUF "saddr" form: addr = s[saddr:saddr+1] + voffset + off
;
; The off form above takes a full 64-bit VGPR-pair address.  Kernels whose
; pointers come from the kernarg keep them in SGPR pairs and use the classic
; saddr form instead - no S->V moves, one less VGPR pair per pointer.  This
; is the form the hardware-verified kernels/gfx1151/k_smoke.asm uses
; (`global_store_b32 v0, v1, s[0:1]` -> dw1 0x00000100, golden on strix-1).
; (design.md 6.5 excludes gfx12's OPTIONAL-saddr-operand globals; the classic
; saddr form is gfx11-native and llvm-mc-golden in the tests.)
;
; saddr is the RAW SGPR pair register number (s[4:5] -> 4; the hardware adds
; 1 internally, there is no even-alignment requirement on the field).  voffset
; is a single VGPR; off is the same 13-bit signed field as the off form.
;
; Encoding (dword 0 is little-endian in the file):
;   dw0 = 0xDC000000 | (opbase << 16) | (off & 0x1FFF)
;   dw1 = (vdst  << 24) | (saddr << 16) | voffset          (load)
;   dw1 = (saddr << 16) | (vdata <<  8) | voffset          (store)
; opbase values are the same as the off form.
;
; llvm-mc syntax (mirrored by the macros):
;   global_load_bXX   vdst, voffset, s[saddr:saddr+1] [, offset:off]
;   global_store_b32  voffset, vdata, s[saddr:saddr+1] [, offset:off]
; (llvm-mc rejects global_store_b64 in the saddr form on gfx1151; use two
; b32 stores or the off form if a 64-bit store is ever needed.)
; ============================================================================

; internal: shared load/store cores (saddr form)
%macro _R11_GLOAD_SADDR 5       ; vdst, voffset, saddr, off, opbase
%if ((%4) < -4096) | ((%4) > 4095)
%error "R11 MUBUF offset %4 out of signed 13-bit range (-4096..4095); split the access or use a second SGPR pointer"
%endif
    dd (0xDC000000 | ((%5) << 16) | ((%4) & 0x1FFF))
    dd ((((%1) & 0xFF) << 24) | (((%3) & 0xFF) << 16) | ((%2) & 0xFF))
%endmacro

%macro _R11_GSTORE_SADDR 5      ; voffset, vdata, saddr, off, opbase
%if ((%4) < -4096) | ((%4) > 4095)
%error "R11 MUBUF offset %4 out of signed 13-bit range (-4096..4095); split the access or use a second SGPR pointer"
%endif
    dd (0xDC000000 | ((%5) << 16) | ((%4) & 0x1FFF))
    dd (((%3) & 0xFF) << 16) | (((%2) & 0xFF) << 8) | ((%1) & 0xFF)
%endmacro

; --- loads: (vdst, voffset, saddr) ------------------------------------------
%macro R11_GLOBAL_LOAD_SADDR_U16 3
    _R11_GLOAD_SADDR %1, %2, %3, 0, 0x4A
%endmacro

; global_load_b32 vdst, voffset, s[saddr:saddr+1] [, offset:off]
; The optional 4th argument is the 13-bit signed byte offset (default 0), so a
; single base pointer can address fixed sub-rows - e.g. the QK-norm+RoPE gate
; half at +1024 within a 512-float row.  3-arg call sites are unchanged
; (off defaults to 0); the 4-arg form is golden-tested against llvm-mc.
%macro R11_GLOBAL_LOAD_SADDR_B32 3-4 0
    _R11_GLOAD_SADDR %1, %2, %3, %4, 0x52
%endmacro

%macro R11_GLOBAL_LOAD_SADDR_B64 3   ; vdst = pair base (v[5:6] -> 5)
    _R11_GLOAD_SADDR %1, %2, %3, 0, 0x56
%endmacro

%macro R11_GLOBAL_LOAD_SADDR_B128 3  ; vdst = 4-register group base
    _R11_GLOAD_SADDR %1, %2, %3, 0, 0x5E
%endmacro

; --- store: (voffset, vdata, saddr [, off]) - offset FIRST, data second -----
; Optional 4th argument = 13-bit signed byte offset (default 0), mirroring the
; load above (e.g. the rotated y1 half stored at +128).
%macro R11_GLOBAL_STORE_SADDR_B32 3-4 0
    _R11_GSTORE_SADDR %1, %2, %3, %4, 0x6A
%endmacro

; ============================================================================
; 64-byte HSA kernel_descriptor_t (data, not ISA - layout is arch-neutral)
;
; R11_KERNEL_DESC entry_off, kernarg_sz, lds_bytes, vgprs, sgprs, rsrc2_extra
; Same layout as gfx12's RDNA4_KERNEL_DESC.  RSRC1 note (LLVM AMDGPUUsage,
; GFX6-GFX12): GRANULATED_WAVEFRONT_SGPR_COUNT (bits [9:6]) is reserved and
; must be 0 on GFX10+ (SGPRs are fully allocated - 106 user SGPRs on gfx11,
; which is why k_smoke works with 0); the field that matters is
; GRANULATED_WORKITEM_VGPR_COUNT (bits [5:0]) = ceil(vgprs/8) - 1 for wave32.
; The formula below produces exactly that for vgprs that are multiples of 8
; ((vgprs-1)/8: 24 VGPRs -> 2).  RSRC2 = 0x4 | rsrc2_extra (0x80 is the bit
; the hardware-verified k_smoke / gfx12 descriptors use).
;
; RSRC1 upper bits 0xE0AF0000 are the gfx1151 value the ROCm toolchain emits
; (measured on strix-1, ROCm LLVM 24; golden test
; tests/gfx1151/test_rdna35_encodings.py::test_kernel_descriptor_*):
;   - clang linked HSACO descriptor (k.kd / k2.kd): 0xE0AF0000 (invariant)
;   - llvm-mc .amdhsa_kernel stub:                  0xE0AC0000 (invariant)
; They agree on bits [31:29]=0b111, [23:20]=0xA, [19:18]=0b11; clang alone
; also sets [17:16].  The previous 0xE00F0000 was missing [23:20]=0xA, which
; both tools set; the macro now matches clang (the shipping toolchain, whose
; output is hardware-verified in the field).  rsrc1[5:0] = (vgprs-1)/8 is
; verified against llvm-mc (vgpr 9->1, 24->2, 32->3).
; ============================================================================
%macro R11_KERNEL_DESC 6
    dd (%3)                                 ; +0x00: group_segment_fixed_size (LDS)
    dd 0                                    ; +0x04: private_segment_fixed_size
    dd (%2)                                 ; +0x08: kernarg_size
    dd 0                                    ; +0x0C: reserved
    dq (%1)                                 ; +0x10: kernel_code_entry_byte_offset
    times 20 db 0                           ; +0x18..+0x2B: reserved
    dd 0x00000010                           ; +0x2C: compute_pgm_rsrc3 (clang k.kd=0x10; llvm-mc stub=0)
    dd (0xE0AF0000 | (((%4) - 1) / 8))      ; +0x30: compute_pgm_rsrc1 (clang gfx1151 value)
    dd (0x00000004 | (%6))                  ; +0x34: compute_pgm_rsrc2
    dw 0x0408                               ; +0x38: kernel_code_properties (kernarg+wave32)
    times 6 db 0                            ; +0x3A..+0x3F: reserved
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
; ===========================================================================
; COPY-PROMOTED FROM toolchain/rdna4_gfx12.inc  (design.md S6.1)
;
; These 75 macros have byte-identical encodings on gfx1151 (verified by
; scripts/isa/encdiff.py: class 'same', and isa-delta.md S4).  Copied verbatim
; so a ported kernel keeps a single include.  Names stay R4_* so encdiff keeps
; validating them against the golden llvm-mc/objdump decode.
;
; Operand-encoder helpers below are arch-independent VOP3 selectors.
; ===========================================================================

%define R_IMM(n)        (128 + (n))     ; inline int constant 0..64
%define R_NEG(n)        (192 + (n))     ; inline neg int constant -1..-16
; Inline float constants (copy-promoted from gfx12 rdna4_gfx12.inc).  Every
; value was verified BYTE-IDENTICAL on gfx1151 with llvm-mc -show-encoding
; (E54): all of `v_mul_f32 v9, <c>, v9` for c in 240..248 encode the inline
; constant directly, so the whole family is safe to promote.  NOTE the value
; of R_INV2PI: 1/(2*pi) = 0.15915494f = 0x3E22F983 (NOT 0x3F22F983, which is
; 2/pi) - measured with python3 struct before promoting.
%define R_F05           240             ; 0.5f
%define R_FN05          241             ; -0.5f
%define R_F1            242             ; 1.0f
%define R_FN1           243             ; -1.0f
%define R_F2            244             ; 2.0f
%define R_FN2           245             ; -2.0f
%define R_F4            246             ; 4.0f
%define R_FN4           247             ; -4.0f
%define R_INV2PI        248             ; 1.0 / (2*pi) = 0.15915494f = 0x3E22F983
%define R_VSRC(v)       (256 + (v))     ; VGPR as 9-bit VOP src operand

%macro R4_DS_BPERMUTE_B32 3         ; vdst, vaddr (lane*4), vdata
    dd 0xDACC0000
    dd ((((%1) & 0xFF) << 24) | (((%3) & 0xFF) << 8) | ((%2) & 0xFF))
%endmacro


%macro R4_DS_LOAD_B32 3             ; vdst, vaddr, offset16
    dd (0xD8D80000 | ((%3) & 0xFFFF))
    dd ((((%1) & 0xFF) << 24) | ((%2) & 0xFF))
%endmacro


%macro R4_DS_STORE_B32 3            ; vaddr, vdata, offset16
    dd (0xD8340000 | ((%3) & 0xFFFF))
    dd ((((%2) & 0xFF) << 8) | ((%1) & 0xFF))
%endmacro


; Scalar ALU operand guard (F3 2026-12-14): user SGPRs are <= 105 and inline
; literals are R_IMM(0..64) = 128..192.  A larger operand (e.g. R_IMM(144) =
; 272) used to be silently masked & 0xFF into a WRONG SGPR reference (encoded
; as s_mul_i32 sX; sY; s16 and faulted with a wild W pointer on strix-1).
; Materialize big constants with R4_S_MOV_B32_LIT into an SGPR first.
%macro R4_S_ADD_CO_CI_U32 3         ; sdst, ssrc0, ssrc1 (op=0x04)
    %if ((%2) > 192) | ((%3) > 192)
    %error "S_ALU operand > 192: not an SGPR nor R_IMM(0..64); would silently wrap to a wrong SGPR"
    %endif
    dd (0x82000000 | (((%1) & 0x7F) << 16) | (((%3) & 0xFF) << 8) | ((%2) & 0xFF))
%endmacro


%macro R4_S_ADD_CO_U32 3            ; sdst, ssrc0, ssrc1 (op=0x00)
    %if ((%2) > 192) | ((%3) > 192)
    %error "S_ALU operand > 192: not an SGPR nor R_IMM(0..64); would silently wrap to a wrong SGPR"
    %endif
    dd (0x80000000 | (((%1) & 0x7F) << 16) | (((%3) & 0xFF) << 8) | ((%2) & 0xFF))
%endmacro


%macro R4_S_AND_B32 3               ; sdst, ssrc0, ssrc1 (op=0x16)
    %if ((%2) > 192) | ((%3) > 192)
    %error "S_ALU operand > 192: not an SGPR nor R_IMM(0..64); would silently wrap to a wrong SGPR"
    %endif
    dd (0x8B000000 | (((%1) & 0x7F) << 16) | (((%3) & 0xFF) << 8) | ((%2) & 0xFF))
%endmacro


%macro R4_S_AND_NOT1_B32 3          ; sdst, ssrc0, ssrc1 (op=0x22)
    %if ((%2) > 192) | ((%3) > 192)
    %error "S_ALU operand > 192: not an SGPR nor R_IMM(0..64); would silently wrap to a wrong SGPR"
    %endif
    dd (0x91000000 | (((%1) & 0x7F) << 16) | (((%3) & 0xFF) << 8) | ((%2) & 0xFF))
%endmacro


%macro R4_S_AND_SAVEEXEC_B32 2      ; sdst, ssrc0
    %if (%2) > 192
    %error "S_ALU operand > 192: not an SGPR nor R_IMM(0..64); would silently wrap to a wrong SGPR"
    %endif
    dd (0xBE802000 | (((%1) & 0x7F) << 16) | ((%2) & 0xFF))
%endmacro


%macro R4_S_BRANCH 1
    dd (0xBFA00000 | ((((%1) - ($ + 4)) >> 2) & 0xFFFF))
%endmacro


%macro R4_S_CBRANCH_EXECNZ 1
    dd (0xBFA60000 | ((((%1) - ($ + 4)) >> 2) & 0xFFFF))
%endmacro


%macro R4_S_CBRANCH_EXECZ 1
    dd (0xBFA50000 | ((((%1) - ($ + 4)) >> 2) & 0xFFFF))
%endmacro


%macro R4_S_CBRANCH_SCC0 1
    dd (0xBFA10000 | ((((%1) - ($ + 4)) >> 2) & 0xFFFF))
%endmacro


%macro R4_S_CBRANCH_SCC1 1
    dd (0xBFA20000 | ((((%1) - ($ + 4)) >> 2) & 0xFFFF))
%endmacro


%macro R4_S_CBRANCH_VCCNZ 1
    dd (0xBFA40000 | ((((%1) - ($ + 4)) >> 2) & 0xFFFF))
%endmacro


%macro R4_S_CBRANCH_VCCZ 1
    dd (0xBFA30000 | ((((%1) - ($ + 4)) >> 2) & 0xFFFF))
%endmacro


%macro R4_S_CMP_EQ_U32 2            ; ssrc0, ssrc1 (op=0x06)
    %if ((%1) > 192) | ((%2) > 192)
    %error "S_ALU operand > 192: not an SGPR nor R_IMM(0..64); would silently wrap to a wrong SGPR"
    %endif
    dd (0xBF060000 | (((%2) & 0xFF) << 8) | ((%1) & 0xFF))
%endmacro


%macro R4_S_CMP_GE_U32 2            ; ssrc0, ssrc1 (op=0x09)
    %if ((%1) > 192) | ((%2) > 192)
    %error "S_ALU operand > 192: not an SGPR nor R_IMM(0..64); would silently wrap to a wrong SGPR"
    %endif
    dd (0xBF090000 | (((%2) & 0xFF) << 8) | ((%1) & 0xFF))
%endmacro


%macro R4_S_CMP_LT_U32 2            ; ssrc0, ssrc1 (op=0x0A)
    %if ((%1) > 192) | ((%2) > 192)
    %error "S_ALU operand > 192: not an SGPR nor R_IMM(0..64); would silently wrap to a wrong SGPR"
    %endif
    dd (0xBF0A0000 | (((%2) & 0xFF) << 8) | ((%1) & 0xFF))
%endmacro


%macro R4_S_LSHL_B32 3              ; sdst, ssrc0, ssrc1 (op=0x08)
    %if ((%2) > 192) | ((%3) > 192)
    %error "S_ALU operand > 192: not an SGPR nor R_IMM(0..64); would silently wrap to a wrong SGPR"
    %endif
    dd (0x84000000 | (((%1) & 0x7F) << 16) | (((%3) & 0xFF) << 8) | ((%2) & 0xFF))
%endmacro


%macro R4_S_LSHR_B32 3              ; sdst, ssrc0, ssrc1 (op=0x0A)
    %if ((%2) > 192) | ((%3) > 192)
    %error "S_ALU operand > 192: not an SGPR nor R_IMM(0..64); would silently wrap to a wrong SGPR"
    %endif
    dd (0x85000000 | (((%1) & 0x7F) << 16) | (((%3) & 0xFF) << 8) | ((%2) & 0xFF))
%endmacro


%macro R4_S_MOV_B32 2               ; sdst, ssrc0
    %if (%2) > 192
    %error "S_ALU operand > 192: not an SGPR nor R_IMM(0..64); would silently wrap to a wrong SGPR"
    %endif
    dd (0xBE800000 | (((%1) & 0x7F) << 16) | ((%2) & 0xFF))
%endmacro


%macro R4_S_MOV_B32_LIT 2           ; sdst, imm32
    dd (0xBE8000FF | (((%1) & 0x7F) << 16))
    dd (%2)
%endmacro


%macro R4_S_MUL_I32 3               ; sdst, ssrc0, ssrc1 (op=0x2C)
    %if ((%2) > 192) | ((%3) > 192)
    %error "S_ALU operand > 192: not an SGPR nor R_IMM(0..64); would silently wrap to a wrong SGPR"
    %endif
    dd (0x96000000 | (((%1) & 0x7F) << 16) | (((%3) & 0xFF) << 8) | ((%2) & 0xFF))
%endmacro


%macro R4_S_NOP 1
    dd (0xBF800000 | ((%1) & 0xFFFF))
%endmacro


%macro R4_S_OR_B32 3                ; sdst, ssrc0, ssrc1 (op=0x18)
    %if ((%2) > 192) | ((%3) > 192)
    %error "S_ALU operand > 192: not an SGPR nor R_IMM(0..64); would silently wrap to a wrong SGPR"
    %endif
    dd (0x8C000000 | (((%1) & 0x7F) << 16) | (((%3) & 0xFF) << 8) | ((%2) & 0xFF))
%endmacro


%macro R4_S_SUB_CO_U32 3            ; sdst, ssrc0, ssrc1 (op=0x01)
    %if ((%2) > 192) | ((%3) > 192)
    %error "S_ALU operand > 192: not an SGPR nor R_IMM(0..64); would silently wrap to a wrong SGPR"
    %endif
    dd (0x80800000 | (((%1) & 0x7F) << 16) | (((%3) & 0xFF) << 8) | ((%2) & 0xFF))
%endmacro


%macro R4_S_XOR_B32 3               ; sdst, ssrc0, ssrc1 (op=0x1A)
    %if ((%2) > 192) | ((%3) > 192)
    %error "S_ALU operand > 192: not an SGPR nor R_IMM(0..64); would silently wrap to a wrong SGPR"
    %endif
    dd (0x8D000000 | (((%1) & 0x7F) << 16) | (((%3) & 0xFF) << 8) | ((%2) & 0xFF))
%endmacro


%macro R4_V_ADD_F32_DPP 4           ; vdst, vsrc0, vsrc1, dpp_ctrl16
    dd (0x060000FA | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9))
    dd (0xFF000000 | (((%4) & 0xFFFF) << 8) | ((%2) & 0xFF))
%endmacro


%macro R4_V_ADD_F32_E32 3           ; vdst, src0, vsrc1 (op=0x03)
    dd ((0x03 << 25) | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
%endmacro


%macro R4_V_ADD_F32_LIT 3           ; vdst, imm32, vsrc1
    dd ((0x03 << 25) | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9) | 0xFF)
    dd (%2)
%endmacro


%macro R4_V_ADD_NC_U32_E32 3        ; vdst, src0, vsrc1 (op=0x25)
    dd ((0x25 << 25) | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
%endmacro


%macro R4_V_AND_B32_E32 3           ; vdst, src0, vsrc1 (op=0x1B)
    dd ((0x1B << 25) | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
%endmacro


%macro R4_V_ASHRREV_I32_E32 3       ; vdst, src0 (shift), vsrc1 (op=0x1A)
    dd ((0x1A << 25) | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
%endmacro


%macro R4_V_BFE_I32 4               ; vdst, src0, offset, width (op=0x211)
    dd (0xD6110000 | ((%1) & 0xFF))
    dd ((((%4) & 0x1FF) << 18) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro


%macro R4_V_BFE_U32 4               ; vdst, src0, offset, width (op=0x210)
    dd (0xD6100000 | ((%1) & 0xFF))
    dd ((((%4) & 0x1FF) << 18) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro


%macro R4_V_CMP_EQ_U32_E32 2        ; src0, vsrc1 -> vcc_lo = (src0 == vsrc1)
    dd (0x7C940000 | (((%2) & 0xFF) << 9) | ((%1) & 0x1FF))
%endmacro


%macro R4_V_CMP_GE_U32_E32 2        ; src0, vsrc1 -> vcc_lo = (src0 >= vsrc1)
    dd (0x7C9C0000 | (((%2) & 0xFF) << 9) | ((%1) & 0x1FF))
%endmacro


%macro R4_V_CMP_GT_F32_E32 2        ; src0, vsrc1 -> vcc_lo = (src0 > vsrc1)
    dd (0x7C280000 | (((%2) & 0xFF) << 9) | ((%1) & 0x1FF))
%endmacro


%macro R4_V_CMP_GT_U32_E32 2        ; src0, vsrc1 -> vcc_lo = (src0 > vsrc1)
    dd (0x7C980000 | (((%2) & 0xFF) << 9) | ((%1) & 0x1FF))
%endmacro


%macro R4_V_CMP_LE_U32_E32 2        ; src0, vsrc1 -> vcc_lo = (src0 <= vsrc1)
    dd (0x7C960000 | (((%2) & 0xFF) << 9) | ((%1) & 0x1FF))
%endmacro


%macro R4_V_CMP_LT_F32_E32 2        ; src0, vsrc1 -> vcc_lo = (src0 < vsrc1)
    dd (0x7C220000 | (((%2) & 0xFF) << 9) | ((%1) & 0x1FF))
%endmacro


%macro R4_V_CMP_LT_U32_E32 2        ; src0, vsrc1 -> vcc_lo = (src0 < vsrc1)
    dd (0x7C920000 | (((%2) & 0xFF) << 9) | ((%1) & 0x1FF))
%endmacro


%macro R4_V_CMP_NE_U32_E32 2        ; src0, vsrc1 -> vcc_lo = (src0 != vsrc1)
    dd (0x7C9A0000 | (((%2) & 0xFF) << 9) | ((%1) & 0x1FF))
%endmacro


%macro R4_V_CNDMASK_B32_E32 3       ; vdst, src0 (false), vsrc1 (true), implicit vcc_lo (op=0x01)
    dd ((0x01 << 25) | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
%endmacro


%macro R4_V_COS_F32_E32 2           ; vdst, src0 in TURNS = rad/(2*pi) (op=0x36)
    dd (0x7E006C00 | (((%1) & 0xFF) << 17) | ((%2) & 0x1FF))
%endmacro


%macro R4_V_CVT_F32_F16_E32 2       ; vdst, src0 (op=0x0B)
    dd (0x7E001600 | (((%1) & 0xFF) << 17) | ((%2) & 0x1FF))
%endmacro


%macro R4_V_CVT_F32_I32_E32 2       ; vdst, src0 (op=0x05)
    dd (0x7E000A00 | (((%1) & 0xFF) << 17) | ((%2) & 0x1FF))
%endmacro


%macro R4_V_CVT_F32_U32_E32 2       ; vdst, src0 (op=0x06)
    dd (0x7E000C00 | (((%1) & 0xFF) << 17) | ((%2) & 0x1FF))
%endmacro


%macro R4_V_CVT_I32_F32_E32 2       ; vdst, src0
    dd (0x7E001100 | (((%1) & 0xFF) << 17) | ((%2) & 0x1FF))
%endmacro


%macro R4_V_DOT4_I32_IU8 4          ; vdst, src0(i8x4), src1(u8x4), src2(i32)
    dd (0xCC164000 | ((%1) & 0xFF))
    dd (0x18000000 | (((%4) & 0x1FF) << 18) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro


%macro R4_V_EXP_F32_E32 2           ; vdst, src0 (op=0x25, computes 2^x)
    dd (0x7E004A00 | (((%1) & 0xFF) << 17) | ((%2) & 0x1FF))
%endmacro


%macro R4_V_FMAC_F32_E32 3          ; vdst += src0 * vsrc1 (op=0x2B)
    dd ((0x2B << 25) | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
%endmacro


%macro R4_V_FMA_F32 4               ; vdst, src0, src1, src2 (op=0x213)
    dd (0xD6130000 | ((%1) & 0xFF))
    dd ((((%4) & 0x1FF) << 18) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro


%macro R4_V_LOG_F32_E32 2           ; vdst, src0 (op=0x27, computes log2(x))
    dd (0x7E004E00 | (((%1) & 0xFF) << 17) | ((%2) & 0x1FF))
%endmacro


%macro R4_V_LSHLREV_B32_E32 3       ; vdst, src0 (shift), vsrc1 (op=0x18)
    dd ((0x18 << 25) | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
%endmacro


%macro R4_V_LSHRREV_B32_E32 3       ; vdst, src0 (shift), vsrc1 (op=0x19)
    dd ((0x19 << 25) | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
%endmacro


%macro R4_V_MAD_U32_U24 4           ; vdst, src0, src1, src2 (op=0x20B)
    dd (0xD60B0000 | ((%1) & 0xFF))
    dd ((((%4) & 0x1FF) << 18) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro


%macro R4_V_MOV_B32_E32 2           ; vdst, src0 (9-bit)
    dd (0x7E000200 | (((%1) & 0xFF) << 17) | ((%2) & 0x1FF))
%endmacro


%macro R4_V_MOV_B32_LIT 2           ; vdst, imm32
    dd (0x7E0002FF | (((%1) & 0xFF) << 17))
    dd (%2)
%endmacro


%macro R4_V_MUL_F32_E32 3           ; vdst, src0, vsrc1 (op=0x08)
    dd ((0x08 << 25) | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
%endmacro


%macro R4_V_MUL_F32_LIT 3           ; vdst, imm32, vsrc1
    dd ((0x08 << 25) | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9) | 0xFF)
    dd (%2)
%endmacro


%macro R4_V_MUL_LO_U32 3            ; vdst, src0, src1 (op=0x32C)
    dd (0xD72C0000 | ((%1) & 0xFF))
    dd ((((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro


%macro R4_V_OR_B32_E32 3            ; vdst, src0, vsrc1 (op=0x1C)
    dd ((0x1C << 25) | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
%endmacro


%macro R4_V_PERM_B32 4              ; vdst, src0, src1, src2
    dd (0xD6440000 | ((%1) & 0xFF))
    dd ((((%4) & 0x1FF) << 18) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro


%macro R4_V_RCP_F32_E32 2           ; vdst, src0 (op=0x2A)
    dd (0x7E005400 | (((%1) & 0xFF) << 17) | ((%2) & 0x1FF))
%endmacro


%macro R4_V_READFIRSTLANE_B32 2     ; sdst (7-bit), vsrc0 (8-bit VGPR)
    dd (0x7E000500 | (((%1) & 0x7F) << 17) | ((%2) & 0xFF))
%endmacro


%macro R4_V_RNDNE_F32_E32 2         ; vdst, src0
    dd (0x7E004700 | (((%1) & 0xFF) << 17) | ((%2) & 0x1FF))
%endmacro


%macro R4_V_RSQ_F32_E32 2           ; vdst, src0 (op=0x2E)
    dd (0x7E005C00 | (((%1) & 0xFF) << 17) | ((%2) & 0x1FF))
%endmacro


%macro R4_V_SIN_F32_E32 2           ; vdst, src0 in TURNS = rad/(2*pi) (op=0x35)
    dd (0x7E006A00 | (((%1) & 0xFF) << 17) | ((%2) & 0x1FF))
%endmacro


%macro R4_V_SUBREV_F32_E32 3        ; vdst, src0, vsrc1 -> vsrc1 - src0 (op=0x05)
    dd ((0x05 << 25) | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
%endmacro


%macro R4_V_SUB_F32_E32 3           ; vdst, src0, vsrc1 -> src0 - vsrc1 (op=0x04)
    dd ((0x04 << 25) | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
%endmacro


%macro R4_V_SUB_NC_U32_E32 3        ; vdst, src0, vsrc1 (op=0x26)
    dd ((0x26 << 25) | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
%endmacro


%macro R4_V_XOR_B32_E32 3           ; vdst, src0, vsrc1 (op=0x1D)
    dd ((0x1D << 25) | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
%endmacro


; Composite wave32 all-lane f32 sum.  Sub-macros are byte-identical; the only
; gfx12-specific piece was s_wait_dscnt, remapped to s_waitcnt lgkmcnt (gfx11
; has no separate dscnt -- DS ops increment lgkmcnt).  See isa-delta.md S4.
%macro R4_WAVE32_SUM_F32 2          ; vdst, vtmp
    R4_V_ADD_F32_DPP     %1, %1, %1, 0x00B1         ; quad_perm:[1,0,3,2] (xor 1)
    R4_V_ADD_F32_DPP     %1, %1, %1, 0x004E         ; quad_perm:[2,3,0,1] (xor 2)
    R4_V_ADD_F32_DPP     %1, %1, %1, 0x0164         ; row_xmask:4         (xor 4)
    R4_V_ADD_F32_DPP     %1, %1, %1, 0x0168         ; row_xmask:8         (xor 8)
    R4_V_MOV_B32_E32     %2, R_IMM(64)              ; lane 16 * 4 = 64
    R4_DS_BPERMUTE_B32   %2, %2, %1                 ; lane 0 reads lane 16
    R11_S_WAITCNT_LGKM   0                  ; gfx11: DS folds into lgkmcnt (no dscnt)
    R4_V_ADD_F32_E32     %1, R_VSRC(%1), %2
%endmacro


; =====================================================================
; BATCH 5 (design 6.2/6.3): dot4 i8 re-derivation, classic min/max, WMMA
; =====================================================================

; v_dot4_i32_i8 (design 6.3).  gfx12's R4_V_DOT4_I32_I8 encodes iu8 + neg_lo
; via the 0x78000000 dw1 bits (isa-delta 4.7); gfx1151 instead has a NATIVE
; signed v_dot4_i32_i8.  This re-derives the macro on the llvm-mc-native gfx11
; encoding so kernels calling R4_V_DOT4_I32_I8 get correct signed-i8
; semantics on gfx1151 (the 544 gfx12 call sites must be re-verified for sign
; handling in F3).  Verified byte-for-byte against llvm-mc gfx1151.
;   dw0 = 0xCC164000 | dst
;   dw1 = 0x78000000 | (src2 << 18) | (src1 << 9) | src0
;   fields are full 9-bit VOP3P source operands: src0=bits[8:0],
;   src1=bits[17:9], src2=bits[26:18]. Pass R_VSRC(v) for a VGPR and
;   R_IMM(n) for an inline int constant.
;   HAZARD (fixed 2026-12-14): this macro used to hard-set the VGPR bit of
;   every field (base 0x7C020100) and mask with & 0xFF, so R_IMM(0) (=128)
;   encoded as v128, an unallocated register. k_gemv_q8 therefore accumulated
;   onto garbage and returned NaN. Golden-pinned vs llvm-mc gfx1151.
%macro R4_V_DOT4_I32_I8 4           ; vdst, src0(i8x4), src1(i8x4), src2(i32)
    dd (0xCC164000 | ((%1) & 0xFF))
    dd (0x78000000 | (((%4) & 0x1FF) << 18) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro


; v_min_f32 / v_max_f32 (classic, design 6.2).  gfx1151 has NO
; v_min_num_f32/v_max_num_f32 (llvm-mc rejects them); it offers only the
; CLASSIC v_min_f32/v_max_f32, which have DIFFERENT NaN semantics (classic
; propagates NaN, the NUM variants ignore it).  Kernels written against the
; gfx12 NUM variants must clamp explicitly on gfx11 (isa-delta 4.8).
;   dw0 = (op << 25) | (dst << 17) | (src1 << 9) | src0 (9-bit)
;   op = 0x0F (min) / 0x10 (max).  src0 bit [8] is the VGPR/SGPR selector
;   (llvm-mc gfx1151 golden: VGPR src0 -> 0x100|reg, e.g.
;   v_max_f32_e32 v1, v10, v3 -> src0 = 0x10A; SGPR src0 -> reg, e.g.
;   v_min_f32_e32 v12, s22, v12 -> src0 = 0x016), so pass it through with
;   & 0x1FF: R_VSRC(v) = 0x100|v for VGPR sources, bare n for SGPR sources.
;   Do NOT OR a constant 0x100 into src0: that forces SGPR sources to be
;   read as (uninitialized) VGPRs - it silently corrupted the Q8_1 clamp
;   (d = amax/127 stayed right via R_VSRC, but s = d*sum(q) and the i8
;   codes became CWSR garbage because min/max read v22/v23 instead of
;   s22/s23 holding +/-127.0f).
%macro R11_V_MIN_F32_E32 3          ; vdst, src0 (9-bit: bare=SGPR, R_VSRC=VGPR), vsrc1 (op=0x0F)
    dd ((0x0F << 25) | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
%endmacro


%macro R11_V_MAX_F32_E32 3          ; vdst, src0 (9-bit: bare=SGPR, R_VSRC=VGPR), vsrc1 (op=0x10)
    dd ((0x10 << 25) | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
%endmacro


; WMMA iu8 / iu4 (design 6.2, isa-delta 4.9).  gfx1151 WMMA fragment layout
; differs from gfx12: iu8 uses 4-VGPR A/B fragments (gfx12 uses 2), and iu4
; (opcode 0xCC45) is gfx1151-only.  gfx1151 also requires a 4th immediate
; operand.  iu8 and iu4 share the dw1 layout; only the dw0 opcode nibble
; differs.  Verified byte-for-byte against llvm-mc gfx1151.
;   dw0 = 0xCC444000 (iu8) / 0xCC454000 (iu4) | dst
;   dw1 = 0x1A020100 | (imm << 18) | (B << 9) | A
;   fields: A=bits[7:0], B=bits[16:9], imm=bits[26:18].
%macro R11_V_WMMA_I32_16X16X16_IU8 4 ; vdst(8 VGPRs), vA(4 VGPRs), vB(4 VGPRs), imm
    dd (0xCC444000 | ((%1) & 0xFF))
    dd (0x1A020100 | (((%4) & 0x1FF) << 18) | (((%3) & 0xFF) << 9) | ((%2) & 0xFF))
%endmacro


%macro R11_V_WMMA_I32_16X16X16_IU4 4 ; vdst(8 VGPRs), vA(2 VGPRs), vB(2 VGPRs), imm
    dd (0xCC454000 | ((%1) & 0xFF))
    dd (0x1A020100 | (((%4) & 0x1FF) << 18) | (((%3) & 0xFF) << 9) | ((%2) & 0xFF))
%endmacro



; --- F4/M2: DPP + VOPD encoders for the GDN/GQA fast-kernel ports --------
; Byte-identical to the gfx12 macros (k_delta128_b4_fast.asm local encoders,
; isa-delta 4.1: VOPD 8-byte VOPPD32 encoding and v_mov_b32_dpp are the same
; on gfx1151).  Golden-pinned against llvm-mc --mcpu=gfx1151 in
; tests/gfx1151/test_rdna35_encodings.py.
;
; v_mov_b32_dpp: src0 is 8-bit (VGPR implied, no R_VSRC needed); dpp_ctrl16
; is the raw control word (row_shr:1 -> 0x0111, quad_perm:[1,0,3,2] ->
; 0x00B1, quad_perm:[2,3,0,1] -> 0x004E, row_xmask:4 -> 0x0164,
; row_xmask:8 -> 0x0168).
%macro R11_V_MOV_B32_DPP 3           ; vdst, vsrc0 (8-bit), dpp_ctrl16
    dd (0x7E0002FA | (((%1) & 0xFF) << 17))
    dd (0xFF000000 | (((%3) & 0xFFFF) << 8) | ((%2) & 0xFF))
%endmacro

; VOPD dual-issue (vdstX & vdstY must have opposite parity!).  srcX0/srcY0
; are 9-bit with bit [8] as the VGPR/SGPR selector (pass R_VSRC(n) for
; VGPR sources, same convention as the other VOP3-family macros here);
; srcX1/srcY1 are plain 8-bit register numbers (no selector bit).
; llvm-mc gfx1151 golden: v_dual_mul_f32 v0, v2, v3 ::
; v_dual_mul_f32 v1, v5, v6 -> [02 07 c6 c8] [05 0d 00 00], i.e. the macro
; takes (0, R_VSRC(2), 3, 1, R_VSRC(5), 6).
%macro R11_V_DUAL_FMAC_F32 6         ; vdstX, srcX0(9-bit), vsrcX1, vdstY, srcY0(9-bit), vsrcY1
    dd (0xC8000000 | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
    dd ((((%1) & 0xFF) << 24) | ((((%4) >> 1) & 0x7F) << 17) | (((%6) & 0xFF) << 9) | ((%5) & 0x1FF))
%endmacro


%macro R11_V_DUAL_MUL_F32 6          ; vdstX, srcX0(9-bit), vsrcX1, vdstY, srcY0(9-bit), vsrcY1
    dd (0xC8C60000 | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
    dd ((((%1) & 0xFF) << 24) | ((((%4) >> 1) & 0x7F) << 17) | (((%6) & 0xFF) << 9) | ((%5) & 0x1FF))
%endmacro
