; ============================================================================
; k_gemv_q5_k.asm - Q5_K expert GEMV for gfx1151 (strix-1 / Radeon 890M)
; F3 / issue #9, milestone M2.  Structurally mirrors k_gemv_q4_k.asm (itself
; a mirror of hardware-verified k_gemv_q8.asm): ONE WAVE32 per workgroup,
; block_x=32, grid_x = ceil(M/2)*32, each wave computes TWO rows (row0 =
; TGID_X*2, row1 = row0+1, odd-M clamp), waitcnt placement / descriptor /
; epilogue copied from them.
;
; Kernarg (32 B, same contract as k_gemv_q8):
;   +0x00 u64  y         f32[M]   output (segment 0)
;   +0x08 u64  W         Q5_K     input (segment 1)
;   +0x10 u64  x_q8_1    Q8_1     input (segment 2, shared by all rows)
;   +0x18 u32 M, +0x1C u32 K      (packed in one u64 slot)
;   K must be a multiple of 256 (one Q5_K superblock per row per iteration).
;
; Q5_K layout (ggml block_q5_K in ggml-common.h + dequantize_row_q5_K in
; ggml-quants.c, pinned 1579b02; one 176-byte superblock = 256 weights):
;   +0 f16 d, +2 f16 dmin, +4..+16 12 scale bytes, +16..+48 qh[32] (the
;   5th bit), +48..+176 qs[128].  NOTE: qh comes BEFORE qs in the C struct
;   (unlike the OpenCL kernels' memory of it — the C struct is authoritative,
;   pinned by tests/gfx1151/test_q5k_dequant_golden.py).
;
; Nibble pairing: identical to k_gemv_q4_k (M1 host-side golden test,
; tests/gfx1151/test_gemv_q4k_dot_model.py):  chunk c=0..3, qs byte b:
;   qs[b]&0xF = element 64c+b (low),  qs[b]>>4 = element 64c+32+b (high),
;   c = b>>5.
; 5th bit (ggml dequantize_row_q5_K, u1 = 1<<2c / u2 = 2<<2c per chunk):
;   low  element 64c+l : qh[l] bit 2c
;   high element 64c+32+l : qh[l] bit 2c+1
;   (lane's 4 qs bytes b=4L..4L+3 share c, l = 4bl..4bl+3 with bl = L&7,
;    so ONE qh dword at qh+4bl serves all 4 elements of both halves.)
;
; Per-lane mapping (lane L, chunk c = L>>3, byte group bl = L&7):
;   qs dword    W_blk + 48 + 4L
;   qh dword    W_blk + 16 + 4bl
;   lo4         elements 64c+4bl..+3   <-> activation Q8_1 block 2c,
;                                        qx bytes 8+4bl
;   hi4         elements 64c+32+4bl..+3 <-> activation Q8_1 block 2c+1
;   scales      j = 2c (lo half) / 2c+1 (hi half), get_scale_min_k4:
;                 c<2 : sc = S[j]&63,        m = S[j+4]&63
;                 c>=2: sc = (S[j+4]&0xF)|((S[j-4]>>6)<<4)
;                       m =  (S[j+4]>>4)|((S[j]>>6)<<4)
;     loaded as three per-lane b32 loads (extra high bytes are masked off by
;     the extract expressions; P2 reads d/dmin bytes for c<2, in-bounds, and
;     its result is discarded by the vcc select):
;       P0 = b32 @ +4+2c   (S[2c], S[2c+1], junk, junk)
;       P1 = b32 @ +8+2c   (S[2c+4], S[2c+5], junk, junk)
;       P2 = b32 @    +2c  (S[2c-4], S[2c-3], ...)
;   math per half:  q4 = nib4 | (5thbit ? 16 : 0)
;                   term = d*sc*dot4(q4,qx4) - dmin*m*sum(qx4)
;                   acc += dx_lo*term_lo + dx_hi*term_hi
;
; VGPRs (41 declared): v0 lane (workgroup-local id); v1/v2 acc row0/row1;
;   v3 = 2c; v4 = 80c; v5 = 80c+4bl; v6 = loop-invariant zero (dot4 src2 +
;   vaddr for +0 loads);
;   v7..v11 row-A {qs,dw,P0,P1,P2}; v12..v16 row-B;
;   v17 qx_lo, v18 qx_hi, v19 dx_lo (f32), v20 dx_hi (f32);
;   v21..v35 temps; v36 = 4L+48 (qs dword offset); v37 = 0x01010101 (ones,
;   also the 5th-bit mask);
;   v38 = 4bl+16 (qh dword offset); v39 = qh_a; v40 = qh_b.
; SGPRs: s2 row0; s[4:5] y; s[6:7] W row0; s[8:9] x; s10 M; s11 K;
;   s12 n_iters (K/256); s13 row bytes; s14 scratch; s15 iter;
;   s16 176 (W stride/iter); s17 320 (x stride/iter); s18:19 W row1; s20 row1;
;   s21 0x0F0F0F0F; s23 0x3F; s24 0x30; s25 0x0F; s30 0xFE; s31 0x1C.
; ============================================================================
bits 64
%include "../../../../toolchain/rdna35_gfx11.inc"

R11_KERNEL_DESC 256, 32, 0, 41, 0, 0x80
times (256 - 64) db 0

; One row of the 2-row wave: term/accumulate for 256 elements (one Q5_K
; superblock) using the shared activation registers v17..v20.
;   %1 qs, %2 dw (d|dmin<<16), %3 P0, %4 P1, %5 P2, %6 qh, %7 acc
%macro Q5K_ROW 7
    ; -- nibble extraction (corrected M1 pairing) --
    R4_V_AND_B32_E32     21, 21, %1                  ; v21 = 0x0F0F0F0F & qs (lo)
    R4_V_LSHRREV_B32_E32 22, R_IMM(4), %1            ; v22 = qs >> 4
    R4_V_AND_B32_E32     22, 21, 22                  ; v22 = hi nibbles (s21 = 0x0F0F0F0F)
    ; -- 5th bit from qh (v3 = 2c, v37 = 0x01010101): lo bit 2c, hi bit 2c+1;
    ; expand to 16-per-byte and OR into the nibbles so q = nib | 16*bit --
    ; (src0 VGPR refs MUST be R_VSRC(): bare numbers in the src0 field are
    ; SGPRs — rdna35_gfx11.inc / test_rdna35_encodings.test_v_min_max_f32)
    R4_V_LSHRREV_B32_E32 30, R_VSRC(3), %6             ; v30 = qh >> 2c (v30/v31 dead
    R4_V_LSHRREV_B32_E32 31, R_IMM(1), 30              ; until scale extraction);
    R4_V_AND_B32_E32     30, R_VSRC(37), 30            ; v31 = qh >> (2c+1)
    R4_V_AND_B32_E32     31, R_VSRC(37), 31            ; mask BEFORE any shift that
    R4_V_LSHLREV_B32_E32 30, R_IMM(4), 30              ; would zero the 0/1 bits
    R4_V_LSHLREV_B32_E32 31, R_IMM(4), 31
    R4_V_OR_B32_E32      21, R_VSRC(21), 30            ; q_lo (0..31, i8-safe)
    R4_V_OR_B32_E32      22, R_VSRC(22), 31            ; q_hi
    ; -- integer partials: dot(nib4, qx4) and sum(qx4) per half --
    ; src2 = v6 (loop-invariant zero, also the vaddr for the +0 loads).
    ; The pre-#53 v6-as-constant workaround is no longer required (R_IMM(0)
    ; is now a real inline-0, ac48846), but v6 must stay allocated as the
    ; vaddr for the W[+0] loads, so dot4 keeps using R_VSRC(6) here.
    R4_V_DOT4_I32_I8     23, R_VSRC(21), R_VSRC(17), R_VSRC(6)
    R4_V_DOT4_I32_I8     24, R_VSRC(22), R_VSRC(18), R_VSRC(6)
    R4_V_DOT4_I32_I8     25, R_VSRC(37), R_VSRC(17), R_VSRC(6)
    R4_V_DOT4_I32_I8     26, R_VSRC(37), R_VSRC(18), R_VSRC(6)
    R4_V_CVT_F32_I32_E32 23, R_VSRC(23)
    R4_V_CVT_F32_I32_E32 24, R_VSRC(24)
    R4_V_CVT_F32_I32_E32 25, R_VSRC(25)
    R4_V_CVT_F32_I32_E32 26, R_VSRC(26)
    ; -- d / dmin: f16 pair packed in one b32 --
    R4_V_CVT_F32_F16_E32 27, R_VSRC(%2)              ; v27 = f32(d)   (low f16)
    R4_V_LSHRREV_B32_E32 28, R_IMM(16), %2           ; v28 = dw >> 16
    R4_V_CVT_F32_F16_E32 28, R_VSRC(28)              ; v28 = f32(dmin)
    ; -- get_scale_min_k4 for j = 2c (lo) / 2c+1 (hi) --
    R4_V_CMP_LE_U32_E32  R_IMM(16), 0                ; vcc = (16 <= lane) = c>=2
    ; hi path (c>=2)
    R4_V_AND_B32_E32     29, 25, %4                  ; v29 = P1 & 0xF
    R4_V_LSHRREV_B32_E32 30, R_IMM(2), %5            ; v30 = P2 >> 2
    R4_V_AND_B32_E32     30, 24, 30                  ; v30 &= 0x30
    R4_V_OR_B32_E32      31, R_VSRC(29), 30          ; v31 = sc_lo(hi)
    R4_V_LSHRREV_B32_E32 29, R_IMM(4), %4            ; v29 = P1 >> 4
    R4_V_AND_B32_E32     29, 25, 29                  ; v29 = (P1>>4)&0xF (m_lo term)
    R4_V_LSHRREV_B32_E32 21, R_IMM(8), %4            ; v21 = P1 >> 8 (v21 free:
    R4_V_AND_B32_E32     21, 25, 21                  ; v21 = (P1>>8)&0xF = S[2c+5]&0xF,
                                                     ; the sc_hi term — was (P1>>4), S1 bug 2)
    R4_V_LSHRREV_B32_E32 30, R_IMM(10), %5           ; v30 = P2 >> 10 (bits 14-15)
    R4_V_AND_B32_E32     30, 24, 30
    R4_V_OR_B32_E32      32, R_VSRC(21), 30          ; v32 = sc_hi(hi)
    R4_V_LSHRREV_B32_E32 30, R_IMM(2), %3            ; v30 = P0 >> 2
    R4_V_AND_B32_E32     30, 24, 30
    R4_V_OR_B32_E32      33, R_VSRC(29), 30          ; v33 = m_lo(hi)
    R4_V_LSHRREV_B32_E32 30, R_IMM(12), %4           ; v30 = P1 >> 12
    R4_V_AND_B32_E32     30, 25, 30
    R4_V_LSHRREV_B32_E32 29, R_IMM(10), %3           ; v29 = P0 >> 10
    R4_V_AND_B32_E32     29, 24, 29
    R4_V_OR_B32_E32      34, R_VSRC(30), 29          ; v34 = m_hi(hi)
    ; lo path (c<2)
    R4_V_AND_B32_E32     29, 23, %3                  ; v29 = P0 & 0x3F
    R4_V_AND_B32_E32     30, 23, %4                  ; v30 = P1 & 0x3F
    R4_V_LSHRREV_B32_E32 35, R_IMM(8), %3            ; v35 = P0 >> 8
    R4_V_AND_B32_E32     35, 23, 35                  ; v35 = sc_hi(lo)
    R4_V_LSHRREV_B32_E32 22, R_IMM(8), %4            ; v22 = P1 >> 8 (nib_hi dead)
    R4_V_AND_B32_E32     22, 23, 22                  ; v22 = m_hi(lo)
    ; select (vcc ? hi : lo) + widen i32 -> f32
    R4_V_CNDMASK_B32_E32 29, R_VSRC(29), 31          ; sc_lo
    R4_V_CNDMASK_B32_E32 30, R_VSRC(30), 33          ; m_lo
    R4_V_CNDMASK_B32_E32 35, R_VSRC(35), 32          ; sc_hi
    R4_V_CNDMASK_B32_E32 22, R_VSRC(22), 34          ; m_hi
    R4_V_CVT_F32_I32_E32 29, R_VSRC(29)
    R4_V_CVT_F32_I32_E32 30, R_VSRC(30)
    R4_V_CVT_F32_I32_E32 35, R_VSRC(35)
    R4_V_CVT_F32_I32_E32 22, R_VSRC(22)
    ; -- term = d*sc*dot - dmin*m*sum(qx), per half --
    R4_V_MUL_F32_E32     29, R_VSRC(29), 27          ; dsc_lo = sc_lo * d
    R4_V_MUL_F32_E32     35, R_VSRC(35), 27          ; dsc_hi
    R4_V_MUL_F32_E32     30, R_VSRC(30), 28          ; dmm_lo = m_lo * dmin
    R4_V_MUL_F32_E32     22, R_VSRC(22), 28          ; dmm_hi
    R4_V_MUL_F32_E32     29, R_VSRC(29), 23          ; dsc_lo * dot_lo
    R4_V_MUL_F32_E32     31, R_VSRC(30), 25          ; dmm_lo * sum_lo
    R4_V_SUB_F32_E32     29, R_VSRC(29), 31          ; term_lo
    R4_V_MUL_F32_E32     35, R_VSRC(35), 24          ; dsc_hi * dot_hi
    R4_V_MUL_F32_E32     32, R_VSRC(22), 26          ; dmm_hi * sum_hi
    R4_V_SUB_F32_E32     35, R_VSRC(35), 32          ; term_hi
    ; -- acc += dx * term --
    R4_V_FMAC_F32_E32    %7, R_VSRC(29), 19          ; dx_lo = v19
    R4_V_FMAC_F32_E32    %7, R_VSRC(35), 20          ; dx_hi = v20
%endmacro

    R4_S_LSHL_B32        2, 2, R_IMM(1)              ; s2 = row0 = TGID_X * 2
    R4_S_ADD_CO_U32      20, 2, R_IMM(1)             ; s20 = row1 = row0 + 1
    R11_S_LOAD_B256      4, 0, 0                     ; s[4:11] = {y,W,x,M,K}
    R11_S_WAITCNT_LGKM   0

    ; loop constants (materialized before first use: S_MUL_I32 takes no
    ; literal > R_IMM(64); the R4_S_* %error guard rejects out-of-range
    ; operands -- R_IMM(144) used to wrap to s16 and fault)
    R4_S_MOV_B32_LIT     22, 176                     ; one Q5_K superblock
    R4_S_MOV_B32_LIT     16, 176                     ; W stride: 1 superblock/iter
    R4_S_MOV_B32_LIT     17, 320                     ; x stride: 8 blocks * 40 B
    R4_S_MOV_B32_LIT     21, 0x0F0F0F0F              ; nibble mask
    R4_S_MOV_B32_LIT     23, 0x3F                    ; 63
    R4_S_MOV_B32_LIT     24, 0x30                    ; 0x30
    R4_S_MOV_B32_LIT     25, 0x0F                    ; 0x0F
    R4_S_MOV_B32_LIT     30, 0xFE                    ; ~1
    R4_S_MOV_B32_LIT     31, 0x1C                    ; 4*7

    R4_S_LSHR_B32        12, 11, R_IMM(8)            ; s12 = n_iters = K/256
    R4_S_MUL_I32         13, 12, 22                  ; s13 = row bytes
    R4_S_MUL_I32         14, 2, 13                   ; s14 = row0 * row_bytes
    R4_S_ADD_CO_U32      6, 6, 14                    ; s[6:7] = W + row0*row_bytes
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      18, 6, 13                   ; s[18:19] = W row1
    R4_S_ADD_CO_CI_U32   19, 7, R_IMM(0)

    ; Odd-M clamp: if row1 >= M, point the row1 W at row0 so every load stays
    ; in bounds (accB becomes garbage; its y store is skipped below).
    R4_S_CMP_LT_U32      20, 10                      ; SCC = (row1 < M)
    R4_S_CBRANCH_SCC1    .row1_ok
    R4_S_MOV_B32         18, 6
    R4_S_MOV_B32         19, 7
.row1_ok:

    R4_S_MOV_B32         15, R_IMM(0)                ; iter = 0

    ; accumulators + per-lane offsets
    R4_V_MOV_B32_E32     1, R_IMM(0)                 ; accA = 0
    R4_V_MOV_B32_E32     2, R_IMM(0)                 ; accB = 0
    R4_V_MOV_B32_LIT     37, 0x01010101              ; ones (i8x4) for sum(qx)
    R4_V_LSHRREV_B32_E32 3, R_IMM(2), 0              ; v3 = lane >> 2      (0..7)
    R4_V_AND_B32_E32     3, 30, 3                    ; v3 = (lane>>2)&0xFE = 2c
    R4_V_MUL_LO_U32      4, R_VSRC(3), R_IMM(40)     ; v4 = 80c
    R4_V_LSHLREV_B32_E32 36, R_IMM(2), 0              ; v36 = 4*lane
    R4_V_ADD_NC_U32_E32  36, R_IMM(48), 36            ; v36 = 4*lane + 48 (qs dword off;
                                                     ; qs region is at +48 because qh[32]
                                                     ; sits at +16 in the C struct —
                                                     ; must be 4*lane, NOT 4bl: 4bl made
                                                     ; every bl group load chunk 0's qs)
    R4_V_LSHLREV_B32_E32 6, R_IMM(2), 0              ; v6 = 4*lane
    R4_V_AND_B32_E32     6, 31, 6                    ; v6 = 4*(lane&7) = 4bl
    R4_V_ADD_NC_U32_E32  38, R_IMM(16), 6             ; v38 = 4bl + 16 (qh dword off)
    R4_V_ADD_NC_U32_E32  5, R_VSRC(4), 6             ; v5 = 80c + 4bl (qx base)
    R4_V_MOV_B32_E32     6, R_IMM(0)                 ; v6 = 0 (vaddr for +0 loads)

.blk_loop:
    ; 16 b32 loads per iteration: 256 elems x 2 rows (x shared across rows)
    R11_GLOBAL_LOAD_SADDR_B32 7, 36, 6               ; v7  = qs_a = W[48+4L]
    R11_GLOBAL_LOAD_SADDR_B32 8, 6, 6                ; v8  = dw_a = W[0] (d|dmin)
    R11_GLOBAL_LOAD_SADDR_B32 9, 3, 6, 4             ; v9  = P0a = W[4+2c]
    R11_GLOBAL_LOAD_SADDR_B32 10, 3, 6, 8            ; v10 = P1a = W[8+2c]
    R11_GLOBAL_LOAD_SADDR_B32 11, 3, 6               ; v11 = P2a = W[2c]
    R11_GLOBAL_LOAD_SADDR_B32 39, 38, 6              ; v39 = qh_a = W[16+4bl]
    R11_GLOBAL_LOAD_SADDR_B32 12, 36, 18             ; v12 = qs_b
    R11_GLOBAL_LOAD_SADDR_B32 13, 6, 18              ; v13 = dw_b
    R11_GLOBAL_LOAD_SADDR_B32 14, 3, 18, 4           ; v14 = P0b
    R11_GLOBAL_LOAD_SADDR_B32 15, 3, 18, 8           ; v15 = P1b
    R11_GLOBAL_LOAD_SADDR_B32 16, 3, 18              ; v16 = P2b
    R11_GLOBAL_LOAD_SADDR_B32 40, 38, 18             ; v40 = qh_b
    R11_GLOBAL_LOAD_SADDR_B32 17, 5, 8, 8            ; v17 = qx_lo = blk[2c].qs[4bl]
    R11_GLOBAL_LOAD_SADDR_B32 18, 5, 8, 48           ; v18 = qx_hi = blk[2c+1].qs[4bl]
    R11_GLOBAL_LOAD_SADDR_B32 19, 4, 8               ; v19 = dx_lo = blk[2c].d (f32)
    R11_GLOBAL_LOAD_SADDR_B32 20, 4, 8, 40           ; v20 = dx_hi = blk[2c+1].d
    R11_S_WAITCNT_VM     0                    ; gfx11: global loads count on VMcnt (same fix as k_gemv_q8 #53)

    Q5K_ROW             7, 8, 9, 10, 11, 39, 1       ; row0 -> v1
    Q5K_ROW             12, 13, 14, 15, 16, 40, 2    ; row1 -> v2

    ; advance: W row0/row1 += 176, x += 320
    R4_S_ADD_CO_U32      6, 6, 16
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      18, 18, 16
    R4_S_ADD_CO_CI_U32   19, 19, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, 17
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    R4_S_ADD_CO_U32      15, 15, R_IMM(1)
    R4_S_CMP_LT_U32      15, 12                      ; SCC = (iter < n_iters)
    R4_S_CBRANCH_SCC1    .blk_loop

    ; epilogue (mirrors k_gemv_q8): wave32 sum, lane-0 stores, odd-M skip
    R4_WAVE32_SUM_F32    1, 6
    R4_WAVE32_SUM_F32    2, 6
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0                 ; vcc.lo bit0 = (0 == v0)
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO               ; exec = lane 0
    R4_S_LSHL_B32        17, 2, R_IMM(2)             ; s17 = row0 * 4
    R4_S_ADD_CO_U32      4, 4, 17                    ; s[4:5] = &y[row0]
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_V_MOV_B32_E32     6, R_IMM(0)
    R11_GLOBAL_STORE_SADDR_B32 6, 1, 4               ; y[row0] = sumA
    R4_S_CMP_LT_U32      20, 10                      ; SCC = (row1 < M)
    R4_S_CBRANCH_SCC0    .no_store_b                 ; odd M: skip y[row1]
    R4_V_MOV_B32_LIT     6, 4
    R11_GLOBAL_STORE_SADDR_B32 6, 2, 4               ; y[row1] = sumB
.no_store_b:
    R4_S_ENDPGM