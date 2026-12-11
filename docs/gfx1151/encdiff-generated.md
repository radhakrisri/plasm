# gfx1201 -> gfx1151 encoding delta (per macro)

Method: each macro emitted once by NASM, bytes disassembled with
`llvm-objdump -d --mcpu=gfx1201` vs `--mcpu=gfx1151`.
`same` = identical decode, `different` = decodes as different instruction(s),
`absent` = gfx1151 cannot decode the bytes.

| macro | class | baremetal/drivers/amd_gfx12/rdna4_decode_gfx12.inc | kernels/gfx1201/qwen4-dflash2/kernels/k_df_wmma_fp4_b8.asm | kernels/gfx1201/qwen4-dflash2/q4_kernels/k_delta128_b4_fast.asm | kernels/gfx1201/qwen4-dflash2/q4_kernels/k_gemv_q4_0_b16_wmma.asm | kernels/gfx1201/qwen4-exl3/kernels/exl3_isa.inc | kernels/gfx1201/qwen4/kernels/k_gqa_gate_fast.asm | toolchain/rdna4_gfx12.inc |
|---|---|---|
| `R4_DEC_GLOBAL_LOAD_B128` | **absent** | R4_DEC_GLOBAL_LOAD_B128 |  |  |  |  |  |  |
| `R4_DS_BPERMUTE_B32` | **same** |  |  |  |  |  |  | R4_DS_BPERMUTE_B32 |
| `R4_DS_LOAD_B128` | **same** |  |  |  | R4_DS_LOAD_B128 |  |  |  |
| `R4_DS_LOAD_B32` | **same** |  |  |  |  |  |  | R4_DS_LOAD_B32 |
| `R4_DS_LOAD_B64` | **same** |  |  |  | R4_DS_LOAD_B64 |  |  |  |
| `R4_DS_STORE_B128` | **same** |  |  |  | R4_DS_STORE_B128 |  |  |  |
| `R4_DS_STORE_B32` | **same** |  |  |  |  |  |  | R4_DS_STORE_B32 |
| `R4_DS_STORE_B64` | **same** |  |  |  | R4_DS_STORE_B64 |  |  |  |
| `R4_GLOBAL_LOAD_B128` | **absent** |  |  |  |  |  |  | R4_GLOBAL_LOAD_B128 |
| `R4_GLOBAL_LOAD_B32` | **absent** |  |  |  |  |  |  | R4_GLOBAL_LOAD_B32 |
| `R4_GLOBAL_LOAD_B64` | **absent** |  |  |  |  |  |  | R4_GLOBAL_LOAD_B64 |
| `R4_GLOBAL_LOAD_I8` | **absent** |  |  |  |  |  |  | R4_GLOBAL_LOAD_I8 |
| `R4_GLOBAL_LOAD_U16` | **absent** |  |  |  |  |  |  | R4_GLOBAL_LOAD_U16 |
| `R4_GLOBAL_LOAD_U8` | **absent** |  |  |  |  |  |  | R4_GLOBAL_LOAD_U8 |
| `R4_GLOBAL_STORE_B128` | **absent** |  |  |  |  |  | R4_GLOBAL_STORE_B128 |  |
| `R4_GLOBAL_STORE_B32` | **absent** |  |  |  |  |  |  | R4_GLOBAL_STORE_B32 |
| `R4_GLOBAL_STORE_B64` | **absent** |  |  |  |  | R4_GLOBAL_STORE_B64 |  |  |
| `R4_S_ADD_CO_CI_U32` | **different** |  |  |  |  |  |  | R4_S_ADD_CO_CI_U32 |
| `R4_S_ADD_CO_U32` | **different** |  |  |  |  |  |  | R4_S_ADD_CO_U32 |
| `R4_S_AND_B32` | **same** |  |  |  |  |  |  | R4_S_AND_B32 |
| `R4_S_AND_NOT1_B32` | **same** |  |  |  |  |  |  | R4_S_AND_NOT1_B32 |
| `R4_S_AND_SAVEEXEC_B32` | **same** |  |  |  |  |  |  | R4_S_AND_SAVEEXEC_B32 |
| `R4_S_BARRIER` | **absent** |  |  |  |  |  |  | R4_S_BARRIER |
| `R4_S_BITCMP1_B32` | **same** |  |  |  |  | R4_S_BITCMP1_B32 |  |  |
| `R4_S_BRANCH` | **same** |  |  |  |  |  |  | R4_S_BRANCH |
| `R4_S_CBRANCH_EXECNZ` | **same** |  |  |  |  |  |  | R4_S_CBRANCH_EXECNZ |
| `R4_S_CBRANCH_EXECZ` | **same** |  |  |  |  |  |  | R4_S_CBRANCH_EXECZ |
| `R4_S_CBRANCH_SCC0` | **same** |  |  |  |  |  |  | R4_S_CBRANCH_SCC0 |
| `R4_S_CBRANCH_SCC1` | **same** |  |  |  |  |  |  | R4_S_CBRANCH_SCC1 |
| `R4_S_CBRANCH_VCCNZ` | **same** |  |  |  |  |  |  | R4_S_CBRANCH_VCCNZ |
| `R4_S_CBRANCH_VCCZ` | **same** |  |  |  |  |  |  | R4_S_CBRANCH_VCCZ |
| `R4_S_CMP_EQ_U32` | **same** |  |  |  |  |  |  | R4_S_CMP_EQ_U32 |
| `R4_S_CMP_GE_U32` | **same** |  |  |  |  |  |  | R4_S_CMP_GE_U32 |
| `R4_S_CMP_LT_U32` | **same** |  |  |  |  |  |  | R4_S_CMP_LT_U32 |
| `R4_S_CTZ_I32_B32` | **same** |  |  |  |  | R4_S_CTZ_I32_B32 |  |  |
| `R4_S_ENDPGM` | **same** |  |  |  |  |  |  | R4_S_ENDPGM |
| `R4_S_LOAD_B128` | **different** |  |  |  |  |  |  | R4_S_LOAD_B128 |
| `R4_S_LOAD_B256` | **different** |  |  |  |  |  |  | R4_S_LOAD_B256 |
| `R4_S_LOAD_B32` | **same** |  |  |  |  |  |  | R4_S_LOAD_B32 |
| `R4_S_LOAD_B64` | **different** |  |  |  |  |  |  | R4_S_LOAD_B64 |
| `R4_S_LOAD_B96` | **different** |  |  |  |  |  |  | R4_S_LOAD_B96 |
| `R4_S_LSHL_B32` | **same** |  |  |  |  |  |  | R4_S_LSHL_B32 |
| `R4_S_LSHR_B32` | **same** |  |  |  |  |  |  | R4_S_LSHR_B32 |
| `R4_S_MOV_B32` | **same** |  |  |  |  |  |  | R4_S_MOV_B32 |
| `R4_S_MOV_B32_LIT` | **same** |  |  |  |  |  |  | R4_S_MOV_B32_LIT |
| `R4_S_MUL_HI_U32` | **same** |  |  |  |  | R4_S_MUL_HI_U32 |  |  |
| `R4_S_MUL_I32` | **same** |  |  |  |  |  |  | R4_S_MUL_I32 |
| `R4_S_NOP` | **same** |  |  |  |  |  |  | R4_S_NOP |
| `R4_S_OR_B32` | **same** |  |  |  |  |  |  | R4_S_OR_B32 |
| `R4_S_SUB_CO_U32` | **different** |  |  |  |  |  |  | R4_S_SUB_CO_U32 |
| `R4_S_WAIT_DSCNT` | **absent** |  |  |  |  |  |  | R4_S_WAIT_DSCNT |
| `R4_S_WAIT_KMCNT` | **absent** |  |  |  |  |  |  | R4_S_WAIT_KMCNT |
| `R4_S_WAIT_LOADCNT` | **absent** |  |  |  |  |  |  | R4_S_WAIT_LOADCNT |
| `R4_S_WAIT_LOADCNT_DSCNT` | **absent** |  |  |  |  |  |  | R4_S_WAIT_LOADCNT_DSCNT |
| `R4_S_WAIT_STORECNT` | **absent** |  |  |  |  |  |  | R4_S_WAIT_STORECNT |
| `R4_S_XOR_B32` | **same** |  |  |  |  |  |  | R4_S_XOR_B32 |
| `R4_V_ADD_F32_DPP` | **same** |  |  |  |  |  |  | R4_V_ADD_F32_DPP |
| `R4_V_ADD_F32_E32` | **same** |  |  |  |  |  |  | R4_V_ADD_F32_E32 |
| `R4_V_ADD_F32_LIT` | **same** |  |  |  |  |  |  | R4_V_ADD_F32_LIT |
| `R4_V_ADD_NC_U32_E32` | **same** |  |  |  |  |  |  | R4_V_ADD_NC_U32_E32 |
| `R4_V_ALIGNBIT_B32` | **same** |  |  |  |  | R4_V_ALIGNBIT_B32 |  |  |
| `R4_V_AND_B32_E32` | **same** |  |  |  |  |  |  | R4_V_AND_B32_E32 |
| `R4_V_AND_OR_B32` | **same** |  | R4_V_AND_OR_B32 |  |  |  |  |  |
| `R4_V_ASHRREV_I32_E32` | **same** |  |  |  |  |  |  | R4_V_ASHRREV_I32_E32 |
| `R4_V_BFE_I32` | **same** |  |  |  |  |  |  | R4_V_BFE_I32 |
| `R4_V_BFE_U32` | **same** |  |  |  |  |  |  | R4_V_BFE_U32 |
| `R4_V_CMP_EQ_U32_E32` | **same** |  |  |  |  |  |  | R4_V_CMP_EQ_U32_E32 |
| `R4_V_CMP_GE_U32_E32` | **same** |  |  |  |  |  |  | R4_V_CMP_GE_U32_E32 |
| `R4_V_CMP_GT_F32_E32` | **same** |  |  |  |  |  |  | R4_V_CMP_GT_F32_E32 |
| `R4_V_CMP_GT_U32_E32` | **same** |  |  |  |  |  |  | R4_V_CMP_GT_U32_E32 |
| `R4_V_CMP_LE_U32_E32` | **same** |  |  |  |  |  |  | R4_V_CMP_LE_U32_E32 |
| `R4_V_CMP_LT_F32_E32` | **same** |  |  |  |  |  |  | R4_V_CMP_LT_F32_E32 |
| `R4_V_CMP_LT_U32_E32` | **same** |  |  |  |  |  |  | R4_V_CMP_LT_U32_E32 |
| `R4_V_CMP_NE_U32_E32` | **same** |  |  |  |  |  |  | R4_V_CMP_NE_U32_E32 |
| `R4_V_CNDMASK_B32_E32` | **same** |  |  |  |  |  |  | R4_V_CNDMASK_B32_E32 |
| `R4_V_COS_F32_E32` | **same** |  |  |  |  |  |  | R4_V_COS_F32_E32 |
| `R4_V_CVT_F16_F32_E32` | **same** |  |  |  |  | R4_V_CVT_F16_F32_E32 |  |  |
| `R4_V_CVT_F32_F16_E32` | **same** |  |  |  |  |  |  | R4_V_CVT_F32_F16_E32 |
| `R4_V_CVT_F32_I32_E32` | **same** |  |  |  |  |  |  | R4_V_CVT_F32_I32_E32 |
| `R4_V_CVT_F32_U32_E32` | **same** |  |  |  |  |  |  | R4_V_CVT_F32_U32_E32 |
| `R4_V_CVT_I32_F32_E32` | **same** |  |  |  |  |  |  | R4_V_CVT_I32_F32_E32 |
| `R4_V_CVT_PK_FP8_F32_HI` | **partial** |  | R4_V_CVT_PK_FP8_F32_HI |  |  |  |  |  |
| `R4_V_CVT_PK_FP8_F32_LO` | **partial** |  | R4_V_CVT_PK_FP8_F32_LO |  |  |  |  |  |
| `R4_V_CVT_PK_RTZ_F16_F32_E32` | **same** |  |  |  |  | R4_V_CVT_PK_RTZ_F16_F32_E32 |  |  |
| `R4_V_DOT2_F32_F16` | **same** |  |  |  |  | R4_V_DOT2_F32_F16 |  |  |
| `R4_V_DOT4_I32_I8` | **different** |  |  |  |  |  |  | R4_V_DOT4_I32_I8 |
| `R4_V_DOT4_I32_IU8` | **same** |  |  |  |  |  |  | R4_V_DOT4_I32_IU8 |
| `R4_V_DUAL_FMAC_F32` | **same** |  |  | R4_V_DUAL_FMAC_F32 |  |  |  |  |
| `R4_V_DUAL_MUL_F32` | **same** |  |  | R4_V_DUAL_MUL_F32 |  |  |  |  |
| `R4_V_EXP_F32_E32` | **same** |  |  |  |  |  |  | R4_V_EXP_F32_E32 |
| `R4_V_FMAC_F32_E32` | **same** |  |  |  |  |  |  | R4_V_FMAC_F32_E32 |
| `R4_V_FMA_F32` | **same** |  |  |  |  |  |  | R4_V_FMA_F32 |
| `R4_V_LOG_F32_E32` | **same** |  |  |  |  |  |  | R4_V_LOG_F32_E32 |
| `R4_V_LSHLREV_B32_E32` | **same** |  |  |  |  |  |  | R4_V_LSHLREV_B32_E32 |
| `R4_V_LSHL_OR_B32` | **same** |  |  |  |  | R4_V_LSHL_OR_B32 |  |  |
| `R4_V_LSHRREV_B32_E32` | **same** |  |  |  |  |  |  | R4_V_LSHRREV_B32_E32 |
| `R4_V_MAD_U32_U24` | **same** |  |  |  |  |  |  | R4_V_MAD_U32_U24 |
| `R4_V_MAX_NUM_F32_DPP` | **absent** |  |  |  |  | R4_V_MAX_NUM_F32_DPP |  |  |
| `R4_V_MAX_NUM_F32_E32` | **absent** |  |  |  |  |  |  | R4_V_MAX_NUM_F32_E32 |
| `R4_V_MIN_NUM_F32_E32` | **absent** |  |  |  |  |  |  | R4_V_MIN_NUM_F32_E32 |
| `R4_V_MOV_B32_DPP` | **same** |  |  | R4_V_MOV_B32_DPP |  |  |  |  |
| `R4_V_MOV_B32_E32` | **same** |  |  |  |  |  |  | R4_V_MOV_B32_E32 |
| `R4_V_MOV_B32_LIT` | **same** |  |  |  |  |  |  | R4_V_MOV_B32_LIT |
| `R4_V_MUL_F32_E32` | **same** |  |  |  |  |  |  | R4_V_MUL_F32_E32 |
| `R4_V_MUL_F32_LIT` | **same** |  |  |  |  |  |  | R4_V_MUL_F32_LIT |
| `R4_V_MUL_LO_U32` | **same** |  |  |  |  |  |  | R4_V_MUL_LO_U32 |
| `R4_V_MUL_U32_U24_E32` | **same** |  |  |  |  | R4_V_MUL_U32_U24_E32 |  |  |
| `R4_V_OR_B32_E32` | **same** |  |  |  |  |  |  | R4_V_OR_B32_E32 |
| `R4_V_PERM_B32` | **same** |  |  |  |  |  |  | R4_V_PERM_B32 |
| `R4_V_PK_ADD_F16` | **same** |  |  |  |  | R4_V_PK_ADD_F16 |  |  |
| `R4_V_PK_FMA_F16` | **same** |  |  |  |  | R4_V_PK_FMA_F16 |  |  |
| `R4_V_RCP_F32_E32` | **same** |  |  |  |  |  |  | R4_V_RCP_F32_E32 |
| `R4_V_READFIRSTLANE_B32` | **same** |  |  |  |  |  |  | R4_V_READFIRSTLANE_B32 |
| `R4_V_RNDNE_F32_E32` | **same** |  |  |  |  |  |  | R4_V_RNDNE_F32_E32 |
| `R4_V_RSQ_F32_E32` | **same** |  |  |  |  |  |  | R4_V_RSQ_F32_E32 |
| `R4_V_SAD_HI_U8` | **same** |  |  |  |  | R4_V_SAD_HI_U8 |  |  |
| `R4_V_SAD_U8` | **same** |  |  |  |  | R4_V_SAD_U8 |  |  |
| `R4_V_SIN_F32_E32` | **same** |  |  |  |  |  |  | R4_V_SIN_F32_E32 |
| `R4_V_SUBREV_F32_E32` | **same** |  |  |  |  |  |  | R4_V_SUBREV_F32_E32 |
| `R4_V_SUB_F32_E32` | **same** |  |  |  |  |  |  | R4_V_SUB_F32_E32 |
| `R4_V_SUB_NC_U32_E32` | **same** |  |  |  |  |  |  | R4_V_SUB_NC_U32_E32 |
| `R4_V_WMMA_F32_16X16X16_FP8_FP8` | **absent** |  | R4_V_WMMA_F32_16X16X16_FP8_FP8 |  |  |  |  |  |
| `R4_V_WMMA_I32_16X16X16_I8` | **different** |  |  |  | R4_V_WMMA_I32_16X16X16_I8 |  |  |  |
| `R4_V_XOR_B32_E32` | **same** |  |  |  |  |  |  | R4_V_XOR_B32_E32 |
| `R4_WAVE32_SUM_F32` | **partial** |  |  |  |  |  |  | R4_WAVE32_SUM_F32 |

## Disassembly detail

### `R4_DEC_GLOBAL_LOAD_B128` — absent
```
[gfx1201] global_load_b128 v[1:4], v1, s[0:1] offset:1
[gfx1151] .long
.long
.long
```

### `R4_DS_BPERMUTE_B32` — same
```
[gfx1201] ds_bpermute_b32 v1, v1, v1
[gfx1151] ds_bpermute_b32 v1, v1, v1
```

### `R4_DS_LOAD_B128` — same
```
[gfx1201] ds_load_b128 v[1:4], v1 offset:1
[gfx1151] ds_load_b128 v[1:4], v1 offset:1
```

### `R4_DS_LOAD_B32` — same
```
[gfx1201] ds_load_b32 v1, v1 offset:1
[gfx1151] ds_load_b32 v1, v1 offset:1
```

### `R4_DS_LOAD_B64` — same
```
[gfx1201] ds_load_b64 v[1:2], v1 offset:1
[gfx1151] ds_load_b64 v[1:2], v1 offset:1
```

### `R4_DS_STORE_B128` — same
```
[gfx1201] ds_store_b128 v1, v[1:4] offset:1
[gfx1151] ds_store_b128 v1, v[1:4] offset:1
```

### `R4_DS_STORE_B32` — same
```
[gfx1201] ds_store_b32 v1, v1 offset:1
[gfx1151] ds_store_b32 v1, v1 offset:1
```

### `R4_DS_STORE_B64` — same
```
[gfx1201] ds_store_b64 v1, v[1:2] offset:1
[gfx1151] ds_store_b64 v1, v[1:2] offset:1
```

### `R4_GLOBAL_LOAD_B128` — absent
```
[gfx1201] global_load_b128 v[1:4], v1, s[0:1] offset:1
[gfx1151] .long
.long
.long
```

### `R4_GLOBAL_LOAD_B32` — absent
```
[gfx1201] global_load_b32 v1, v1, s[0:1] offset:1
[gfx1151] .long
.long
.long
```

### `R4_GLOBAL_LOAD_B64` — absent
```
[gfx1201] global_load_b64 v[1:2], v1, s[0:1] offset:1
[gfx1151] .long
.long
.long
```

### `R4_GLOBAL_LOAD_I8` — absent
```
[gfx1201] global_load_i8 v1, v1, s[0:1] offset:1
[gfx1151] .long
.long
.long
```

### `R4_GLOBAL_LOAD_U16` — absent
```
[gfx1201] global_load_u16 v1, v1, s[0:1] offset:1
[gfx1151] .long
.long
.long
```

### `R4_GLOBAL_LOAD_U8` — absent
```
[gfx1201] global_load_u8 v1, v1, s[0:1] offset:1
[gfx1151] .long
.long
.long
```

### `R4_GLOBAL_STORE_B128` — absent
```
[gfx1201] global_store_b128 v1, v[1:4], s[0:1] offset:1
[gfx1151] .long
.long
.long
```

### `R4_GLOBAL_STORE_B32` — absent
```
[gfx1201] global_store_b32 v1, v1, s[0:1] offset:1
[gfx1151] .long
.long
.long
```

### `R4_GLOBAL_STORE_B64` — absent
```
[gfx1201] global_store_b64 v1, v[1:2], s[0:1] offset:1
[gfx1151] .long
.long
.long
```

### `R4_S_ADD_CO_CI_U32` — different
```
[gfx1201] s_add_co_ci_u32 s1, s1, s1
[gfx1151] s_addc_u32 s1, s1, s1
```

### `R4_S_ADD_CO_U32` — different
```
[gfx1201] s_add_co_u32 s1, s1, s1
[gfx1151] s_add_u32 s1, s1, s1
```

### `R4_S_AND_B32` — same
```
[gfx1201] s_and_b32 s1, s1, s1
[gfx1151] s_and_b32 s1, s1, s1
```

### `R4_S_AND_NOT1_B32` — same
```
[gfx1201] s_and_not1_b32 s1, s1, s1
[gfx1151] s_and_not1_b32 s1, s1, s1
```

### `R4_S_AND_SAVEEXEC_B32` — same
```
[gfx1201] s_and_saveexec_b32 s1, s1
[gfx1151] s_and_saveexec_b32 s1, s1
```

### `R4_S_BARRIER` — absent
```
[gfx1201] s_barrier_signal -1
s_barrier_wait 0xffff
[gfx1151] .long
.long
```

### `R4_S_BITCMP1_B32` — same
```
[gfx1201] s_bitcmp1_b32 s1, s1
[gfx1151] s_bitcmp1_b32 s1, s1
```

### `R4_S_BRANCH` — same
```
[gfx1201] s_branch 65483
[gfx1151] s_branch 65483
```

### `R4_S_CBRANCH_EXECNZ` — same
```
[gfx1201] s_cbranch_execnz 65482
[gfx1151] s_cbranch_execnz 65482
```

### `R4_S_CBRANCH_EXECZ` — same
```
[gfx1201] s_cbranch_execz 65481
[gfx1151] s_cbranch_execz 65481
```

### `R4_S_CBRANCH_SCC0` — same
```
[gfx1201] s_cbranch_scc0 65480
[gfx1151] s_cbranch_scc0 65480
```

### `R4_S_CBRANCH_SCC1` — same
```
[gfx1201] s_cbranch_scc1 65479
[gfx1151] s_cbranch_scc1 65479
```

### `R4_S_CBRANCH_VCCNZ` — same
```
[gfx1201] s_cbranch_vccnz 65478
[gfx1151] s_cbranch_vccnz 65478
```

### `R4_S_CBRANCH_VCCZ` — same
```
[gfx1201] s_cbranch_vccz 65477
[gfx1151] s_cbranch_vccz 65477
```

### `R4_S_CMP_EQ_U32` — same
```
[gfx1201] s_cmp_eq_u32 s1, s1
[gfx1151] s_cmp_eq_u32 s1, s1
```

### `R4_S_CMP_GE_U32` — same
```
[gfx1201] s_cmp_ge_u32 s1, s1
[gfx1151] s_cmp_ge_u32 s1, s1
```

### `R4_S_CMP_LT_U32` — same
```
[gfx1201] s_cmp_lt_u32 s1, s1
[gfx1151] s_cmp_lt_u32 s1, s1
```

### `R4_S_CTZ_I32_B32` — same
```
[gfx1201] s_ctz_i32_b32 s1, s1
[gfx1151] s_ctz_i32_b32 s1, s1
```

### `R4_S_ENDPGM` — same
```
[gfx1201] s_endpgm
[gfx1151] s_endpgm
```

### `R4_S_LOAD_B128` — different
```
[gfx1201] s_load_b128 s[0:3], s[0:1], 0x1
[gfx1151] s_load_b32 s1, s[0:1], 0x1 glc
```

### `R4_S_LOAD_B256` — different
```
[gfx1201] s_load_b256 s[0:7], s[0:1], 0x1
[gfx1151] s_load_b32 s1, s[0:1], 0x1 glc dlc
```

### `R4_S_LOAD_B32` — same
```
[gfx1201] s_load_b32 s1, s[0:1], 0x1
[gfx1151] s_load_b32 s1, s[0:1], 0x1
```

### `R4_S_LOAD_B64` — different
```
[gfx1201] s_load_b64 s[0:1], s[0:1], 0x1
[gfx1151] s_load_b32 s1, s[0:1], 0x1 dlc
```

### `R4_S_LOAD_B96` — different
```
[gfx1201] s_load_b96 s[0:2], s[0:1], 0x1
[gfx1151] s_load_b32 s1, s[0:1], 0x1 dlc
```

### `R4_S_LSHL_B32` — same
```
[gfx1201] s_lshl_b32 s1, s1, s1
[gfx1151] s_lshl_b32 s1, s1, s1
```

### `R4_S_LSHR_B32` — same
```
[gfx1201] s_lshr_b32 s1, s1, s1
[gfx1151] s_lshr_b32 s1, s1, s1
```

### `R4_S_MOV_B32` — same
```
[gfx1201] s_mov_b32 s1, s1
[gfx1151] s_mov_b32 s1, s1
```

### `R4_S_MOV_B32_LIT` — same
```
[gfx1201] s_mov_b32 s1, lit(0x1)
[gfx1151] s_mov_b32 s1, lit(0x1)
```

### `R4_S_MUL_HI_U32` — same
```
[gfx1201] s_mul_hi_u32 s1, s1, s1
[gfx1151] s_mul_hi_u32 s1, s1, s1
```

### `R4_S_MUL_I32` — same
```
[gfx1201] s_mul_i32 s1, s1, s1
[gfx1151] s_mul_i32 s1, s1, s1
```

### `R4_S_NOP` — same
```
[gfx1201] s_nop 1
[gfx1151] s_nop 1
```

### `R4_S_OR_B32` — same
```
[gfx1201] s_or_b32 s1, s1, s1
[gfx1151] s_or_b32 s1, s1, s1
```

### `R4_S_SUB_CO_U32` — different
```
[gfx1201] s_sub_co_u32 s1, s1, s1
[gfx1151] s_sub_u32 s1, s1, s1
```

### `R4_S_WAIT_DSCNT` — absent
```
[gfx1201] s_wait_dscnt 0x1
[gfx1151] .long
```

### `R4_S_WAIT_KMCNT` — absent
```
[gfx1201] s_wait_kmcnt 0x1
[gfx1151] .long
```

### `R4_S_WAIT_LOADCNT` — absent
```
[gfx1201] s_wait_loadcnt 0x1
[gfx1151] .long
```

### `R4_S_WAIT_LOADCNT_DSCNT` — absent
```
[gfx1201] s_wait_loadcnt_dscnt 0x1
[gfx1151] .long
```

### `R4_S_WAIT_STORECNT` — absent
```
[gfx1201] s_wait_storecnt 0x1
[gfx1151] .long
```

### `R4_S_XOR_B32` — same
```
[gfx1201] s_xor_b32 s1, s1, s1
[gfx1151] s_xor_b32 s1, s1, s1
```

### `R4_V_ADD_F32_DPP` — same
```
[gfx1201] v_add_f32_dpp v1, v1, v1 quad_perm:[1,0,0,0] row_mask:0xf bank_mask:0xf
[gfx1151] v_add_f32_dpp v1, v1, v1 quad_perm:[1,0,0,0] row_mask:0xf bank_mask:0xf
```

### `R4_V_ADD_F32_E32` — same
```
[gfx1201] v_add_f32_e32 v1, s1, v1
[gfx1151] v_add_f32_e32 v1, s1, v1
```

### `R4_V_ADD_F32_LIT` — same
```
[gfx1201] v_add_f32_e32 v1, lit(0x1), v1
[gfx1151] v_add_f32_e32 v1, lit(0x1), v1
```

### `R4_V_ADD_NC_U32_E32` — same
```
[gfx1201] v_add_nc_u32_e32 v1, s1, v1
[gfx1151] v_add_nc_u32_e32 v1, s1, v1
```

### `R4_V_ALIGNBIT_B32` — same
```
[gfx1201] v_alignbit_b32 v1, s1, s1, s1
[gfx1151] v_alignbit_b32 v1, s1, s1, s1
```

### `R4_V_AND_B32_E32` — same
```
[gfx1201] v_and_b32_e32 v1, s1, v1
[gfx1151] v_and_b32_e32 v1, s1, v1
```

### `R4_V_AND_OR_B32` — same
```
[gfx1201] v_and_or_b32 v1, s1, s1, s1
[gfx1151] v_and_or_b32 v1, s1, s1, s1
```

### `R4_V_ASHRREV_I32_E32` — same
```
[gfx1201] v_ashrrev_i32_e32 v1, s1, v1
[gfx1151] v_ashrrev_i32_e32 v1, s1, v1
```

### `R4_V_BFE_I32` — same
```
[gfx1201] v_bfe_i32 v1, s1, s1, s1
[gfx1151] v_bfe_i32 v1, s1, s1, s1
```

### `R4_V_BFE_U32` — same
```
[gfx1201] v_bfe_u32 v1, s1, s1, s1
[gfx1151] v_bfe_u32 v1, s1, s1, s1
```

### `R4_V_CMP_EQ_U32_E32` — same
```
[gfx1201] v_cmp_eq_u32_e32 vcc_lo, s1, v1
[gfx1151] v_cmp_eq_u32_e32 vcc_lo, s1, v1
```

### `R4_V_CMP_GE_U32_E32` — same
```
[gfx1201] v_cmp_ge_u32_e32 vcc_lo, s1, v1
[gfx1151] v_cmp_ge_u32_e32 vcc_lo, s1, v1
```

### `R4_V_CMP_GT_F32_E32` — same
```
[gfx1201] v_cmp_gt_f32_e32 vcc_lo, s1, v1
[gfx1151] v_cmp_gt_f32_e32 vcc_lo, s1, v1
```

### `R4_V_CMP_GT_U32_E32` — same
```
[gfx1201] v_cmp_gt_u32_e32 vcc_lo, s1, v1
[gfx1151] v_cmp_gt_u32_e32 vcc_lo, s1, v1
```

### `R4_V_CMP_LE_U32_E32` — same
```
[gfx1201] v_cmp_le_u32_e32 vcc_lo, s1, v1
[gfx1151] v_cmp_le_u32_e32 vcc_lo, s1, v1
```

### `R4_V_CMP_LT_F32_E32` — same
```
[gfx1201] v_cmp_lt_f32_e32 vcc_lo, s1, v1
[gfx1151] v_cmp_lt_f32_e32 vcc_lo, s1, v1
```

### `R4_V_CMP_LT_U32_E32` — same
```
[gfx1201] v_cmp_lt_u32_e32 vcc_lo, s1, v1
[gfx1151] v_cmp_lt_u32_e32 vcc_lo, s1, v1
```

### `R4_V_CMP_NE_U32_E32` — same
```
[gfx1201] v_cmp_ne_u32_e32 vcc_lo, s1, v1
[gfx1151] v_cmp_ne_u32_e32 vcc_lo, s1, v1
```

### `R4_V_CNDMASK_B32_E32` — same
```
[gfx1201] v_cndmask_b32_e32 v1, s1, v1, vcc_lo
[gfx1151] v_cndmask_b32_e32 v1, s1, v1, vcc_lo
```

### `R4_V_COS_F32_E32` — same
```
[gfx1201] v_cos_f32_e32 v1, s1
[gfx1151] v_cos_f32_e32 v1, s1
```

### `R4_V_CVT_F16_F32_E32` — same
```
[gfx1201] v_cvt_f16_f32_e32 v1.l, s1
[gfx1151] v_cvt_f16_f32_e32 v1.l, s1
```

### `R4_V_CVT_F32_F16_E32` — same
```
[gfx1201] v_cvt_f32_f16_e32 v1, s1
[gfx1151] v_cvt_f32_f16_e32 v1, s1
```

### `R4_V_CVT_F32_I32_E32` — same
```
[gfx1201] v_cvt_f32_i32_e32 v1, s1
[gfx1151] v_cvt_f32_i32_e32 v1, s1
```

### `R4_V_CVT_F32_U32_E32` — same
```
[gfx1201] v_cvt_f32_u32_e32 v1, s1
[gfx1151] v_cvt_f32_u32_e32 v1, s1
```

### `R4_V_CVT_I32_F32_E32` — same
```
[gfx1201] v_cvt_i32_f32_e32 v1, v1
[gfx1151] v_cvt_i32_f32_e32 v1, v1
```

### `R4_V_CVT_PK_FP8_F32_HI` — partial
```
[gfx1201] v_cvt_pk_fp8_f32 v1.h, s1, s1 op_sel:[0,0,1]
[gfx1151] .long
v_cndmask_b32_e32 v0, s1, v1, vcc_lo
```

### `R4_V_CVT_PK_FP8_F32_LO` — partial
```
[gfx1201] v_cvt_pk_fp8_f32 v1.l, s1, s1
[gfx1151] .long
v_cndmask_b32_e32 v0, s1, v1, vcc_lo
```

### `R4_V_CVT_PK_RTZ_F16_F32_E32` — same
```
[gfx1201] v_cvt_pk_rtz_f16_f32_e32 v1, s1, v1
[gfx1151] v_cvt_pk_rtz_f16_f32_e32 v1, s1, v1
```

### `R4_V_DOT2_F32_F16` — same
```
[gfx1201] v_dot2_f32_f16 v1, s1, s1, s1
[gfx1151] v_dot2_f32_f16 v1, s1, s1, s1
```

### `R4_V_DOT4_I32_I8` — different
```
[gfx1201] v_dot4_i32_iu8 v1, s1, s1, s1 neg_lo:[1,1,0]
[gfx1151] v_dot4_i32_i8 v1, s1, s1, s1
```

### `R4_V_DOT4_I32_IU8` — same
```
[gfx1201] v_dot4_i32_iu8 v1, s1, s1, s1
[gfx1151] v_dot4_i32_iu8 v1, s1, s1, s1
```

### `R4_V_DUAL_FMAC_F32` — same
```
[gfx1201] v_dual_fmac_f32 v1, s1, v1 :: v_dual_fmac_f32 v0, s1, v1
[gfx1151] v_dual_fmac_f32 v1, s1, v1 :: v_dual_fmac_f32 v0, s1, v1
```

### `R4_V_DUAL_MUL_F32` — same
```
[gfx1201] v_dual_mul_f32 v1, s1, v1 :: v_dual_mul_f32 v0, s1, v1
[gfx1151] v_dual_mul_f32 v1, s1, v1 :: v_dual_mul_f32 v0, s1, v1
```

### `R4_V_EXP_F32_E32` — same
```
[gfx1201] v_exp_f32_e32 v1, s1
[gfx1151] v_exp_f32_e32 v1, s1
```

### `R4_V_FMAC_F32_E32` — same
```
[gfx1201] v_fmac_f32_e32 v1, s1, v1
[gfx1151] v_fmac_f32_e32 v1, s1, v1
```

### `R4_V_FMA_F32` — same
```
[gfx1201] v_fma_f32 v1, s1, s1, s1
[gfx1151] v_fma_f32 v1, s1, s1, s1
```

### `R4_V_LOG_F32_E32` — same
```
[gfx1201] v_log_f32_e32 v1, s1
[gfx1151] v_log_f32_e32 v1, s1
```

### `R4_V_LSHLREV_B32_E32` — same
```
[gfx1201] v_lshlrev_b32_e32 v1, s1, v1
[gfx1151] v_lshlrev_b32_e32 v1, s1, v1
```

### `R4_V_LSHL_OR_B32` — same
```
[gfx1201] v_lshl_or_b32 v1, s1, s1, s1
[gfx1151] v_lshl_or_b32 v1, s1, s1, s1
```

### `R4_V_LSHRREV_B32_E32` — same
```
[gfx1201] v_lshrrev_b32_e32 v1, s1, v1
[gfx1151] v_lshrrev_b32_e32 v1, s1, v1
```

### `R4_V_MAD_U32_U24` — same
```
[gfx1201] v_mad_u32_u24 v1, s1, s1, s1
[gfx1151] v_mad_u32_u24 v1, s1, s1, s1
```

### `R4_V_MAX_NUM_F32_DPP` — absent
```
[gfx1201] v_max_num_f32_dpp v1, v1, v1 quad_perm:[1,0,0,0] row_mask:0xf bank_mask:0xf
[gfx1151] .long
.long
```

### `R4_V_MAX_NUM_F32_E32` — absent
```
[gfx1201] v_max_num_f32_e32 v1, s1, v1
[gfx1151] .long
```

### `R4_V_MIN_NUM_F32_E32` — absent
```
[gfx1201] v_min_num_f32_e32 v1, s1, v1
[gfx1151] .long
```

### `R4_V_MOV_B32_DPP` — same
```
[gfx1201] v_mov_b32_dpp v1, v1 quad_perm:[1,0,0,0] row_mask:0xf bank_mask:0xf
[gfx1151] v_mov_b32_dpp v1, v1 quad_perm:[1,0,0,0] row_mask:0xf bank_mask:0xf
```

### `R4_V_MOV_B32_E32` — same
```
[gfx1201] v_mov_b32_e32 v1, s1
[gfx1151] v_mov_b32_e32 v1, s1
```

### `R4_V_MOV_B32_LIT` — same
```
[gfx1201] v_mov_b32_e32 v1, lit(0x1)
[gfx1151] v_mov_b32_e32 v1, lit(0x1)
```

### `R4_V_MUL_F32_E32` — same
```
[gfx1201] v_mul_f32_e32 v1, s1, v1
[gfx1151] v_mul_f32_e32 v1, s1, v1
```

### `R4_V_MUL_F32_LIT` — same
```
[gfx1201] v_mul_f32_e32 v1, lit(0x1), v1
[gfx1151] v_mul_f32_e32 v1, lit(0x1), v1
```

### `R4_V_MUL_LO_U32` — same
```
[gfx1201] v_mul_lo_u32 v1, s1, s1
[gfx1151] v_mul_lo_u32 v1, s1, s1
```

### `R4_V_MUL_U32_U24_E32` — same
```
[gfx1201] v_mul_u32_u24_e32 v1, s1, v1
[gfx1151] v_mul_u32_u24_e32 v1, s1, v1
```

### `R4_V_OR_B32_E32` — same
```
[gfx1201] v_or_b32_e32 v1, s1, v1
[gfx1151] v_or_b32_e32 v1, s1, v1
```

### `R4_V_PERM_B32` — same
```
[gfx1201] v_perm_b32 v1, s1, s1, s1
[gfx1151] v_perm_b32 v1, s1, s1, s1
```

### `R4_V_PK_ADD_F16` — same
```
[gfx1201] v_pk_add_f16 v1, s1, s1
[gfx1151] v_pk_add_f16 v1, s1, s1
```

### `R4_V_PK_FMA_F16` — same
```
[gfx1201] v_pk_fma_f16 v1, s1, s1, s1
[gfx1151] v_pk_fma_f16 v1, s1, s1, s1
```

### `R4_V_RCP_F32_E32` — same
```
[gfx1201] v_rcp_f32_e32 v1, s1
[gfx1151] v_rcp_f32_e32 v1, s1
```

### `R4_V_READFIRSTLANE_B32` — same
```
[gfx1201] v_readfirstlane_b32 s1, v1
[gfx1151] v_readfirstlane_b32 s1, v1
```

### `R4_V_RNDNE_F32_E32` — same
```
[gfx1201] v_rndne_f32_e32 v1, v1
[gfx1151] v_rndne_f32_e32 v1, v1
```

### `R4_V_RSQ_F32_E32` — same
```
[gfx1201] v_rsq_f32_e32 v1, s1
[gfx1151] v_rsq_f32_e32 v1, s1
```

### `R4_V_SAD_HI_U8` — same
```
[gfx1201] v_sad_hi_u8 v1, s1, s1, s1
[gfx1151] v_sad_hi_u8 v1, s1, s1, s1
```

### `R4_V_SAD_U8` — same
```
[gfx1201] v_sad_u8 v1, s1, s1, s1
[gfx1151] v_sad_u8 v1, s1, s1, s1
```

### `R4_V_SIN_F32_E32` — same
```
[gfx1201] v_sin_f32_e32 v1, s1
[gfx1151] v_sin_f32_e32 v1, s1
```

### `R4_V_SUBREV_F32_E32` — same
```
[gfx1201] v_subrev_f32_e32 v1, s1, v1
[gfx1151] v_subrev_f32_e32 v1, s1, v1
```

### `R4_V_SUB_F32_E32` — same
```
[gfx1201] v_sub_f32_e32 v1, s1, v1
[gfx1151] v_sub_f32_e32 v1, s1, v1
```

### `R4_V_SUB_NC_U32_E32` — same
```
[gfx1201] v_sub_nc_u32_e32 v1, s1, v1
[gfx1151] v_sub_nc_u32_e32 v1, s1, v1
```

### `R4_V_WMMA_F32_16X16X16_FP8_FP8` — absent
```
[gfx1201] v_wmma_f32_16x16x16_fp8_fp8 v[16:23], v[24:25], v[16:17], v[16:23]
[gfx1151] .long
.long
```

### `R4_V_WMMA_I32_16X16X16_I8` — different
```
[gfx1201] v_wmma_i32_16x16x16_iu8 v[16:23], v[24:25], v[16:17], v[16:23] neg_lo:[1,1,0]
[gfx1151] v_wmma_i32_16x16x16_iu8 v[16:23], v[24:27], v[16:19], v[16:23] neg_lo:[1,1,0]
```

### `R4_V_XOR_B32_E32` — same
```
[gfx1201] v_xor_b32_e32 v1, s1, v1
[gfx1151] v_xor_b32_e32 v1, s1, v1
```

### `R4_WAVE32_SUM_F32` — partial
```
[gfx1201] v_add_f32_dpp v1, v1, v1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
v_add_f32_dpp v1, v1, v1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
v_add_f32_dpp v1, v1, v1 row_xmask:4 row_mask:0xf bank_mask:0xf
v_add_f32_dpp v1, v1, v1 row_xmask:8 row_mask:0xf bank_mask:0xf
v_mov_b32_e32 v1, 64
ds_bpermute_b32 v1, v1, v1
s_wait_dscnt 0x0
v_add_f32_e32 v1, v1, v1
[gfx1151] v_add_f32_dpp v1, v1, v1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
v_add_f32_dpp v1, v1, v1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
v_add_f32_dpp v1, v1, v1 row_xmask:4 row_mask:0xf bank_mask:0xf
v_add_f32_dpp v1, v1, v1 row_xmask:8 row_mask:0xf bank_mask:0xf
v_mov_b32_e32 v1, 64
ds_bpermute_b32 v1, v1, v1
.long
v_add_f32_e32 v1, v1, v1
```
