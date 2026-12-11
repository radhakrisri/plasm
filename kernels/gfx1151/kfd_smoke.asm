; ============================================================================
; kernels/gfx1151/kfd_smoke.asm - Zero-libc, Zero-ROCm /dev/kfd smoke test
;
; Drives kernels/gfx1151/kfd.asm (raw /dev/kfd + direct PM4) with the hand
; assembled RDNA 3.5 kernel k_smoke (`out[tid] = tid*3 + base`, 256 threads).
; Every output dword of every dispatch is verified.
;
; Usage:  kfd_smoke [mode] [ndispatch]
;
;   single   (default) 1 dispatch, SYS acquire.  The S2 baseline: proves the
;            queue, kernel and fence work on this chip at all.
;   multi [N=8]        N dispatches in ONE queue.  Every dispatch after the
;            first is preceded by CS_PARTIAL_FLUSH + ACQUIRE_MEM with the
;            gfx11 GCR value (PM4_GCR_ACQ_GFX11), i.e. the second-dispatch
;            acquire path that S2 left untested (it still carried the gfx1201
;            GCR constants).
;   long  [N=256]      N >= 200 dispatches in ONE queue with NO acquire between
;            them, so the driver's auto-kick (dispatch #16, then every 64) is
;            the only thing that publishes work to the CP.  Verifies every
;            output dword *and* asserts the ring was published at least once
;            per 64 dispatches (kfd_kick_count), which is what makes this mode
;            able to fail if the auto-kick regresses.
;
; Exit codes: 0 pass, 1 kfd_init, 2 kfd_alloc, 3 kfd_sync timeout,
;             4 usage, 5 output mismatch, 6 kick-count assertion.
; ============================================================================

bits 64
default rel

%include "kfd_consts.inc"

extern kfd_init
extern kfd_alloc
extern kfd_enqueue
extern kfd_sync
extern kfd_fini
extern kfd_print_str
extern kfd_print_hex64
extern kfd_print_u32
extern kfd_kicks
extern topo_node
extern topo_gfx_ver
extern topo_cu_count
extern topo_wave_num
extern topo_cwsr_size
extern topo_dbg_mem
extern topo_ctl_stack
extern topo_num_xcc
extern cwsr_alloc_sz

; Threads per dispatch (one workgroup), bytes per output buffer, and the
; per-dispatch kernarg base so no dispatch can be mistaken for another.
%define SMOKE_THREADS        256
%define SMOKE_OUT_BYTES      1024
%define SMOKE_BASE           0x1000
%define SMOKE_BASE_STEP      0x100
%define SMOKE_MULTI_DEFAULT_DISPS  8
%define SMOKE_LONG_DEFAULT_DISPS  256     ; >= 200 dispatches (issue 8)
%define SMOKE_MAX_DISPS      4096

%define OFF_CODE        0x000000
%define OFF_KERNARG     0x001000      ; 16 B per dispatch
%define OFF_OUT         0x008000      ; SMOKE_OUT_BYTES per dispatch

section .rodata
m_start:        db 'KFD-GFX1151: initializing /dev/kfd + direct PM4 queue...',10,0
m_topo:         db 'KFD-GFX1151 topo: ',0
l_node:         db 'node=',0
l_gfx:          db ' gfx=',0
l_cu:           db ' cu=',0
l_waves:        db ' waves=',0
l_cwsr:         db ' cwsr=',0
l_dbg:          db ' dbg=',0
l_alloc:        db ' alloc=',0
l_ctl:          db ' ctl=',0
l_xcc:          db ' xcc=',0
m_nl:           db 10,0

m_mode_single:  db 'single',0
m_mode_multi:   db 'multi',0
m_mode_long:    db 'long',0
m_pass1:        db '*** KFD-GFX1151 SMOKE PASS (',0
m_pass2:        db '): disps=',0
m_pass3:        db ' dwords=',0
m_slash:        db '/',0
m_pass4:        db ' verified kicks=',0
m_pass5:        db ' ***',10,0
m_empty:        db 0

m_fail_stage:   db 'KFD-GFX1151 FAIL stage=',0
m_fail_ret:     db ' ret=0x',0
m_fail_mis:     db 'KFD-GFX1151 MISMATCH disp=',0
m_fail_tid:     db ' tid=',0
m_fail_got:     db ' got=',0
m_fail_want:    db ' want=',0
m_fail_kicks:   db 'KFD-GFX1151 FAIL kicks=',0
m_fail_kexp:    db ' (expected >= ',0
m_fail_kact:    db ')',10,0
m_fail_usage:   db 'KFD-GFX1151 usage: kfd_smoke [single|multi|long] [1..4096]',10,0

align 64
k_smoke_blob:
    incbin "build/k_smoke.bin"
k_smoke_blob_end:
K_SMOKE_SIZE equ (k_smoke_blob_end - k_smoke_blob)

section .bss
v_base:     resd 1          ; expected base of the dispatch being verified
v_got:      resd 1
v_want:     resd 1

section .text
global _start

; streq(rdi = a, rsi = b) -> eax = 1 if equal
streq:
    push rdi
    push rsi
    xor eax,eax
.lp:
    movzx ecx,byte [rdi]
    movzx edx,byte [rsi]
    cmp ecx,edx
    jne .out
    test ecx,ecx
    jz .eq
    inc rdi
    inc rsi
    jmp .lp
.eq:
    mov eax,1
.out:
    pop rsi
    pop rdi
    ret

; smoke_atoi(rdi = ascii) -> eax
smoke_atoi:
    xor eax,eax
.lp:
    movzx ecx,byte [rdi]
    sub ecx,'0'
    cmp ecx,9
    ja .done
    imul eax,eax,10
    add eax,ecx
    inc rdi
    jmp .lp
.done:
    ret

fail:
    ; rdi = stage code, rsi = value
    push rsi
    push rdi
    lea rdi,[m_fail_stage]
    call kfd_print_str
    pop rdi
    call kfd_print_hex64
    lea rdi,[m_fail_ret]
    call kfd_print_str
    pop rdi
    call kfd_print_hex64
    call print_nl
    mov edi,1
    mov eax,SYS_exit
    syscall

print_nl:
    lea rdi,[m_nl]
    jmp kfd_print_str

_start:
    lea rdi,[m_start]
    call kfd_print_str

    ; --- argv: mode = argv[1] (default single), ndisps = argv[2] ---
    xor r14d,r14d               ; mode: 0 single, 1 multi, 2 long
    xor r15d,r15d               ; ndisps (0 = default for the mode)
    cmp qword [rsp],2
    jb .args_done
    mov rdi,[rsp+16]            ; argv[1]: single (default) | multi | long
    lea rsi,[m_mode_multi]
    call streq
    test eax,eax
    jnz .set_multi
    lea rsi,[m_mode_long]
    call streq
    test eax,eax
    jnz .set_long
    lea rsi,[m_mode_single]
    call streq
    test eax,eax
    jnz .set_single
    jmp .usage
.set_multi:
    mov r14d,1
    jmp .args_done
.set_long:
    mov r14d,2
    jmp .args_done
.set_single:
    xor r14d,r14d
.args_done:
    cmp qword [rsp],3
    jb .def_ndisps
    mov rdi,[rsp+24]            ; argv[2]
    call smoke_atoi
    test eax,eax
    jz .usage
    mov r15d,eax
.def_ndisps:
    test r15d,r15d
    jnz .range_ok
    cmp r14d,1
    jne .long_default
    mov r15d,SMOKE_MULTI_DEFAULT_DISPS
    jmp .range_ok
.long_default:
    cmp r14d,2
    jne .single_default
    mov r15d,SMOKE_LONG_DEFAULT_DISPS
    jmp .range_ok
.single_default:
    mov r15d,1
.range_ok:
    cmp r15d,SMOKE_MAX_DISPS
    ja .usage

    ; --- init the KFD queue (sizes come from the topology) ---
    call kfd_init
    test rax,rax
    js .e_init

    ; Print the topology-derived sizes: this is the evidence that nothing is
    ; hard-coded (compare scripts/kfd/kfd_topology.py on the same host).
    lea rdi,[m_topo]
    call kfd_print_str
    mov esi,[topo_node]
    lea rdi,[l_node]
    call kfd_print_u32
    mov esi,[topo_gfx_ver]
    lea rdi,[l_gfx]
    call kfd_print_u32
    mov esi,[topo_cu_count]
    lea rdi,[l_cu]
    call kfd_print_u32
    mov esi,[topo_wave_num]
    lea rdi,[l_waves]
    call kfd_print_u32
    mov esi,[topo_cwsr_size]
    lea rdi,[l_cwsr]
    call kfd_print_u32
    mov esi,[topo_dbg_mem]
    lea rdi,[l_dbg]
    call kfd_print_u32
    mov esi,[cwsr_alloc_sz]
    lea rdi,[l_alloc]
    call kfd_print_u32
    mov esi,[topo_ctl_stack]
    lea rdi,[l_ctl]
    call kfd_print_u32
    mov esi,[topo_num_xcc]
    lea rdi,[l_xcc]
    call kfd_print_u32
    call print_nl

    ; --- arena: code + per-dispatch kernarg + per-dispatch output ---
    mov rax,r15
    imul rax,SMOKE_OUT_BYTES
    lea rdi,[rax + OFF_OUT]
    mov rsi,KFD_ALLOC_GTT_EXEC
    call kfd_alloc
    test rax,rax
    jz .e_alloc
    mov rbx,rax                 ; arena base (CPU VA == GPU VA)

    ; Copy the kernel blob at +OFF_CODE
    mov rdi,rbx
    lea rsi,[k_smoke_blob]
    mov ecx,K_SMOKE_SIZE
    rep movsb

    ; --- queue every dispatch in the one ring, then one kfd_sync ---
    xor r12d,r12d               ; dispatch index
.disp_loop:
    mov rax,r12
    imul rax,16
    lea rbp,[rbx + OFF_KERNARG]
    add rbp,rax                 ; rbp = kernarg slot (rbp survives kfd_enqueue)

    mov rcx,r12
    imul rcx,SMOKE_OUT_BYTES
    lea rax,[rbx + OFF_OUT]
    add rax,rcx                 ; out_va for this dispatch
    mov [rbp],rax

    mov eax,SMOKE_BASE          ; base = 0x1000 + i * 0x100
    imul eax,r12d,SMOKE_BASE_STEP
    mov [rbp+8],eax

    lea rdi,[rbx + OFF_CODE]
    mov rsi,rbp
    mov edx,SMOKE_THREADS
    mov ecx,SMOKE_THREADS
    xor r8d,r8d
    ; barrier flag: first dispatch SYS (nothing queued yet), then multi -> BAR
    ; (flush + gfx11 acquire) and long -> NOBAR (independent dispatches).
    xor r9d,r9d
    test r12d,r12d
    jz .first_disp
    cmp r14d,1
    jne .rest_flag
    mov r9d,1
    jmp .rest_flag
.first_disp:
    mov r9d,2
.rest_flag:
    call kfd_enqueue
    inc r12d
    cmp r12d,r15d
    jb .disp_loop

    call kfd_sync
    test rax,rax
    js .e_sync

    ; --- verify every output dword of every dispatch ---
    xor r13d,r13d               ; dispatch index
.v_outer:
    mov eax,SMOKE_BASE
    imul eax,r13d,SMOKE_BASE_STEP
    mov [v_base],eax
    xor ecx,ecx                 ; tid
.v_inner:
    mov rdx,r13
    imul rdx,SMOKE_THREADS
    add rdx,rcx
    shl rdx,2
    lea rax,[rbx + OFF_OUT + rdx]
    mov r8d,[rax]
    mov eax,ecx
    imul eax,3
    add eax,[v_base]
    cmp r8d,eax
    jne .mismatch
    inc ecx
    cmp ecx,SMOKE_THREADS
    jb .v_inner
    inc r13d
    cmp r13d,r15d
    jb .v_outer

    ; --- assert the ring was published: 1 sync kick + one per 64 dispatches ---
    mov eax,1
    xor r13d,r13d
.kick_lp:
    inc r13d
    cmp r13d,r15d
    ja .kick_done
    test r13d,63
    jnz .kick_16
    inc eax
.kick_16:
    cmp r13d,16
    jne .kick_lp
    inc eax
    jmp .kick_lp
.kick_done:
    mov [v_want],eax            ; minimum expected doorbell writes
    call kfd_kicks
    mov r12d,eax                ; actual doorbell writes
    mov edx,[v_want]
    cmp r12d,edx
    jb .bad_kicks
    ; verified dword count = ndisps * SMOKE_THREADS
    mov rbp,r15
    shl rbp,8

    ; --- pass: *** KFD-GFX1151 SMOKE PASS (mode): disps=N dwords=T/T verified kicks=K ***
    lea rdi,[m_pass1]
    call kfd_print_str
    cmp r14d,1
    je .p_multi
    cmp r14d,2
    je .p_long
    lea rdi,[m_mode_single]
    jmp .p_mode_done
.p_multi:
    lea rdi,[m_mode_multi]
    jmp .p_mode_done
.p_long:
    lea rdi,[m_mode_long]
.p_mode_done:
    call kfd_print_str
    lea rdi,[m_pass2]
    call kfd_print_str
    mov esi,r15d
    lea rdi,[m_empty]
    call kfd_print_u32
    lea rdi,[m_pass3]
    call kfd_print_str
    mov esi,ebp
    lea rdi,[m_empty]
    call kfd_print_u32
    lea rdi,[m_slash]
    call kfd_print_str
    mov esi,ebp
    lea rdi,[m_empty]
    call kfd_print_u32
    lea rdi,[m_pass4]
    call kfd_print_str
    mov esi,r12d
    lea rdi,[m_empty]
    call kfd_print_u32
    lea rdi,[m_pass5]
    call kfd_print_str

    call kfd_fini
    xor edi,edi
    mov eax,SYS_exit
    syscall

.mismatch:
    mov [v_got],r8d
    mov [v_want],eax
    lea rdi,[m_fail_mis]
    call kfd_print_str
    mov esi,r13d
    lea rdi,[m_empty]
    call kfd_print_u32
    lea rdi,[m_fail_tid]
    call kfd_print_str
    mov esi,ecx
    lea rdi,[m_empty]
    call kfd_print_u32
    lea rdi,[m_fail_got]
    call kfd_print_str
    mov esi,[v_got]
    lea rdi,[m_empty]
    call kfd_print_u32
    lea rdi,[m_fail_want]
    call kfd_print_str
    mov esi,[v_want]
    lea rdi,[m_empty]
    call kfd_print_u32
    call print_nl
    call kfd_fini
    mov edi,5
    mov eax,SYS_exit
    syscall

.bad_kicks:
    lea rdi,[m_fail_kicks]
    call kfd_print_str
    mov esi,r12d
    lea rdi,[m_empty]
    call kfd_print_u32
    lea rdi,[m_fail_kexp]
    call kfd_print_str
    mov esi,[v_want]
    lea rdi,[m_empty]
    call kfd_print_u32
    lea rdi,[m_fail_kact]
    call kfd_print_str
    call kfd_fini
    mov edi,6
    mov eax,SYS_exit
    syscall


.e_init:
    mov edi,1
    mov rsi,rax
    jmp fail
.e_alloc:
    mov edi,2
    mov rsi,rax
    jmp fail
.e_sync:
    mov edi,3
    mov rsi,rax
    jmp fail

; Bad usage: exits before touching /dev/kfd (last block so nothing falls in).
.usage:
    lea rdi,[m_fail_usage]
    call kfd_print_str
    mov edi,4
    mov eax,SYS_exit
    syscall