; ============================================================================
; kernels/gfx1151/qwen4/k_run.asm - Generic container runner for the F3
; parity/bench harness (zero-libc, zero-ROCm, links kernels/gfx1151/kfd.o).
;
; Usage:  k_run <container_in> <container_out>
;
; Reads the container image built by kernels/gfx1151/qwen4/parity/container.py
; (format documented there), copies it VERBATIM into one GTT allocation via
; kfd_alloc (file offset == GPU offset), patches segment-reference kernarg
; slots to GPU VAs, dispatches the embedded kernel `ndisp` times through the
; F2 KFD layer, waits for completion, then writes the whole arena back to
; <container_out> so the Python harness can read the output segments.
;
; For bench containers (bench_bytes > 0) the runner measures the whole
; enqueue+sync window with CLOCK_MONOTONIC and prints:
;     KRUN TIME_NS=<total ns> NDSP=<ndisp>
; The Python side derives GB/s from bench_bytes (the runner knows nothing
; about kernel semantics).
;
; Exit codes: 0 pass, 1 usage, 2 open, 3 alloc, 4 read/write, 5 kfd_init,
;             6 sync timeout, 7 bad container.
; ============================================================================

bits 64
default rel

%include "../kfd_consts.inc"

; Extra syscalls/flags not needed by the smoke test.
%define SYS_pread64     17
%define SYS_pwrite64    18
%define O_WRONLY        1
%define O_CREAT         0x40
%define O_TRUNC         0x200
%define MODE_0644       0x1A4

; Container header field offsets (must match parity/container.py).
%define C_MAGIC         0x00
%define C_VERSION       0x04
%define C_NSEG          0x08
%define C_NKA           0x0C
%define C_KSIZE         0x10
%define C_GRID          0x18
%define C_BLOCK         0x1C
%define C_LDS           0x20
%define C_BARRIER       0x24
%define C_TOTAL         0x28
%define C_KA_OFF        0x30
%define C_KCODE_OFF     0x34
%define C_BENCH_BYTES   0x38
%define C_NDISP         0x40
%define C_SEGTAB        0x80

extern kfd_init
extern kfd_alloc
extern kfd_enqueue
extern kfd_sync
extern kfd_fini
extern kfd_print_str
extern kfd_print_hex64

section .rodata
m_start:        db 'KRUN-GFX1151: parity/bench runner',10,0
m_pass:         db 'KRUN-GFX1151 PASS',10,0
m_time_lbl:     db 'KRUN TIME_NS=',0
m_ndisp_lbl:    db ' NDSP=',0
m_fail_stage:   db 'KRUN-GFX1151 FAIL stage=',0
m_nl:           db 10,0
m_usage:        db 'KRUN-GFX1151 usage: k_run <container_in> <container_out>',10,0

section .bss
hdr_buf:      resb 128          ; first 128 bytes of the container
ts_a:         resb 16           ; CLOCK_MONOTONIC timespec before
ts_b:         resb 16           ; CLOCK_MONOTONIC timespec after
num_buf:      resb 32           ; decimal scratch for print_u64
fd_in:        resd 1
fd_out:       resd 1
grid_x:       resd 1
block_x:      resd 1
lds_bytes:    resd 1
barrier_flag: resd 1
ndisp_cnt:    resd 1
total_ns:     resq 1
copied:       resq 1

section .text
global _start

; ----------------------------------------------------------------------------
; print_u64(rdi = label zstr, rsi = value) - "<label><decimal>\n" (stdout)
; ----------------------------------------------------------------------------
print_u64:
    push rbx
    push r10
    push r11
    mov rbx, rsi
    lea r10, [num_buf+31]
    mov byte [r10], 10          ; trailing newline (digits land before it)
.start:
    mov rax, rbx
    xor rdx, rdx
    mov r11, 10
    div r11                     ; rax = quotient, rdx = digit
    add dl, '0'
    dec r10                     ; first digit lands at num_buf[30]
    mov [r10], dl
    mov rbx, rax                ; F3 fix: advance to the next digit -- the
                                ; old code reloaded the ORIGINAL value every
                                ; iteration, so div never reached 0 and the
                                ; loop ran away for any value >= 10 (only
                                ; single-digit values ever terminated)
    test rbx, rbx
    jnz .start
    ; label first
    call kfd_print_str          ; rdi = label (untouched)
    ; digits: one char at a time via SYS_write, through the trailing '\n'
.digits:
    lea rcx, [num_buf+32]
    cmp r10, rcx
    jae .done
    mov eax, SYS_write
    mov edi, 1
    mov rsi, r10
    mov rdx, 1
    syscall
    inc r10
    jmp .digits
.done:
    pop r11
    pop r10
    pop rbx
    ret

; ----------------------------------------------------------------------------
; fail(rdi = stage code, rsi = value)
; ----------------------------------------------------------------------------
fail:
    push rsi
    push rdi
    lea rdi, [m_fail_stage]
    call kfd_print_str
    pop rdi
    call kfd_print_hex64
    lea rdi, [m_nl]
    call kfd_print_str
    mov edi, 1
    mov eax, SYS_exit
    syscall

_start:
    lea rdi, [m_start]
    call kfd_print_str

    ; --- argv ---
    cmp qword [rsp], 3
    jb .usage
    mov r12, [rsp+16]           ; argv[1] = input path
    mov r13, [rsp+24]           ; argv[2] = output path

    ; --- open input ---
    mov eax, SYS_openat
    mov edi, AT_FDCWD
    mov rsi, r12
    mov edx, O_RDONLY
    xor r10d, r10d
    syscall
    test rax, rax
    js .e_open
    mov [fd_in], eax

    ; --- open output (create/trunc) ---
    mov eax, SYS_openat
    mov edi, AT_FDCWD
    mov rsi, r13
    mov edx, O_WRONLY | O_CREAT | O_TRUNC
    mov r10d, MODE_0644
    syscall
    test rax, rax
    js .e_open
    mov [fd_out], eax

    ; --- read the 128-byte header ---
    mov eax, SYS_pread64
    mov edi, [fd_in]
    lea rsi, [hdr_buf]
    mov edx, 128
    xor r10d, r10d
    syscall
    cmp rax, 128
    jne .e_read
    mov eax, [hdr_buf+C_MAGIC]
    cmp eax, 0x31524B50
    jne .e_container
    cmp dword [hdr_buf+C_VERSION], 1
    jne .e_container

    ; --- init KFD ---
    call kfd_init
    test rax, rax
    js .e_init

    ; --- allocate the arena (file offset == GPU offset) ---
    mov rdi, [hdr_buf+C_TOTAL]
    mov esi, KFD_ALLOC_GTT_EXEC
    call kfd_alloc
    test rax, rax
    jz .e_alloc
    mov rbx, rax                ; arena VA (kept for the whole run)

    ; --- read the whole container into the arena ---
    mov [copied], qword 0
.read_loop:
    mov rax, [copied]
    cmp rax, [hdr_buf+C_TOTAL]
    jae .read_done
    mov rdx, [hdr_buf+C_TOTAL]
    sub rdx, rax
    cmp rdx, 0x100000
    jbe .chunk_ok
    mov edx, 0x100000
.chunk_ok:
    push rdx                    ; chunk size
    mov eax, SYS_pread64
    mov edi, [fd_in]
    mov rsi, rbx
    add rsi, [copied]
    pop rdx
    mov r10, [copied]           ; file offset: pread64's 4th arg is r10 and
                                ; kfd_init leaves r10=1 (MAP_SHARED) behind -
                                ; without this the copy lands 1 byte shifted
    syscall
    test rax, rax
    jle .e_read
    add [copied], rax
    jmp .read_loop
.read_done:

    ; --- patch segment-reference kernarg slots ---
    mov r15d, [hdr_buf+C_NKA]
    mov r8d, [hdr_buf+C_KA_OFF]
    xor ecx, ecx
.patch_loop:
    cmp ecx, r15d
    jae .patch_done
    ; slot_va = rbx + ka_off + rcx*8  (base+index+disp only: build with adds)
    mov rsi, rbx
    add rsi, r8
    lea rsi, [rsi+rcx*8]
    mov rsi, [rsi]              ; slot value
    bt rsi, 63
    jnc .patch_next
    mov edx, esi                ; idx = low 32 bits
    shl edx, 4                  ; idx*16 (scale field only allows 1/2/4/8)
    ; seg_va = rbx + [rbx + C_SEGTAB + rdx]
    mov rdi, rbx
    mov rsi, [rdi+rdx+C_SEGTAB] ; segment file offset
    add rsi, rbx                ; GPU VA
    lea rdi, [rbx+r8]
    mov [rdi+rcx*8], rsi
.patch_next:
    inc ecx
    jmp .patch_loop
.patch_done:

    ; --- stash dispatch geometry ---
    mov eax, [hdr_buf+C_GRID]
    mov [grid_x], eax
    mov eax, [hdr_buf+C_BLOCK]
    mov [block_x], eax
    mov eax, [hdr_buf+C_LDS]
    mov [lds_bytes], eax
    mov eax, [hdr_buf+C_BARRIER]
    mov [barrier_flag], eax
    mov eax, [hdr_buf+C_NDISP]
    mov [ndisp_cnt], eax
    test eax, eax
    jnz .ndisp_ok
    mov dword [ndisp_cnt], 1
.ndisp_ok:

    ; --- time the dispatch window ---
    mov eax, SYS_clock_gettime
    mov edi, CLOCK_MONOTONIC
    lea rsi, [ts_a]
    syscall

    ; --- dispatch x ndisp ---
    xor r15d, r15d
.disp_loop:
    cmp r15d, dword [ndisp_cnt]
    jae .disp_done
    lea rdi, [rbx]
    mov eax, [hdr_buf+C_KCODE_OFF]   ; u32: high half of the qword at +0x34 is
    add rdi, rax           ; kernel descriptor VA (bench_bytes; a qword add
                           ; would fold bench_bytes into the VA)
    lea rsi, [rbx]
    mov eax, [hdr_buf+C_KA_OFF]      ; u32 load: the qword at +0x30 is
    add rsi, rax            ; kernarg_off | kernel_off<<32 -- adding it whole
                           ; offsets the kernarg VA by 4 TiB (GPU page fault)
    mov edx, [grid_x]
    mov ecx, [block_x]
    mov r8d, [lds_bytes]
    mov r9d, [barrier_flag]
    call kfd_enqueue
    inc r15d
    jmp .disp_loop
.disp_done:

    ; --- sync ---
    call kfd_sync
    test rax, rax
    js .e_sync

    ; --- stop the clock ---
    mov eax, SYS_clock_gettime
    mov edi, CLOCK_MONOTONIC
    lea rsi, [ts_b]
    syscall

    ; total_ns = (b_sec - a_sec)*1e9 + (b_nsec - a_nsec)
    mov rax, [ts_b]
    sub rax, [ts_a]
    imul rax, 1000000000
    mov rcx, [ts_b+8]
    sub rcx, [ts_a+8]
    add rax, rcx
    mov [total_ns], rax

    ; --- write the arena back ---
    mov eax, SYS_pwrite64
    mov edi, [fd_out]
    mov rsi, rbx
    mov rdx, [hdr_buf+C_TOTAL]
    xor r10d, r10d
    syscall
    test rax, rax
    jle .e_write

    ; --- report ---
    lea rdi, [m_time_lbl]
    mov rsi, [total_ns]
    call print_u64
    lea rdi, [m_ndisp_lbl]
    mov esi, dword [ndisp_cnt]
    call print_u64
    lea rdi, [m_pass]
    call kfd_print_str

    call kfd_fini
    xor edi, edi
    mov eax, SYS_exit
    syscall

; --- error paths -----------------------------------------------------------
.usage:
    lea rdi, [m_usage]
    call kfd_print_str
    mov edi, 1
    mov eax, SYS_exit
    syscall
.e_open:
    mov edi, 2
    mov rsi, rax
    jmp fail
.e_read:
    mov edi, 4
    mov rsi, rax
    jmp fail
.e_alloc:
    mov edi, 3
    xor rsi, rsi
    jmp fail
.e_init:
    mov edi, 5
    mov rsi, rax
    jmp fail
.e_container:
    mov edi, 7
    xor rsi, rsi
    jmp fail
.e_sync:
    mov edi, 6
    mov rsi, rax
    jmp fail
.e_write:
    mov edi, 4
    mov rsi, rax
    jmp fail
