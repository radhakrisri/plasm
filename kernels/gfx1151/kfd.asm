; ============================================================================
; kernels/gfx1151/kfd.asm - Pure x86-64 NASM Zero-Libc /dev/kfd Direct PM4 Driver
;
; Zero ROCm, zero libhsa, zero libc, zero C code.
; Talks directly to /dev/kfd + /dev/dri/renderD<minor> via raw Linux syscalls
; for AMD RDNA 3.5 (gfx1151 / Strix Halo) Direct PM4 compute dispatch
; (KFD_QUEUE_TYPE_COMPUTE = 0).
;
; Queue sizing is *read from the KFD topology at run time* (kfd_init pass 2 +
; topo_parse_sizes below), so the same binary works on any APU whose
; cwsr_size / ctl_stack_size / CU count differ.  scripts/kfd/kfd_topology.py
; is the unit-tested reference implementation of these rules.
;
; Exports (exact ABI preserved):
;   kfd_init() -> rax (0 on success, <0 negative stage code on error)
;   kfd_alloc(rdi = size, rsi = flags) -> rax = va (0 on fail), rdx = handle
;   kfd_enqueue(rdi = kernel_desc_va, rsi = kernarg_va,
;               edx = grid_x, ecx = block_x, r8d = lds_bytes, r9d = barrier_flag)
;   kfd_kick() -> void
;   kfd_sync() -> rax (0 ok, -1 timeout)
;   kfd_dispatch(rdi = kernel_desc_va, rsi = kernarg_va,
;                edx = grid_x, ecx = block_x, r8d = lds_bytes) -> rax (0 ok, -1 timeout)
;   kfd_fini() -> void
;   kfd_print_str(rdi = zstr) -> void
;   kfd_print_hex64(rdi = val) -> void
;   kfd_print_u32(rdi = zstr label incl. '=', esi = u32) -> void   (no newline)
;   kfd_kicks() -> rax (doorbell writes since init: diagnostic)
; Topology values read by kfd_init (for diagnostics / tests):
;   topo_node, topo_gfx_ver, topo_cu_count, topo_wave_num, topo_cwsr_size,
;   topo_dbg_mem, topo_ctl_stack, topo_num_xcc, cwsr_alloc_sz
; ============================================================================

bits 64
default rel

%include "kfd_consts.inc"

%define KFD_RING_SIZE       0x80000             ; 512 KiB = 131,072 dwords
%define KFD_RING_DWORDS     (KFD_RING_SIZE / 4) ; 131,072 dwords
%define KFD_RING_MASK_DW    (KFD_RING_DWORDS - 1)

; No cwsr_size / ctl_stack_size / debug_memory_size constants live here: they
; are derived in topo_parse_sizes() from the selected node's properties.
; AMDKFD_IOC_CREATE_QUEUE requires ctl_stack_size to equal sysfs *exactly* and
; the CWSR mapping to be *exactly* ALIGN(cwsr_size + debug_memory_size, PAGE)
; * num_xcc (drivers/gpu/drm/amd/amdkfd/kfd_queue.c).

section .rodata
p_kfd:              db '/dev/kfd',0
p_environ:          db '/proc/self/environ',0
p_kfd_nodes_pfx:    db '/sys/class/kfd/kfd/topology/nodes/',0
p_suf_props:        db '/properties',0
p_suf_gpu_id:       db '/gpu_id',0
p_render_pfx:       db '/dev/dri/renderD',0
k_env_kfd_node:     db 'PLASM_KFD_NODE=',0
k_env_render_node:  db 'PLASM_RENDER_NODE=',0
k_env_gfx_target:   db 'PLASM_KFD_GFX_TARGET=',0
k_prop_gfx_ver:     db 'gfx_target_version ',0
k_prop_drm_minor:   db 'drm_render_minor ',0
k_prop_simd_count:  db 'simd_count ',0
k_prop_simd_per_cu: db 'simd_per_cu ',0
k_prop_max_waves:   db 'max_waves_per_simd ',0
k_prop_cwsr_size:   db 'cwsr_size ',0
k_prop_ctl_stack:   db 'ctl_stack_size ',0
k_prop_num_xcc:     db 'num_xcc ',0
k_w_ctl_mismatch:   db 'kfd: warning: derived ctl_stack != topology ctl_stack_size',10,0

section .bss
align 16
fd_kfd:         resd 1
fd_drm:         resd 1
gpu_id:         resd 1
queue_id:       resd 1
sel_node:       resd 1          ; selected KFD topology node index
sel_minor:      resd 1          ; its drm_render_minor
fb_node:        resd 1          ; first GPU node seen when target not found
found_node:     resd 1          ; node matching gfx_target_wanted (0 = none)
; Values derived by kfd_init pass 2 from the selected node's properties.
topo_gfx_ver:   resd 1
topo_simd_count: resd 1
topo_simd_per_cu: resd 1
topo_max_waves: resd 1
topo_cu_count:  resd 1
topo_wave_num:  resd 1
topo_cwsr_size: resd 1
topo_dbg_mem:   resd 1
topo_ctl_stack: resd 1
topo_num_xcc:   resd 1
topo_node:      resd 1          ; selected node index, for diagnostics
cwsr_alloc_sz:  resq 1          ; ALIGN(cwsr_size + debug_memory_size, PAGE) * num_xcc
gfx_target_wanted: resd 1
kfd_kick_count: resq 1          ; doorbell writes since init
gpuvm_base:     resq 1
va_cursor:      resq 1
va_ring:        resq 1
va_eop:         resq 1
va_ptrs:        resq 1
va_sig:         resq 1
va_cwsr:        resq 1
doorbell_ptr:   resq 1
wptr_val:       resq 1          ; monotonic 64-bit dword write pointer
fence_seq:      resq 1          ; monotonic 64-bit RELEASE_MEM fence counter
last_desc_va:   resq 1          ; SH reg cache: last kernel descriptor VA
last_lds_bytes: resd 1          ; SH reg cache: last dynamic LDS bytes
last_block_x:   resd 1          ; SH reg cache: last COMPUTE_NUM_THREAD_X
queued_disps:   resd 1          ; dispatches queued since last kfd_sync
_pad0:          resd 1

h_ring:         resq 1
h_eop:          resq 1
h_ptrs:         resq 1
h_sig:          resq 1
h_cwsr:         resq 1

align 16
sysfs_buf:      resb 64
ioc_buf:        resb 128
hex_buf:        resb 32
u32_buf:        resb 32
path_buf:       resb 128
render_path_buf:resb 128
props_buf:      resb 4096
env_buf:        resb 8192

section .text
global kfd_init
global kfd_alloc
global kfd_dispatch
global kfd_enqueue
global kfd_kick
global kfd_sync
global kfd_fini
global kfd_print_str
global kfd_print_hex64
global kfd_print_u32
global kfd_kicks
global topo_node
global topo_gfx_ver
global topo_cu_count
global topo_wave_num
global topo_cwsr_size
global topo_dbg_mem
global topo_ctl_stack
global topo_num_xcc
global cwsr_alloc_sz

; ----------------------------------------------------------------------------
; Minimal zero-libc print helpers
; ----------------------------------------------------------------------------
kfd_print_str:
    push rdi
    xor edx,edx
.len:
    cmp byte [rdi+rdx],0
    je .go
    inc edx
    jmp .len
.go:
    mov rsi,rdi
    mov edi,1
    mov eax,SYS_write
    syscall
    pop rdi
    ret

kfd_print_hex64:
    lea rsi,[hex_buf]
    mov ecx,16
.lp:
    rol rdi,4
    mov eax,edi
    and eax,15
    add al,'0'
    cmp al,'9'
    jbe .st
    add al,('a' - '0' - 10)
.st:
    mov [rsi],al
    inc rsi
    dec ecx
    jnz .lp
    mov byte [rsi],0
    lea rdi,[hex_buf]
    jmp kfd_print_str

; parse_u32(rdi = ascii) -> eax
parse_u32:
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

; kfd_read_file(rdi = path, rsi = dst, edx = max_len) -> rax (bytes read, <0 on open err)
kfd_read_file:
    push r12
    push r13
    push r14
    push r15
    mov r13,rsi                 ; dst
    mov r14d,edx                ; max_len
    mov rsi,rdi                 ; path
    mov edi,AT_FDCWD
    mov edx,O_RDONLY
    xor r10d,r10d
    mov eax,SYS_openat
    syscall
    test rax,rax
    js .err
    mov r12,rax                 ; fd
    xor r15d,r15d               ; total
.rd_lp:
    mov edx,r14d
    sub edx,r15d
    jle .rd_done
    mov rdi,r12
    lea rsi,[r13 + r15]
    mov eax,SYS_read
    syscall
    test rax,rax
    jle .rd_done
    add r15,rax
    jmp .rd_lp
.rd_done:
    mov byte [r13 + r15],0
    mov rdi,r12
    mov eax,SYS_close
    syscall
    mov rax,r15
    jmp .out
.err:
    mov rax,-1
.out:
    pop r15
    pop r14
    pop r13
    pop r12
    ret

; kfd_copy_str(rdi = dst, rsi = src) -> rax (ptr to NUL terminator in dst)
kfd_copy_str:
.lp:
    mov al,[rsi]
    mov [rdi],al
    test al,al
    jz .done
    inc rdi
    inc rsi
    jmp .lp
.done:
    mov rax,rdi
    ret

; kfd_fmt_u32(rdi = dst, esi = val) -> rax (ptr to NUL terminator in dst)
kfd_fmt_u32:
    mov eax,esi
    xor ecx,ecx
    mov r8d,10
.dig:
    xor edx,edx
    div r8d
    add dl,'0'
    push rdx
    inc ecx
    test eax,eax
    jnz .dig
.out:
    pop rdx
    mov [rdi],dl
    inc rdi
    dec ecx
    jnz .out
    mov byte [rdi],0
    mov rax,rdi
    ret

; kfd_find_env(rdi = buf, rsi = buf_len, rdx = key_with_eq) -> rax (ptr to val or 0)
kfd_find_env:
    lea r8,[rdi + rsi]
.entry:
    cmp rdi,r8
    jae .not_found
    cmp byte [rdi],0
    je .skip_nul
    mov r9,rdi
    mov r10,rdx
.cmp:
    mov al,[r10]
    test al,al
    jz .matched
    cmp r9,r8
    jae .not_found
    cmp [r9],al
    jne .next_entry
    inc r9
    inc r10
    jmp .cmp
.matched:
    cmp r9,r8
    jae .not_found
    cmp byte [r9],0
    je .not_found
    mov rax,r9
    ret
.next_entry:
    cmp rdi,r8
    jae .not_found
    cmp byte [rdi],0
    je .skip_nul
    inc rdi
    jmp .next_entry
.skip_nul:
    inc rdi
    jmp .entry
.not_found:
    xor eax,eax
    ret

; kfd_parse_prop_u32(rdi = props_buf, rsi = key_with_space) -> rax (u32 value or -1)
kfd_parse_prop_u32:
.line:
    cmp byte [rdi],0
    je .not_found
    mov r9,rdi
    mov r10,rsi
.cmp:
    mov al,[r10]
    test al,al
    jz .matched
    cmp [r9],al
    jne .next_line
    inc r9
    inc r10
    jmp .cmp
.matched:
    mov rdi,r9
    call parse_u32
    mov eax,eax
    ret
.next_line:
    mov al,[rdi]
    test al,al
    jz .not_found
    inc rdi
    cmp al,10
    jne .next_line
    jmp .line
.not_found:
    mov rax,-1
    ret

; kfd_print_u32(rdi = zstr label (caller includes '='), esi = u32) -> void
; Prints "label<value>" with no newline.
kfd_print_u32:
    push rbx
    push r12
    mov rbx,rsi                  ; value
    mov rsi,rdi                  ; src = label
    lea rdi,[u32_buf]            ; dst
    call kfd_copy_str
    mov rdi,rax                  ; append point in u32_buf
    mov esi,ebx
    call kfd_fmt_u32
    lea rdi,[u32_buf]
    pop r12
    pop rbx
    jmp kfd_print_str

; kfd_kicks() -> rax = number of doorbell writes since init
kfd_kicks:
    mov rax,[kfd_kick_count]
    ret

; ----------------------------------------------------------------------------
; Internal: topology helpers (reference implementation: scripts/kfd/kfd_topology.py)
; ----------------------------------------------------------------------------

; topo_build_path(rdi = node index, rsi = suffix) -> rax = path_buf
;   path_buf = /sys/class/kfd/kfd/topology/nodes/<node><suffix>
topo_build_path:
    push rbx
    push r12
    mov rbx,rdi                 ; node
    mov r12,rsi                 ; suffix
    lea rdi,[path_buf]
    lea rsi,[p_kfd_nodes_pfx]
    call kfd_copy_str
    mov rdi,rax
    mov esi,ebx
    call kfd_fmt_u32
    mov rdi,rax
    mov rsi,r12
    call kfd_copy_str
    lea rax,[path_buf]
    pop r12
    pop rbx
    ret

; topo_get(rdi = props_buf, rsi = key_with_space) -> eax (u32, 0 if absent)
topo_get:
    push rbx
    push r12
    mov rbx,rdi
    mov r12,rsi
    call kfd_parse_prop_u32
    test rax,rax
    js .absent
    mov eax,eax
    pop r12
    pop rbx
    ret
.absent:
    xor eax,eax
    pop r12
    pop rbx
    ret

; topo_parse_sizes(rdi = props_buf) -> rax (0 ok, -1 unusable topology)
;
; Fills the topo_* / cwsr_alloc_sz globals from one node's properties:
;   cu_count          = simd_count / simd_per_cu
;   wave_num          = cu_count * simd_per_cu * max_waves_per_simd
;   debug_memory_size = ALIGN(wave_num * 32, 64)     ; not exposed in sysfs
;   cwsr_alloc_sz     = ALIGN(cwsr_size + debug_memory_size, PAGE) * num_xcc
; Missing or zero required properties are fatal (stage -13): CREATE_QUEUE would
; fail with EINVAL anyway, and a wrong size fails silently later.
topo_parse_sizes:
    push rbp
    mov rbp,rdi

    mov rdi,rbp
    lea rsi,[k_prop_gfx_ver]
    call topo_get
    test eax,eax
    jz .bad
    mov [topo_gfx_ver],eax

    mov rdi,rbp
    lea rsi,[k_prop_drm_minor]
    call topo_get
    test eax,eax
    jz .bad
    mov [sel_minor],eax

    mov rdi,rbp
    lea rsi,[k_prop_cwsr_size]
    call topo_get
    test eax,eax
    jz .bad
    mov [topo_cwsr_size],eax

    mov rdi,rbp
    lea rsi,[k_prop_ctl_stack]
    call topo_get
    test eax,eax
    jz .bad
    mov [topo_ctl_stack],eax

    mov rdi,rbp
    lea rsi,[k_prop_simd_count]
    call topo_get
    test eax,eax
    jz .bad
    mov [topo_simd_count],eax

    mov rdi,rbp
    lea rsi,[k_prop_simd_per_cu]
    call topo_get
    test eax,eax
    jz .bad
    cmp eax,1                   ; guard: divisor must be > 0
    jl .bad
    mov [topo_simd_per_cu],eax

    mov rdi,rbp
    lea rsi,[k_prop_max_waves]
    call topo_get
    test eax,eax
    jz .bad
    mov [topo_max_waves],eax

    ; num_xcc is optional (absent on older kernels) -> 1
    mov rdi,rbp
    lea rsi,[k_prop_num_xcc]
    call topo_get
    test eax,eax
    jnz .have_xcc
    mov dword [topo_num_xcc],1
    jmp .derived
.have_xcc:
    mov [topo_num_xcc],eax

.derived:
    ; cu_count = simd_count / simd_per_cu
    mov eax,[topo_simd_count]
    xor edx,edx
    div dword [topo_simd_per_cu]
    mov [topo_cu_count],eax

    ; wave_num = cu_count * simd_per_cu * max_waves_per_simd
    imul eax,[topo_simd_per_cu]
    imul eax,[topo_max_waves]
    mov [topo_wave_num],eax

    ; debug_memory_size = ALIGN(wave_num * 32, 64)
    shl eax,5                   ; *32
    add eax,63
    and eax,-64
    mov [topo_dbg_mem],eax

    ; cwsr_alloc_sz = ALIGN(cwsr_size + debug_memory_size, PAGE_SIZE) * num_xcc
    mov eax,[topo_cwsr_size]
    add eax,[topo_dbg_mem]
    add eax,4095
    and eax,-4096
    imul eax,[topo_num_xcc]
    mov [cwsr_alloc_sz],rax

    ; Cross-check against the driver's own ctl_stack formula: a mismatch means
    ; this kernel derives the size differently; warn but trust sysfs.
    mov eax,[topo_cu_count]
    imul edx,[topo_wave_num],12
    add eax,edx
    add eax,8
    add eax,4095
    and eax,-4096
    cmp eax,[topo_ctl_stack]
    je .ok
    lea rdi,[k_w_ctl_mismatch]
    call kfd_print_str
.ok:
    xor eax,eax
    pop rbp
    ret
.bad:
    mov rax,-1
    pop rbp
    ret

; ----------------------------------------------------------------------------
; Internal: kfd_alloc_at(rdi=va, rsi=size, edx=flags, rcx=&handle, r8d=do_mmap)
; Returns rax = 0 on success, <0 on error
; ----------------------------------------------------------------------------
kfd_alloc_at:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi                 ; va
    mov r13,rsi                 ; size
    mov r14d,edx                ; flags
    mov r15,rcx                 ; &handle
    mov ebx,r8d                 ; do_mmap_cpu

    ; Zero ioc_buf
    lea rdi,[ioc_buf]
    xor eax,eax
    mov ecx,16
    rep stosq

    lea rdx,[ioc_buf]
    mov [rdx+0],r12             ; va_addr
    mov [rdx+8],r13             ; size
    mov eax,[gpu_id]
    mov [rdx+32],eax            ; gpu_id
    mov [rdx+36],r14d           ; flags

    mov edi,[fd_kfd]
    mov esi,AMDKFD_IOC_ALLOC_MEMORY_OF_GPU
    mov eax,SYS_ioctl
    syscall
    test rax,rax
    js .err

    lea rdx,[ioc_buf]
    mov rax,[rdx+16]            ; handle
    mov [r15],rax
    mov r9,[rdx+24]             ; mmap_offset

    test ebx,ebx
    jz .map_gpu
    mov rdi,r12                 ; addr = va
    mov rsi,r13                 ; length = size
    mov edx,PROT_READ | PROT_WRITE
    mov r10d,MAP_SHARED | MAP_FIXED
    mov r8d,[fd_drm]
    mov eax,SYS_mmap
    syscall
    cmp rax,r12
    jne .mmap_err

.map_gpu:
    lea rdx,[ioc_buf]
    mov rax,[r15]
    mov [rdx+0],rax             ; handle
    lea rax,[gpu_id]
    mov [rdx+8],rax             ; device_ids_array_ptr
    mov dword [rdx+16],1        ; n_devices
    mov dword [rdx+20],0        ; n_success

    mov edi,[fd_kfd]
    mov esi,AMDKFD_IOC_MAP_MEMORY_TO_GPU
    mov eax,SYS_ioctl
    syscall
    test rax,rax
    js .err

    xor eax,eax
    jmp .done
.mmap_err:
    mov rax,-12
.err:
.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; kfd_init() -> rax (0 on success, negative stage code on failure)
; ----------------------------------------------------------------------------
kfd_init:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,32
    ; Stack locals:
    ;   [rsp+0]  qword env_len
    ;   [rsp+8]  dword node_end
    ;   [rsp+12] dword found_node (+1 encoding: 0 = none)
    ;   [rsp+16] dword fb_node (+1 encoding: 0 = none)

    ; 1. Read /proc/self/environ for optional PLASM_KFD_NODE / PLASM_RENDER_NODE
    ;    / PLASM_KFD_GFX_TARGET overrides
    lea rdi,[p_environ]
    lea rsi,[env_buf]
    mov edx,8191
    call kfd_read_file
    test rax,rax
    jns .env_ok
    xor eax,eax
.env_ok:
    mov [rsp+0],rax
    mov dword [rsp+12],0
    mov dword [rsp+16],0

    ; PLASM_KFD_GFX_TARGET=<ver> overrides the preferred target version
    mov dword [gfx_target_wanted],GFX_TARGET_GFX1151
    lea rdi,[env_buf]
    mov rsi,[rsp+0]
    lea rdx,[k_env_gfx_target]
    call kfd_find_env
    test rax,rax
    jz .scan_target_done
    mov rdi,rax
    call parse_u32
    test eax,eax
    jz .scan_target_done
    mov [gfx_target_wanted],eax
.scan_target_done:

    ; Check PLASM_KFD_NODE=<N> override
    lea rdi,[env_buf]
    mov rsi,[rsp+0]
    lea rdx,[k_env_kfd_node]
    call kfd_find_env
    test rax,rax
    jz .scan_all
    mov rdi,rax
    call parse_u32
    mov r12d,eax                ; node_cur = N
    mov [rsp+8],eax             ; node_end = N (inclusive)
    lea eax,[rax+1]
    mov [rsp+12],eax            ; found_node (+1 so node 0 is representable)
    jmp .node_lp
.scan_all:
    xor r12d,r12d               ; node_cur = 0
    mov dword [rsp+8],15        ; node_end = 15

    ; Dynamic KFD topology scan: select the node whose gfx_target_version equals
    ; gfx_target_wanted, else the first GPU node.  A GPU node reports a non-zero
    ; gfx_target_version and a non-zero drm_render_minor (the CPU "node" of an
    ; APU reports zeros for both, so it is never a dispatch target).
.node_lp:
    cmp r12d,[rsp+8]
    ja .node_done

    ; Read /sys/class/kfd/kfd/topology/nodes/<N>/gpu_id
    mov edi,r12d
    lea rsi,[p_suf_gpu_id]
    call topo_build_path
    lea rdi,[path_buf]
    lea rsi,[sysfs_buf]
    mov edx,63
    call kfd_read_file
    test rax,rax
    jle .node_next
    lea rdi,[sysfs_buf]
    call parse_u32
    test eax,eax
    jz .node_next               ; not a KFD GPU node

    ; Read .../properties and check gfx_target_version + drm_render_minor
    mov edi,r12d
    lea rsi,[p_suf_props]
    call topo_build_path
    lea rdi,[path_buf]
    lea rsi,[props_buf]
    mov edx,4095
    call kfd_read_file
    test rax,rax
    jle .node_next

    lea rdi,[props_buf]
    lea rsi,[k_prop_gfx_ver]
    call kfd_parse_prop_u32
    test rax,rax
    jle .node_next              ; CPU node (or unreadable)
    lea rdi,[props_buf]
    lea rsi,[k_prop_drm_minor]
    call kfd_parse_prop_u32
    test rax,rax
    jle .node_next
    cmp rax,[gfx_target_wanted]
    jne .save_fallback
    lea eax,[r12d+1]
    mov [rsp+12],eax            ; found_node
    jmp .node_done
.save_fallback:
    cmp dword [rsp+16],0
    jne .node_next
    lea eax,[r12d+1]
    mov [rsp+16],eax            ; fb_node
.node_next:
    inc r12d
    jmp .node_lp

.node_done:
    ; Pass 2: read the selected node's gpu_id + properties and derive every
    ; queue size from them (no per-chip constants).
    mov eax,[rsp+12]
    test eax,eax
    jnz .have_sel
    mov eax,[rsp+16]
    test eax,eax
    jz .e1
.have_sel:
    dec eax
    mov [sel_node],eax

    mov edi,eax
    lea rsi,[p_suf_gpu_id]
    call topo_build_path
    lea rdi,[path_buf]
    lea rsi,[sysfs_buf]
    mov edx,63
    call kfd_read_file
    test rax,rax
    jle .e1
    lea rdi,[sysfs_buf]
    call parse_u32
    mov [gpu_id],eax

    mov edi,[sel_node]         ; dword slot: 32-bit load, zero-extended
    lea rsi,[p_suf_props]
    call topo_build_path
    lea rdi,[path_buf]
    lea rsi,[props_buf]
    mov edx,4095
    call kfd_read_file
    test rax,rax
    jle .e13
    lea rdi,[props_buf]        ; address, not contents
    call topo_parse_sizes
    test rax,rax
    js .e13
    mov eax,[sel_node]
    mov [topo_node],eax
.have_node:

    ; 2. Open /dev/kfd
    mov edi,AT_FDCWD
    lea rsi,[p_kfd]
    mov edx,O_RDWR | O_CLOEXEC
    xor r10d,r10d
    mov eax,SYS_openat
    syscall
    test rax,rax
    js .e2
    mov [fd_kfd],eax

    ; 3. Open /dev/dri/renderD<minor> (or PLASM_RENDER_NODE override)
    lea rdi,[env_buf]
    mov rsi,[rsp+0]
    lea rdx,[k_env_render_node]
    call kfd_find_env
    test rax,rax
    jnz .use_env_render
    lea rdi,[render_path_buf]
    lea rsi,[p_render_pfx]
    call kfd_copy_str
    mov rdi,rax
    mov esi,[sel_minor]
    call kfd_fmt_u32
    lea rax,[render_path_buf]
.use_env_render:
    mov edi,AT_FDCWD
    mov rsi,rax
    mov edx,O_RDWR | O_CLOEXEC
    xor r10d,r10d
    mov eax,SYS_openat
    syscall
    test rax,rax
    js .e3
    mov [fd_drm],eax

    ; 4. AMDKFD_IOC_ACQUIRE_VM
    lea rdx,[ioc_buf]
    mov eax,[fd_drm]
    mov [rdx+0],eax
    mov eax,[gpu_id]
    mov [rdx+4],eax
    mov edi,[fd_kfd]
    mov esi,AMDKFD_IOC_ACQUIRE_VM
    mov eax,SYS_ioctl
    syscall
    test rax,rax
    js .e4

    ; 5. Assign fixed internal VAs inside GPUVM aperture
    mov rax,0x0000001000000000
    mov [gpuvm_base],rax
    mov [va_ring],rax           ; +0x00000000 : 512 KiB AQL ring
    add rax,0x00100000
    mov [va_eop],rax            ; +0x00100000 : 4 KiB EOP in VRAM
    add rax,0x00100000
    mov [va_ptrs],rax           ; +0x00200000 : 4 KiB dedicated wptr/rptr BO
    add rax,0x00100000
    mov [va_sig],rax            ; +0x00300000 : 4 KiB completion signal BO
    add rax,0x00100000
    mov [va_cwsr],rax           ; +0x00400000 : CWSR buffer
    ; User bump allocator base = CWSR + its topology-derived size, rounded up
    ; to 1 MiB (so a bigger cwsr_size on another APU cannot overlap it).
    mov rcx,[cwsr_alloc_sz]
    add rcx,0xFFFFF
    and rcx,-0x100000
    add rax,rcx
    mov [va_cursor],rax

    ; 6. Allocate PM4 ring (512 KiB, executable coherent GTT)
    mov rdi,[va_ring]
    mov rsi,KFD_RING_SIZE
    mov edx,KFD_ALLOC_GTT_EXEC
    lea rcx,[h_ring]
    mov r8d,1
    call kfd_alloc_at
    test rax,rax
    js .e6

    ; 7. Allocate 4 KiB EOP buffer in VRAM
    mov rdi,[va_eop]
    mov rsi,4096
    mov edx,KFD_MEM_VRAM | KFD_MEM_WRITABLE | KFD_MEM_EXECUTABLE | KFD_MEM_NO_SUBSTITUTE
    lea rcx,[h_eop]
    xor r8d,r8d
    call kfd_alloc_at
    test rax,rax
    js .e7

    ; 8. Allocate dedicated 4 KiB wptr/rptr page
    mov rdi,[va_ptrs]
    mov rsi,4096
    mov edx,KFD_ALLOC_GTT_EXEC
    lea rcx,[h_ptrs]
    mov r8d,1
    call kfd_alloc_at
    test rax,rax
    js .e8

    ; 8b. Allocate 4 KiB completion signal page
    mov rdi,[va_sig]
    mov rsi,4096
    mov edx,KFD_ALLOC_GTT_EXEC
    lea rcx,[h_sig]
    mov r8d,1
    call kfd_alloc_at
    test rax,rax
    js .e8

    ; 9. Allocate CWSR buffer: exactly ALIGN(cwsr_size + debug_memory_size) * xcc
    mov rdi,[va_cwsr]
    mov rsi,[cwsr_alloc_sz]
    mov edx,KFD_MEM_GTT | KFD_MEM_WRITABLE | KFD_MEM_PUBLIC | KFD_MEM_COHERENT
    lea rcx,[h_cwsr]
    xor r8d,r8d
    call kfd_alloc_at
    test rax,rax
    js .e9

    ; Zero ring, ptrs, and completion fence page; reset PM4 queue state
    mov rdi,[va_ring]
    xor eax,eax
    mov ecx,KFD_RING_SIZE / 8
    rep stosq
    mov rdi,[va_ptrs]
    mov ecx,4096 / 8
    rep stosq
    mov rdi,[va_sig]
    mov ecx,4096 / 8
    rep stosq
    mov qword [wptr_val],0
    mov qword [fence_seq],0
    mov qword [last_desc_va],0
    mov dword [last_lds_bytes],0xFFFFFFFF
    mov dword [last_block_x],0
    mov dword [queued_disps],0
    mov qword [kfd_kick_count],0

    ; 10. Create Direct PM4 compute queue (KFD_QUEUE_TYPE_COMPUTE = 0)
    lea rdi,[ioc_buf]
    xor eax,eax
    mov ecx,16
    rep stosq

    lea rdx,[ioc_buf]
    mov rax,[va_ring]
    mov [rdx+0],rax             ; ring_base_address
    mov rax,[va_ptrs]
    mov [rdx+8],rax             ; write_pointer_address
    add rax,0x40
    mov [rdx+16],rax            ; read_pointer_address
    mov dword [rdx+32],KFD_RING_SIZE
    mov eax,[gpu_id]
    mov [rdx+36],eax
    mov dword [rdx+40],KFD_QUEUE_TYPE_COMPUTE
    mov dword [rdx+44],100
    mov dword [rdx+48],7
    mov rax,[va_eop]
    mov [rdx+56],rax
    mov qword [rdx+64],4096
    mov rax,[va_cwsr]
    mov [rdx+72],rax
    mov eax,[topo_cwsr_size]    ; topology cwsr_size (CREATE_QUEUE checks >=)
    mov [rdx+80],eax
    mov eax,[topo_ctl_stack]    ; topology ctl_stack_size (must match exactly)
    mov [rdx+84],eax

    mov edi,[fd_kfd]
    mov esi,AMDKFD_IOC_CREATE_QUEUE
    mov eax,SYS_ioctl
    syscall
    test rax,rax
    js .e10

    mov eax,[ioc_buf+52]
    mov [queue_id],eax

    ; 11. Map BAR2 hardware doorbell page
    mov r12,[ioc_buf+24]
    mov r9,r12
    and r9,-4096
    and r12,4095

    xor edi,edi
    mov rsi,8192
    mov edx,PROT_READ | PROT_WRITE
    mov r10d,MAP_SHARED
    mov r8d,[fd_kfd]
    mov eax,SYS_mmap
    syscall
    test rax,rax
    js .e11
    add rax,r12
    mov [doorbell_ptr],rax

    ; 12. Emit invariant SH compute registers ONCE at init
    ;     (SH_COMPUTE_PGM_RSRC3=0x10, TMPRING_SIZE=0, RESTART_X/Y/Z=0,
    ;      RESOURCE_LIMITS=0, START_X/Y/Z=0, NUM_THREAD_Y/Z=1,1, PARTIAL=0)
    mov rbx,[va_ring]
    mov dword [rbx+ 0*4], 0xC0017602
    mov dword [rbx+ 1*4], SH_COMPUTE_PGM_RSRC3
    mov dword [rbx+ 2*4], 0x00000010

    mov dword [rbx+ 3*4], 0xC0017602
    mov dword [rbx+ 4*4], SH_COMPUTE_TMPRING_SIZE
    mov dword [rbx+ 5*4], 0

    mov dword [rbx+ 6*4], 0xC0037602
    mov dword [rbx+ 7*4], SH_COMPUTE_RESTART_X
    mov dword [rbx+ 8*4], 0
    mov dword [rbx+ 9*4], 0
    mov dword [rbx+10*4], 0

    mov dword [rbx+11*4], 0xC0017602
    mov dword [rbx+12*4], SH_COMPUTE_RESOURCE_LIMITS
    mov dword [rbx+13*4], 0

    mov dword [rbx+14*4], 0xC0087602
    mov dword [rbx+15*4], SH_COMPUTE_START_X
    mov dword [rbx+16*4], 0
    mov dword [rbx+17*4], 0
    mov dword [rbx+18*4], 0
    mov dword [rbx+19*4], 0
    mov dword [rbx+20*4], 1
    mov dword [rbx+21*4], 1
    mov dword [rbx+22*4], 0
    mov dword [rbx+23*4], 0

    mov dword [rbx+24*4], PM4_ACQUIRE_MEM_HDR
    mov dword [rbx+25*4], 0
    mov dword [rbx+26*4], 0xFFFFFFFF
    mov dword [rbx+27*4], 0x00FFFFFF
    mov dword [rbx+28*4], 0
    mov dword [rbx+29*4], 0
    mov dword [rbx+30*4], 10
    mov dword [rbx+31*4], PM4_GCR_ACQ_GFX11

    mov qword [wptr_val], 32
    sfence

    xor eax,eax
    jmp .ret

.e1:  mov rax,-1
      jmp .ret
.e2:  mov rax,-2
      jmp .ret
.e3:  mov rax,-3
      jmp .ret
.e4:  mov rax,-4
      jmp .ret
.e6:  mov rax,-6
      jmp .ret
.e7:  mov rax,-7
      jmp .ret
.e8:  mov rax,-8
      jmp .ret
.e9:  mov rax,-9
      jmp .ret
.e10: mov rax,-10
      jmp .ret
.e11: mov rax,-11
      jmp .ret
.e12: mov rax,-12
.e13: mov rax,-13               ; unusable KFD topology (missing/zero size props)
.ret:
    add rsp,32
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ----------------------------------------------------------------------------
; kfd_alloc(rdi = size, rsi = flags) -> rax = va (0 on fail), rdx = handle
; ----------------------------------------------------------------------------
kfd_alloc:
    push rbx
    push r12
    push r13
    sub rsp,16                  ; [rsp+0] = handle out

    ; Page-align size up to 4096 bytes
    add rdi,4095
    and rdi,-4096
    mov r12,rdi                 ; aligned size
    mov r13d,esi                ; flags

    ; Bump VA cursor (64 KiB aligned)
    mov rbx,[va_cursor]
    mov rax,r12
    add rax,0xFFFF
    and rax,-0x10000
    add rax,rbx
    mov [va_cursor],rax

    ; do_mmap_cpu = 1 if (flags & KFD_MEM_PUBLIC)
    xor r8d,r8d
    test r13d,KFD_MEM_PUBLIC
    jz .no_cpu
    mov r8d,1
.no_cpu:
    mov rdi,rbx                 ; va
    mov rsi,r12                 ; size
    mov edx,r13d                ; flags
    lea rcx,[rsp]               ; &handle
    call kfd_alloc_at
    test rax,rax
    js .fail

    mov rax,rbx                 ; return va
    mov rdx,[rsp]               ; return handle
    jmp .out
.fail:
    xor eax,eax
    xor edx,edx
.out:
    add rsp,16
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; kfd_dispatch(rdi = kernel_desc_va, rsi = kernarg_va,
;              edx = grid_x, ecx = block_x, r8d = lds_bytes) -> rax (0 ok, -1 timeout)
; Blocking single-kernel dispatch with full SYS cache acquire + RELEASE_MEM.
; ----------------------------------------------------------------------------
kfd_dispatch:
    mov r9d,2
    call kfd_enqueue
    jmp kfd_sync

; ----------------------------------------------------------------------------
; kfd_enqueue(rdi = kernel_desc_va, rsi = kernarg_va,
;             edx = grid_x, ecx = block_x, r8d = lds_bytes, r9d = barrier_flag)
; Direct PM4 compute dispatch into 512 KiB ring with SH register caching.
;   barrier_flag:
;     0 = NOBAR (no flush, no acquire — safe only between independent dispatches)
;     1 = BAR   (CS_PARTIAL_FLUSH + ACQUIRE_MEM)
;     2 = SYS   (CS_PARTIAL_FLUSH + ACQUIRE_MEM; also emitted when nothing is
;                queued yet, where no flush is needed)
; On gfx11 the driver emits one ACQUIRE_MEM GCR set (gfx_v11_0_emit_mem_sync),
; so BAR and SYS differ only in the CS_PARTIAL_FLUSH in front of them; see
; PM4_GCR_ACQ_GFX11 in kfd_consts.inc.  Several dispatches may be queued in one
; ring before a kfd_sync (see the auto-kick below), which is what the multi and
; long smoke modes exercise.
; Preserves rbx, rbp, r12..r15.
; ----------------------------------------------------------------------------
kfd_enqueue:
    push rbx
    push rbp
    push r12

    mov r12d,edx                ; save grid_x

    ; Ring wrap guard: ensure >= 64 contiguous dwords before ring end
    mov r10,[wptr_val]
    mov eax,r10d
    and eax,KFD_RING_MASK_DW
    cmp eax,(KFD_RING_DWORDS - 64)
    jbe .ring_ok
    mov r11d,KFD_RING_DWORDS
    sub r11d,eax                ; remaining dwords to end of ring
    add r10,r11
    mov rbx,[va_ring]
    lea rbx,[rbx + rax*4]
.pad_lp:
    mov dword [rbx],PM4_NOP_1DW
    add rbx,4
    dec r11d
    jnz .pad_lp
    xor eax,eax
.ring_ok:
    mov rbx,[va_ring]
    lea rbx,[rbx + rax*4]       ; rbx = current PM4 ring write ptr
    xor ebp,ebp                 ; ebp = dwords emitted

    ; Barrier / Acquire logic
    cmp dword [queued_disps],0
    je .emit_acq
    test r9d,r9d
    jz .no_bar

    ; BAR (1) and SYS (2) mid-batch: CS_PARTIAL_FLUSH so the preceding
    ; dispatch's writes land before the acquire invalidates the caches.
    mov dword [rbx + rbp*4 + 0], PM4_EVENT_WRITE_CS_FLUSH
    mov dword [rbx + rbp*4 + 4], PM4_CS_PARTIAL_FLUSH_OFFLD
    add ebp,2
.emit_acq:
    mov eax,PM4_GCR_ACQ_GFX11
.emit_acq_common:
    mov dword [rbx + rbp*4 +  0], PM4_ACQUIRE_MEM_HDR
    mov dword [rbx + rbp*4 +  4], 0
    mov dword [rbx + rbp*4 +  8], 0xFFFFFFFF
    mov dword [rbx + rbp*4 + 12], 0x00FFFFFF
    mov dword [rbx + rbp*4 + 16], 0
    mov dword [rbx + rbp*4 + 20], 0
    mov dword [rbx + rbp*4 + 24], 10
    mov dword [rbx + rbp*4 + 28], eax
    add ebp,8

.no_bar:
    ; SH register cache: COMPUTE_PGM_LO/HI + RSRC1/2
    cmp rdi,[last_desc_va]
    jne .emit_pgm
    cmp r8d,[last_lds_bytes]
    je .same_pgm
.emit_pgm:
    mov [last_desc_va],rdi
    mov [last_lds_bytes],r8d

    ; code_va = rdi + [rdi + 0x10] (kernel_code_entry_byte_offset)
    mov rax,[rdi + 0x10]
    add rax,rdi
    shr rax,8
    mov dword [rbx + rbp*4 +  0], 0xC0027602
    mov dword [rbx + rbp*4 +  4], SH_COMPUTE_PGM_LO
    mov dword [rbx + rbp*4 +  8], eax
    shr rax,32
    mov dword [rbx + rbp*4 + 12], eax
    add ebp,4

    ; rsrc2_lds = ([rdi+0x34] & ~(0x1FF << 15)) | (((max(r8d, [rdi+0x00]) + 511) >> 9) << 15)
    mov eax,[rdi + 0x00]        ; static group_segment_fixed_size
    cmp r8d,eax
    cmova eax,r8d
    add eax,511
    shr eax,9
    and eax,0x1FF
    shl eax,15
    mov r11d,[rdi + 0x34]       ; compute_pgm_rsrc2
    and r11d,~(0x1FF << 15)
    or r11d,eax
    mov eax,[rdi + 0x30]        ; compute_pgm_rsrc1
    mov dword [rbx + rbp*4 +  0], 0xC0027602
    mov dword [rbx + rbp*4 +  4], SH_COMPUTE_PGM_RSRC1
    mov dword [rbx + rbp*4 +  8], eax
    mov dword [rbx + rbp*4 + 12], r11d
    add ebp,4

.same_pgm:
    ; COMPUTE_USER_DATA_0/1 = kernarg_va (rsi)
    mov dword [rbx + rbp*4 +  0], 0xC0027602
    mov dword [rbx + rbp*4 +  4], SH_COMPUTE_USER_DATA_0
    mov dword [rbx + rbp*4 +  8], esi
    mov rax,rsi
    shr rax,32
    mov dword [rbx + rbp*4 + 12], eax
    add ebp,4

    ; SH register cache: COMPUTE_NUM_THREAD_X = block_x (ecx)
    cmp ecx,[last_block_x]
    je .same_bx
    mov [last_block_x],ecx
    mov dword [rbx + rbp*4 + 0], 0xC0017602
    mov dword [rbx + rbp*4 + 4], SH_COMPUTE_NUM_THREAD_X
    mov dword [rbx + rbp*4 + 8], ecx
    add ebp,3

.same_bx:
    ; DISPATCH_DIRECT(num_wg = grid_x / block_x, 1, 1, Wave32)
    mov eax,r12d
    xor edx,edx
    div ecx                     ; eax = num_wg
    mov dword [rbx + rbp*4 +  0], PM4_DISPATCH_DIRECT_SC
    mov dword [rbx + rbp*4 +  4], eax
    mov dword [rbx + rbp*4 +  8], 1
    mov dword [rbx + rbp*4 + 12], 1
    mov dword [rbx + rbp*4 + 16], PM4_DISPATCH_INIT_WAVE32
    add ebp,5

    add r10,rbp
    mov [wptr_val],r10
    mov eax,[queued_disps]
    inc eax
    mov [queued_disps],eax
    ; Auto-kick GPU at dispatch #16 and every 64 dispatches thereafter so GPU
    ; overlaps execution with CPU PM4 packet emission (~912 disps per verify).
    test eax,63
    jz .auto_kick
    cmp eax,16
    jne .no_kick
.auto_kick:
    inc qword [kfd_kick_count]
    sfence
    mov rax,[va_ptrs]
    mov [rax],r10
    sfence
    mov rax,[doorbell_ptr]
    mov [rax],r10
    sfence
.no_kick:

    pop r12
    pop rbp
    pop rbx
    ret

; ----------------------------------------------------------------------------
; kfd_kick() -> void
; Publishes wptr_val (dwords) and rings BAR2 doorbell without waiting.
; ----------------------------------------------------------------------------
kfd_kick:
    inc qword [kfd_kick_count]
    mov r10,[wptr_val]
    sfence
    mov rax,[va_ptrs]
    mov [rax],r10
    sfence
    mov rax,[doorbell_ptr]
    mov [rax],r10
    sfence
    ret

; ----------------------------------------------------------------------------
; kfd_sync() -> rax (0 ok, -1 timeout)
; Appends CS_PARTIAL_FLUSH + RELEASE_MEM (64-bit monotonic fence_seq write to
; va_sig in coherent GTT), publishes wptr & rings BAR2 doorbell, spins until
; [va_sig] >= fence_seq, and resets queued_disps = 0.
; ----------------------------------------------------------------------------
kfd_sync:
    push rbx
    push r12
    push r13
    push r14
    sub rsp,40                  ; [rsp+0] = ts_start (16B), [rsp+16] = ts_now (16B)

    mov r12,[fence_seq]
    inc r12
    mov [fence_seq],r12

    ; Ring wrap guard (need 10 dwords)
    mov r10,[wptr_val]
    mov eax,r10d
    and eax,KFD_RING_MASK_DW
    cmp eax,(KFD_RING_DWORDS - 64)
    jbe .ring_ok
    mov r11d,KFD_RING_DWORDS
    sub r11d,eax
    add r10,r11
    mov rbx,[va_ring]
    lea rbx,[rbx + rax*4]
.pad_lp:
    mov dword [rbx],PM4_NOP_1DW
    add rbx,4
    dec r11d
    jnz .pad_lp
    xor eax,eax
.ring_ok:
    mov rbx,[va_ring]
    lea rbx,[rbx + rax*4]

    ; CS_PARTIAL_FLUSH | OFFLOAD_ENABLE (2 dw)
    mov dword [rbx + 0*4], PM4_EVENT_WRITE_CS_FLUSH
    mov dword [rbx + 1*4], PM4_CS_PARTIAL_FLUSH_OFFLD

    ; RELEASE_MEM (8 dw): EOP_TS + GL2_WB|GL2_INV + 64-bit immediate write to va_sig
    mov dword [rbx + 2*4], PM4_RELEASE_MEM_HDR
    mov dword [rbx + 3*4], PM4_RELEASE_MEM_DW1
    mov dword [rbx + 4*4], PM4_RELEASE_MEM_DW2
    mov rax,[va_sig]
    mov dword [rbx + 5*4], eax
    shr rax,32
    mov dword [rbx + 6*4], eax
    mov dword [rbx + 7*4], r12d
    mov rax,r12
    shr rax,32
    mov dword [rbx + 8*4], eax
    mov dword [rbx + 9*4], 0

    add r10,10
    mov [wptr_val],r10
    inc qword [kfd_kick_count]
    sfence
    mov rax,[va_ptrs]
    mov [rax],r10
    sfence
    mov rax,[doorbell_ptr]
    mov [rax],r10
    sfence

    mov rbx,[va_sig]
    mov r13,r10                 ; preserve wptr_val across syscalls
    mov edi,CLOCK_MONOTONIC
    lea rsi,[rsp]               ; &ts_start
    mov eax,SYS_clock_gettime
    syscall
    xor r14d,r14d               ; spin counter
.wait:
    cmp qword [rbx],r12
    jae .done
    inc r14d
    test r14d,0xFFFF
    jnz .spin_pause
    ; Every 65,536 iterations (~5-10 ms): check 15s wall-clock timeout
    mov edi,CLOCK_MONOTONIC
    lea rsi,[rsp+16]            ; &ts_now
    mov eax,SYS_clock_gettime
    syscall
    mov rax,[rsp+16]            ; ts_now.tv_sec
    sub rax,[rsp]               ; - ts_start.tv_sec
    cmp rax,15
    jge .timeout
    ; Every 1,048,576 iterations: re-knock BAR2 doorbell
    test r14d,0xFFFFF
    jnz .spin_pause
    mov rax,[doorbell_ptr]
    mov [rax],r13
    sfence
.spin_pause:
    pause
    jmp .wait
.timeout:
    ; Debug: print rptr, wptr, cur_sig, exp_seq on timeout
    mov rax,[va_ptrs]
    mov rdi,[rax+0x40]
    call kfd_print_hex64
    mov rdi,[wptr_val]
    call kfd_print_hex64
    mov rdi,[rbx]
    call kfd_print_hex64
    mov rdi,r12
    call kfd_print_hex64
    mov rax,-1
    jmp .ret
.done:
    lfence
    mov dword [queued_disps],0
    xor eax,eax
.ret:
    add rsp,40
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; kfd_fini() -> void
; ----------------------------------------------------------------------------
kfd_fini:
    lea rdx,[ioc_buf]
    mov eax,[queue_id]
    mov [rdx+0],eax
    mov edi,[fd_kfd]
    mov esi,AMDKFD_IOC_DESTROY_QUEUE
    mov eax,SYS_ioctl
    syscall

    mov edi,[fd_drm]
    mov eax,SYS_close
    syscall
    mov edi,[fd_kfd]
    mov eax,SYS_close
    syscall
    ret
