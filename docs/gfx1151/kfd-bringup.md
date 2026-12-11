# gfx1151 /dev/kfd bring-up (spike S2)

Status: **in progress** — findings are appended as the spike proceeds.
Host: strix-1 (Strix Halo APU, gfx1151, kernel 7.0.0-48-generic).

## 1. What fails today: gfx1201 smoke on gfx1151 (RED evidence)

`kernels/gfx1201/kfd_smoke` built unmodified and run on strix-1 under
`flock /srv/plasm/gpu.lock` (2025-12-11):

```
$ ./tests/kfd/run_smoke.sh kernels/gfx1201/build/kfd_smoke
run 1: rc=1 output:
KFD-GFX1201: initializing /dev/kfd + AQL queue...
KFD-GFX1201 FAIL stage=0000000000000001 ret=0xfffffffffffffff6
PASSED 0/1
FAIL: kernels/gfx1201/build/kfd_smoke did not pass 1/1 on strix-1
```

Stage `-10` (0xfffffffffffffff6) is `kfd_init`'s `.e10` label:
**`AMDKFD_IOC_CREATE_QUEUE` returns `EINVAL`**.

strace (run under the GPU lock):

```
openat(AT_FDCWD, "/dev/dri/renderD128", O_RDWR|O_CLOEXEC) = 5
ioctl(4, AMDKFD_IOC_ACQUIRE_VM, ...)          = 0
ioctl(4, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, ...) = 0   (ring: GTT exec)
ioctl(4, AMDKFD_IOC_MAP_MEMORY_TO_GPU, ...)   = 0
ioctl(4, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, ...) = 0   (EOP: VRAM carve-out)
ioctl(4, AMDKFD_IOC_MAP_MEMORY_TO_GPU, ...)   = 0
ioctl(4, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, ...) = 0   (wptr/rptr page, GTT)
ioctl(4, AMDKFD_IOC_MAP_MEMORY_TO_GPU, ...)   = 0
ioctl(4, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, ...) = 0   (signal page, GTT)
ioctl(4, AMDKFD_IOC_MAP_MEMORY_TO_GPU, ...)   = 0
ioctl(4, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, ...) = 0   (CWSR ~30 MiB, GTT)
ioctl(4, AMDKFD_IOC_MAP_MEMORY_TO_GPU, ...)   = 0
ioctl(4, AMDKFD_IOC_CREATE_QUEUE, ...)        = -1 EINVAL (Invalid argument)
```

No GPU fault / ring timeout in `journalctl -k` for the failure itself
(only unrelated apparmor audit noise) — the queue is rejected before any
GPU work is submitted.

### Root cause (from `drivers/gpu/drm/amd/amdkfd/kfd_queue.c`)

`kfd_queue_acquire_buffers()` enforces, for compute queues:

1. `properties->ctl_stack_size == node_props.ctl_stack_size` — **must match
   exactly**. gfx1151 topology reports `ctl_stack_size 16384` (0x4000);
   `kfd.asm` hardcodes `KFD_CTL_STACK_SZ 0x7000` (gfx12 value) → `EINVAL`.
2. `properties->ctx_save_restore_area_size >= node_props.cwsr_size`
   (gfx1151: `19185664` = 0x12457C0 ≈ 18.3 MiB). The gfx12 value
   `0x1d47000` (≈30 MiB) is larger, so this passes, but should be trimmed.
3. `eop_ring_buffer_size >= node_props.eop_buffer_size` — 4 KiB is fine.

Everything else in `kfd_init` succeeds on the APU: topology fallback picks
node 1 (`gfx_target_version 110501`, `drm_render_minor 128`), ACQUIRE_VM,
GTT and the 512 MiB VRAM carve-out allocations, and the CWSR GTT allocation
all succeed.

## 2. Host facts (strix-1, KFD topology node 1)

```
gfx_target_version   110501        (gfx1151)
drm_render_minor     128
cwsr_size            19185664      (0x12457C0, ~18.3 MiB)
ctl_stack_size       16384         (0x4000)
max_waves_per_simd   16
wave_front_size      32            (wave32-only APU)
simd_arrays_per_engine 2
cu_per_simd_array    10
simd_per_cu          2             (80 SIMDs, 40 CUs? see note)
mem_banks/0          heap_type 1 (system/LPDDR5), 120259084288 bytes
```

VRAM carve-out is small: `dmesg`: `amdgpu: VRAM: 512M ... (512M used)`,
LPDDR5 256-bit shared with the CPU. Kernel cmdline:
`ttm.pages_limit=29360128 ttm.page_pool_size=29360128` (~112 GiB GTT cap).

(TODO: apertures via AMDKFD_IOC_GET_PROCESS_APERTURES_NEW, bandwidth
measurements VRAM vs GTT, queue/PM4 deltas, prototype results.)