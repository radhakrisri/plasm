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
   (gfx1151: `19185664` = 0x124C000 ≈ 18.3 MiB).
3. **The CWSR BO mapping must be exactly**
   `ALIGN((ctx_save_restore_area_size + node_props.debug_memory_size) *
   num_xcc, PAGE_SIZE)` — `kfd_queue_buffer_get()` requires the VM mapping
   to start at the requested address and end exactly `expected_size`.
   `debug_memory_size` is computed in `kfd_queue_ctx_save_restore_size()`
   and is **not** in sysfs:
   `debug_memory_size = ALIGN(wave_num * 32, 64)`.
   For gfx1151: `cu_num = simd_count/simd_per_cu = 80/2 = 40`,
   `wave_num = 40 * 2 SIMD * 16 max_waves = 1280` (cross-checked:
   `ctl_stack_size = ALIGN(40 + 1280*12 + 8, 4096) = 16384` ✓ matches the
   topology value), so `debug_memory_size = 40960` (0xA000) and the CWSR
   BO must be **exactly 19185664 + 40960 = 19226624 bytes (0x1250000)**.
   Any slack (gfx12's 0x1d57000 alloc, or +0x10000) also fails.
4. `eop_ring_buffer_size >= node_props.eop_buffer_size` — 4 KiB is fine
   (`eop_buffer_size = 4096` for gfx ≥ 80000).

### Probe evidence (`tests/kfd/probe_create_queue.py`, run on strix-1)

A ctypes probe replicating the exact ioctl sequence bisected the failure:

```
variant=base          (CWSR BO = 19185664+40960, ctl 0x4000): CREATE_QUEUE OK queue_id=0
variant=cwsr_nodeonly (CWSR BO = 19185664 only):               CREATE_QUEUE fail EINVAL
variant=no_eop        (base minus EOP buffer):                  CREATE_QUEUE OK queue_id=0
```

Before the fix, every variant (gfx12 ctl 0x7000, CWSR slack, EOP in GTT,
ring 0x200000, AQL format) failed with EINVAL — confirming checks 1–3.

Note on the ioctl structs (kernel 7.0.0-48, `/usr/include/linux/kfd_ioctl.h`):
`kfd_ioctl_alloc_memory_of_gpu_args` is
`{va u64, size u64, handle u64 (out), mmap_offset u64, gpu_id u32, flags u32}`
— handle @16, gpu_id @32, flags @36; `kfd_ioctl_acquire_vm_args` is
`{drm_fd u32, gpu_id u32}`. `kfd.asm` already matches these.

Everything else in `kfd_init` succeeds on the APU: topology fallback picks
node 1 (`gfx_target_version 110501`, `drm_render_minor 128`), ACQUIRE_VM,
GTT and the 512 MiB VRAM carve-out allocations, and the CWSR GTT allocation
all succeed.

## 2. Queue creation: fixed (GREEN for CREATE_QUEUE)

`kernels/gfx1151/proto/kfd.asm` now uses, for gfx1151:

- topology filter `gfx_target_version == 110501`
- `KFD_CTL_STACK_SZ = 0x4000` (exact topology match)
- `KFD_CWSR_SIZE = 19185664`, `KFD_CWSR_ALLOC_SZ = 19226624`
  (cwsr_size + debug_memory_size, exact)

Result on strix-1: `AMDKFD_IOC_CREATE_QUEUE` succeeds; the smoke now reaches
PM4 dispatch, which currently **times out** (15 s sync timeout, rptr stuck
at 0, no kernel errors in `journalctl -k`). Next step: convert the PM4
packet sequence (init SH regs, DISPATCH) from the gfx12 (RDNA4) format to
the gfx9/10/11 (soc15) format. **(Superseded — see section 4: the PM4
packet format was never the problem; the dispatched kernel code was.)**

## 3. Host facts (strix-1, KFD topology node 1)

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

## 4. Queue-never-drains root cause: the smoke shader was gfx12 code (GREEN)

**Root cause.** `k_smoke.asm` was assembled from `rdna4_gfx12.inc`:
`s_load_b96`, `s_wait_kmcnt` and the gfx12 `global_store` encoding. None of
those exist / fault on gfx1151 (RDNA 3.5, gfx11 family): `s_load_b96` and
the split waitcnts are gfx12-only, and the gfx12 global-store form faults.
The dispatched wave hung, so the trailing `RELEASE_MEM` never ran and the CP
never wrote `rptr` back — the 15 s sync timeout with `rptr=0` was a hung
shader, **not** a queue-setup or PM4-packet-format problem.

**Evidence chain (mechanical diff, no desk-checking):**

1. **Setup-identity diff.** Both programs (`kfd.asm` and
   `tests/kfd/probe_doorbell.py`) were instrumented to dump every ioctl arg
   struct in hex right before each syscall (`PLASM_KFD_TRACE`), plus
   `strace -f -X verbose` captures of both. Field-by-field: ACQUIRE_VM,
   every ALLOC_MEMORY_OF_GPU (va/size/flags/handle/mmap_offset),
   MAP_MEMORY_TO_GPU, CREATE_QUEUE (ring/eop/ptrs/cwsr addresses, sizes,
   ctl_stack_size, queue_type/priority) and the doorbell mmap
   (`0xdf86000000000000`, len 8192, MAP_SHARED) are **identical**. The only
   remaining difference was the ring contents at the DISPATCH_DIRECT slot.
2. **ROCr-ioctl A/B** (commit `5ce691d`): issuing ROCr's
   GET_PROCESS_APERTURES_NEW / SET_MEMORY_POLICY / RUNTIME_ENABLE changes
   nothing — disproved as a hypothesis.
3. **Filler bisect.** Replacing the 5-dword DISPATCH_DIRECT with the
   harness's safe SET_SH_REG filler (same 70-dword stream, same process,
   same queue) makes the stream drain `rptr 0->70` and land the
   RELEASE_MEM write — proving the CP consumes the ring fine and localizing
   the stall to the dispatch packet's *execution*.
4. **Golden gfx1151 code.** Replacing only the kernel code bytes with
   `llvm-mc -triple=amdgcn -mcpu=gfx1151` output for
   `out[tid] = tid*3 + base` (s_load_b32/s_load_b64/s_waitcnt lgkmcnt/
   v_mad_u32_u24/v_lshlrev_b32_e32/global_store_b32/s_endpgm, 44 bytes)
   passes: 256/256 outputs, 20/20 runs, zero kernel-log faults.

**Change list (this PR):**

- `kernels/gfx1151/proto/k_smoke.asm`: code section replaced with the
  44-byte llvm-mc-golden gfx1151 blob (literal `db` bytes + the exact
  `.s` source in comments; TODO(F1) to swap in `rdna35_gfx11.inc` macros).
  The 256-byte HSA descriptor is unchanged — its fields are queue-level SH
  register values with identical gfx11/gfx12 semantics.
- `kernels/gfx1151/proto/kfd_smoke.asm`: banners `KFD-GFX1201` ->
  `KFD-GFX1151` ("RDNA4" -> "RDNA3.5"), stale gfx1201/Navi-48 header
  comments fixed.
- `kernels/gfx1151/proto/kfd.asm`: removed the S2b WIP debug prints from
  the sync-timeout path; header comments fixed.
- `kernels/gfx1151/proto/kfd_consts.inc`: GFX12 -> GFX11 section comment
  labels (values unchanged; SH reg offsets and packet headers verified
  draining on gfx1151).
- `kernels/gfx1151/proto/Makefile`: `make verify` now pins
  `rdna.py --arch gfx1151`.

**Result:** `tests/kfd/run_smoke.sh -n 100` -> **PASSED 100/100** on
strix-1 under `flock /srv/plasm/gpu.lock` (red: gfx12 shader hung the wave;
green: gfx1151 shader, 256/256 outputs every run).

**Follow-ups (not in this PR):**

- F1: replace the literal blob with `toolchain/rdna35_gfx11.inc` macros
  (`R11_S_LOAD_B32`/`R11_S_LOAD_B64`/`R11_S_WAITCNT_LGKM`/
  `R11_GLOBAL_STORE_B32` + the gfx12-identical promoted macros).
- `PM4_GCR_BAR_GFX12` (subsequent-dispatch acquire GCR) is untested on
  gfx1151 — the smoke dispatches once per process with the SYS GCR.
- Multi-dispatch / auto-kick paths (dispatch #16, every 64) untested on
  gfx1151.