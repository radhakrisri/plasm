#!/usr/bin/env python3
"""Probe AMDKFD_IOC_CREATE_QUEUE parameter combinations on strix-1.

Bisect which queue parameter the kernel rejects with EINVAL.
Run under flock /srv/plasm/gpu.lock. Usage: probe_create_queue.py [variant]
Variants: base | no_eop | eop_gtt | ring_big | cwsr_slack | aql | ctl_gfx12
"""
import ctypes, fcntl, mmap, os, struct, sys

libc = ctypes.CDLL(None, use_errno=True)

KFD_IOC_ACQUIRE_VM = 0x40084B15
KFD_IOC_ALLOC_MEMORY_OF_GPU = 0xC0284B16
KFD_IOC_MAP_MEMORY_TO_GPU = 0xC0184B18
KFD_IOC_CREATE_QUEUE = 0xC0604B02

VRAM, GTT = 0x1, 0x2
WRITABLE, COHERENT, UNCACHED, NO_SUBSTITUTE = 0x80000000, 0x04000000, 0x02000000, 0x10000000
PUBLIC, EXECUTABLE = 0x20000000, 0x40000000

GPU_ID = 32280
CWSR_SIZE = 19185664      # topology cwsr_size
CTL_STACK = 16384         # topology ctl_stack_size
RING = 0x80000
BASE = 0x1000000000

variant = sys.argv[1] if len(sys.argv) > 1 else "base"

kfd = os.open("/dev/kfd", os.O_RDWR)
drm = os.open("/dev/dri/renderD128", os.O_RDWR)

def ioctl(fd, req, buf):
    r = fcntl.ioctl(fd, req, buf)
    return r

# ACQUIRE_VM: { __u32 drm_fd; __u32 gpu_id; }
buf = struct.pack("<II", drm, GPU_ID)
try:
    ioctl(kfd, KFD_IOC_ACQUIRE_VM, buf)
    print("ACQUIRE_VM ok")
except OSError as e:
    print("ACQUIRE_VM fail", e); sys.exit(1)

def alloc_map(va, size, flags, cpu_map=False):
    # kfd_ioctl_alloc_memory_of_gpu_args:
    # va_addr u64, size u64, gpu_id u32, flags u32, fd u32(mmap_offset out), handle u64, mm_id u64
    buf = bytearray(40)
    struct.pack_into("<QQ", buf, 0, va, size)
    struct.pack_into("<II", buf, 32, GPU_ID, flags)
    bufv = bytearray(buf)
    r = ioctl(kfd, KFD_IOC_ALLOC_MEMORY_OF_GPU, bufv)
    buf = bufv
    handle = struct.unpack_from("<Q", buf, 16)[0]
    # MAP_MEMORY_TO_GPU: handle u64, device_ids_ptr u64, n_devices u32, n_success u32
    gid = (ctypes.c_uint32 * 1)(GPU_ID)
    class MapBuf(ctypes.Structure):
        _fields_ = [("handle", ctypes.c_uint64), ("device_ids", ctypes.c_void_p),
                    ("n_devices", ctypes.c_uint32), ("n_success", ctypes.c_uint32)]
    mb = MapBuf(handle, ctypes.addressof(gid), 1, 0)
    r = fcntl.ioctl(kfd, KFD_IOC_MAP_MEMORY_TO_GPU, mb)
    return handle, r

# Allocate ring (GTT exec coherent), ptrs page, sig page, eop, cwsr
GTT_EXEC = GTT | WRITABLE | PUBLIC | COHERENT | UNCACHED | EXECUTABLE
alloc_map(BASE, RING, GTT_EXEC)                      # ring
alloc_map(BASE + 0x100000, 0x1000,
          VRAM if variant != "eop_gtt" else GTT_EXEC)  # eop (4K)
alloc_map(BASE + 0x200000, 0x1000, GTT_EXEC)         # wptr/rptr page
alloc_map(BASE + 0x300000, 0x1000, GTT_EXEC)         # sig page
cwsr_alloc = CWSR_SIZE + 40960 if variant != "cwsr_nodeonly" else CWSR_SIZE  # debug_memory_size = 40960
alloc_map(BASE + 0x400000, cwsr_alloc, GTT | WRITABLE | PUBLIC | COHERENT)

eop_addr = 0 if variant == "no_eop" else BASE + 0x100000
eop_size = 0 if variant == "no_eop" else 0x1000
ring_size = 0x200000 if variant == "ring_big" else RING
ctl = 0x7000 if variant == "ctl_gfx12" else CTL_STACK

# CREATE_QUEUE args (0x60 bytes):
# u64 ring_base, u64 wptr, u64 rptr, u64 doorbell(out),
# u32 ring_size, u32 gpu_id, u32 queue_type, u32 queue_percentage,
# u32 queue_priority, u32 queue_id(out),
# u64 eop_buffer_address, u64 eop_buffer_size,
# u64 ctx_save_restore_address, u32 ctx_save_restore_size, u32 ctl_stack_size,
# u32 sdma_engine_id, u32 metadata_ring_size
q = bytearray(0x60)
struct.pack_into("<QQQQ", q, 0, BASE, BASE + 0x200000, BASE + 0x200040, 0)
qtype = 2 if variant == "aql" else 0   # 0=COMPUTE, 2=COMPUTE_AQL
struct.pack_into("<IIIIII", q, 32, ring_size, GPU_ID, qtype, 100, 7, 0)
struct.pack_into("<QQ", q, 56, eop_addr, eop_size)
struct.pack_into("<QIIII", q, 72, BASE + 0x400000, CWSR_SIZE, ctl, 0, 0)

try:
    r = fcntl.ioctl(kfd, KFD_IOC_CREATE_QUEUE, bytes(q), True)
    qid = struct.unpack_from("<I", r, 52)[0]
    print(f"variant={variant}: CREATE_QUEUE OK queue_id={qid}")
except OSError as e:
    print(f"variant={variant}: CREATE_QUEUE fail errno={e.errno} ({e.strerror})")