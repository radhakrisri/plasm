#!/usr/bin/env python3
"""Doorbell + rptr diagnostic for a usermode PM4 queue on strix-1 (gfx1151).

Creates a KFD_QUEUE_TYPE_COMPUTE queue exactly like kernels/gfx1151/proto/kfd.asm,
then writes ONE minimal, correctly-formatted soc15 type-3 RELEASE_MEM packet
that stores a 64-bit magic value into a signal page, rings the BAR2 doorbell,
and polls the CP read pointer (rptr BO) and the signal value.

Purpose: separate "doorbell/queue never reaches CP" (rptr stays 0) from
"PM4 packet content wrong" (rptr advances, signal wrong/missing).

Run under flock /srv/plasm/gpu.lock. Usage: probe_doorbell.py
"""
import ctypes, fcntl, mmap, os, struct, sys, time

target = sys.argv[1] if len(sys.argv) > 1 else "ring"   # ring | sig | init | initN

libc = ctypes.CDLL(None, use_errno=True)

KFD_IOC_ACQUIRE_VM = 0x40084B15
KFD_IOC_ALLOC_MEMORY_OF_GPU = 0xC0284B16
KFD_IOC_MAP_MEMORY_TO_GPU = 0xC0184B18
KFD_IOC_CREATE_QUEUE = 0xC0604B02

VRAM, GTT = 0x1, 0x2
WRITABLE, COHERENT, UNCACHED, NO_SUBSTITUTE = 0x80000000, 0x04000000, 0x02000000, 0x10000000
PUBLIC, EXECUTABLE = 0x20000000, 0x40000000
GTT_EXEC = GTT | WRITABLE | PUBLIC | COHERENT | UNCACHED | EXECUTABLE

# ROCr setup ioctls (owner hypothesis: upstream PR #2 issues these; do they matter?).
# Numbers/structs verified against /tmp/kfdref/kfd_ioctl_upstream.h.
KFD_IOC_GET_PROCESS_APERTURES_NEW = 0xC0104B14  # IOWR(0x14, {u64 ptr; u32 num; u32 pad})
KFD_IOC_SET_MEMORY_POLICY         = 0x40204B04  # IOW(0x04, {u64 base; u64 size; u32 gpu_id; u32 def; u32 alt; u32 misc})
KFD_IOC_RUNTIME_ENABLE            = 0xC0104B25  # IOWR(0x25, {u64 r_debug; u32 mode_mask; u32 caps_mask})
ROCR = os.environ.get("PLASM_ROCR") == "1"

GPU_ID = 32280
CWSR_SIZE = 19185664
CTL_STACK = 16384
RING = 0x80000
BASE = 0x1000000000
RING_SIZE = RING
MAGIC = 0x12345678DEADBEEF

kfd = os.open("/dev/kfd", os.O_RDWR)
drm = os.open("/dev/dri/renderD128", os.O_RDWR)

def ioctl(fd, req, buf, mutate=True):
    return fcntl.ioctl(fd, req, buf, mutate)

# --- ACQUIRE_VM ---
ioctl(kfd, KFD_IOC_ACQUIRE_VM, struct.pack("<II", drm, GPU_ID))
print("ACQUIRE_VM ok")

if ROCR:
    # ROCr setup sequence, same order as upstream PR #2 (johnlockejrr) / ROCr.
    # ACQUIRE_VM must precede these (it binds the process device they operate on).
    class Aper(ctypes.Structure):
        _fields_ = [("lds_base", ctypes.c_uint64), ("lds_limit", ctypes.c_uint64),
                    ("scratch_base", ctypes.c_uint64), ("scratch_limit", ctypes.c_uint64),
                    ("gpuvm_base", ctypes.c_uint64), ("gpuvm_limit", ctypes.c_uint64),
                    ("gpu_id", ctypes.c_uint32), ("pad", ctypes.c_uint32)]
    class AperArgs(ctypes.Structure):
        _fields_ = [("ptr", ctypes.c_void_p), ("num_of_nodes", ctypes.c_uint32),
                    ("pad", ctypes.c_uint32)]
    aper = Aper()
    try:
        ioctl(kfd, KFD_IOC_GET_PROCESS_APERTURES_NEW,
              AperArgs(ctypes.addressof(aper), 1, 0))
        print(f"  GET_PROCESS_APERTURES_NEW ok: gpuvm=0x{aper.gpuvm_base:x}..0x{aper.gpuvm_limit:x}")
    except OSError as e:
        print(f"  GET_PROCESS_APERTURES_NEW failed: {e}")
    try:
        pol = bytearray(32)                      # alternate base/size=0, gpu_id@16, policies=0(cached), misc=0
        struct.pack_into("<I", pol, 16, GPU_ID)
        ioctl(kfd, KFD_IOC_SET_MEMORY_POLICY, pol)
        print("  SET_MEMORY_POLICY ok (gpu_id set, default/alternate policy=cached)")
    except OSError as e:
        print(f"  SET_MEMORY_POLICY failed: {e}")
    try:
        rt = bytearray(16)                       # r_debug=0, mode_mask=KFD_RUNTIME_ENABLE_MODE_ENABLE_MASK
        struct.pack_into("<I", rt, 8, 1)
        ioctl(kfd, KFD_IOC_RUNTIME_ENABLE, rt)
        print("  RUNTIME_ENABLE ok")
    except OSError as e:
        print(f"  RUNTIME_ENABLE failed (result ignored upstream): {e}")

class MapBuf(ctypes.Structure):
    _fields_ = [("handle", ctypes.c_uint64), ("device_ids", ctypes.c_void_p),
                ("n_devices", ctypes.c_uint32), ("n_success", ctypes.c_uint32)]

def alloc_map(va, size, flags):
    buf = bytearray(40)
    struct.pack_into("<QQ", buf, 0, va, size)
    struct.pack_into("<II", buf, 32, GPU_ID, flags)
    ioctl(kfd, KFD_IOC_ALLOC_MEMORY_OF_GPU, buf)
    handle = struct.unpack_from("<Q", buf, 16)[0]
    mmap_offset = struct.unpack_from("<Q", buf, 24)[0]
    gid = (ctypes.c_uint32 * 1)(GPU_ID)
    mb = MapBuf(handle, ctypes.addressof(gid), 1, 0)
    ioctl(kfd, KFD_IOC_MAP_MEMORY_TO_GPU, mb)
    return handle, mmap_offset

h_ring, off_ring = alloc_map(BASE, RING_SIZE, GTT_EXEC)
h_eop,  off_eop  = alloc_map(BASE + 0x100000, 0x1000, VRAM | WRITABLE | EXECUTABLE | NO_SUBSTITUTE)
h_ptrs, off_ptrs = alloc_map(BASE + 0x200000, 0x1000, GTT_EXEC)
h_sig,  off_sig  = alloc_map(BASE + 0x300000, 0x1000, GTT_EXEC)
h_cwsr, off_cwsr = alloc_map(BASE + 0x400000, CWSR_SIZE + 40960,
                             GTT | WRITABLE | PUBLIC | COHERENT)
print("alloc+map ok (ring/eop/ptrs/sig/cwsr)")

# CPU maps of ring, ptrs page, sig page via the render node
ring_mm = mmap.mmap(drm, RING_SIZE, mmap.MAP_SHARED,
                    mmap.PROT_READ | mmap.PROT_WRITE, offset=off_ring)
ptrs_mm = mmap.mmap(drm, 0x1000, mmap.MAP_SHARED,
                    mmap.PROT_READ | mmap.PROT_WRITE, offset=off_ptrs)
sig_mm  = mmap.mmap(drm, 0x1000, mmap.MAP_SHARED,
                    mmap.PROT_READ | mmap.PROT_WRITE, offset=off_sig)

# --- CREATE_QUEUE (PM4, KFD_QUEUE_TYPE_COMPUTE = 0) ---
q = bytearray(0x60)
struct.pack_into("<QQQQ", q, 0, BASE, BASE + 0x200000, BASE + 0x200040, 0)
struct.pack_into("<IIIIII", q, 32, RING_SIZE, GPU_ID, 0, 100, 7, 0)
struct.pack_into("<QQ", q, 56, BASE + 0x100000, 0x1000)
struct.pack_into("<QIIII", q, 72, BASE + 0x400000, CWSR_SIZE, CTL_STACK, 0, 0)
r = ioctl(kfd, KFD_IOC_CREATE_QUEUE, bytes(q), True)
qid = struct.unpack_from("<I", r, 52)[0]
db_off = struct.unpack_from("<Q", r, 24)[0]
print(f"CREATE_QUEUE OK queue_id={qid}")
print(f"doorbell_offset = 0x{db_off:016x}")
print(f"  type bits(63:62)   = {(db_off >> 62) & 3}   (3 = KFD_MMAP_TYPE_DOORBELL)")
print(f"  gpu_id field(61:46)= 0x{(db_off >> 46) & 0x3FFF:x}")
print(f"  in-frame byte off  = 0x{db_off & 0x3FFFFFFFFFFF:x}")

# --- Map the doorbell process slice (8 KiB), like ROCr does ---
# Python's mmap module cannot express the 64-bit KFD mmap offset, so use libc.
db_len = 8192
PROT_READ_WRITE = 0x1 | 0x2   # PROT_READ | PROT_WRITE
MAP_SHARED_FLAG = 0x01
libc.mmap.restype = ctypes.c_void_p
libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int,
                      ctypes.c_int, ctypes.c_int, ctypes.c_longlong]
db_base = libc.mmap(None, db_len, PROT_READ_WRITE, MAP_SHARED_FLAG, kfd,
                    ctypes.c_longlong(db_off & ~0xFFF))
if db_base in (None, ctypes.c_void_p(-1).value):
    print("doorbell mmap FAILED errno", ctypes.get_errno()); sys.exit(1)
print(f"doorbell mmap ok at offset 0x{db_off & ~0xFFF:x}, len={db_len}, base=0x{db_base:x}")
in_page = db_off & 0xFFF
assert in_page % 8 == 0, f"in-page doorbell offset 0x{in_page:x} not 8B aligned"
db64 = (ctypes.c_uint64 * (db_len // 8)).from_address(db_base)
db_slot = in_page // 8
print(f"in-page doorbell slot offset = 0x{in_page:x} (u64 slot {db_slot})")

# --- Build the packet stream ---
# target=init / initN: replay the asm's invariant init packets (SET_SH_REG group
# + ACQUIRE_MEM) then a trailing RELEASE_MEM, to find which packet stalls the CP.
INIT_PKTS = [
    # (dwords) SH_COMPUTE_PGM_RSRC3 = 0x10
    [0xC0017602, 0x0228, 0x00000010],
    # SH_COMPUTE_TMPRING_SIZE = 0
    [0xC0017602, 0x0218, 0x00000000],
    # SH_COMPUTE_RESTART_X/Y/Z = 0,0,0 (count=3 -> reg + 3 values)
    [0xC0037602, 0x021B, 0x00000000, 0x00000000, 0x00000000],
    # SH_COMPUTE_RESOURCE_LIMITS = 0
    [0xC0017602, 0x0215, 0x00000000],
    # SH_COMPUTE_START_X block (count=8 -> reg + 8 values)
    [0xC0087602, 0x0204, 0, 0, 0, 0, 1, 1, 0, 0],
    # ACQUIRE_MEM: hdr count=6 -> 7 body dwords, GCR last
    [0xC0065800, 0x00000000, 0xFFFFFFFF, 0x00FFFFFF, 0, 0, 10, 0x0001C1C1],
]

if target.startswith("init"):
    n_init = len(INIT_PKTS)
    if target[4:].isdigit():
        n_init = int(target[4:])
    body = b"".join(struct.pack("<%dI" % len(p), *p) for p in INIT_PKTS[:n_init])
    init_dwords = len(body) // 4
    dst_va = BASE + 0x300000
    dst_mm = sig_mm
    dst_off = 0
    rel = struct.pack("<IIIIIIII",
        0xC0064902, 0x00028514, 0x43000000,
        dst_va & 0xFFFFFFFF, dst_va >> 32,
        MAGIC & 0xFFFFFFFF, MAGIC >> 32, 0)
    stream = body + rel
    ring_mm[0:len(stream)] = stream
    wptr = len(stream) // 4
    print(f"target={target} init_pkts={n_init} init_dwords={init_dwords} "
          f"total_dwords={wptr} dst_va=0x{dst_va:x}")
    print(f"ring[0:32] = {ring_mm[0:32].hex()}")
elif target == "full":
    # Replay kfd.asm's FULL 70-dword stream: 32-dword init + 28-dword dispatch
    # register writes + 10-dword flush/RELEASE_MEM.  The DISPATCH_DIRECT slot is
    # replaced by a safe 5-dword SET_SH_REG filler (RESTART_X/Y/Z=0, already proven
    # safe by init) so the CP consumes the layout without executing a kernel.
    parts = []
    for p in INIT_PKTS:
        parts.extend(p)                                                          # 0-31  init (32 dw)
    parts += [0xC0065800, 0, 0xFFFFFFFF, 0x00FFFFFF, 0, 0, 10, 0x0001C1C1]       # 32-39 ACQUIRE_MEM SYS (8)
    dummy_code = BASE + 0x2400000
    parts += [0xC0027602, 0x020C, dummy_code & 0xFFFFFFFF, dummy_code >> 32]      # 40-43 PGM_LO (4)
    parts += [0xC0027602, 0x0212, 0x000E000E, 0x00000000]                         # 44-47 RSRC1/2 (4)
    dummy_kernarg = BASE + 0x241000
    parts += [0xC0027602, 0x0240, dummy_kernarg & 0xFFFFFFFF, dummy_kernarg >> 32]# 48-51 USER_DATA_0/1 (4)
    parts += [0xC0017602, 0x0207, 256]                                            # 52-54 NUM_THREAD_X (3)
    parts += [0xC0037602, 0x021B, 0, 0, 0]                                        # 55-59 filler (5)
    parts += [0xC0004600, 0x80000407]                                             # 60-61 CS_PARTIAL_FLUSH (2)
    dst_va = BASE + 0x300000
    parts += [0xC0064902, 0x00028514, 0x43000000,                                 # 62-69 RELEASE_MEM (8)
              dst_va & 0xFFFFFFFF, dst_va >> 32,
              MAGIC & 0xFFFFFFFF, MAGIC >> 32, 0]
    stream = struct.pack("<%dI" % len(parts), *parts)
    ring_mm[0:len(stream)] = stream
    wptr = len(parts)
    dst_mm = sig_mm
    dst_off = 0
    print(f"target=full total_dwords={wptr} (init32+dispatch28+flushrel10)")
    print(f"ring[0:32] = {ring_mm[0:32].hex()}")
else:
    # target=ring: write into the ring BO itself (GPUVA proven mapped: CP fetched
    # the packet from it).  target=sig: write into the dedicated signal page.
    if target == "ring":
        dst_va = BASE + 0x1000
        dst_mm = ring_mm
        dst_off = 0x1000
    else:
        dst_va = BASE + 0x300000
        dst_mm = sig_mm
        dst_off = 0
    SIG_LO = dst_va & 0xFFFFFFFF
    SIG_HI = dst_va >> 32
    pkt = struct.pack("<IIIIIIII",
        0xC0064902,          # type3, compute, opcode 0x49 RELEASE_MEM, count=6 (7 body dwords)
        0x00028514,          # event_type=0x14, event_index=5 (EOP), tc_wb=1, tc_action=1
        0x43000000,          # dst_sel=0 (MC)@16, int_sel=3@24 (send data after WC), data_sel=2@29 (64-bit)
        dst_va & 0xFFFFFFFF,  # address_lo: RAW dword-aligned addr (bits 1:0 reserved), NOT >>2
        dst_va >> 32,         # address_hi
        MAGIC & 0xFFFFFFFF,  # data_lo
        MAGIC >> 32,         # data_hi
        0,                   # int_ctxid
    )
    ring_mm[0:len(pkt)] = pkt
    wptr = len(pkt) // 4
    print(f"target={target} dst_va=0x{dst_va:x}")
    print(f"ring[0:32] = {ring_mm[0:32].hex()}")
print(f"ring dwords before kick: rptr={struct.unpack_from('<I', ptrs_mm, 0x40)[0]} "
      f"wptr_bo={struct.unpack_from('<Q', ptrs_mm, 0)[0]} dst={dst_mm[dst_off:dst_off+8].hex()}")

# --- Publish wptr and ring the doorbell (64-bit), exactly like kfdtest AI ---
ptrs_mm[0:8] = struct.pack("<Q", wptr)
db64[db_slot] = wptr
print(f"kicked: wptr={wptr} dwords rung on doorbell slot 0x{db_slot*8:x}")

# --- Poll rptr and the target location for 5 s ---
deadline = time.time() + 5.0
rptr_seen = 0
while time.time() < deadline:
    rptr = struct.unpack_from("<I", ptrs_mm, 0x40)[0]
    if rptr != rptr_seen:
        print(f"  t+{5.0-(deadline-time.time()):.2f}s rptr -> {rptr}")
        rptr_seen = rptr
    sig = struct.unpack_from("<Q", dst_mm, dst_off)[0]
    if sig == MAGIC:
        print(f"WRITE OK at 0x{dst_va:x}: value=0x{sig:016x} rptr={rptr}")
        sys.exit(0)
    time.sleep(0.02)

rptr = struct.unpack_from("<I", ptrs_mm, 0x40)[0]
sig = struct.unpack_from("<Q", dst_mm, dst_off)[0]
print(f"TIMEOUT: rptr={rptr} dst[0x{dst_off:x}]=0x{sig:016x} (expected 0x{MAGIC:016x})")
print(f"doorbell slot readback = 0x{db64[db_slot]:016x} (rung 0x{wptr:x})")
sys.exit(1)