#!/usr/bin/env python3
"""Minimal GGUF v3 reader with tensor DATA extraction (stdlib only).

scripts/bench/gguf_info.py parses the header / KV / tensor-info table but not
the tensor data section.  The F3 parity harness needs the raw bytes of real
model tensors, so this module adds:

  * the tensor data section: it starts right after the tensor-info table,
    aligned up to ``general.alignment`` from the metadata (32 when absent,
    per the GGUF spec),
  * per-shard resolution for split GGUFs: each shard's tensor offsets are
    relative to THAT shard's own data section (verified against
    Qwen4-35B-A3B-UD-Q4_K_M shards on strix-1: every tensor of a shard fits
    inside that shard's file),
  * ``tensor_bytes(name)`` -> the raw quantized tensor bytes.

Dimension convention (ggml/GGUF): dims are [ne0, ne1, ...] with ne0 the
FASTEST-varying (contiguous) dimension.  A weight used as W[M, K] by the GEMV
kernels (K contiguous per row) is stored as dims [K, M].
"""
import os
import struct

GGUF_MAGIC = 0x46554747  # "GGUF"
SUPPORTED_VERSIONS = (3,)

# Tensor data type ids -> (block_size, type_size).  Mirrors the table in
# scripts/bench/gguf_info.py (kept local so the harness is self-contained).
TYPES = {
    "F32": (0, 1, 4), "F16": (1, 1, 2),
    "Q4_0": (2, 32, 18), "Q4_1": (3, 32, 20),
    "Q5_0": (6, 32, 22), "Q5_1": (7, 32, 24),
    "Q8_0": (8, 32, 34), "Q8_1": (9, 32, 40),
    "Q2_K": (10, 256, 84), "Q3_K": (11, 256, 110),
    "Q4_K": (12, 256, 144), "Q5_K": (13, 256, 176), "Q6_K": (14, 256, 210),
    "Q8_K": (15, 256, 292),
    "IQ4_XS": (23, 256, 136), "IQ4_NL": (20, 32, 18),
    "BF16": (30, 1, 2),
}
TYPE_BY_ID = {v[0]: k for k, v in TYPES.items()}

# GGUF metadata value type ids we need to skip correctly.
_KV_SCALAR_SIZES = {
    0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1,
    10: 8, 11: 8, 12: 8,
}


class GGUFError(Exception):
    pass


class Tensor:
    __slots__ = ("name", "dims", "type_id", "type_name", "offset", "nbytes")

    def __init__(self, name, dims, type_id, offset):
        self.name = name
        self.dims = dims
        self.type_id = type_id
        self.type_name = TYPE_BY_ID.get(type_id, f"type{type_id}")
        self.offset = offset
        _tid, bs, tsz = TYPES.get(self.type_name, (0, 1, 1))
        n = 1
        for d in dims:
            n *= d
        bs = bs or 1
        self.nbytes = (n + bs - 1) // bs * tsz

    def __repr__(self):
        return f"Tensor({self.name!r}, {self.type_name}, {self.dims})"


class GGUFFile:
    """One GGUF shard.  Parses header/KV/tensor-info and exposes tensor data."""

    def __init__(self, path):
        self.path = path
        self.size = os.path.getsize(path)
        self.metadata = {}
        self.tensors = []
        self.data_base = 0
        self._parse()

    # -- low-level readers -------------------------------------------------
    def _open(self):
        return open(self.path, "rb")

    def _parse(self):
        with self._open() as f:
            magic, version = struct.unpack("<II", f.read(8))
            if magic != GGUF_MAGIC:
                raise GGUFError(f"{self.path}: bad magic {magic:#x}")
            if version not in SUPPORTED_VERSIONS:
                raise GGUFError(f"{self.path}: unsupported version {version}")
            tensor_count, kv_count = struct.unpack("<QQ", f.read(16))

            for _ in range(kv_count):
                key = self._read_string(f)
                val = self._read_value(f)
                self.metadata[key] = val

            for _ in range(tensor_count):
                name = self._read_string(f)
                n_dims, = struct.unpack("<I", f.read(4))
                # GGUF v3 stores dims as u64 (verified against real
                # Qwen4-35B-A3B-UD-Q4_K_M shards on the strix hosts).
                dims = list(struct.unpack("<" + "Q" * n_dims, f.read(8 * n_dims)))
                type_id, offset = struct.unpack("<IQ", f.read(12))
                self.tensors.append(Tensor(name, dims, type_id, offset))

            # Data section: aligned up from the current position.
            pos = f.tell()
            align = self.metadata.get("general.alignment") or 32
            self.data_base = (pos + align - 1) // align * align

    def _read_string(self, f):
        (n,) = struct.unpack("<Q", f.read(8))
        return f.read(n).decode("utf-8")

    def _read_value(self, f):
        (vt,) = struct.unpack("<I", f.read(4))
        if vt in _KV_SCALAR_SIZES:
            return struct.unpack("<" + {0: "B", 1: "b", 2: "H", 3: "h",
                                        4: "I", 5: "i", 6: "f", 7: "?",
                                        10: "Q", 11: "q", 12: "d"}[vt],
                                 f.read(_KV_SCALAR_SIZES[vt]))[0]
        if vt == 8:  # string
            return self._read_string(f)
        if vt == 9:  # array
            (etype, alen) = struct.unpack("<IQ", f.read(12))
            return [self._read_value_typed(f, etype) for _ in range(alen)]
        raise GGUFError(f"unsupported KV value type {vt}")

    def _read_value_typed(self, f, vt):
        if vt in _KV_SCALAR_SIZES:
            fmt = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f",
                   7: "?", 10: "Q", 11: "q", 12: "d"}[vt]
            return struct.unpack("<" + fmt, f.read(_KV_SCALAR_SIZES[vt]))[0]
        if vt == 8:
            return self._read_string(f)
        if vt == 9:
            (etype, alen) = struct.unpack("<IQ", f.read(12))
            return [self._read_value_typed(f, etype) for _ in range(alen)]
        raise GGUFError(f"unsupported array element type {vt}")

    # -- tensor data -------------------------------------------------------
    def find(self, name):
        for t in self.tensors:
            if t.name == name:
                return t
        return None

    def tensor_bytes(self, t):
        """Raw bytes of tensor `t` from THIS shard (offsets are per-shard)."""
        start = self.data_base + t.offset
        end = start + t.nbytes
        if end > self.size:
            raise GGUFError(
                f"{self.path}: tensor {t.name} extends past EOF "
                f"({end} > {self.size}) - it likely lives in another shard")
        with self._open() as f:
            f.seek(start)
            return f.read(t.nbytes)


def load_model(model_dir):
    """Load all shards of the UD-Q4_K_M model; return a merged view.

    Returns an object with `.metadata`, `.tensors` (all shards) and
    `.tensor_bytes(name)` that resolves the owning shard.
    """
    shards = []
    for fn in sorted(os.listdir(model_dir)):
        if fn.endswith(".gguf"):
            shards.append(GGUFFile(os.path.join(model_dir, fn)))
    if not shards:
        raise GGUFError(f"no .gguf files in {model_dir}")

    class Model:
        pass

    m = Model()
    m.shards = shards
    m.metadata = shards[0].metadata
    m.tensors = []
    _by_name = {}
    for sh in shards:
        for t in sh.tensors:
            m.tensors.append(t)
            _by_name[t.name] = (sh, t)
    m._by_name = _by_name

    def find(name):
        hit = _by_name.get(name)
        return hit[1] if hit else None   # Tensor, matching GGUFFile.find

    def tensor_bytes(name):
        sh, t = _by_name[name]
        return sh.tensor_bytes(t)

    def tensor_bytes(name):
        sh, t = _by_name[name]
        return sh.tensor_bytes(t)

    def tensor_slice(name, byte_off, nbytes):
        """Read nbytes of a tensor at byte offset within it (no full read).

        Expert tensors are ~151 MB; parity tests only need a few rows.
        """
        sh, t = _by_name[name]
        if byte_off < 0 or byte_off + nbytes > t.nbytes:
            raise GGUFError(
                f"slice [{byte_off}, {byte_off + nbytes}) out of range "
                f"for {name} (nbytes={t.nbytes})")
        with sh._open() as f:
            f.seek(sh.data_base + t.offset + byte_off)
            data = f.read(nbytes)
        if len(data) != nbytes:
            raise GGUFError(f"short read on {name}: {len(data)} != {nbytes}")
        return data

    m.find = find
    m.tensor_bytes = tensor_bytes
    m.tensor_slice = tensor_slice
    return m


DEFAULT_MODEL_DIR = "/srv/plasm/models/qwen4-35b-a3b"


def default_model_dir():
    return os.environ.get("PLASM_MODEL_DIR", DEFAULT_MODEL_DIR)
