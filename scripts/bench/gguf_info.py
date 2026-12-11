#!/usr/bin/env python3
"""Minimal GGUF v3 reader (stdlib only) for the S3 roofline spike.

Parses the header, key/value metadata and the tensor-info table of a GGUF
file. The tensor *data* section is not read; byte sizes are derived from
dims + quant type with the ggml block layout table.

Type ids / block layouts mirror ggml's `ggml_type` enum and
`ggml_blck_size()`/`type_size()` (see ggml-common.h / ggml.c upstream).
Only the types a UD-Q4_K_M-family model actually uses are in the table;
unknown types raise so we never silently mis-compute sizes.
"""
import struct
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

GGUF_MAGIC = b"GGUF"
SUPPORTED_VERSIONS = (2, 3)

# ggml type enum ids we support: name -> (type_id, block_size, type_size)
TYPE_BY_NAME: Dict[str, Tuple[int, int, int]] = {
    "F32": (0, 1, 4),
    "F16": (1, 1, 2),
    "Q4_0": (2, 32, 18),
    "Q5_0": (6, 32, 22),
    "Q8_0": (8, 32, 34),
    "Q4_K": (12, 256, 144),
    "Q5_K": (13, 256, 176),
    "Q6_K": (14, 256, 210),
    "IQ2_XXS": (16, 256, 66),
    "IQ2_XS": (17, 256, 74),
    "IQ3_XXS": (18, 256, 98),
    "IQ1_S": (19, 256, 50),
    "IQ4_NL": (20, 32, 18),
    "IQ3_S": (21, 256, 110),
    "IQ2_S": (22, 256, 82),
    "IQ4_XS": (23, 256, 136),
    "IQ1_M": (29, 256, 56),
    "BF16": (30, 1, 2),
}
TYPE_BY_ID: Dict[int, Tuple[str, int, int]] = {
    v[0]: (k, v[1], v[2]) for k, v in TYPE_BY_NAME.items()
}

# GGUF metadata value type ids (gguf.h gguf_type)
_KV_UINT8, _KV_INT8, _KV_UINT16, _KV_INT16 = 0, 1, 2, 3
_KV_UINT32, _KV_INT32, _KV_FLOAT32, _KV_BOOL = 4, 5, 6, 7
_KV_STRING, _KV_ARRAY, _KV_UINT64, _KV_INT64, _KV_FLOAT64 = 8, 9, 10, 11, 12

_KV_SCANS = {
    _KV_UINT8: ("B", 1), _KV_INT8: ("b", 1), _KV_UINT16: ("H", 2),
    _KV_INT16: ("h", 2), _KV_UINT32: ("I", 4), _KV_INT32: ("i", 4),
    _KV_FLOAT32: ("f", 4), _KV_BOOL: ("?", 1), _KV_UINT64: ("Q", 8),
    _KV_INT64: ("q", 8), _KV_FLOAT64: ("d", 8),
}


class GGUFError(Exception):
    pass


@dataclass
class Tensor:
    name: str
    gtype: int
    dims: List[int]
    offset: int = 0

    @property
    def type_name(self) -> str:
        return TYPE_BY_ID[self.gtype][0]

    @property
    def n_elements(self) -> int:
        n = 1
        for d in self.dims:
            n *= d
        return n


@dataclass
class GGUF:
    version: int
    metadata: Dict[str, object] = field(default_factory=dict)
    tensors: List[Tensor] = field(default_factory=list)


def merge_ggufs(*gs: "GGUF") -> "GGUF":
    """Merge split-GGUF shards: metadata from the first file, tensor table
    unioned by name with the first file winning on duplicates."""
    if not gs:
        raise GGUFError("merge_ggufs needs at least one file")
    seen: Dict[str, Tensor] = {}
    order: List[str] = []
    for g in gs:
        for t in g.tensors:
            if t.name not in seen:
                seen[t.name] = t
                order.append(t.name)
    return GGUF(gs[0].version, dict(gs[0].metadata), [seen[n] for n in order])


def block_size(gtype: int) -> int:
    return TYPE_BY_ID[gtype][1]


def type_size(gtype: int) -> int:
    return TYPE_BY_ID[gtype][2]


def tensor_nbytes(gtype: int, dims) -> int:
    """Byte size of a tensor: dims padded up to the quant block size, then
    block_count * type_size (ggml's layout for quantized types)."""
    ne = 1
    for d in dims:
        ne *= d
    blck = block_size(gtype)
    padded = ((ne + blck - 1) // blck) * blck
    return padded // blck * type_size(gtype)


class _Reader:
    def __init__(self, data: bytes):
        self.d = data
        self.p = 0

    def take(self, n: int) -> bytes:
        if self.p + n > len(self.d):
            raise GGUFError("truncated GGUF at offset %d (need %d)" % (self.p, n))
        out = self.d[self.p : self.p + n]
        self.p += n
        return out

    def u(self, fmt: str):
        n = struct.calcsize("<" + fmt)
        return struct.unpack("<" + fmt, self.take(n))[0]

    def string(self) -> str:
        n = self.u("Q")
        return self.take(n).decode("utf-8")


def _read_value(r: _Reader, vtype: int):
    if vtype in _KV_SCANS:
        fmt, _ = _KV_SCANS[vtype]
        return r.u(fmt)
    if vtype == _KV_STRING:
        return r.string()
    if vtype == _KV_ARRAY:
        etype = r.u("I")
        count = r.u("Q")
        if count > 1 << 24:
            raise GGUFError("array too large (%d); refusing to read" % count)
        return [_read_value(r, etype) for _ in range(count)]
    raise GGUFError("unknown KV value type %d at offset %d" % (vtype, r.p))


def parse_gguf(data) -> GGUF:
    """Parse a GGUF file (bytes or open binary file object)."""
    if hasattr(data, "read"):
        data = data.read()
    r = _Reader(data)
    if r.take(4) != GGUF_MAGIC:
        raise GGUFError("bad magic (not a GGUF file)")
    version = r.u("I")
    if version not in SUPPORTED_VERSIONS:
        raise GGUFError("unsupported GGUF version %d" % version)
    ntensors = r.u("Q")
    nkv = r.u("Q")
    if ntensors > 1 << 20:
        raise GGUFError("implausible tensor count %d" % ntensors)
    meta: Dict[str, object] = {}
    for _ in range(nkv):
        key = r.string()
        vtype = r.u("I")
        meta[key] = _read_value(r, vtype)
    tensors: List[Tensor] = []
    for _ in range(ntensors):
        name = r.string()
        ndim = r.u("I")
        dims = [r.u("Q") for _ in range(ndim)]
        gtype = r.u("I")
        offset = r.u("Q")
        if gtype not in TYPE_BY_ID:
            raise GGUFError("tensor %r: unsupported ggml type id %d" % (name, gtype))
        tensors.append(Tensor(name, gtype, dims, offset))
    return GGUF(version, meta, tensors)


def parse_path(path) -> GGUF:
    with open(path, "rb") as f:
        return parse_gguf(f)