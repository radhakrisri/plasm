#!/usr/bin/env python3
"""M2: state/activation buffer plan for the qwen4 host engine.

The 640 MiB state BO layout (GDN state, conv states, KV cache, all
activations, logits) is architecture-neutral: the dims live in
kernels/gfx1201/qwen4/qwen4_consts.inc and the gfx1151 engine reuses them
unchanged.  Rather than copying the .inc (and drifting), this module
PARSES the real file:

  * parse_defines() reads every ``%define NAME value`` (hex, decimal, and
    simple integer arithmetic like ``(4 - 1) * 3`` resolved against earlier
    defines - no eval of arbitrary code);
  * plan_buffers() pairs each state/activation region's offset (from the
    .inc) with a byte size derived from the parsed architecture constants,
    and the plan self-checks that regions are non-overlapping and inside
    the BO.

Sizes are the B=6 (MTP speculative verify) sizings the .inc documents;
B=1 decode uses the same layout, just fewer live elements.
"""
import ast
import re

_DEFINE_RE = re.compile(r"^%define\s+(\w+)\s+(.+?)\s*(?:;.*)?$")

# Region name -> byte-size expression over parsed defines (and constants).
# Mirrors the comments in qwen4_consts.inc; the tests pin them against the
# real file so a sizing drift shows up as a failure, not silent corruption.
_STATE_SIZES = {
    "ST_GDN_STATE": "N_GDN * V_HEADS * D_STATE * D_STATE * 4",
    "ST_GDN_CONV": "N_GDN * 3 * CONV_DIM * 4",
    "ST_PLE_CONV": "PLE_HIST * CONV_DIM * 4",
    "ST_KV_K": "11 * MAX_SEQ * N_HEAD_KV * HEAD_DIM * 4",
    "ST_KV_V": "11 * MAX_SEQ * N_HEAD_KV * HEAD_DIM * 4",
}

_ACT_SIZES = {
    "ACT_RES_HC": "B * HC_DIM * 4",
    "ACT_XN": "B * HC_DIM * 4",
    "ACT_CUR": "B * EMBD * 4",
    "ACT_HC_LO_INJ": "B * 512 * 4",
    "ACT_HC_GATE": "B * HC_DIM * 4",
    "ACT_QKVZ": "B * 12288 * 4",
    "ACT_QKV_CONV": "B * HC_DIM * 4",
    "ACT_BA": "B * 64 * 4",
    "ACT_GDN_OUT": "B * 4096 * 4",
    "ACT_ATTN_QFULL": "B * HC_DIM * 4",
    "ACT_ATTN_Q": "B * 4096 * 4",
    "ACT_ATTN_GATE": "B * 4096 * 4",
    "ACT_ATTN_K": "B * 512 * 4",
    "ACT_ATTN_V": "B * 512 * 4",
    "ACT_ATTN_OUT": "B * 4096 * 4",
    "ACT_BLOCK_OUT": "B * EMBD * 4",
    "ACT_PLE_EMB": "B * EMBD * 4",
    "ACT_PLE_KEY": "B * HC_DIM * 4",
    "ACT_PLE_VAL": "B * EMBD * 4",
    "ACT_PLE_GATED": "B * HC_DIM * 4",
    "ACT_PLE_NORMED": "B * HC_DIM * 4",
    "ACT_ROUTER_LOGITS": "B * 256 * 4",
    "ACT_TOPK_IDS": "B * 8 * 4",
    "ACT_TOPK_W": "B * 8 * 4",
    "ACT_UNIQ_IDS": "48 * 4",
    "ACT_UNIQ_MASK": "48 * 4",
    "ACT_UNIQ_SLOTS": "48 * 4",
    "ACT_EXP_GATE": "B * 8 * 512 * 4",
    "ACT_EXP_UP": "B * 8 * 512 * 4",
    "ACT_MOE_OUT": "B * EMBD * 4",
    "ACT_SHEXP_OUT": "B * EMBD * 4",
    "ACT_SHEXP_GATE": "B * 4 * 4",
    "ACT_SHEXP_G": "B * 512 * 4",
    "ACT_SHEXP_U": "B * 512 * 4",
    # Q8_1 quantized scratch: 40 bytes per 32 elements.
    "ACT_XN_Q8": "B * HC_DIM // 32 * 40",
    "ACT_LO_Q8": "B * 256 // 32 * 40",
    "ACT_CUR_Q8": "B * EMBD // 32 * 40",
    "ACT_MIX_Q8": "B * 4096 // 32 * 40",
    "ACT_SHEXP_G_Q8": "B * 512 // 32 * 40",
    "ACT_EXP_G_Q8": "B * 8 * 512 // 32 * 40",
    # MTP hidden-state scratch.
    "ACT_H_TRUNK": "B * HC_DIM * 4",
    "ACT_H_MTP": "HC_DIM * 4",
    "ACT_MTP_E_Q8": "EMBD // 32 * 40",
    "ACT_MTP_H_Q8": "HC_DIM // 32 * 40",
    "ACT_MTP_EH_Q8": "4 * 4096 // 32 * 40",
    # Logits & argmax.
    "ACT_LOGITS": "B * VOCAB * 4",
    "ACT_ARGMAX_VAL": "B * 2048 * 4",
    "ACT_ARGMAX_IDX": "B * 2048 * 4",
    "ACT_ARGMAX_OUT": "B * 4",
}

BATCH = 6  # the .inc sizes activations for B=6 (MTP verify); B=1 decode reuses it


class Region:
    __slots__ = ("name", "offset", "size")

    def __init__(self, name, offset, size):
        self.name = name
        self.offset = offset
        self.size = size

    def __repr__(self):
        return (f"Region({self.name}, off={self.offset:#x}, "
                f"size={self.size} ({self.size / 2**20:.2f} MiB))")


class BufferPlan:
    def __init__(self, defines, regions, total_size):
        self.defines = defines
        self.regions = regions
        self.total_size = total_size

    def region(self, name):
        for r in self.regions:
            if r.name == name:
                return r
        raise KeyError(name)


def _eval_expr(expr, env):
    """Evaluate simple integer arithmetic: names, ints, + - * // / ( )."""
    tree = ast.parse(expr, mode="eval")

    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, int):
                return node.value
            raise ValueError(f"non-int constant in {expr!r}")
        if isinstance(node, ast.Name):
            if node.id in env:
                return env[node.id]
            raise KeyError(node.id)
        if isinstance(node, ast.BinOp):
            a, b = ev(node.left), ev(node.right)
            if isinstance(node.op, ast.Add):
                return a + b
            if isinstance(node.op, ast.Sub):
                return a - b
            if isinstance(node.op, ast.Mult):
                return a * b
            if isinstance(node.op, ast.FloorDiv):
                return a // b
            if isinstance(node.op, ast.Div):
                return a // b
            raise ValueError(f"operator {type(node.op).__name__} not allowed")
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -ev(node.operand)
        raise ValueError(f"node {type(node).__name__} not allowed in {expr!r}")

    return ev(tree)


def parse_defines(path):
    """Parse ``%define NAME value`` lines; resolve arithmetic against
    already-seen defines.  Returns {name: int}."""
    defines = {}
    with open(path, "r") as f:
        for line in f:
            m = _DEFINE_RE.match(line.rstrip("\n"))
            if not m:
                continue
            name, expr = m.group(1), m.group(2)
            try:
                defines[name] = _eval_expr(expr, defines)
            except (KeyError, ValueError, SyntaxError):
                # Non-numeric or forward-referencing define (e.g. flag
                # presets): skip; the engine only needs integer constants.
                continue
    return defines


def plan_buffers(consts_path):
    """Build the state-BO buffer plan from a qwen4_consts.inc file."""
    d = parse_defines(consts_path)
    env = dict(d)
    env.update({
        "B": BATCH,
        "EMBD": d["Q4_N_EMBD"],
        "HC_DIM": d["Q4_HC_DIM"],
        "VOCAB": d["Q4_N_VOCAB"],
        "MAX_SEQ": d["Q4_MAX_SEQ"],
        "V_HEADS": d["Q4_SSM_N_V_HEADS"],
        "D_STATE": d["Q4_SSM_D_STATE"],
        "CONV_DIM": d["Q4_SSM_CONV_DIM"],
        "N_HEAD_KV": d["Q4_N_HEAD_KV"],
        "HEAD_DIM": d["Q4_HEAD_DIM"],
        "PLE_HIST": d["Q4_PLE_HIST"],
        # 40 layers, every 4th (il%4==3) is full attention -> 30 GDN.
        "N_GDN": d["Q4_N_LAYER"] - d["Q4_N_LAYER"] // 4,
    })

    regions = []
    sizes = {}
    sizes.update(_STATE_SIZES)
    sizes.update(_ACT_SIZES)
    for name, expr in sizes.items():
        if name not in d:
            raise KeyError(f"{name}: offset not found in {consts_path}")
        regions.append(Region(name, d[name], _eval_expr(expr, env)))

    regions.sort(key=lambda r: r.offset)
    total = d["ST_TOTAL_SIZE"]
    prev_end = 0
    for r in regions:
        if r.offset < prev_end:
            raise ValueError(f"plan error: {r.name} overlaps previous region")
        if r.offset + r.size > total:
            raise ValueError(f"plan error: {r.name} past ST_TOTAL_SIZE")
        prev_end = r.offset + r.size
    return BufferPlan(d, regions, total)


DEFAULT_CONSTS = "kernels/gfx1201/qwen4/qwen4_consts.inc"