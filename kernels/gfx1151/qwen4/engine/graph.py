"""Dispatch graph derived from the gfx1201 reference (M4, issue #10).

Parses ``kernels/gfx1201/qwen4/main.asm`` line by line and mirrors its
dispatch sites one-for-one for B=1 (single-token decode): order, count,
grid_x, block_x, lds_bytes and barrier per site.  Nothing here is hardcoded
from planning notes — the numbers pinned in
``tests/gfx1151/test_qwen4_engine.py`` are a snapshot of this derivation,
and the counting evidence is recorded in ``experiments/f4h.md`` (E6).

Why derive instead of quoting: the issue #10 note said 1158 dispatches/token
("1 prologue + 30 GDN*28 + 10 attn*30 + 8 PLE + 9 epilogue"), but a
mechanical recount of main.asm gives **1157** — the PLE block is 7 sites
(2x ``run_gemv_bf16`` + 5 ENQ), not 8.  Everything else in the note matches
the source.

Structure of ``qwen4_forward_token`` (main.asm), for il in [0, Q4_N_LAYER):

    prologue    embed + PLE lookup + INIT_HC                ->  1 site
    ple         il==1 only: 2 gemv_bf16 + 5 ENQ             ->  7 sites
    layer_pre   run_hc_mix(260)                             ->  5 sites
    mixer       is_full_attn(il) = (il % 4 == 3)
                (gguf_qwen4.asm:650-656; layer 40 is the MTP path,
                 outside the trunk loop)
      gdn       2x gemv_q4_0 + gemv_q8 + CONV4_SILU + DELTA128   -> 5
      attn      4x gemv_q4_0 + quant_q8_1 + QK_NORM_ROPE
                + GQA_GATE_FAST                                   -> 7
    layer_post  HC_COMBINE + run_hc_mix(260) + MoE block         -> 18
    epilogue    COPY_F32 + run_hc_mix(256) + LM head + 2 argmax  ->  9

    total = 1 + 7 + 40*(5+18) + 30*5 + 10*7 + 9 = 1157

Helper bodies (``run_gemv_*``, ``run_quant_q8_1``, ``run_moe_by_type``,
``run_hc_mix``) are parsed for their kernel kslot, grid shift, block and
LDS, so a geometry change inside a helper is picked up automatically.
``run_moe_by_type`` selects its kernel by *runtime* quant type (four
branches: Q4_K/Q5_K/Q6_K/IQ4_XS); ``expert_type`` picks the branch — the
Q4_K_M model resolves to MOE_Q4K.  A helper body containing ``%if`` is
rejected rather than guessed.
"""

from __future__ import annotations

import argparse
import csv
import re
from collections import namedtuple
from pathlib import Path

from .buffers import DEFAULT_CONSTS, parse_defines

REPO_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_MAIN = REPO_ROOT / "kernels/gfx1201/qwen4/main.asm"
# gfx1151 and gfx1201 share the model architecture constants; buffers.py
# already pins the single source of truth.
DEFAULT_CONSTS = Path(DEFAULT_CONSTS)

#: runtime quant type -> kslot suffix used by run_moe_by_type's four branches
_MOE_TYPE_TO_SLOT = {
    "Q4_K": "MOE_Q4K",
    "Q5_K": "MOE_Q5K",
    "Q6_K": "MOE_Q6K",
    "IQ4_XS": "MOE_IQ4XS",
}

Site = namedtuple(
    "Site", "seq name grid_x block_x lds barrier phase il"
)


class GraphParseError(RuntimeError):
    """main.asm no longer matches the structure this derivation expects."""


# --------------------------------------------------------------------------
# line patterns
# --------------------------------------------------------------------------
_RE_TOP_LABEL = re.compile(r"^([A-Za-z_]\w*):")
_RE_CALL = re.compile(r"^\s*call\s+([A-Za-z_]\w*)")
_RE_ENQ = re.compile(
    r"^\s*ENQ\s+KSLOT_(\w+)\s*,\s*([^,]+?)\s*,\s*([^,]+?)\s*,\s*([^,]+?)\s*,\s*([^,]+?)\s*$"
)
_RE_MOV = re.compile(r"^\s*(mov|lea)\s+([a-z0-9]+)\s*,\s*(.+?)\s*$")
_RE_XOR = re.compile(r"^\s*xor\s+([a-z0-9]+)\s*,\s*([a-z0-9]+)\s*$")
_RE_ADD_KSLOT = re.compile(r"add\s+rdi\s*,\s*KSLOT_(\w+)")
_RE_SHL_EDX = re.compile(r"shl\s+edx\s*,\s*(\d+)")

# calls inside qwen4_forward_token that do NOT dispatch on the GPU
_NON_DISPATCH_CALLS = {
    "kfd_sync",
    "qwen4_embed_token",
    "qwen4_ple_lookup",
    "kfd_enqueue",
}

# 32-bit GP registers we track as geometry operands
_TRACK_REGS = {
    "eax", "ebx", "ecx", "edx", "esi", "edi", "ebp",
    "r8d", "r9d", "r10d", "r11d", "r12d", "r13d", "r14d", "r15d",
    "rax", "rbx", "rcx", "rdx", "rsi", "rdi", "rbp",
    "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15",
}


def _strip_comment(line: str) -> str:
    i = line.find(";")
    return line if i < 0 else line[:i]


class _Regs:
    """Register value tracker with a parent chain (helper bodies read the
    caller's registers, e.g. run_hc_mix's ``mov r15d,ecx``)."""

    __slots__ = ("v", "parent")

    def __init__(self, parent=None):
        self.v = {}
        self.parent = parent

    def set(self, reg, val):
        self.v[reg] = val

    def get(self, reg):
        if reg in self.v:
            return self.v[reg]
        if self.parent is not None:
            return self.parent.get(reg)
        return None


def _resolve(tok, env, regs, depth=0, seen=frozenset()):
    """Resolve an operand token to an int: immediate, register chain,
    %define, or integer arithmetic over defines."""
    if isinstance(tok, int):
        return tok
    tok = tok.strip()
    if depth > 16:
        raise GraphParseError(f"register chain too deep: {tok!r}")
    if re.fullmatch(r"[+-]?(0[xX][0-9a-fA-F]+|\d+)", tok):
        return int(tok, 0)
    v = regs.get(tok)
    if v is not None:
        if tok in seen:
            # mutual copies (e.g. run_hc_mix's mov r15d,ecx / mov ecx,r15d):
            # fall back to the parent scope's value for this register.
            if regs.parent is not None and regs.parent.get(tok) is not None:
                return _resolve(regs.parent.get(tok), env, regs.parent,
                                depth + 1, seen | {tok})
            raise GraphParseError(f"register cycle at {tok!r}")
        return _resolve(v, env, regs, depth + 1, seen | {tok})
    if tok in env:
        return env[tok]
    # integer arithmetic (nasm '/' on integers truncates -> use '//')
    expr = re.sub(r"[^0-9a-zA-Z_+\-*/%() ]", "", tok)
    names = set(re.findall(r"[A-Za-z_]\w*", expr))
    if not names <= set(env):
        raise GraphParseError(f"cannot resolve operand {tok!r}")
    try:
        return int(eval(expr.replace("/", "//"), {"__builtins__": {}}, dict(env)))
    except Exception as exc:  # noqa: BLE001 - re-raised as GraphParseError
        raise GraphParseError(f"cannot resolve operand {tok!r}: {exc}") from exc


# --------------------------------------------------------------------------
# helper-body parsing
# --------------------------------------------------------------------------
class _Helper:
    __slots__ = ("name", "kslot", "grid_shift", "block_x", "lds", "body")

    def __init__(self, name, kslot, grid_shift, block_x, lds, body):
        self.name = name
        self.kslot = kslot
        self.grid_shift = grid_shift  # None => grid passed through in edx
        self.block_x = block_x
        self.lds = lds
        self.body = body


def _extract_body(lines, name, path):
    """Return the instruction lines of top-level label ``name:``."""
    try:
        i = next(k for k, l in enumerate(lines)
                 if _RE_TOP_LABEL.match(l) and _RE_TOP_LABEL.match(l).group(1) == name)
    except StopIteration:
        raise GraphParseError(f"{path}: helper {name!r} not found") from None
    j = i + 1
    while j < len(lines):
        s = _strip_comment(lines[j]).strip()
        m = _RE_TOP_LABEL.match(s)
        if m or s.startswith("; Helper") or s.startswith("; ==="):
            break
        j += 1
    else:
        raise GraphParseError(f"{path}: helper {name!r} has no terminator")
    return lines[i + 1:j]


def _parse_helper(lines, name, expert_type, path):
    body = _extract_body(lines, name, path)
    if any("%if" in l for l in body):
        raise GraphParseError(
            f"{path}: helper {name!r} contains %if — refusing to guess "
            "which branch the B=1 trunk takes"
        )
    slots = _RE_ADD_KSLOT.findall("\n".join(body))
    if name == "run_hc_mix":
        # composite helper: 3 ENQ + 2 run_gemv_q8 calls, expanded by _scan;
        # no single kslot/geometry of its own.
        return _Helper(name, None, None, 0, 0, body)
    if name == "run_moe_by_type":
        # four runtime-quant-type branches; pick via expert_type
        want = _MOE_TYPE_TO_SLOT.get(expert_type)
        if want is None or want not in slots:
            raise GraphParseError(
                f"{path}: run_moe_by_type branches {slots} do not contain "
                f"expert type {expert_type!r}"
            )
        kslot = want
    else:
        if len(slots) != 1:
            raise GraphParseError(
                f"{path}: helper {name!r} expected exactly one kslot, got {slots}"
            )
        kslot = slots[0]
    m = _RE_SHL_EDX.search("\n".join(body))
    grid_shift = int(m.group(1)) if m else None
    text = "\n".join(body)
    if not re.search(r"mov\s+ecx\s*,\s*32\b", text):
        raise GraphParseError(f"{path}: helper {name!r}: block_x != 32?")
    if not re.search(r"xor\s+r8d\s*,\s*r8d", text):
        raise GraphParseError(f"{path}: helper {name!r}: lds != 0?")
    return _Helper(name, kslot, grid_shift, 32, 0, body)


# --------------------------------------------------------------------------
# region walking
# --------------------------------------------------------------------------
def _find_after(lines, pattern, start, path, what):
    rx = re.compile(pattern)
    for k in range(start, len(lines)):
        if rx.match(_strip_comment(lines[k]).strip()):
            return k
    raise GraphParseError(f"{path}: cannot find {what} after line {start}")


def _scan(body, helpers, env, regs, phase, il, out, path):
    """Walk one region (or helper body), appending Sites to *out*.

    Invariant checked at the end: every ENQ line and every ``call run_*``
    line produces exactly one site, except run_hc_mix which expands to 5.
    """
    n_enq = n_call = n_hc = 0
    for raw in body:
        line = _strip_comment(raw)
        s = line.strip()
        if not s:
            continue

        m = _RE_MOV.match(s)
        if m and m.group(2) in _TRACK_REGS and not m.group(3).lstrip().startswith("["):
            # eager resolution: by the time a dispatch reads the register,
            # every relevant copy has a concrete value (breaks mutual-copy
            # cycles like run_hc_mix's mov r15d,ecx / mov ecx,r15d).
            src = m.group(3).strip()
            try:
                val = _resolve(src, env, regs)
            except GraphParseError:
                val = src  # defer; resolved at use time via the chain
            regs.set(m.group(2), val)
            continue
        m = _RE_XOR.match(s)
        if m and m.group(1) in _TRACK_REGS and m.group(2) == m.group(1):
            regs.set(m.group(1), "0")
            continue

        m = _RE_ENQ.match(s)
        if m:
            n_enq += 1
            kslot, g, b, l, bar = m.groups()
            out.append(Site(
                seq=len(out),
                name=kslot,
                grid_x=_resolve(g, env, regs),
                block_x=_resolve(b, env, regs),
                lds=_resolve(l, env, regs),
                barrier=_resolve(bar, env, regs),
                phase=phase,
                il=il,
            ))
            continue

        m = _RE_CALL.match(s)
        if m:
            fn = m.group(1)
            if fn in _NON_DISPATCH_CALLS:
                continue
            if not fn.startswith("run_"):
                raise GraphParseError(f"{path}: unknown call {fn!r} in {phase}")
            if fn not in helpers:
                raise GraphParseError(f"{path}: no parser for helper {fn!r}")
            h = helpers[fn]
            n_call += 1
            if fn == "run_hc_mix":
                # expand the 5-site hyper-connection mix inline
                sub = _Regs(regs)
                before = len(out)
                _scan(h.body, helpers, env, sub, phase, il, out, path)
                if len(out) - before != 5:
                    raise GraphParseError(
                        f"{path}: run_hc_mix expanded to {len(out) - before} "
                        "sites, expected 5"
                    )
                n_hc += 1
                continue
            if h.grid_shift is None:
                grid = _resolve(_req(regs, "edx", path), env, regs)
            else:
                m_val = _resolve(_req(regs, "ecx", path), env, regs)
                grid = m_val << h.grid_shift
            barrier = _resolve(_req(regs, "r9d", path), env, regs)
            out.append(Site(
                seq=len(out),
                name=h.kslot,
                grid_x=grid,
                block_x=h.block_x,
                lds=h.lds,
                barrier=barrier,
                phase=phase,
                il=il,
            ))
            continue
        # anything else: ignore (loads, leas, jumps, ALLOC_KA, ...)

    return n_enq, n_call, n_hc


def _req(regs, name, path):
    v = regs.get(name)
    if v is None:
        raise GraphParseError(f"{path}: register {name} not set before dispatch")
    return v


# --------------------------------------------------------------------------
# graph construction
# --------------------------------------------------------------------------
def build_graph(consts_path=DEFAULT_CONSTS, main_path=DEFAULT_MAIN,
                expert_type="Q4_K"):
    """Return the per-token dispatch graph as a list of :class:`Site`."""
    consts_path = Path(consts_path)
    main_path = Path(main_path)
    env = dict(parse_defines(consts_path))
    lines = main_path.read_text().splitlines()

    helper_names = [
        "run_quant_q8_1", "run_gemv_q8", "run_gemv_f32", "run_gemv_bf16",
        "run_gemv_q4_0", "run_moe_by_type", "run_hc_mix",
    ]
    helpers = {n: _parse_helper(lines, n, expert_type, main_path)
               for n in helper_names}

    n_layer = env["Q4_N_LAYER"]

    # --- anchors (monotonic; each must exist after the previous) ----------
    f0 = _find_after(lines, r"qwen4_forward_token:", 0, main_path,
                     "qwen4_forward_token")
    ll = _find_after(lines, r"\.layer_loop:", f0, main_path, ".layer_loop")
    pg = _find_after(lines, r"cmp\s+r14d\s*,\s*1\b", ll, main_path, "cmp r14d,1")
    pj = _find_after(lines, r"jne\s+\.skip_ple\b", pg, main_path, "jne .skip_ple")
    sp = _find_after(lines, r"\.skip_ple:", pj, main_path, ".skip_ple")
    fc = _find_after(lines, r"cmp\s+dword\s+\[r15\+Q4Layer\.is_full_attn\]",
                     sp, main_path, "is_full_attn cmp")
    fj = _find_after(lines, r"jne\s+\.do_full_attn\b", fc, main_path,
                     "jne .do_full_attn")
    dfa = _find_after(lines, r"\.do_full_attn:", fj, main_path, ".do_full_attn")
    jam = _find_after(lines, r"jmp\s+\.after_mixer\b", fj, main_path,
                      "jmp .after_mixer")
    am = _find_after(lines, r"\.after_mixer:", jam, main_path, ".after_mixer")
    jb = _find_after(lines, r"jb\s+\.layer_loop\b", am, main_path,
                     "jb .layer_loop")
    sy = _find_after(lines, r"call\s+kfd_sync\b", jb, main_path, "call kfd_sync")

    sites = []

    def scan(body, phase, il, parent_regs=None):
        regs = _Regs(parent_regs)
        before = len(sites)
        n_enq, n_call, n_hc = _scan(body, helpers, env, regs, phase, il,
                                    sites, main_path)
        # independent invariant: dispatch lines + 4 extra per run_hc_mix
        # expansion (1 call site -> 5 sites)
        n_dispatch_lines = n_enq + n_call
        expected = n_dispatch_lines + 4 * n_hc
        got = len(sites) - before
        if got != expected:
            raise GraphParseError(
                f"{main_path}: {phase} region produced {got} sites from "
                f"{n_dispatch_lines} dispatch lines (+{n_hc} run_hc_mix), "
                f"expected {expected}"
            )

    scan(lines[f0 + 1:ll], "prologue", -1)
    scan(lines[pj + 1:sp], "ple", 1)
    for il in range(n_layer):
        scan(lines[sp + 1:fc], "layer_pre", il)
        if il % 4 == 3:
            scan(lines[dfa + 1:am], "attn", il)
        else:
            scan(lines[fj + 1:jam], "gdn", il)
        scan(lines[am + 1:jb], "layer_post", il)
    scan(lines[jb + 1:sy], "epilogue", -1)

    # renumber seq (helper expansion appended in place; seq already correct
    # because _scan used len(out) — but make the invariant explicit)
    for i, s in enumerate(sites):
        if s.seq != i:
            raise GraphParseError(f"{main_path}: seq out of order at {i}")
    return sites


# --------------------------------------------------------------------------
# CSV + CLI
# --------------------------------------------------------------------------
_CSV_FIELDS = ["seq", "name", "grid_x", "block_x", "lds", "barrier",
               "phase", "il"]


def write_csv(sites, path):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(_CSV_FIELDS)
        for s in sites:
            w.writerow([getattr(s, k) for k in _CSV_FIELDS])


def read_csv(path):
    out = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            out.append(Site(
                seq=int(row["seq"]), name=row["name"],
                grid_x=int(row["grid_x"]), block_x=int(row["block_x"]),
                lds=int(row["lds"]), barrier=int(row["barrier"]),
                phase=row["phase"], il=int(row["il"]),
            ))
    return out


# Binary graph format consumed by kernels/gfx1151/qwen4/stub_runner.c:
#   u32 magic ('F4H1' = 0x46344831), u32 n_sites,
#   n_sites x {u32 grid_x, u32 block_x, u32 lds, u32 barrier}  (little-endian)
GRAPH_MAGIC = 0x46344831


def write_bin(sites, path):
    import struct
    with open(path, "wb") as f:
        f.write(struct.pack("<II", GRAPH_MAGIC, len(sites)))
        for s in sites:
            f.write(struct.pack("<IIII", s.grid_x, s.block_x,
                                s.lds, s.barrier))


def read_bin(path):
    import struct
    with open(path, "rb") as f:
        data = f.read()
    magic, n = struct.unpack_from("<II", data, 0)
    if magic != GRAPH_MAGIC:
        raise GraphParseError(f"bad graph magic {magic:#x} in {path}")
    if len(data) != 8 + n * 16:
        raise GraphParseError(f"truncated graph {path}: {len(data)} bytes")
    out = []
    for i in range(n):
        grid_x, block_x, lds, barrier = struct.unpack_from("<IIII", data,
                                                           8 + i * 16)
        out.append(Site(seq=i, name="", grid_x=grid_x, block_x=block_x,
                        lds=lds, barrier=barrier, phase="", il=-1))
    return out


def summarize(sites):
    from collections import Counter
    phases = Counter(s.phase for s in sites)
    layers = Counter(s.il for s in sites if s.il >= 0)
    return {
        "total": len(sites),
        "phases": dict(phases),
        "layers": layers,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--main", default=str(DEFAULT_MAIN))
    ap.add_argument("--consts", default=str(DEFAULT_CONSTS))
    ap.add_argument("--expert-type", default="Q4_K",
                    choices=sorted(_MOE_TYPE_TO_SLOT))
    ap.add_argument("--csv", default=None, help="write the graph to a CSV")
    ap.add_argument("--bin", default=None,
                    help="write the graph in the stub_runner binary format")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    sites = build_graph(args.consts, args.main, args.expert_type)
    if args.csv:
        write_csv(sites, args.csv)
    if args.bin:
        write_bin(sites, args.bin)
    if not args.quiet:
        info = summarize(sites)
        print(f"total dispatches/token: {info['total']}")
        for ph in ("prologue", "ple", "layer_pre", "gdn", "attn",
                   "layer_post", "epilogue"):
            print(f"  {ph:11s} {info['phases'].get(ph, 0)}")
        l0 = info["layers"].get(0)
        l1 = info["layers"].get(1)
        l3 = info["layers"].get(3)
        print(f"  layer 0 (gdn): {l0}  layer 1 (gdn+ple): {l1}  "
              f"layer 3 (attn): {l3}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())