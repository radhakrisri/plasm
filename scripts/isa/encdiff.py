#!/usr/bin/env python3
"""encdiff.py - gfx1201 -> gfx1151 instruction encoding delta tool.

For every NASM macro in the plasm machine-code includes, emit one invocation
with NASM, slice out the raw bytes and disassemble them with
`llvm-objdump -d --mcpu=gfx1201` and `--mcpu=gfx1151`. Each macro is then
classified:

  same      - gfx1151 disassembles the bytes to the same instruction(s)
  different - gfx1151 decodes them, but as different instruction(s)
  absent    - gfx1151 cannot decode them (.long / <unknown> / invalid)

`llvm-mc --mcpu=... -show-encoding` probes (mnemonic level) are also supported
via `probe_mnemonics`.

Run on a host with nasm + ROCm LLVM (e.g. the strix hosts):

  python3 scripts/isa/encdiff.py --root . --inc toolchain/rdna4_gfx12.inc
      [--inc kernels/gfx1201/qwen4-exl3/kernels/exl3_isa.inc ...]
      [--llvm-bin /opt/rocm/llvm/bin] [--format md|json]

Macros flagged COMPOSITE (emit more than one instruction, e.g. barrier or
wave32 reduction helpers) are listed but their bytes are compared as a whole.
"""
import argparse
import json
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

MACRO_RE = re.compile(r"^\s*%\s*macro\s+([A-Za-z_][A-Za-z0-9_]*)\s*(\d*)", re.IGNORECASE)
ENDMACRO_RE = re.compile(r"^\s*%\s*endmacro", re.IGNORECASE)
DD_RE = re.compile(r"^\s*dd\b", re.IGNORECASE)

EF_AMDGPU_MACH_AMDGCN_GFX1201 = 0x4E
EF_AMDGPU_MACH_AMDGCN_GFX1151 = 0x4A


def extract_macros(inc_text: str) -> str:
    """Keep only %define lines and %macro...%endmacro blocks."""
    out, inside = [], False
    for raw in inc_text.splitlines():
        line = raw.split(";", 1)[0].rstrip()
        if re.match(r"^\s*%\s*define\s", line, re.IGNORECASE):
            out.append(raw.rstrip())
            continue
        if MACRO_RE.match(line):
            inside = True
            out.append(raw.rstrip())
            continue
        if ENDMACRO_RE.match(line):
            inside = False
            out.append(raw.rstrip())
            continue
        if inside:
            out.append(raw.rstrip())
    return "\n".join(out) + "\n"


def parse_macros(inc_text: str) -> dict:
    """Parse a NASM include: macro name -> (arity, emitted dword count).

    Dword count counts `dd` lines in the macro body, recursively expanding
    invocations of other macros defined in the same text.
    """
    # First pass: collect definitions.
    defs = {}  # name -> (arity, [body lines])
    cur = None
    for raw in inc_text.splitlines():
        line = raw.split(";", 1)[0]
        m = MACRO_RE.match(line)
        if m:
            cur = (int(m.group(2) or 0), [])
            defs[m.group(1)] = cur
            continue
        if ENDMACRO_RE.match(line):
            cur = None
            continue
        if cur is not None:
            cur[1].append(line)

    lengths = {}

    def dword_count(body):
        total = 0
        for line in body:
            if DD_RE.match(line):
                total += 1
                continue
            token = re.split(r"[\s,]+", line.strip(), maxsplit=1)[0]
            if token in defs and token not in lengths:
                lengths[token] = dword_count(defs[token][1])
            if token in defs:
                total += lengths[token]
        return total

    for name, (arity, body) in defs.items():
        lengths[name] = dword_count(body)
    return {name: (defs[name][0], n) for name, n in lengths.items()}


def parse_mc_encoding(mc_output: str):
    """Parse llvm-mc -show-encoding output -> list of byte ints, or None."""
    m = re.search(r"encoding:\s*\[(.*?)\]", mc_output)
    if not m:
        return None
    return [int(b, 16) for b in m.group(1).split(",")]


def classify_mc(enc_gfx12, enc_gfx11) -> str:
    if enc_gfx11 is None:
        return "absent"
    return "same" if enc_gfx12 == enc_gfx11 else "different"


def _disasm_text(objdump_out: str) -> str:
    """Normalise objdump output to just instruction mnemonics+operands."""
    lines = []
    for line in objdump_out.splitlines():
        line = line.strip()
        if not line or line.startswith("/") or "//" not in line:
            continue
        text = line.split("//", 1)[0].strip()
        if text.startswith(".long") or text.startswith(".4byte"):
            lines.append(text.split()[0])
        else:
            lines.append(text)
    return "\n".join(lines)


def classify_objdump(out_gfx12: str, out_gfx11: str) -> str:
    """Classify a macro's bytes: same / different / partial / absent on gfx11.

    `partial` = a multi-instruction sequence where gfx1151 decodes some
    instructions but not all (e.g. a DPP reduction containing s_wait_dscnt).
    """
    t12 = _disasm_text(out_gfx12)
    t11 = _disasm_text(out_gfx11)
    bad = any(tok in t11 for tok in (".long", ".4byte", "<unknown>", "invalid", "bad"))
    if not t11:
        return "absent"
    if bad:
        valid = [
            ln for ln in t11.splitlines()
            if not any(tok in ln for tok in (".long", ".4byte", "<unknown>"))
        ]
        if valid:
            return "partial"
        return "absent"
    return "same" if t12 == t11 else "different"


def wrap_amdgpu_elf(code: bytes, sym_name: str = "kernel",
                    e_flags: int = EF_AMDGPU_MACH_AMDGCN_GFX1201) -> bytes:
    """Minimal ELF64 EM_AMDGPU relocatable object with .text (like rdna.py)."""
    shstrtab = b"\x00.text\x00.shstrtab\x00.symtab\x00.strtab\x00"
    strtab = b"\x00" + sym_name.encode() + b"\x00"
    symtab = struct.pack("<IBBHQQ", 0, 0, 0, 0, 0, 0)
    symtab += struct.pack("<IBBHQQ", 1, 0x12, 0, 1, 0, len(code))
    ehdr_sz = 64
    text_off = ehdr_sz
    shstr_off = text_off + len(code)
    str_off = shstr_off + len(shstrtab)
    sym_off = (str_off + len(strtab) + 7) & ~7
    pad = b"\x00" * (sym_off - (str_off + len(strtab)))
    sh_off = sym_off + len(symtab)
    ehdr = struct.pack(
        "<16sHHIQQQIHHHHHH",
        b"\x7fELF\x02\x01\x01\x40\x02" + b"\x00" * 7,
        1, 224, 1, 0, 0, sh_off, e_flags, ehdr_sz, 0, 0, 64, 5, 2,
    )
    shdrs = b"".join([
        struct.pack("<IIQQQQIIQQ", 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
        struct.pack("<IIQQQQIIQQ", 1, 1, 6, 0, text_off, len(code), 0, 0, 4, 0),
        struct.pack("<IIQQQQIIQQ", 7, 3, 0, 0, shstr_off, len(shstrtab), 0, 0, 1, 0),
        struct.pack("<IIQQQQIIQQ", 17, 2, 0, 0, sym_off, len(symtab), 4, 1, 8, 24),
        struct.pack("<IIQQQQIIQQ", 25, 3, 0, 0, str_off, len(strtab), 0, 0, 1, 0),
    ])
    return ehdr + code + shstrtab + strtab + pad + symtab + shdrs


# Macros whose default operand 1 is not a legal instantiation (e.g. WMMA needs
# 4-aligned VGPR fragment operands). Re-instantiate with these instead.
DEFAULT_OVERRIDES = {
    "R4_V_WMMA_I32_16X16X16_I8": [16, 280, 272, 272],   # C/D=v16, A=v24, B=v16
    "R4_V_WMMA_F32_16X16X16_FP8_FP8": [16, 280, 272, 272],
}


def gen_nasm_probe(macros: dict, inc_paths=(), overrides=None) -> str:
    """NASM source including the macro definitions and invoking each once."""
    overrides = overrides or DEFAULT_OVERRIDES
    lines = ["bits 64"]
    for inc in inc_paths:
        lines.append(f'%include "{inc}"')
    lines.append("encdiff_probe_lbl:")  # branch macros need a label operand
    for name, (arity, ndwords) in sorted(macros.items()):
        if ndwords == 0 or not name.startswith("R4_"):
            continue
        if name in overrides:
            args = ", ".join(str(a) for a in overrides[name])
        elif arity == 0:
            args = ""
        elif "BRANCH" in name:
            args = "encdiff_probe_lbl"
        else:
            args = ", ".join(["1"] * arity)
        lines.append(f"; MACRO {name}")
        lines.append(f"    {name} {args}".rstrip())
    return "\n".join(lines) + "\n"


def disassemble(code: bytes, objdump: str, cpu: str) -> str:
    with tempfile.NamedTemporaryFile(suffix=".o", delete=False) as tf:
        tf.write(wrap_amdgpu_elf(code, "k"))
        tmp = Path(tf.name)
    try:
        r = subprocess.run(
            [objdump, "-d", f"--mcpu={cpu}", str(tmp)],
            capture_output=True, text=True,
        )
        return r.stdout + r.stderr
    finally:
        tmp.unlink(missing_ok=True)


def run_probe(root: Path, incs, llvm_bin: str, cpus=("gfx1201", "gfx1151")) -> dict:
    nasm = "nasm"
    objdump = str(Path(llvm_bin) / "llvm-objdump")
    macros = {}
    origin = {}
    for inc in incs:
        text = extract_macros((root / inc).read_text())
        for name, spec in parse_macros(text).items():
            macros[name] = spec  # last definition wins (NASM semantics)
            origin[name] = inc

    with tempfile.TemporaryDirectory() as td:
        # Write extracted macro-only copies next to each other so %include works.
        extracted = Path(td) / "macros_extracted.inc"
        extracted.write_text("".join(
            extract_macros((root / inc).read_text()) for inc in incs
        ))
        inc_abs = [str(extracted)]
        probe = Path(td) / "probe.asm"
        probe.write_text(gen_nasm_probe(macros, inc_abs))
        binpath = Path(td) / "probe.bin"
        subprocess.run(
            [nasm, "-f", "bin", "-o", str(binpath), str(probe)],
            check=True, capture_output=True, text=True,
        )
        blob = binpath.read_bytes()

    results = {}
    off = 0
    for name, (arity, ndwords) in sorted(macros.items()):
        if not name.startswith("R4_") or ndwords == 0:
            continue  # not emitted by gen_nasm_probe
        nbytes = ndwords * 4
        code = blob[off:off + nbytes]
        off += nbytes
        if len(code) != nbytes:
            results[name] = {"class": "skip", "origin": origin[name]}
            continue
        outs = {cpu: disassemble(code, objdump, cpu) for cpu in cpus}
        cls = classify_objdump(outs[cpus[0]], outs[cpus[1]])
        results[name] = {
            "class": cls,
            "origin": origin[name],
            "arity": arity,
            "dwords": ndwords,
            "bytes": code.hex(),
            "disasm": {cpu: _disasm_text(outs[cpu]) for cpu in cpus},
        }
    return {"macros": results}


def to_markdown(result: dict) -> str:
    lines = [
        "# gfx1201 -> gfx1151 encoding delta (per macro)",
        "",
        "Method: each macro emitted once by NASM, bytes disassembled with",
        "`llvm-objdump -d --mcpu=gfx1201` vs `--mcpu=gfx1151`.",
        "`same` = identical decode, `different` = decodes as different instruction(s),",
        "`absent` = gfx1151 cannot decode the bytes.",
        "",
        "| macro | class | " + " | ".join(sorted({m['origin'] for m in result['macros'].values()})) + " |",
        "|---|---|---|",
    ]
    origins = sorted({m["origin"] for m in result["macros"].values()})
    for name, m in result["macros"].items():
        cells = " | ".join(name if m.get("origin") == o else "" for o in origins)
        lines.append(f"| `{name}` | **{m['class']}** | {cells} |")
    lines.append("")
    lines.append("## Disassembly detail")
    lines.append("")
    for name, m in result["macros"].items():
        if m["class"] == "skip":
            continue
        lines.append(f"### `{name}` — {m['class']}")
        lines.append("```")
        for cpu, text in m.get("disasm", {}).items():
            lines.append(f"[{cpu}] {text}")
        lines.append("```")
        lines.append("")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=".", type=Path)
    ap.add_argument("--inc", action="append", required=True)
    ap.add_argument("--llvm-bin", default="/opt/rocm/llvm/bin")
    ap.add_argument("--format", choices=["md", "json"], default="md")
    args = ap.parse_args(argv)
    result = run_probe(args.root, args.inc, args.llvm_bin)
    if args.format == "json":
        json.dump(result, sys.stdout, indent=2, sort_keys=True)
        print()
    else:
        sys.stdout.write(to_markdown(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())