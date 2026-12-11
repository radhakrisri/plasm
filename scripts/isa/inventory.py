#!/usr/bin/env python3
"""inventory.py - Macro usage inventory for the plasm gfx12 machine-code kernels.

Scans a plasm checkout for NASM macro *definitions* (`%macro NAME ...`) in
`*.asm` / `*.inc` files and counts macro *usages* per kernel family:

  qwen4          kernels/gfx1201/qwen4/**
  qwen4-dflash2  kernels/gfx1201/qwen4-dflash2/**
  qwen4-exl3     kernels/gfx1201/qwen4-exl3/**
  dense          kernels/gfx1201/dense/**
  dflash-fp4     kernels/gfx1201/dflash-fp4/**   (OpenCL/HIP sources: no NASM macros)
  baremetal      baremetal/**
  gfx1201-common kernels/gfx1201/*.{asm,inc} (kfd engine glue, smoke kernels)

A usage is any line whose first non-blank, non-comment token equals the macro
name (NASM invokes macros like instructions; `;` starts a comment).

Usage:
  python3 scripts/isa/inventory.py [--root .] [--format md|json]
                                   [--defs toolchain/rdna4_gfx12.inc ...]

`--defs` restricts the headline table to macros defined in the given file(s)
(repeatable); all other macros found in the tree are still inventoried and
reported under "locally defined macros".
"""
import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

MACRO_DEF_RE = re.compile(r"^\s*%\s*macro\s+([A-Za-z_][A-Za-z0-9_]*)", re.IGNORECASE)
SOURCE_SUFFIXES = {".asm", ".inc"}

FAMILY_ORDER = [
    "qwen4",
    "qwen4-dflash2",
    "qwen4-exl3",
    "dense",
    "dflash-fp4",
    "baremetal",
    "gfx1201-common",
]

# (path prefix parts, family) — longest/most specific first.
FAMILY_RULES = [
    (("kernels", "gfx1201", "qwen4-dflash2"), "qwen4-dflash2"),
    (("kernels", "gfx1201", "qwen4-exl3"), "qwen4-exl3"),
    (("kernels", "gfx1201", "qwen4"), "qwen4"),
    (("kernels", "gfx1201", "dense"), "dense"),
    (("kernels", "gfx1201", "dflash-fp4"), "dflash-fp4"),
    (("baremetal",), "baremetal"),
]


def family_for(rel_path: Path) -> str:
    """Kernel family for a repo-relative path."""
    parts = rel_path.parts
    for prefix, family in FAMILY_RULES:
        if parts[: len(prefix)] == prefix:
            return family
    if parts[:2] == ("kernels", "gfx1201"):
        return "gfx1201-common"
    return "other"


def iter_sources(root: Path):
    for p in sorted(root.rglob("*")):
        if p.suffix.lower() in SOURCE_SUFFIXES and p.is_file():
            yield p


def strip_comment(line: str) -> str:
    idx = line.find(";")
    return line if idx < 0 else line[:idx]


def scan_file(path: Path):
    """Return (defined_macro_names, Counter of used macro names) for one file."""
    defined = set()
    used = defaultdict(int)
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for raw in fh:
            line = strip_comment(raw).strip()
            if not line:
                continue
            m = MACRO_DEF_RE.match(line)
            if m:
                defined.add(m.group(1))
                continue
            token = re.split(r"[\s,]+", line, maxsplit=1)[0]
            if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", token):
                used[token] += 1
    return defined, used


def build_inventory(root: Path | str, used_names=None) -> dict:
    """Build the inventory dict for the checkout at `root`.

    If `used_names` is given (a set), macros outside that set are treated as
    unused regardless of textual usage (test hook).
    """
    root = Path(root)
    macros = {}            # name -> defining file (first definition wins)
    usage = defaultdict(lambda: defaultdict(int))  # name -> family -> count
    for path in iter_sources(root):
        rel = path.relative_to(root)
        defined, used = scan_file(path)
        family = family_for(rel)
        for name in defined:
            macros.setdefault(name, str(rel))
        for name, n in used.items():
            usage[name][family] += n

    def totals_for(name):
        return {f: usage.get(name, {}).get(f, 0) for f in FAMILY_ORDER}

    result = {
        "macros": macros,
        "usage": {name: totals_for(name) for name in macros},
        "family_totals": {
            f: sum(usage.get(n, {}).get(f, 0) for n in macros) for f in FAMILY_ORDER
        },
    }
    if used_names is not None:
        result["unused"] = sorted(n for n in macros if n not in used_names)
    else:
        result["unused"] = sorted(
            n for n in macros if sum(result["usage"][n].values()) == 0
        )
    return result


def to_markdown(inv: dict, defs_files=None) -> str:
    families = [f for f in FAMILY_ORDER if inv["family_totals"].get(f, 0) or f != "other"]
    lines = ["# Macro usage inventory", ""]

    names = sorted(inv["macros"])
    if defs_files:
        defs = {str(Path(f)) for f in defs_files}
        primary = [n for n in names if inv["macros"][n] in defs]
        local = [n for n in names if inv["macros"][n] not in defs]
    else:
        primary, local = names, []

    header = "| macro | " + " | ".join(families) + " | total |"
    sep = "|" + "---|" * (len(families) + 2)

    def row(n):
        cells = [str(inv["usage"][n].get(f, 0)) for f in families]
        return "| `" + n + "` | " + " | ".join(cells) + " | " + str(sum(inv["usage"][n].values())) + " |"

    if primary:
        lines.append("")
        lines.append("## Macros from " + ", ".join(sorted(defs_files or [])))
        lines.append("")
        lines.append(header)
        lines.append(sep)
        lines.extend(row(n) for n in primary)
    lines.append("")
    lines.append("## Unused macros (defined, zero usages)")
    lines.append("")
    if inv["unused"]:
        lines.extend("- `" + n + "` (" + inv["macros"][n] + ")" for n in inv["unused"])
    else:
        lines.append("- (none)")
    if local:
        lines.append("")
        lines.append("## Locally defined macros (outside the toolchain include)")
        lines.append("")
        lines.append(header)
        lines.append(sep)
        lines.extend(row(n) for n in local)
    lines.append("")
    lines.append("## Family totals (macro invocations)")
    lines.append("")
    for f in families:
        lines.append(f"- {f}: {inv['family_totals'][f]}")
    lines.append("")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=".", type=Path, help="plasm checkout root")
    ap.add_argument(
        "--defs",
        action="append",
        default=None,
        help="toolchain include file(s) for the headline table (repeatable)",
    )
    ap.add_argument("--format", choices=["md", "json"], default="md")
    args = ap.parse_args(argv)

    inv = build_inventory(args.root)
    if args.format == "json":
        json.dump(inv, sys.stdout, indent=2, sort_keys=True)
        print()
    else:
        defs = [str(Path(d)) for d in (args.defs or [])]
        # Normalise: macros map stores posix-relative paths; compare on that.
        norm = []
        for d in defs:
            try:
                norm.append(str(Path(d).resolve().relative_to(args.root.resolve())))
            except ValueError:
                norm.append(d)
        sys.stdout.write(to_markdown(inv, norm or None))
    return 0


if __name__ == "__main__":
    sys.exit(main())