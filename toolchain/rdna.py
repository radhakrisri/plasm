#!/usr/bin/env python3
"""rdna.py - RDNA machine-code verifier against LLVM llvm-objdump.

Wraps raw assembled code bytes (or extracts a symbol from an ELF .o) into a
minimal ELF64 AMDGPU object and verifies every instruction decodes cleanly
with llvm-objdump `-d --mcpu=<arch>`. Supported `--arch` values map to their
AMDGPU ELF `e_flags` machine code (see ARCH_EFLAGS): gfx1201 (RDNA4, 0x4E,
default) and gfx1151 (RDNA 3.5, 0x4A).

The objdump binary is resolved in this order:
1. `--objdump` on the command line,
2. the `LLVM_OBJDUMP` environment variable (lets CI use distro LLVM),
3. the ROCm default `/opt/rocm/llvm/bin/llvm-objdump`.
"""
import argparse
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

DEFAULT_OBJDUMP = "/opt/rocm/llvm/bin/llvm-objdump"

# AMDGPU ELF e_flags machine codes (EF_AMDGPU_MACH_AMDGCN_*). The low 16 bits
# of e_flags carry the target machine; llvm-objdump/ld.lld use them to pick the
# default disassembly target. Keep in sync with scripts/isa/encdiff.py.
ARCH_EFLAGS = {
    "gfx1201": 0x4E,  # EF_AMDGPU_MACH_AMDGCN_GFX1201 (RDNA4)
    "gfx1151": 0x4A,  # EF_AMDGPU_MACH_AMDGCN_GFX1151 (RDNA 3.5)
}


def resolve_eflags(arch: str) -> int:
    """Map an --arch string to its AMDGPU ELF e_flags machine code."""
    try:
        return ARCH_EFLAGS[arch]
    except KeyError:
        raise ValueError(
            f"unknown arch {arch!r}; known arches: {', '.join(sorted(ARCH_EFLAGS))}"
        ) from None


def resolve_objdump(cli_value):
    """Pick the objdump binary: CLI flag > $LLVM_OBJDUMP > ROCm default."""
    if cli_value:
        return cli_value
    return os.environ.get("LLVM_OBJDUMP") or DEFAULT_OBJDUMP


def wrap_amdgpu_elf(code: bytes, sym_name: str = "kernel", arch: str = "gfx1201") -> bytes:
    """Build a minimal ELF64 EM_AMDGPU relocatable object containing .text."""
    shstrtab = b"\x00.text\x00.shstrtab\x00.symtab\x00.strtab\x00"
    strtab = b"\x00" + sym_name.encode() + b"\x00"
    # Elf64_Sym: null + kernel symbol at .text+0
    symtab = struct.pack("<IBBHQQ", 0, 0, 0, 0, 0, 0)
    symtab += struct.pack("<IBBHQQ", 1, 0x12, 0, 1, 0, len(code))  # STB_GLOBAL|STT_FUNC

    ehdr_sz = 64
    text_off = ehdr_sz
    shstr_off = text_off + len(code)
    str_off = shstr_off + len(shstrtab)
    sym_off = (str_off + len(strtab) + 7) & ~7
    pad = b"\x00" * (sym_off - (str_off + len(strtab)))
    sh_off = sym_off + len(symtab)

    e_flags = resolve_eflags(arch)
    ehdr = struct.pack(
        "<16sHHIQQQIHHHHHH",
        b"\x7fELF\x02\x01\x01\x40\x02" + b"\x00" * 7,  # ELF64, LE, ELFOSABI_AMDGPU_HSA
        1,          # ET_REL
        224,        # EM_AMDGPU
        1,          # EV_CURRENT
        0, 0, sh_off,
        e_flags,    # EF_AMDGPU_MACH_AMDGCN_* machine code for `arch`
        ehdr_sz, 0, 0, 64, 5, 2,
    )
    shdrs = b"".join([
        struct.pack("<IIQQQQIIQQ", 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
        struct.pack("<IIQQQQIIQQ", 1, 1, 6, 0, text_off, len(code), 0, 0, 4, 0),        # .text
        struct.pack("<IIQQQQIIQQ", 7, 3, 0, 0, shstr_off, len(shstrtab), 0, 0, 1, 0),   # .shstrtab
        struct.pack("<IIQQQQIIQQ", 17, 2, 0, 0, sym_off, len(symtab), 4, 1, 8, 24),     # .symtab
        struct.pack("<IIQQQQIIQQ", 25, 3, 0, 0, str_off, len(strtab), 0, 0, 1, 0),      # .strtab
    ])
    return ehdr + code + shstrtab + strtab + pad + symtab + shdrs


def verify_bin(path: Path, objdump: str, arch: str, skip_desc: int) -> int:
    raw = path.read_bytes()
    code = raw[skip_desc:]
    assert len(code) > 0 and len(code) % 4 == 0, f"bad code length {len(code)}"
    with tempfile.NamedTemporaryFile(suffix=".o", delete=False) as tf:
        tf.write(wrap_amdgpu_elf(code, path.stem, arch))
        tmp = Path(tf.name)
    try:
        out = subprocess.check_output([objdump, "-d", f"--mcpu={arch}", str(tmp)], text=True)
        print(out)
        bad = [ln for ln in out.splitlines() if "invalid" in ln.lower() or "<unknown>" in ln.lower() or "code_end" in ln.lower()]
        if bad:
            print("VERIFY FAIL — invalid/unknown instructions:", file=sys.stderr)
            for ln in bad:
                print("  " + ln, file=sys.stderr)
            return 1
        print(f"RDNA VERIFY PASS: {path.name} ({len(code)} bytes, 0 invalid instructions on {arch})")
        return 0
    finally:
        tmp.unlink(missing_ok=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bin_file", type=Path)
    ap.add_argument("--arch", default="gfx1201")
    ap.add_argument("--objdump", default=None,
                    help="llvm-objdump path (default: $LLVM_OBJDUMP or " + DEFAULT_OBJDUMP + ")")
    ap.add_argument("--skip-desc", type=int, default=64, help="bytes of HSA kernel descriptor to skip")
    args = ap.parse_args()
    sys.exit(verify_bin(args.bin_file, resolve_objdump(args.objdump), args.arch, args.skip_desc))


if __name__ == "__main__":
    main()
