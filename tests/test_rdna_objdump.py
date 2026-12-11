#!/usr/bin/env python3
"""Unit tests for toolchain/rdna.py objdump resolution (LLVM_OBJDUMP env override)."""
import importlib.util
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
RDNA_PY = REPO_ROOT / "toolchain" / "rdna.py"
DEFAULT_OBJDUMP = "/opt/rocm/llvm/bin/llvm-objdump"


def load_rdna():
    spec = importlib.util.spec_from_file_location("rdna_under_test", RDNA_PY)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def make_stub_objdump(dirpath: Path, name: str, log: Path, output: str, exit_code: int = 0) -> Path:
    stub = dirpath / name
    stub.write_text(
        "#!/bin/sh\n"
        f"printf '%s\\n' \"$@\" > {log}\n"
        f"printf '%s\\n' {output!r} 2>/dev/null || true\n"
        f"cat <<'STUBEOF'\n{output}\nSTUBEOF\n"
        f"exit {exit_code}\n"
    )
    stub.chmod(stub.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return stub


class ResolveObjdumpTest(unittest.TestCase):
    """resolve_objdump(cli_value): CLI wins, then $LLVM_OBJDUMP, then ROCm default."""

    def test_env_var_overrides_default(self):
        rdna = load_rdna()
        env = {"LLVM_OBJDUMP": "/opt/custom/bin/llvm-objdump"}
        with mock.patch.dict(os.environ, env, clear=True):
            self.assertEqual(rdna.resolve_objdump(None), "/opt/custom/bin/llvm-objdump")

    def test_default_when_env_absent(self):
        rdna = load_rdna()
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(rdna.resolve_objdump(None), DEFAULT_OBJDUMP)

    def test_cli_value_wins_over_env(self):
        rdna = load_rdna()
        env = {"LLVM_OBJDUMP": "/opt/custom/bin/llvm-objdump"}
        with mock.patch.dict(os.environ, env, clear=True):
            self.assertEqual(rdna.resolve_objdump("/my/objdump"), "/my/objdump")


class VerifyBinObjdumpInvocationTest(unittest.TestCase):
    """verify_bin must invoke exactly the resolved objdump, and honor its output."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.bin_file = self.root / "fake.bin"
        self.bin_file.write_bytes(b"\x00" * 16)  # 4 instructions, multiple of 4
        self.log = self.root / "objdump-argv.log"

    def _run(self, env_extra=None):
        env = dict(os.environ)
        env.pop("LLVM_OBJDUMP", None)
        if env_extra:
            env.update(env_extra)
        return subprocess.run(
            [sys.executable, str(RDNA_PY), "--skip-desc", "0", str(self.bin_file)],
            capture_output=True, text=True, env=env,
        )

    def test_env_objdump_is_used_and_pass(self):
        stub = make_stub_objdump(
            self.root, "llvm-objdump", self.log,
            "  0: be ef 00 00    s_endpgm",
        )
        r = self._run({"LLVM_OBJDUMP": str(stub)})
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("RDNA VERIFY PASS", r.stdout)
        argv = self.log.read_text().splitlines()
        self.assertEqual(argv[0], "-d")
        self.assertEqual(argv[1], "--mcpu=gfx1201")

    def test_unknown_instruction_from_objdump_fails(self):
        stub = make_stub_objdump(
            self.root, "llvm-objdump", self.log,
            "  0: <unknown>    ???",
        )
        r = self._run({"LLVM_OBJDUMP": str(stub)})
        self.assertEqual(r.returncode, 1)
        self.assertIn("VERIFY FAIL", r.stderr)

    def test_missing_objdump_errors_cleanly(self):
        r = self._run({"LLVM_OBJDUMP": str(self.root / "no-such-objdump")})
        self.assertNotEqual(r.returncode, 0)


class ArchEflagsTest(unittest.TestCase):
    """Pure-python e_flags mapping (runs everywhere, no LLVM needed).

    wrap_amdgpu_elf must stamp the AMDGPU ELF e_flags machine code that matches
    --arch: gfx1201 -> 0x4E (unchanged default), gfx1151 -> 0x4A.
    """

    E_FLAGS_OFFSET = 48  # ELF64: e_ident(16)+type(2)+machine(2)+version(4)+entry(8)+phoff(8)+shoff(8)

    def setUp(self):
        self.rdna = load_rdna()

    def _e_flags(self, arch):
        elf = self.rdna.wrap_amdgpu_elf(b"\x00\x00\x80\xbf" * 2, "k", arch)
        import struct
        return struct.unpack_from("<I", elf, self.E_FLAGS_OFFSET)[0]

    def test_gfx1201_default_eflags(self):
        # Default arch must stay gfx1201 / 0x4E (existing behaviour unchanged).
        self.assertEqual(self.rdna.resolve_eflags("gfx1201"), 0x4E)
        self.assertEqual(self._e_flags("gfx1201"), 0x4E)
        # Omitted arch defaults to gfx1201.
        self.assertEqual(self._e_flags_default(), 0x4E)

    def _e_flags_default(self):
        import struct
        elf = self.rdna.wrap_amdgpu_elf(b"\x00\x00\x80\xbf" * 2, "k")
        return struct.unpack_from("<I", elf, self.E_FLAGS_OFFSET)[0]

    def test_gfx1151_eflags(self):
        self.assertEqual(self.rdna.resolve_eflags("gfx1151"), 0x4A)
        self.assertEqual(self._e_flags("gfx1151"), 0x4A)

    def test_unknown_arch_raises(self):
        with self.assertRaises(ValueError):
            self.rdna.resolve_eflags("gfx999")
        with self.assertRaises(ValueError):
            self.rdna.wrap_amdgpu_elf(b"\x00" * 4, "k", "gfx999")

    def test_machine_is_amdgpu_for_both_arches(self):
        import struct
        for arch in ("gfx1201", "gfx1151"):
            elf = self.rdna.wrap_amdgpu_elf(b"\x00\x00\x80\xbf" * 2, "k", arch)
            self.assertEqual(struct.unpack_from("<H", elf, 18)[0], 224)  # EM_AMDGPU


class VerifyBinArchFlagTest(unittest.TestCase):
    """rdna.py --arch gfx1151 must forward --mcpu=gfx1151 to llvm-objdump."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.bin_file = self.root / "fake.bin"
        self.bin_file.write_bytes(b"\x00" * 16)
        self.log = self.root / "objdump-argv.log"

    def _run_arch(self, arch):
        stub = make_stub_objdump(
            self.root, "llvm-objdump", self.log,
            "  0: be ef 00 00    s_endpgm",
        )
        env = dict(os.environ)
        env.pop("LLVM_OBJDUMP", None)
        env["LLVM_OBJDUMP"] = str(stub)
        return subprocess.run(
            [sys.executable, str(RDNA_PY), "--skip-desc", "0",
             "--arch", arch, str(self.bin_file)],
            capture_output=True, text=True, env=env,
        )

    def test_arch_gfx1151_forwards_mcpu(self):
        r = self._run_arch("gfx1151")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("RDNA VERIFY PASS", r.stdout)
        self.assertIn("gfx1151", r.stdout)
        argv = self.log.read_text().splitlines()
        self.assertIn("--mcpu=gfx1151", argv)

    def test_arch_gfx1201_still_default_path(self):
        r = self._run_arch("gfx1201")
        self.assertEqual(r.returncode, 0, r.stderr)
        argv = self.log.read_text().splitlines()
        self.assertIn("--mcpu=gfx1201", argv)


if __name__ == "__main__":
    unittest.main()