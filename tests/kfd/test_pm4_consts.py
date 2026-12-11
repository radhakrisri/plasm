#!/usr/bin/env python3
"""Guards for the gfx1151 PM4 constants and the runtime-sizing rule.

Two things this pins down, both of which cost a day of GPU debugging in S2
(docs/gfx1151/kfd-bringup.md):

1. **The ACQUIRE_MEM GCR value must be a gfx11 (soc15) encoding.**  The S2
   prototype inherited the gfx1201 (RDNA4) pair `PM4_GCR_BAR_GFX12` /
   `PM4_GCR_SYS_GFX12` from kernels/gfx1201.  The gfx11 value is the one the
   kernel driver emits for a memsync on gfx11, transcribed here from
   `drivers/gpu/drm/amd/amdgpu/gfx_v11_0.c:gfx_v11_0_emit_mem_sync()` with the
   field bits from `drivers/gpu/drm/amd/amdgpu/nvd.h`.

2. **The queue sizes must come from the KFD topology, not from literals.**
   `AMDKFD_IOC_CREATE_QUEUE` needs `ctl_stack_size` to match sysfs exactly and
   the CWSR mapping to be exactly `ALIGN(cwsr_size + debug_memory_size, 4096)`;
   S2 hard-coded both for one chip.  kfd.asm may not contain those numbers.

Stdlib only, no GPU.
"""
import re
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
GFX1151_DIR = REPO_ROOT / "kernels" / "gfx1151"
CONSTS = GFX1151_DIR / "kfd_consts.inc"
DRIVER_ASM = GFX1151_DIR / "kfd.asm"

# drivers/gpu/drm/amd/amdgpu/nvd.h — ACQUIRE_MEM GCR_CNTL field bits.
ACQUIRE_GCR_FIELDS = {
    "GLI_INV": 1 << 0,
    "GLM_WB": 1 << 4,
    "GLM_INV": 1 << 5,
    "GLK_INV": 1 << 7,
    "GLV_INV": 1 << 8,
    "GL1_INV": 1 << 9,
    "GL2_INV": 1 << 14,
    "GL2_WB": 1 << 15,
}

# gfx_v11_0.c:gfx_v11_0_emit_mem_sync() OR-s exactly these eight fields.
GFX11_ACQUIRE_GCR = sum(ACQUIRE_GCR_FIELDS.values())  # 0x0000C3B1


def defines(path: Path) -> dict:
    """`%define NAME value` lines -> {NAME: value-text}."""
    out = {}
    for line in path.read_text().splitlines():
        m = re.match(r"\s*%define\s+(\w+)\s+(.+?)\s*(?:;.*)?$", line)
        if m:
            out[m.group(1)] = m.group(2)
    return out


class AcquireGcrTest(unittest.TestCase):
    def setUp(self):
        self.defines = defines(CONSTS)

    def test_gfx11_acquire_gcr_matches_gfx_v11_0_emit_mem_sync(self):
        self.assertIn("PM4_GCR_ACQ_GFX11", self.defines,
                      "kfd_consts.inc must define the gfx11 acquire GCR value")
        got = int(self.defines["PM4_GCR_ACQ_GFX11"], 0)
        self.assertEqual(
            got, GFX11_ACQUIRE_GCR,
            "PM4_GCR_ACQ_GFX11 must equal GLI|GLM_WB|GLM_INV|GLK_INV|GLV_INV|"
            "GL1_INV|GL2_INV|GL2_WB (gfx_v11_0_emit_mem_sync)")

    def test_no_gfx12_gcr_values_left_in_gfx1151(self):
        for name in ("PM4_GCR_BAR_GFX12", "PM4_GCR_SYS_GFX12"):
            self.assertNotIn(name, self.defines,
                             f"{name} is a gfx12 (RDNA4) encoding; gfx1151 must not use it")
        text = DRIVER_ASM.read_text()
        for name in ("PM4_GCR_BAR_GFX12", "PM4_GCR_SYS_GFX12"):
            self.assertNotIn(name, text)

    def test_driver_asm_uses_the_gfx11_gcr_at_every_acquire_site(self):
        text = DRIVER_ASM.read_text()
        self.assertIn("PM4_GCR_ACQ_GFX11", text)
        self.assertNotIn("PM4_GCR_", text.replace("PM4_GCR_ACQ_GFX11", ""))


class RuntimeSizingTest(unittest.TestCase):
    """No hard-coded gfx1151 queue sizes in the driver."""

    def setUp(self):
        self.text = DRIVER_ASM.read_text()

    def test_no_hard_coded_cwsr_or_ctl_stack_numbers(self):
        for literal in ("19185664", "19226624", "40960"):
            self.assertNotIn(literal, self.text,
                             f"{literal} must be derived from the KFD topology, "
                             "not hard-coded (see scripts/kfd/kfd_topology.py)")

    def test_sizes_are_read_from_sysfs_properties(self):
        for key in ("cwsr_size", "ctl_stack_size", "simd_count", "simd_per_cu",
                    "max_waves_per_simd", "num_xcc"):
            self.assertIn(key, self.text,
                          f"kfd.asm must read the '{key}' topology property")

    def test_target_version_is_a_named_constant_not_a_literal(self):
        self.assertEqual(defines(CONSTS).get("GFX_TARGET_GFX1151"), "110501")
        self.assertNotIn("110501", self.text,
                         "kfd.asm must use GFX_TARGET_GFX1151 / PLASM_KFD_GFX_TARGET")


class SmokeModesTest(unittest.TestCase):
    """The smoke must cover the paths S2 left untested."""

    def setUp(self):
        self.text = (GFX1151_DIR / "kfd_smoke.asm").read_text()

    def test_multi_and_long_modes_exist(self):
        for mode in ("multi", "long"):
            self.assertIn(mode, self.text)

    def test_long_mode_covers_at_least_200_dispatches_by_default(self):
        # nasm spelling is "%define NAME 256" ("NAME equ 256" is the MASM one)
        m = re.search(r"(?:%define\s+SMOKE_LONG_DEFAULT_DISPS|"
                      r"SMOKE_LONG_DEFAULT_DISPS\s+equ)[ \t]+(\d+)", self.text)
        self.assertIsNotNone(m, "kfd_smoke.asm must define SMOKE_LONG_DEFAULT_DISPS")
        self.assertGreaterEqual(int(m.group(1)), 200)

    def test_every_dispatch_output_is_verified(self):
        self.assertIn("verify", self.text.lower())


if __name__ == "__main__":
    unittest.main()