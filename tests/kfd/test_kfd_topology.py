#!/usr/bin/env python3
"""Unit tests for scripts/kfd/kfd_topology.py — the reference implementation
of the KFD topology sizing rules that kernels/gfx1151/kfd.asm implements in
assembly.

The rules matter because AMDKFD_IOC_CREATE_QUEUE rejects a compute queue whose
`ctl_stack_size` is not *exactly* the topology value and whose CWSR mapping is
not *exactly* `ALIGN((cwsr_size + debug_memory_size) * num_xcc, PAGE_SIZE)`
(drivers/gpu/drm/amd/amdkfd/kfd_queue.c: kfd_queue_acquire_buffers()).
`debug_memory_size` is not exposed in sysfs, so it has to be derived from the
CU/wave counts — that derivation is what these tests pin down, plus the node
selection rule, so both strix hosts and a future APU with different sizes work
without recompiling.

Fixtures are synthetic except STRIX_NODE1, which is the verbatim
/sys/class/kfd/kfd/topology/nodes/1/properties of the development host
(gfx1151 / Strix Halo, kernel 7.0.0-48). Stdlib only.
"""
import io
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "kfd"))

import kfd_topology as kt  # noqa: E402

# Verbatim /sys/class/kfd/kfd/topology/nodes/1/properties on the gfx1151 host.
STRIX_NODE1 = """\
cpu_cores_count 0
simd_count 80
mem_banks_count 1
caches_count 86
io_links_count 1
p2p_links_count 0
cpu_core_id_base 0
simd_id_base 2147487744
max_waves_per_simd 16
lds_size_in_kb 64
gds_size_in_kb 0
num_gws 64
wave_front_size 32
array_count 4
simd_arrays_per_engine 2
cu_per_simd_array 10
simd_per_cu 2
max_slots_scratch_cu 32
gfx_target_version 110501
vendor_id 4098
device_id 5510
location_id 50176
domain 0
drm_render_minor 128
hive_id 0
num_sdma_engines 1
num_sdma_xgmi_engines 0
num_sdma_queues_per_engine 6
num_cp_queues 8
cwsr_size 19185664
ctl_stack_size 16384
max_engine_clk_fcompute 2900
local_mem_size 0
fw_version 34
capability 671326848
capability2 0
debug_prop 1495
sdma_fw_version 18
unique_id 0
num_xcc 1
max_engine_clk_ccompute 5187
"""

# Verbatim node 0 of the same host: the CPU "node", every GPU field zero.
STRIX_NODE0_CPU = """\
cpu_cores_count 32
simd_count 0
mem_banks_count 1
caches_count 0
io_links_count 1
p2p_links_count 0
cpu_core_id_base 0
simd_id_base 0
max_waves_per_simd 0
lds_size_in_kb 0
gds_size_in_kb 0
num_gws 0
wave_front_size 0
array_count 0
simd_arrays_per_engine 0
cu_per_simd_array 0
simd_per_cu 0
max_slots_scratch_cu 0
gfx_target_version 0
vendor_id 0
device_id 0
location_id 0
domain 0
drm_render_minor 0
hive_id 0
num_sdma_engines 0
num_sdma_xgmi_engines 0
num_sdma_queues_per_engine 0
num_cp_queues 0
cwsr_size 0
ctl_stack_size 0
max_engine_clk_ccompute 5187
"""


def synth_node(gfx_version=110501, simd_count=80, simd_per_cu=2,
               max_waves=16, cwsr_size=19185664, ctl_stack_size=16384,
               drm_minor=128, num_xcc=1):
    """A minimal but complete GPU node (only the keys the sizing rules need)."""
    return (
        f"gfx_target_version {gfx_version}\n"
        f"drm_render_minor {drm_minor}\n"
        f"simd_count {simd_count}\n"
        f"simd_per_cu {simd_per_cu}\n"
        f"max_waves_per_simd {max_waves}\n"
        f"cwsr_size {cwsr_size}\n"
        f"ctl_stack_size {ctl_stack_size}\n"
        f"num_xcc {num_xcc}\n"
    )


class ParsePropertiesTest(unittest.TestCase):
    def test_parses_key_value_lines(self):
        props = kt.parse_properties(STRIX_NODE1)
        self.assertEqual(props["gfx_target_version"], "110501")
        self.assertEqual(props["cwsr_size"], "19185664")
        self.assertEqual(props["ctl_stack_size"], "16384")
        self.assertEqual(props["num_xcc"], "1")

    def test_ignores_blank_lines_and_trailing_space(self):
        props = kt.parse_properties("\n\n  cwsr_size 19185664  \n\n")
        self.assertEqual(props["cwsr_size"], "19185664")

    def test_cpu_node_has_no_gpu_fields(self):
        props = kt.parse_properties(STRIX_NODE0_CPU)
        self.assertEqual(kt.gfx_target_version(props), 0)
        self.assertFalse(kt.is_gpu_node(props))


class SizingRulesTest(unittest.TestCase):
    """The gfx1151 numbers S2 derived by hand must come out of the formulas."""

    def setUp(self):
        self.props = kt.parse_properties(STRIX_NODE1)

    def test_cu_count(self):
        self.assertEqual(kt.cu_count(self.props), 40)

    def test_wave_count(self):
        # cu_num * simd_per_cu * max_waves_per_simd = 40 * 2 * 16
        self.assertEqual(kt.wave_count(self.props), 1280)

    def test_debug_memory_size_is_not_in_sysfs_and_is_derived(self):
        self.assertNotIn("debug_memory_size", self.props)
        # ALIGN(wave_num * 32, 64) = 1280 * 32 = 40960
        self.assertEqual(kt.debug_memory_size(self.props), 40960)

    def test_ctl_stack_formula_matches_sysfs(self):
        # ctl_stack_size = ALIGN(cu_num + wave_num * 12 + 8, PAGE_SIZE)
        self.assertEqual(kt.ctl_stack_from_waves(self.props), 16384)
        self.assertEqual(kt.ctl_stack_from_waves(self.props),
                         kt.ctl_stack_size(self.props))

    def test_cwsr_alloc_size_is_the_exact_create_queue_requirement(self):
        # 19185664 + 40960 = 19226624 (the S2 magic constant, now derived)
        self.assertEqual(kt.cwsr_alloc_size(self.props), 19226624)

    def test_queue_sizes_bundle(self):
        sizes = kt.queue_sizes(self.props)
        self.assertEqual(sizes["gfx_target_version"], 110501)
        self.assertEqual(sizes["cwsr_size"], 19185664)
        self.assertEqual(sizes["ctl_stack_size"], 16384)
        self.assertEqual(sizes["cu_count"], 40)
        self.assertEqual(sizes["wave_count"], 1280)
        self.assertEqual(sizes["debug_memory_size"], 40960)
        self.assertEqual(sizes["cwsr_alloc_size"], 19226624)
        self.assertEqual(sizes["num_xcc"], 1)


class FutureApuTest(unittest.TestCase):
    """A different APU must produce different sizes — no gfx1151 constants."""

    def test_different_cwsr_and_wave_counts(self):
        props = kt.parse_properties(synth_node(
            gfx_version=120000, simd_count=64, simd_per_cu=2, max_waves=8,
            cwsr_size=8388608, ctl_stack_size=8192))
        self.assertEqual(kt.cu_count(props), 32)
        self.assertEqual(kt.wave_count(props), 512)          # 32*2*8
        self.assertEqual(kt.debug_memory_size(props), 16384)  # 512*32
        self.assertEqual(kt.cwsr_alloc_size(props), 8404992)  # 8388608+16384

    def test_num_xcc_scales_the_allocation(self):
        one = kt.parse_properties(synth_node(num_xcc=1))
        two = kt.parse_properties(synth_node(num_xcc=2))
        self.assertEqual(kt.cwsr_alloc_size(one), 19226624)
        self.assertEqual(kt.cwsr_alloc_size(two), 2 * 19226624)

    def test_wave32_and_wave64_hosts(self):
        w32 = kt.parse_properties(synth_node(max_waves=16))
        w64 = kt.parse_properties(synth_node(max_waves=32))
        self.assertEqual(kt.debug_memory_size(w64),
                         2 * kt.debug_memory_size(w32))


class ErrorHandlingTest(unittest.TestCase):
    def test_missing_required_key_raises(self):
        props = kt.parse_properties(synth_node())
        del props["cwsr_size"]
        with self.assertRaises(kt.TopologyError):
            kt.queue_sizes(props)

    def test_zero_cwsr_size_raises(self):
        props = kt.parse_properties(synth_node(cwsr_size=0))
        with self.assertRaises(kt.TopologyError):
            kt.queue_sizes(props)

    def test_zero_simd_per_cu_raises_instead_of_dividing_by_zero(self):
        props = kt.parse_properties(synth_node(simd_per_cu=0))
        with self.assertRaises(kt.TopologyError):
            kt.cu_count(props)


class SelectNodeTest(unittest.TestCase):
    def nodes(self):
        return [
            ("0", kt.parse_properties(STRIX_NODE0_CPU)),
            ("1", kt.parse_properties(STRIX_NODE1)),
        ]

    def test_prefers_the_requested_gfx_target_version(self):
        name, props = kt.select_node(self.nodes(), target=kt.GFX_TARGET_GFX1151)
        self.assertEqual(name, "1")
        self.assertEqual(kt.gfx_target_version(props), kt.GFX_TARGET_GFX1151)

    def test_skips_cpu_node_when_nothing_matches(self):
        name, _props = kt.select_node(self.nodes(), target=999999)
        self.assertEqual(name, "1", "CPU node (gfx_target_version 0) must be skipped")

    def test_no_gpu_node_at_all_raises(self):
        with self.assertRaises(kt.TopologyError):
            kt.select_node([("0", kt.parse_properties(STRIX_NODE0_CPU))])

    def test_honours_an_explicit_other_target(self):
        other = kt.parse_properties(synth_node(gfx_version=120000))
        name, props = kt.select_node([("0", other)], target=120000)
        self.assertEqual(kt.gfx_target_version(props), 120000)


class CliTest(unittest.TestCase):
    """`python3 scripts/kfd/kfd_topology.py` is what a human/CI runs on a host."""

    def write_sysfs(self, root: Path, nodes):
        for name, text in nodes:
            d = root / name
            d.mkdir()
            (d / "gpu_id").write_text("12345\n")
            (d / "properties").write_text(text)

    def run_cli(self, root, *args):
        proc = subprocess.run(
            [sys.executable, str(REPO_ROOT / "scripts" / "kfd" / "kfd_topology.py"),
             "--sysfs", str(root), *args],
            capture_output=True, text=True)
        return proc

    def test_prints_key_value_pairs_for_the_selected_node(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "nodes"
            root.mkdir()
            self.write_sysfs(root, [("0", STRIX_NODE0_CPU), ("1", STRIX_NODE1)])
            proc = self.run_cli(root)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            out = dict(line.split("=", 1) for line in proc.stdout.splitlines()
                       if "=" in line and not line.startswith("#"))
            self.assertEqual(out["node"], "1")
            self.assertEqual(out["cwsr_size"], "19185664")
            self.assertEqual(out["ctl_stack_size"], "16384")
            self.assertEqual(out["debug_memory_size"], "40960")
            self.assertEqual(out["cwsr_alloc_size"], "19226624")
            self.assertEqual(out["cu_count"], "40")
            self.assertEqual(out["wave_count"], "1280")

    def test_emits_a_shell_friendly_form(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "nodes"
            root.mkdir()
            self.write_sysfs(root, [("1", STRIX_NODE1)])
            proc = self.run_cli(root, "--shell")
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("export PLASM_KFD_CWSR_ALLOC_SIZE=19226624", proc.stdout)
            self.assertIn("export PLASM_KFD_CTL_STACK_SIZE=16384", proc.stdout)

    def test_no_matching_node_exits_nonzero(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "nodes"
            root.mkdir()
            self.write_sysfs(root, [("0", STRIX_NODE0_CPU)])
            proc = self.run_cli(root, "--target", "110501")
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("no KFD node", proc.stderr)

    def test_missing_sysfs_exits_nonzero(self):
        proc = self.run_cli(Path("/nonexistent/topology/nodes"))
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("no KFD node", proc.stderr)


if __name__ == "__main__":
    unittest.main()