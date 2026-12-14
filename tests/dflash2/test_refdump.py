#!/usr/bin/env python3
"""Unit tests for the DFlash2 golden-dump set (stdlib only, always runs in CI).

bench_dflash2_cpu reads taps_ctx.f32, emb_block.f32, ref_xf_bf16.f32 and
ref_hp_bf16.f32 from the ref dir for its parity section (plus optional
ref_{xf,hp}_q8.f32 / q4 files). verify_dflash2_ref.py --dump-dir used to dump
only inside the `if q4 exists` branch and never wrote the hp/bf16/q8 refs.
These tests pin the dump-set logic in df_refdump.py (numpy-free by design:
neither the workstation nor the strix hosts have numpy).
"""
import ast
import os
import sys
import tempfile
import unittest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DF_DIR = os.path.join(REPO_ROOT, "kernels", "gfx1201", "qwen4-dflash2")
sys.path.insert(0, DF_DIR)

import df_refdump  # noqa: E402


class _FakeArray:
    """Stands in for a numpy array: tofile() writes deterministic bytes."""

    def __init__(self, tag):
        self.tag = tag

    def tofile(self, path):
        with open(path, "wb") as f:
            f.write(bytes([self.tag]) * 4)


class TestPlanDumpSet(unittest.TestCase):
    def test_bf16_only_dump_is_independent_of_q4(self):
        names = df_refdump.plan_dump_set()
        for needed in ("taps_ctx.f32", "emb_block.f32",
                       "ref_xf_bf16.f32", "ref_hp_bf16.f32"):
            self.assertIn(needed, names)
        self.assertNotIn("ref_xf_q8.f32", names)
        self.assertNotIn("ref_xf_q4.f32", names)

    def test_q8_adds_q8_refs(self):
        names = df_refdump.plan_dump_set(has_q8=True)
        self.assertIn("ref_xf_q8.f32", names)
        self.assertIn("ref_hp_q8.f32", names)
        self.assertNotIn("ref_xf_q4.f32", names)

    def test_q4_adds_q4_refs(self):
        names = df_refdump.plan_dump_set(has_q8=True, has_q4=True)
        self.assertIn("ref_xf_q4.f32", names)
        self.assertIn("ref_hp_q4.f32", names)
        self.assertIn("ref_xf_q8.f32", names)

    def test_matches_bench_requirement(self):
        # The exact files bench_dflash2_cpu's verify section loads unconditionally.
        bench = open(os.path.join(DF_DIR, "cpu_drafter", "bench_dflash2_cpu.c")).read()
        needed = set()
        for marker in ("taps_ctx.f32", "emb_block.f32", "ref_xf_bf16.f32",
                       "ref_hp_bf16.f32"):
            self.assertIn(marker, bench, f"bench no longer reads {marker}?")
            needed.add(marker)
        self.assertTrue(needed.issubset(set(df_refdump.plan_dump_set())),
                        "dump set must cover the bench's required golden files")


class TestWriteDumps(unittest.TestCase):
    def test_writes_exactly_the_given_files(self):
        arrays = {name: _FakeArray(ord(name[0])) for name in df_refdump.plan_dump_set(has_q8=True)}
        with tempfile.TemporaryDirectory() as td:
            out = os.path.join(td, "refs")
            written = df_refdump.write_dumps(out, arrays)
            self.assertEqual(sorted(written), sorted(arrays))
            self.assertEqual(sorted(os.listdir(out)), sorted(arrays))
            for name in arrays:
                self.assertGreater(os.path.getsize(os.path.join(out, name)), 0)


class TestVerifyScriptWiring(unittest.TestCase):
    def test_verify_script_uses_refdump_outside_q4_branch(self):
        path = os.path.join(DF_DIR, "verify_dflash2_ref.py")
        with open(path) as f:
            src = f.read()
        self.assertIn("df_refdump", src,
                      "verify_dflash2_ref.py must use df_refdump for its --dump-dir output")
        # The write_dumps call must not sit inside an 'if args.q4 ...' block.
        tree = ast.parse(src)
        parents = {}
        for node in ast.walk(tree):
            for child in ast.iter_child_nodes(node):
                parents[child] = node

        def guards_q4(node):
            while node in parents:
                node = parents[node]
                if (isinstance(node, ast.If) and "args.q4" in ast.dump(node.test)):
                    return True
            return False

        def is_write_dumps(n):
            if isinstance(n, ast.Name):
                return n.id == "write_dumps"
            if isinstance(n, ast.Attribute):
                return n.attr == "write_dumps"
            return False

        dumps = [n for n in ast.walk(tree)
                 if isinstance(n, ast.Call) and is_write_dumps(n.func)]
        self.assertTrue(dumps, "verify_dflash2_ref.py must call write_dumps")
        for call in dumps:
            self.assertFalse(guards_q4(call),
                             "write_dumps must not be inside the 'if args.q4' branch")


if __name__ == "__main__":
    unittest.main()