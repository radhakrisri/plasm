#!/usr/bin/env python3
"""F6a parity test: DFlash2 CPU drafter (Q8_0, AVX-512 VNNI) on Strix Halo.

Opt-in: set PLASM_DF_CPU_TEST=1 on a Strix Halo host. Without it every test in
this module skips, so CI and workstations stay green. Stdlib only (no numpy):
the workstation and CI hosts have no numpy.

Required inputs (all produced by the F6a pack/verify milestones; their absence
is a hard FAIL, never a skip):
  PLASM_DF_Q8       packed Q8_0 weights   (pack_dflash2.py --quant q8_0)
                    default $PLASM_MODEL_DIR/qwen4-dflash2/dflash2_q8_0.bin
  PLASM_DF_CB       packed BF16 codebooks (pack_dflash2.py --codebooks)
                    default $PLASM_MODEL_DIR/qwen4-dflash2/dflash2_codebooks.bin
  PLASM_DF_REF_DIR  golden dumps dir with taps_ctx.f32, emb_block.f32,
                    ref_xf_bf16.f32, ref_hp_bf16.f32 (and ref_xf_q8.f32,
                    ref_hp_q8.f32 if present)
                    default /tmp/df2_cpu_ref

What it proves:
  1. cpu_drafter builds with MARCH=znver5 on the host toolchain.
  2. test_df_cpu_bridge passes (DRAFTER_ABI.md conformance).
  3. bench_dflash2_cpu parity: cos(CPU out, BF16 golden) >= 0.995 for both
     x_final [7,2048] and hp [7,256], computed here in pure Python from the
     cpu_xf.f32 / cpu_hp.f32 the bench writes into the ref dir.
"""
import array
import math
import os
import subprocess
import sys
import unittest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
CPU_DIR = os.path.join(REPO_ROOT, "kernels", "gfx1201", "qwen4-dflash2", "cpu_drafter")

OPT_IN = os.environ.get("PLASM_DF_CPU_TEST", "0") == "1"


def _model_dir():
    return os.environ.get("PLASM_MODEL_DIR", "/srv/plasm/models")


def q8_path():
    return os.environ.get(
        "PLASM_DF_Q8", os.path.join(_model_dir(), "qwen4-dflash2", "dflash2_q8_0.bin"))


def cb_path():
    return os.environ.get(
        "PLASM_DF_CB", os.path.join(_model_dir(), "qwen4-dflash2", "dflash2_codebooks.bin"))


def ref_dir():
    return os.environ.get("PLASM_DF_REF_DIR", "/tmp/df2_cpu_ref")


def load_f32(path):
    a = array.array("f")
    with open(path, "rb") as f:
        a.frombytes(f.read())
    if sys.byteorder == "big":  # pragma: no cover - x86 only
        a.byteswap()
    return a


def cosine(a, b):
    dot = na = nb = 0.0
    for x, y in zip(a, b):
        x = float(x)
        y = float(y)
        dot += x * y
        na += x * x
        nb += y * y
    return dot / (math.sqrt(na) * math.sqrt(nb) + 1e-12)


def run(cmd, **kw):
    return subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True, **kw)


def df_env():
    """Env the bridge auto-init reads (df_cpu_bridge.c: ensure_bridge_init)."""
    env = dict(os.environ)
    env["DF_Q8_PATH"] = q8_path()
    env["DF_CB_PATH"] = cb_path()
    return env


@unittest.skipUnless(OPT_IN, "set PLASM_DF_CPU_TEST=1 on a strix host to run")
class TestCpuDrafterBuild(unittest.TestCase):
    def test_builds_with_march_znver5(self):
        r = run(["make", "-C", CPU_DIR, "MARCH=znver5", "-j8"])
        self.assertEqual(r.returncode, 0,
                         f"cpu_drafter build failed:\n{r.stdout}\n{r.stderr}")
        for binary in ("test_df_cpu_bridge", "bench_dflash2_cpu"):
            self.assertTrue(os.access(os.path.join(CPU_DIR, binary), os.X_OK),
                            f"{binary} missing after build")


@unittest.skipUnless(OPT_IN, "set PLASM_DF_CPU_TEST=1 on a strix host to run")
class TestCpuDrafterAbi(unittest.TestCase):
    def test_df_cpu_bridge_passes(self):
        binary = os.path.join(CPU_DIR, "test_df_cpu_bridge")
        if not os.access(binary, os.X_OK):
            r = run(["make", "-C", CPU_DIR, "MARCH=znver5"])
            self.assertEqual(r.returncode, 0, r.stderr)
        r = run([binary], env=df_env())
        self.assertEqual(r.returncode, 0, f"test_df_cpu_bridge failed:\n{r.stdout}\n{r.stderr}")
        self.assertIn("PASS", r.stdout)


@unittest.skipUnless(OPT_IN, "set PLASM_DF_CPU_TEST=1 on a strix host to run")
class TestCpuDrafterParity(unittest.TestCase):
    """Parity of the Q8_0 CPU drafter against the numpy BF16 golden."""

    COS_THRESHOLD = 0.995

    def _require(self, path, what):
        self.assertTrue(os.path.isfile(path),
                        f"missing {what}: {path} (run the F6a pack/verify milestones)")

    def test_parity_vs_bf16_golden(self):
        rd = ref_dir()
        self._require(q8_path(), "packed Q8_0 weights (pack_dflash2.py --quant q8_0)")
        self._require(cb_path(), "packed codebooks (pack_dflash2.py --codebooks)")
        for name in ("taps_ctx.f32", "emb_block.f32", "ref_xf_bf16.f32", "ref_hp_bf16.f32"):
            self._require(os.path.join(rd, name), f"golden dump {name} (verify_dflash2_ref.py --dump-dir {rd})")

        # Build first so the bench exists.
        r = run(["make", "-C", CPU_DIR, "MARCH=znver5", "-j8"])
        self.assertEqual(r.returncode, 0, r.stderr)

        cmd = [os.path.join(CPU_DIR, "bench_dflash2_cpu"),
               "--q8", q8_path(), "--codebooks", cb_path(),
               "--ref-dir", rd, "--threads", "16",
               "--warmup", "2", "--iters", "5"]
        r = run(cmd, timeout=1800, env=df_env())
        self.assertEqual(r.returncode, 0, f"bench failed:\n{r.stdout}\n{r.stderr}")
        self.assertNotIn("Verify skipped", r.stdout,
                         f"bench could not load inputs from {rd}:\n{r.stdout}")

        for got, golden, n in (("cpu_xf.f32", "ref_xf_bf16.f32", 7 * 2048),
                               ("cpu_hp.f32", "ref_hp_bf16.f32", 7 * 256)):
            self._require(os.path.join(rd, got), f"bench output {got}")
            a = load_f32(os.path.join(rd, got))
            b = load_f32(os.path.join(rd, golden))
            self.assertEqual(len(a), n)
            self.assertEqual(len(b), n)
            cos = cosine(a, b)
            self.assertGreaterEqual(
                cos, self.COS_THRESHOLD,
                f"cos({got}, {golden}) = {cos:.6f} < {self.COS_THRESHOLD}")

    def test_parity_vs_q8_golden(self):
        """The CPU kernel tracks the numpy Q8_0 reference closely but is not
        bit-identical (different FMA/bf16 intermediates). Measured on strix-1
        (2026-12-12): cos 0.99906 (x_final) / 0.99925 (hp); gate at 0.998."""
        rd = ref_dir()
        for name in ("ref_xf_q8.f32", "ref_hp_q8.f32"):
            self._require(os.path.join(rd, name), f"golden dump {name}")
        for got, golden, n in (("cpu_xf.f32", "ref_xf_q8.f32", 7 * 2048),
                               ("cpu_hp.f32", "ref_hp_q8.f32", 7 * 256)):
            a = load_f32(os.path.join(rd, got))
            b = load_f32(os.path.join(rd, golden))
            self.assertEqual(len(a), n)
            self.assertEqual(len(b), n)
            cos = cosine(a, b)
            self.assertGreaterEqual(cos, 0.998, f"cos({got}, {golden}) = {cos:.6f}")


if __name__ == "__main__":
    unittest.main()