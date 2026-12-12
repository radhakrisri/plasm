#!/usr/bin/env python3
"""Unit tests for scripts/bench/llama.cpp (task: eval/inkling/b).

These are static checks: they lock down every property of the build/run
pair and the baseline doc that the evaluation relies on, so a refactor
cannot silently drop the pins, the GPU-lock wrapping, the ro model
mounts, or the pinned bench configuration.

Run:  python3 -m unittest discover -s tests/infra -v -p "test_bench_llama_scripts.py"
"""

import os
import re
import unittest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))
BENCH_DIR = os.path.join(REPO_ROOT, "scripts", "bench", "llama.cpp")
CONTAINERFILE = os.path.join(BENCH_DIR, "Containerfile")
RUN_SH = os.path.join(BENCH_DIR, "run.sh")
BASELINE = os.path.join(REPO_ROOT, "docs", "gfx1151", "baseline.md")

DIGEST_RE = re.compile(r"^FROM docker\.io/rocm/dev-ubuntu-24\.04@sha256:[0-9a-f]{64}\s*$", re.MULTILINE)
TAG_RE = re.compile(r"^ARG LLAMA_CPP_TAG=v\d+\.\d+\.\d+\s*$", re.MULTILINE)
COMMIT_RE = re.compile(r"^ARG LLAMA_CPP_COMMIT=[0-9a-f]{40}\s*$", re.MULTILINE)


def read(path):
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


class ContainerfileTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = read(CONTAINERFILE)

    def test_base_image_pinned_by_digest(self):
        self.assertTrue(DIGEST_RE.search(self.text),
                        "Containerfile must pin the base image by digest (FROM ...@sha256:<64 hex>)")

    def test_llama_cpp_tag_pinned(self):
        self.assertTrue(TAG_RE.search(self.text), "Containerfile must pin LLAMA_CPP_TAG to a vX.Y.Z tag")

    def test_llama_cpp_commit_pinned_and_verified(self):
        self.assertTrue(COMMIT_RE.search(self.text), "Containerfile must pin LLAMA_CPP_COMMIT to a full 40-hex commit")
        self.assertIn("git rev-parse HEAD", self.text)

    def test_rocm_hip_build_for_gfx1151_release(self):
        self.assertIn("-DGGML_HIP=ON", self.text)
        self.assertIn("-DGPU_TARGETS=gfx1151", self.text)
        self.assertIn("-DCMAKE_BUILD_TYPE=Release", self.text)

    def test_no_secrets_in_containerfile(self):
        for token in ("HF_TOKEN", "ghp_", "hf_", "password", "secret"):
            self.assertNotIn(token, self.text.lower())


class RunShTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = read(RUN_SH)

    def test_gpu_lock_wraps_the_podman_run(self):
        self.assertIn("flock /srv/plasm/gpu.lock", self.text)
        flock_at = self.text.index("flock /srv/plasm/gpu.lock")
        run_at = self.text.index("podman run")
        self.assertLess(flock_at, run_at, "flock must wrap the podman run")

    def test_image_name_and_devices(self):
        self.assertIn("eval-inkling-llama", self.text)
        self.assertIn("--device /dev/kfd", self.text)
        self.assertIn("--device /dev/dri", self.text)

    def test_model_mounted_read_only_and_used(self):
        self.assertIn("/srv/plasm/models:/srv/plasm/models:ro", self.text)
        self.assertIn("Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf", self.text)

    def test_bench_configuration(self):
        self.assertIn("llama-bench", self.text)
        self.assertIn("-p 512", self.text)
        self.assertIn("-n 128", self.text)
        self.assertIn("-r 3", self.text)
        self.assertIn("-ngl 999", self.text)

    def test_no_secrets_in_argv(self):
        for token in ("HF_TOKEN", "ghp_", "hf_"):
            self.assertNotIn(token, self.text)


class BaselineDocTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = read(BASELINE)

    def test_required_content(self):
        self.assertIn("sha256:", self.text)                       # image digest
        self.assertIn("v1.1.1", self.text)                        # llama.cpp tag
        self.assertIn("pp512", self.text)
        self.assertIn("tg128", self.text)
        self.assertIn("llama-bench", self.text)
        self.assertIn("eval-inkling-llama", self.text)
        self.assertIn("Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf", self.text)


if __name__ == "__main__":
    unittest.main()
