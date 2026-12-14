#!/usr/bin/env python3
"""F5c: the upstream PR #2 patch series must apply cleanly to the pinned SHA.

PR #2's code never enters this repo. Every change to their engine lives in
``scripts/bench/upstream-pr2/patches/NNNN-*.patch`` and is applied at image
build time by ``scripts/bench/upstream-pr2/Containerfile.f5c`` (variant tag
``localhost/s7-pr2-bench:f5c``). This offline (no-GPU) test proves the series
is still valid for the pinned SHA:

  1. every file in ``patches/`` matches ``^\\d{4}-[A-Za-z0-9._-]+\\.patch$``
     (numbered, applied in order),
  2. the series is non-empty (an empty series means the Containerfile variant
     and the docs are lying),
  3. the whole series applies, in order, to a fresh checkout of the pinned
     SHA (``git apply``, sequential, on a throwaway clone).

Pinned-SHA source resolution, in order:

  * ``$PLASM_PR2_SRC`` — a local checkout/clone of johnlockejrr/plasm that
    contains the pinned SHA (used on the strix hosts, where the S7 reference
    clone lives); the test clones --shared from it into a temp dir, so the
    source checkout is never modified.
  * otherwise a shallow ``git fetch --depth 1`` of the pinned SHA from GitHub
    into a temp dir (needs network; GitHub allows fetching a raw SHA).
  * otherwise the apply test skips with a reason (tests/bench is not under
    the no-skip gate; the naming/series tests still run).

Git isolation (worker-spec-template v2): every git subprocess runs with a
temporary HOME, ``GIT_CONFIG_GLOBAL=/dev/null``, ``GIT_CONFIG_NOSYSTEM=1``,
and with inherited ``GIT_DIR``/``GIT_WORK_TREE``/``GIT_INDEX_FILE`` stripped.
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
PATCHES_DIR = REPO_ROOT / "scripts" / "bench" / "upstream-pr2" / "patches"

PR2_REPO = "https://github.com/johnlockejrr/plasm"
PR2_SHA = "0f3fe70f302f164a11ec9111557cd2838665f95f"

PATCH_NAME_RE = re.compile(r"^\d{4}-[A-Za-z0-9._-]+\.patch$")

# Env for every git subprocess we spawn (test-isolation rule).
_GIT_STRIP = ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE")


def _git_env(home: str) -> dict:
    env = {k: v for k, v in os.environ.items() if k not in _GIT_STRIP}
    env["HOME"] = home
    env["GIT_CONFIG_GLOBAL"] = "/dev/null"
    env["GIT_CONFIG_NOSYSTEM"] = "1"
    return env


def _git(args, cwd, env):
    return subprocess.run(
        ["git", *args], cwd=cwd, env=env,
        capture_output=True, text=True, timeout=600,
    )


def patch_files():
    if not PATCHES_DIR.is_dir():
        return []
    return sorted(
        p for p in PATCHES_DIR.iterdir()
        if p.is_file() and p.name.endswith(".patch")
    )


def _pinned_tree(tmp: str):
    """Return a path containing a clean checkout of PR2_SHA, or None.

    Tries $PLASM_PR2_SRC first (shared clone, never mutates the source),
    then a shallow network fetch.
    """
    env_home = os.path.join(tmp, "home")
    os.makedirs(env_home, exist_ok=True)
    env = _git_env(env_home)

    src = os.environ.get("PLASM_PR2_SRC")
    if src and Path(src, ".git").exists():
        probe = _git(["cat-file", "-e", PR2_SHA], src, env)
        if probe.returncode == 0:
            dest = os.path.join(tmp, "pr2")
            r = _git(["clone", "--quiet", "--shared", src, dest], tmp, env)
            if r.returncode == 0:
                r = _git(["checkout", "--quiet", "--detach", PR2_SHA], dest, env)
                if r.returncode == 0:
                    return dest
            shutil.rmtree(dest, ignore_errors=True)

    # Network path: shallow fetch of the raw SHA.
    dest = os.path.join(tmp, "pr2-net")
    os.makedirs(dest, exist_ok=True)
    r = _git(["init", "--quiet", dest], dest, env)
    if r.returncode != 0:
        return None
    r = _git(["fetch", "--quiet", "--depth", "1", PR2_REPO, PR2_SHA], dest, env)
    if r.returncode != 0:
        return None
    r = _git(["checkout", "--quiet", "--detach", "FETCH_HEAD"], dest, env)
    if r.returncode == 0:
        return dest
    return None


class TestF5cPatchNaming(unittest.TestCase):
    def test_only_numbered_patches(self):
        files = patch_files()
        self.assertTrue(
            PATCHES_DIR.is_dir(),
            f"missing patch series dir {PATCHES_DIR}",
        )
        for p in files:
            self.assertRegex(
                p.name, PATCH_NAME_RE,
                f"patch file {p.name} must match ^NNNN-<slug>.patch",
            )

    def test_series_nonempty(self):
        names = [p.name for p in patch_files()]
        self.assertTrue(
            names,
            f"patch series is empty: {PATCHES_DIR} has no *.patch files "
            "(Containerfile.f5c and docs/gfx1151/f5-decode-profile.md rely "
            "on at least patch 0001)",
        )
        nums = [int(n.split("-", 1)[0]) for n in names]
        self.assertEqual(
            nums, sorted(set(nums)),
            "patch numbers must be unique and ordered: %r" % names,
        )


@unittest.skipIf(
    os.environ.get("F5C_SKIP_APPLY") == "1",
    "F5C_SKIP_APPLY=1 set",
)
class TestF5cPatchApplies(unittest.TestCase):
    def test_series_applies_to_pinned_sha(self):
        names = [p.name for p in patch_files()]
        self.assertTrue(names, "no patches to apply")
        with tempfile.TemporaryDirectory(prefix="f5c-pr2-") as tmp:
            tree = _pinned_tree(tmp)
            self.assertIsNotNone(
                tree,
                "cannot obtain the pinned SHA: set PLASM_PR2_SRC to a "
                f"johnlockejrr/plasm checkout containing {PR2_SHA}, or allow "
                "a shallow network fetch",
            )
            env = _git_env(os.path.join(tmp, "home2"))
            head = _git(["rev-parse", "HEAD"], tree, env).stdout.strip()
            self.assertEqual(head, PR2_SHA)
            for name in names:
                r = _git(
                    ["apply", "--verbose", str(PATCHES_DIR / name)], tree, env,
                )
                self.assertEqual(
                    r.returncode, 0,
                    f"patch {name} does not apply to {PR2_SHA}:\n"
                    f"{r.stdout}\n{r.stderr}",
                )


if __name__ == "__main__":
    unittest.main()