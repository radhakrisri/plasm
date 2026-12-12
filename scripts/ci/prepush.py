#!/usr/bin/env python3
"""prepush.py — decide and run the pre-push gate (see hooks/pre-push).

The full local gate (scripts/verify.sh) needs nasm and LLVM
(llvm-objdump/llvm-mc). On a toolchain-less workstation that makes the hook
block every push, so this script picks between three modes:

  * **full**   — every tool present locally: run scripts/verify.sh.
  * **lite**   — any of nasm / llvm-objdump / llvm-mc missing locally: run
                 only the toolchain-free checks (scripts/verify-lite.sh:
                 `python3 -m unittest discover tests` + the workflow-YAML
                 syntax check) and print where the full gate still runs.
  * **remote** — `PLASM_PREPUSH_REMOTE=<host>` is set: run the full gate on
                 that strix host via `scripts/strix/run.sh <host> --
                 scripts/verify.sh` (explicit opt-in, wins over the probe).

The decision logic lives here as pure functions so it is unit-tested
(tests/infra/test_push_gate.py) without needing any toolchain.
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
VERIFY_SH = REPO_ROOT / "scripts" / "verify.sh"
VERIFY_LITE_SH = REPO_ROOT / "scripts" / "verify-lite.sh"
RUN_SH = REPO_ROOT / "scripts" / "strix" / "run.sh"
CHECK_YAML_PY = REPO_ROOT / "scripts" / "ci" / "check_workflow_yaml.py"

# Tools the full gate needs that a python3-only workstation lacks.
TOOLCHAIN_TOOLS = ("nasm", "llvm-objdump", "llvm-mc")
# ROCm default, same fallback order as toolchain/rdna.py.
ROCM_LLVM_BIN = "/opt/rocm/llvm/bin"

LITE_NOTE = """\
pre-push: running the toolchain-free checks only (unit tests + workflow YAML).
Missing locally: {missing}.
The full gate (kernels, baremetal) runs in CI (.github/workflows/ci.yml) and
on a Strix Halo host:  scripts/strix/run.sh strix-1 -- scripts/verify.sh
To run it from your pre-push too:  PLASM_PREPUSH_REMOTE=strix-1 git push ..."""


def find_tool(name, env=None):
    """Resolve one toolchain tool: $PATH, then $LLVM_OBJDUMP (for
    llvm-objdump), then the ROCm bin dir. Returns a path or None."""
    env = os.environ if env is None else env
    if name == "llvm-objdump":
        override = env.get("LLVM_OBJDUMP")
        if override and Path(override).is_file():
            return override
    found = shutil.which(name, path=env.get("PATH"))
    if found:
        return found
    candidate = Path(ROCM_LLVM_BIN) / name
    if candidate.is_file():
        return str(candidate)
    return None


def missing_tools(toolchain=None):
    """Names (sorted) of the toolchain tools that are not available."""
    if toolchain is None:
        toolchain = {t: find_tool(t) for t in TOOLCHAIN_TOOLS}
    return sorted(t for t, path in toolchain.items() if not path)


def decide_mode(missing, remote_host):
    """Pick the gate mode: explicit remote opt-in, else toolchain probe."""
    if remote_host:
        return "remote"
    return "lite" if missing else "full"


def full_command():
    """argv for the full local gate."""
    return ["bash", str(VERIFY_SH)]


def lite_commands():
    """argv lists for the toolchain-free checks (single source: verify-lite.sh
    runs the same two steps; here we keep them individually testable)."""
    return [
        ["python3", "-m", "unittest", "discover", "tests"],
        ["python3", str(CHECK_YAML_PY), str(REPO_ROOT)],
    ]


def remote_command(host):
    """argv for the full gate on a strix host via scripts/strix/run.sh."""
    return ["bash", str(RUN_SH), host, "--", "scripts/verify.sh"]


# git exports these into hook subprocesses; leaking them makes child git
# commands (e.g. tests that `git init` a throwaway repo) operate on the
# outer repo instead. GIT_SSH_COMMAND is intentionally kept.
GIT_HOOK_VARS = (
    "GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_OBJECT_DIRECTORY",
    "GIT_ALTERNATE_OBJECT_DIRECTORIES", "GIT_COMMON_DIR", "GIT_PREFIX",
    "GIT_NAMESPACE", "GIT_QUARANTINE_PATH", "GIT_PUSH_OPTION_COUNT",
)


def clean_hook_env(env):
    """env without the git hook variables that must not leak to children."""
    clean = dict(env)
    for key in GIT_HOOK_VARS:
        clean.pop(key, None)
    clean.pop("GIT_PUSH_OPTION_COUNT", None)
    for key in [k for k in clean if k.startswith("GIT_PUSH_OPTION_")]:
        clean.pop(key, None)
    return clean


def main(run=None, env=None):
    """Run the chosen gate mode. Returns a process exit code.

    `run` (default subprocess.run) is injected by the unit tests; it must be
    callable as run(argv).
    """
    run = subprocess.run if run is None else run
    env = os.environ if env is None else env
    child_env = clean_hook_env(env)
    missing = missing_tools()
    mode = decide_mode(missing, env.get("PLASM_PREPUSH_REMOTE"))

    if mode == "lite":
        print(LITE_NOTE.format(missing=", ".join(missing)))
        for argv in lite_commands():
            print(f"pre-push: $ {' '.join(argv)}")
            rc = run(argv, env=child_env).returncode
            if rc != 0:
                print(f"pre-push: FAILED (exit {rc}): {' '.join(argv)}", file=sys.stderr)
                return rc
        print("pre-push: lite gate PASS (full gate runs in CI; "
              "PLASM_PREPUSH_REMOTE=<host> runs it on a strix host)")
        return 0

    if mode == "remote":
        argv = remote_command(env["PLASM_PREPUSH_REMOTE"])
    else:
        argv = full_command()
    print(f"pre-push: $ {' '.join(argv)}")
    return run(argv, env=child_env).returncode


if __name__ == "__main__":
    sys.exit(main())