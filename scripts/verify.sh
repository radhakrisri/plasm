#!/usr/bin/env bash
# verify.sh — the local pre-submit gate. Runs on a strix host, in CI, or in
# a pre-push hook. Everything here works WITHOUT a GPU.
#
# Usage: scripts/verify.sh
# Env:   LLVM_OBJDUMP — llvm-objdump path (default: ROCm /opt/rocm/llvm/bin)
set -u
cd "$(dirname "$0")/.."
ROOT="$PWD"

fail_step=""

step() {
    local name="$1"; shift
    if [ -n "$fail_step" ]; then
        echo "SKIP (a previous step failed): $name"
        return 0
    fi
    echo
    echo "============================================================"
    echo "VERIFY STEP: $name"
    echo "============================================================"
    if ! "$@"; then
        fail_step="$name"
        echo "VERIFY FAIL: $name" >&2
    fi
}

# 1. Unit tests (stdlib only).
step "unittest" python3 -m unittest discover tests

# 2. gfx1201 kernel smoke + KFD binary.
step "kernels/gfx1201 verify" make -C kernels/gfx1201 verify

# 3. qwen4 kernels + KFD binary.
step "qwen4 verify" make -C kernels/gfx1201/qwen4 -j verify

# 4. dflash2 end-to-end (GPU + CPU builds).
step "qwen4-dflash2 verify" make -C kernels/gfx1201/qwen4-dflash2 -f Makefile_e2e -j all cpu verify

# 5. exl3 end-to-end (GPU + CPU builds).
step "qwen4-exl3 verify" make -C kernels/gfx1201/qwen4-exl3 -f Makefile_exl3 -j all cpu verify

# 6. Bare-metal kernel verification (offline; no UEFI run).
step "baremetal verify kernels" \
    make -C baremetal verify-q4-kernels verify-df-kernels verify-exl3-kernels verify-exl3-b16-kernels

# 7. Workflow YAML syntax check.
step "workflow YAML syntax" python3 - "$ROOT" <<'EOF'
import sys
from pathlib import Path
root = Path(sys.argv[1])
try:
    import yaml
except ImportError:
    print("python3-yaml is required for the workflow syntax check "
          "(e.g. apt install python3-yaml)", file=sys.stderr)
    sys.exit(1)
wf_dir = root / ".github" / "workflows"
files = sorted(wf_dir.glob("*.yml")) + sorted(wf_dir.glob("*.yaml"))
if not files:
    print("no workflow YAML files found", file=sys.stderr)
    sys.exit(1)
for f in files:
    list(yaml.safe_load_all(f.read_text()))
    print(f"YAML OK: {f.relative_to(root)}")
EOF

echo
if [ -n "$fail_step" ]; then
    echo "=============================" >&2
    echo "VERIFY FAILED at step: $fail_step" >&2
    echo "=============================" >&2
    exit 1
fi
echo "VERIFY PASS: all steps green"