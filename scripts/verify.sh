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

# 2b. gfx1151 production KFD layer: offline kernel verify. The sizing rules are
#     covered by step 1 (tests/kfd/*); the /dev/kfd smoke needs a GPU host, so
#     CI runs it in the gpu job.
step "kernels/gfx1151 verify" make -C kernels/gfx1151 verify

# 3. qwen4 kernels + KFD binary.
step "qwen4 verify" make -C kernels/gfx1201/qwen4 -j verify

# 3b. F4-host M4 (issue #10): gfx1151 qwen4 dispatch-graph stub.  Offline
#     build + static verify of k_touch.bin and stub_runner only; the GPU run
#     (stub_runner against the 1157-site graph) is in the gpu job.
step "qwen4 gfx1151 stub verify" make -C kernels/gfx1151/qwen4 -j verify

# 4. dflash2 end-to-end (GPU + CPU builds).
step "qwen4-dflash2 verify" make -C kernels/gfx1201/qwen4-dflash2 -f Makefile_e2e -j all cpu verify

# 5. exl3 end-to-end (GPU + CPU builds).
step "qwen4-exl3 verify" make -C kernels/gfx1201/qwen4-exl3 -f Makefile_exl3 -j all cpu verify

# 6. Bare-metal kernel verification (offline; no UEFI run).
step "baremetal verify kernels" \
    make -C baremetal verify-q4-kernels verify-df-kernels verify-exl3-kernels verify-exl3-b16-kernels

# 7. Workflow YAML syntax check (shared with the pre-push hook's lite mode).
step "workflow YAML syntax" python3 "$ROOT/scripts/check_workflow_yaml.py" "$ROOT"

echo
if [ -n "$fail_step" ]; then
    echo "=============================" >&2
    echo "VERIFY FAILED at step: $fail_step" >&2
    echo "=============================" >&2
    exit 1
fi
echo "VERIFY PASS: all steps green"