#!/usr/bin/env bash
# verify-lite.sh — the toolchain-free part of scripts/verify.sh.
#
# Runs the checks that need nothing but python3 (+ python3-yaml): the unit
# tests and the workflow-YAML syntax check. Used by the pre-push hook when
# nasm / llvm-objdump / llvm-mc are missing on this machine; the full gate
# still runs in CI and on a strix host:
#
#   scripts/strix/run.sh strix-1 -- scripts/verify.sh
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

# 2. Workflow YAML syntax check.
step "workflow YAML syntax" python3 "$ROOT/scripts/ci/check_workflow_yaml.py" "$ROOT"

echo
if [ -n "$fail_step" ]; then
    echo "=============================" >&2
    echo "VERIFY-LITE FAILED at step: $fail_step" >&2
    echo "=============================" >&2
    exit 1
fi
echo "VERIFY-LITE PASS: toolchain-free steps green"