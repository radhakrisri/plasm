#!/usr/bin/env bash
# pre-push.sh — pick the gate for THIS machine and run it.
#
# Three modes:
#   PLASM_PREPUSH_REMOTE=<host>  full gate on that strix host (no toolchain
#                               needed locally) via scripts/strix/run.sh
#   local toolchain present      full gate, scripts/verify.sh
#   otherwise                   toolchain-free checks only:
#                               python3 -m unittest discover tests +
#                               scripts/check-workflow-yaml.py
#
# Local toolchain = nasm + llvm-mc on PATH, plus an executable llvm-objdump
# ($LLVM_OBJDUMP, then llvm-objdump on PATH, then the ROCm default
# [$PLASM_ROCM_OBJDUMP]).
set -u

root="$(cd -- "${BASH_SOURCE[0]%/*}/.." && pwd)"
cd "$root"

resolve_objdump() {
    if [ -n "${LLVM_OBJDUMP:-}" ]; then
        echo "$LLVM_OBJDUMP"; return
    fi
    if command -v llvm-objdump >/dev/null 2>&1; then
        command -v llvm-objdump; return
    fi
    echo "${PLASM_ROCM_OBJDUMP:-/opt/rocm/llvm/bin/llvm-objdump}"
}

if [ -n "${PLASM_PREPUSH_REMOTE:-}" ]; then
    host="$PLASM_PREPUSH_REMOTE"
    echo "pre-push: PLASM_PREPUSH_REMOTE=$host — full gate on $host"
    exec scripts/strix/run.sh "$host" -- scripts/verify.sh
fi

missing=()
command -v nasm >/dev/null 2>&1 || missing+=("nasm")
command -v llvm-mc >/dev/null 2>&1 || missing+=("llvm-mc")
objdump="$(resolve_objdump)"
[ -x "$objdump" ] || missing+=("llvm-objdump ($objdump)")

if [ "${#missing[@]}" -eq 0 ]; then
    echo "pre-push: toolchain present — full gate (scripts/verify.sh)"
    exec scripts/verify.sh
fi

echo "pre-push: missing local toolchain: ${missing[*]}"
echo "pre-push: running toolchain-free checks only:"
echo "  python3 -m unittest discover tests"
echo "  scripts/check-workflow-yaml.py (workflow YAML syntax)"
echo "pre-push: the full gate runs in CI and via:"
echo "  scripts/strix/run.sh strix-1 -- scripts/verify.sh"

python3 -m unittest discover tests || exit $?
python3 scripts/check-workflow-yaml.py || exit $?

echo "pre-push: toolchain-free checks green (full gate in CI / on strix hosts)"
