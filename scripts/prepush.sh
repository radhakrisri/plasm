#!/usr/bin/env bash
# prepush.sh — the pre-push gate, adapted to the machine it runs on.
#
# Modes (decide with `scripts/prepush.sh decide`):
#
#   full    Local toolchain present (nasm AND llvm-objdump/llvm-mc):
#           run the full offline gate `scripts/verify.sh` here.
#   remote  PLASM_PREPUSH_REMOTE=<host> is set: run the full gate on that
#           Strix Halo host via `scripts/strix/run.sh <host> -- scripts/verify.sh`.
#           The remote opt-in wins even when the local toolchain is present.
#   lite    Toolchain missing and no remote: run only the toolchain-free
#           checks (unit tests + workflow YAML syntax check) and print a note
#           that the full gate runs in CI and on a strix host.
#
# Usage:
#   scripts/prepush.sh decide   # print the mode (full|remote|lite)
#   scripts/prepush.sh full     # run the full gate locally
#   scripts/prepush.sh remote   # run the full gate on $PLASM_PREPUSH_REMOTE
#   scripts/prepush.sh lite     # run the toolchain-free checks
#   scripts/prepush.sh          # decide, then run that mode (used by the hook)
#
# Env:
#   PLASM_PREPUSH_REMOTE   host alias for remote mode (e.g. strix-1)
#   LLVM_OBJDUMP           explicit llvm-objdump path (counts as toolchain present)
#   PLASM_ROCM_LLVM_DIR    ROCm install prefix for toolchain probing
#                          (default: /opt/rocm/llvm; tests point this elsewhere)
set -u

cd "$(dirname "$0")/.."
ROOT="$PWD"

have_nasm() {
    command -v nasm >/dev/null 2>&1
}

have_llvm() {
    # Explicit objdump path (CI and hosts export LLVM_OBJDUMP).
    if [ -n "${LLVM_OBJDUMP:-}" ] && [ -x "${LLVM_OBJDUMP}" ]; then
        return 0
    fi
    command -v llvm-objdump >/dev/null 2>&1 && return 0
    command -v llvm-mc >/dev/null 2>&1 && return 0
    # ROCm default location, same fallback as toolchain/rdna.py.
    [ -x "${PLASM_ROCM_LLVM_DIR:-/opt/rocm/llvm}/bin/llvm-objdump" ] && return 0
    return 1
}

decide() {
    if [ -n "${PLASM_PREPUSH_REMOTE:-}" ]; then
        echo remote
    elif have_nasm && have_llvm; then
        echo full
    else
        echo lite
    fi
}

run_full() {
    exec "$ROOT/scripts/verify.sh"
}

run_remote() {
    if [ -z "${PLASM_PREPUSH_REMOTE:-}" ]; then
        echo "prepush: remote mode needs PLASM_PREPUSH_REMOTE=<host>" >&2
        exit 2
    fi
    echo "prepush: running the full gate on ${PLASM_PREPUSH_REMOTE}" >&2
    exec "$ROOT/scripts/strix/run.sh" "$PLASM_PREPUSH_REMOTE" -- scripts/verify.sh
}

run_lite() {
    local rc=0
    echo "============================================================"
    echo "PRE-PUSH STEP: unittest (toolchain-free)"
    echo "============================================================"
    python3 -m unittest discover tests || rc=1
    echo
    echo "============================================================"
    echo "PRE-PUSH STEP: workflow YAML syntax"
    echo "============================================================"
    python3 "$ROOT/scripts/check_workflow_yaml.py" "$ROOT" || rc=1

    echo
    if [ "$rc" -ne 0 ]; then
        echo "PRE-PUSH FAILED: toolchain-free checks did not pass" >&2
        return "$rc"
    fi
    cat <<'NOTE'
prepush: local toolchain (nasm / llvm-objdump|llvm-mc) is missing, so only the
toolchain-free checks ran (unit tests + workflow YAML syntax).

The FULL gate (kernel builds + verification) runs in CI on every push/PR, and
on a Strix Halo host with:

    scripts/strix/run.sh strix-1 -- scripts/verify.sh

To run the full gate remotely from this hook instead, export e.g.
    PLASM_PREPUSH_REMOTE=strix-1
before pushing.
NOTE
    return 0
}

mode="${1:-}"
case "${mode:-$(decide)}" in
    decide) decide ;;
    full)   run_full ;;
    remote) run_remote ;;
    lite)   run_lite ;;
    *)
        echo "usage: scripts/prepush.sh [decide|full|remote|lite]" >&2
        exit 2
        ;;
esac