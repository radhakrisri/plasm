#!/usr/bin/env bash
# ============================================================================
# tests/kfd/run_smoke.sh — run a zero-libc KFD smoke binary on a Strix Halo
# host under the mandatory GPU lock and verify its output pattern.
#
# Usage:
#   tests/kfd/run_smoke.sh [-h HOST] [-n RUNS] [-p PASS_MARKER] <binary>
#
#   <binary>       path to the smoke executable, relative to the repo root
#                  on the remote host work dir (default: remote ~/work/f2-kfd)
#   -h HOST        ssh alias (default: strix-1)
#   -n RUNS        number of runs; all must pass (default: 1)
#   -p MARKER      substring that marks a PASS line (default: "SMOKE PASS")
#   -d REMOTE_DIR  remote working dir (default: ~/work/f2-kfd)
#
# Exit code: 0 if every run printed the PASS marker and exited 0, else 1.
# Every run is wrapped in `flock /srv/plasm/gpu.lock` (shared GPU hosts).
# ============================================================================
set -euo pipefail

host=strix-1
runs=1
marker="SMOKE PASS"
rdir='$HOME/work/f2-kfd'
timeout_s=60

while getopts "h:n:p:d:t:" opt; do
  case "$opt" in
    h) host="$OPTARG" ;;
    n) runs="$OPTARG" ;;
    p) marker="$OPTARG" ;;
    d) rdir="$OPTARG" ;;
    t) timeout_s="$OPTARG" ;;
    *) echo "usage: run_smoke.sh [-h host] [-n runs] [-p marker] [-d dir] [-t secs] <binary>" >&2; exit 2 ;;
  esac
done
shift $((OPTIND - 1))
bin="${1:-}"
if [ -z "$bin" ]; then
  echo "error: binary path required" >&2
  exit 2
fi

# Remote command: run the binary `runs` times under the GPU lock, count passes.
remote_cmd="
set -u
pass=0
for i in \$(seq 1 $runs); do
  out=\$(timeout $timeout_s flock /srv/plasm/gpu.lock $rdir/$bin 2>&1)
  rc=\$?
  if [ \$rc -eq 0 ] && printf '%s' \"\$out\" | grep -q '$marker'; then
    pass=\$((pass + 1))
  else
    echo \"run \$i: rc=\$rc output:\"
    printf '%s\n' \"\$out\"
  fi
done
echo \"PASSED \$pass/$runs\"
[ \$pass -eq $runs ]
"

if ssh -o ConnectTimeout=10 "$host" "$remote_cmd"; then
  echo "OK: $marker smoke passed $runs/$runs on $host ($bin)"
  exit 0
else
  echo "FAIL: $bin did not pass $runs/$runs on $host" >&2
  exit 1
fi