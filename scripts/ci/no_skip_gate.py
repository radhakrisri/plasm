#!/usr/bin/env python3
"""no_skip_gate.py — CI gate: silent test skips are failures (task F0.6).

The LLVM_MC lesson: the gfx1151 golden-encoding tests under tests/gfx1151/
skipped silently in CI whenever llvm-mc was missing, and the job stayed green
while nothing was verified. This gate runs unittest over a package and fails
if the summary reports ANY skip, any failure/error, or zero tests ran.

Usage:
    no_skip_gate.py [--package tests/gfx1151] [--top-dir .]

Exit codes: 0 = ran with 0 skips and no failures; 1 = gate violation.
Unit tests: tests/infra/test_no_skip_gate.py (includes a deliberately
skipped golden test that the gate must reject).
"""

import argparse
import re
import subprocess
import sys

RAN_RE = re.compile(r"Ran (\d+) tests? in ")
COUNT_RE = re.compile(r"(failures|errors|skipped|expected failures"
                      r"|unexpected successes)=(\d+)")
SKIPPED_TEST_RE = re.compile(r"^(.*?) \((\S+?)\.\S+\) \.\.\. skipped", re.M)


def parse_summary(text):
    """Extract {ran, failures, errors, skipped} from unittest's stderr."""
    out = {"ran": 0, "failures": 0, "errors": 0, "skipped": 0}
    m = RAN_RE.search(text)
    if m:
        out["ran"] = int(m.group(1))
    for key, value in COUNT_RE.findall(text):
        if key in out:
            out[key] = int(value)
    return out


def skipped_test_names(text):
    """Names of skipped tests, from unittest -v output (best effort)."""
    return [m.group(1).strip() + " (" + m.group(2) + ")"
            for m in SKIPPED_TEST_RE.finditer(text)]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--package", default="tests/gfx1151",
                    help="package/directory to discover tests in")
    ap.add_argument("--top-dir", default=None,
                    help="top-level directory for unittest discover (default: repo root)")
    ap.add_argument("--python", default=sys.executable)
    args = ap.parse_args(argv)

    repo_root = args.top_dir or subprocess.run(
        ["git", "rev-parse", "--show-toplevel"],
        capture_output=True, text=True).stdout.strip() or "."

    cmd = [args.python, "-m", "unittest", "discover",
           "-s", args.package, "-t", repo_root, "-v"]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    output = proc.stdout + proc.stderr
    summary = parse_summary(output)

    print("NO-SKIP GATE: package=%s ran=%d skipped=%d failures=%d errors=%d"
          % (args.package, summary["ran"], summary["skipped"],
             summary["failures"], summary["errors"]))

    problems = []
    if summary["ran"] == 0:
        problems.append("no tests ran in %s (a silently broken discovery "
                        "is as bad as a skip)" % args.package)
    if summary["skipped"] > 0:
        names = skipped_test_names(output)
        listing = ""
        if names:
            listing = "\n  skipped tests:\n    " + "\n    ".join(names)
        problems.append("%d test(s) skipped in %s — skips are failures here "
                        "(install the missing tool or fix the skip "
                        "condition)%s" % (summary["skipped"], args.package,
                                          listing))
    if summary["failures"] or summary["errors"]:
        problems.append("unittest reported failures=%d errors=%d"
                        % (summary["failures"], summary["errors"]))
    elif proc.returncode != 0 and not problems:
        problems.append("unittest exited %d without a parsable summary"
                        % proc.returncode)

    if problems:
        print("NO-SKIP GATE: FAIL", file=sys.stderr)
        for p in problems:
            print("  - " + p, file=sys.stderr)
        return 1
    print("NO-SKIP GATE: PASS (0 skips)")
    return 0


if __name__ == "__main__":
    sys.exit(main())