#!/usr/bin/env python3
"""lint_waitcnt.py - flag LGKM-only waits that leave global loads in flight.

On gfx11 (RDNA3.5) global/buffer loads are counted by VMcnt; s_waitcnt
lgkmcnt(0) only covers scalar/LDS/constant loads. Waiting on LGKM after a
global load lets the next VALU read registers whose loads haven't landed:
this is exactly how k_gemv_q8 returned NaN (2026-12-14). Rule: after a global
load, the first wait must include VM (R11_S_WAITCNT_VM or _VMLGKM).

Usage: lint_waitcnt.py [files...]   (default: kernels/gfx1151/**/*.asm)
Exit 1 on any finding.
"""
import glob
import re
import sys

LOAD_RE = re.compile(r"\bR11_GLOBAL_LOAD\w*|\bR\d+_BUFFER_LOAD\w*|\bR4_GLOBAL_LOAD\w*")
VMWAIT_RE = re.compile(r"\bR11_S_WAITCNT_VM\b|\bR11_S_WAITCNT_VMLGKM\b")
LGKM_RE = re.compile(r"\bR11_S_WAITCNT_LGKM\b")


def lint(text):
    """[(line, load_line)] for each LGKM-only wait with a global load pending."""
    issues, pending = [], None
    for n, line in enumerate(text.splitlines(), 1):
        code = line.split(";", 1)[0]
        if LOAD_RE.search(code):
            pending = pending or n
        elif VMWAIT_RE.search(code):
            pending = None
        elif LGKM_RE.search(code) and pending:
            issues.append((n, pending))
            pending = None
    return issues


def main(argv=None):
    files = (argv if argv is not None else sys.argv[1:]) or sorted(
        glob.glob("kernels/gfx1151/**/*.asm", recursive=True))
    bad = 0
    for f in files:
        with open(f) as fh:
            for n, p in lint(fh.read()):
                print("%s:%d: LGKM-only s_waitcnt with a global load pending "
                      "since line %d (use R11_S_WAITCNT_VM/_VMLGKM)" % (f, n, p))
                bad += 1
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
