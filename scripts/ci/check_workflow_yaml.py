#!/usr/bin/env python3
"""check_workflow_yaml.py — syntax-check every GitHub workflow YAML file.

Extracted from scripts/verify.sh so both the full gate (verify.sh, step 7)
and the toolchain-free lite gate (verify-lite.sh / pre-push hook) share one
implementation. Needs python3-yaml.

Usage: python3 scripts/ci/check_workflow_yaml.py <repo-root>
"""
import sys
from pathlib import Path

root = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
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