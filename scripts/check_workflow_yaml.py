#!/usr/bin/env python3
"""check_workflow_yaml.py — syntax-check .github/workflows/*.yml.

Used by scripts/verify.sh (full gate) and by the pre-push hook's lite mode
(toolchain-free checks). Needs python3-yaml.

Usage: python3 scripts/check_workflow_yaml.py [repo_root]
"""
import sys
from pathlib import Path


def main(argv):
    root = Path(argv[1]) if len(argv) > 1 else Path(__file__).resolve().parent.parent
    try:
        import yaml
    except ImportError:
        print("python3-yaml is required for the workflow syntax check "
              "(e.g. apt install python3-yaml)", file=sys.stderr)
        return 1
    wf_dir = root / ".github" / "workflows"
    files = sorted(wf_dir.glob("*.yml")) + sorted(wf_dir.glob("*.yaml"))
    if not files:
        print("no workflow YAML files found", file=sys.stderr)
        return 1
    for f in files:
        list(yaml.safe_load_all(f.read_text()))
        print(f"YAML OK: {f.relative_to(root)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))