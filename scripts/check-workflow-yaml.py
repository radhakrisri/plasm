#!/usr/bin/env python3
"""Workflow YAML syntax check (stdlib + PyYAML).

Parses every YAML file in the repo's .github/workflows/ directory. Used by
scripts/verify.sh and by the toolchain-free path of scripts/pre-push.sh.

Usage: check-workflow-yaml.py [repo-root]
  repo-root defaults to the repo containing this script.
"""
import sys
from pathlib import Path


def check(root):
    try:
        import yaml
    except ImportError:
        print("python3-yaml is required for the workflow syntax check "
              "(e.g. apt install python3-yaml)", file=sys.stderr)
        return 1
    root = Path(root)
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
    default_root = Path(__file__).resolve().parents[1]
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else default_root
    sys.exit(check(root))
