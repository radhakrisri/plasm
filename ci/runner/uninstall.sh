#!/usr/bin/env bash
# uninstall.sh — remove the plasm gfx1151 self-hosted runner from this host, as
# the runner user (ghrunner).  Idempotent: safe to run even if nothing (or only
# part of it) was installed.
#
# Run over SSH as ghrunner, e.g.:
#   ssh strix-2-runner 'bash -s' < ci/runner/uninstall.sh
set -euo pipefail

SCRIPT_DIR="$(cd -P "$(dirname "$(readlink -f "$0")")" && pwd)"
INSTALL_DIR="$HOME/.config/plasm-runner"
UNIT_DIR="$HOME/.config/systemd/user"
UNIT_NAME="plasm-runner.service"

log() { printf '%s\n' "uninstall: $*" >&2; }

export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"

# Stop + disable the service (ignore errors if it was never installed).
systemctl --user disable --now "$UNIT_NAME" 2>/dev/null || true
rm -f "$UNIT_DIR/$UNIT_NAME"
systemctl --user daemon-reload 2>/dev/null || true

# Remove the installed scripts (leave the PAT file alone; that is owned by the
# root prep script and rotated separately).
rm -f "$INSTALL_DIR/register.sh" "$INSTALL_DIR/run-one.sh"

# Remove the image (best effort).  The version comes from the Containerfile when
# it is available.
if command -v podman >/dev/null 2>&1 && [ -f "$SCRIPT_DIR/Containerfile" ]; then
    RUNNER_VERSION="$(sed -nE 's/^ARG RUNNER_VERSION=([0-9.]+).*/\1/p' "$SCRIPT_DIR/Containerfile" | head -1 || true)"
    if [ -n "$RUNNER_VERSION" ]; then
        podman rmi "plasm-runner:$RUNNER_VERSION" 2>/dev/null || true
    fi
fi

log "uninstalled $UNIT_NAME"