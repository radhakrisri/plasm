#!/usr/bin/env bash
# install.sh — install the plasm gfx1151 self-hosted runner on this host, as
# the runner user (ghrunner).  Idempotent: safe to re-run after a PAT rotation,
# a runner-version bump, or a script change.
#
# Run over SSH as ghrunner, e.g.:
#   ssh strix-2-runner 'bash -s' < ci/runner/install.sh
#
# Steps:
#   1. build the pinned runner image (plasm-runner:<version> from the
#      Containerfile);
#   2. install register.sh / run-one.sh under ~/.config/plasm-runner and the
#      systemd --user unit under ~/.config/systemd/user;
#   3. daemon-reload, enable and (re)start the unit.
set -euo pipefail

SCRIPT_DIR="$(cd -P "$(dirname "$(readlink -f "$0")")" && pwd)"
INSTALL_DIR="$HOME/.config/plasm-runner"
UNIT_DIR="$HOME/.config/systemd/user"
UNIT_NAME="plasm-runner.service"

log() { printf '%s\n' "install: $*" >&2; }

command -v podman >/dev/null 2>&1 || { log "error: podman not found"; exit 1; }

# systemd --user talks to the per-user manager over its bus.  Make the bus
# reachable from a non-interactive SSH session (requires linger for this user).
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"

# 1. Runner version is taken from the Containerfile (single source of truth).
CONTAINERFILE="$SCRIPT_DIR/Containerfile"
[ -f "$CONTAINERFILE" ] || { log "error: Containerfile not found at $CONTAINERFILE"; exit 1; }
RUNNER_VERSION="$(sed -nE 's/^ARG RUNNER_VERSION=([0-9.]+).*/\1/p' "$CONTAINERFILE" | head -1)"
[ -n "$RUNNER_VERSION" ] || { log "error: could not read RUNNER_VERSION from Containerfile"; exit 1; }
IMAGE="plasm-runner:$RUNNER_VERSION"

log "building $IMAGE (GitHub Actions runner $RUNNER_VERSION)"
podman build -t "$IMAGE" -f "$CONTAINERFILE" "$SCRIPT_DIR"

# 2. Install scripts + unit.
mkdir -p "$INSTALL_DIR" "$UNIT_DIR"
install -m 0755 "$SCRIPT_DIR/register.sh" "$INSTALL_DIR/register.sh"
install -m 0755 "$SCRIPT_DIR/run-one.sh"  "$INSTALL_DIR/run-one.sh"
install -m 0644 "$SCRIPT_DIR/$UNIT_NAME"  "$UNIT_DIR/$UNIT_NAME"

# Soft check: the PAT is provisioned by the root prep script (see
# docs/gfx1151/pre-checks.md).  Warn, but do not fail, if it is missing.
if [ ! -r "$INSTALL_DIR/github-token" ]; then
    log "warning: $INSTALL_DIR/github-token not readable; registration will fail until the root prep script has provisioned it"
fi

# 3. Enable + (re)start the user service.
systemctl --user daemon-reload
systemctl --user enable "$UNIT_NAME"
systemctl --user restart "$UNIT_NAME"

log "installed $IMAGE and enabled $UNIT_NAME"
log "status:  systemctl --user status $UNIT_NAME"
log "logs:    journalctl --user -u $UNIT_NAME -f"