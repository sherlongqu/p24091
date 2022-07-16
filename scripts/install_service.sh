#!/usr/bin/env bash
# Install or remove the edgevision systemd units.
#
# Usage: install_service.sh [install|uninstall|restart]
set -euo pipefail

readonly SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
readonly REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
readonly SERVICE_USER="${SERVICE_USER:-nano}"
readonly INSTALL_PREFIX="${INSTALL_PREFIX:-/opt/edgevision}"

log() { printf '[service] %s\n' "$*"; }

install_units() {
  log "installing units to /etc/systemd/system"
  sudo install -m 0644 "${REPO_ROOT}/systemd/edgevision.service" /etc/systemd/system/edgevision.service
  sudo install -m 0644 "${REPO_ROOT}/systemd/edgevision-perf.service" \
    /etc/systemd/system/edgevision-perf.service
  if [[ ! -f /etc/default/edgevision ]]; then
    sudo install -m 0644 "${REPO_ROOT}/systemd/edgevision.default" /etc/default/edgevision
  fi

  sudo mkdir -p "${INSTALL_PREFIX}/logs" "${INSTALL_PREFIX}/recordings"
  sudo chown -R "${SERVICE_USER}:${SERVICE_USER}" "${INSTALL_PREFIX}/logs" \
    "${INSTALL_PREFIX}/recordings" 2>/dev/null || true

  sudo systemctl daemon-reload
  sudo systemctl enable edgevision-perf.service
  sudo systemctl enable edgevision.service
  log "enabled; start with: sudo systemctl start edgevision"
}

uninstall_units() {
  sudo systemctl stop edgevision.service edgevision-perf.service 2>/dev/null || true
  sudo systemctl disable edgevision.service edgevision-perf.service 2>/dev/null || true
  sudo rm -f /etc/systemd/system/edgevision.service /etc/systemd/system/edgevision-perf.service
  sudo systemctl daemon-reload
  log "units removed (configuration in /etc/default/edgevision kept)"
}

case "${1:-install}" in
  install) install_units ;;
  uninstall) uninstall_units ;;
  restart)
    sudo systemctl restart edgevision-perf.service
    sudo systemctl restart edgevision.service
    sudo systemctl --no-pager --lines=20 status edgevision.service || true
    ;;
  *)
    printf 'usage: %s [install|uninstall|restart]\n' "$0" >&2
    exit 2
    ;;
esac
