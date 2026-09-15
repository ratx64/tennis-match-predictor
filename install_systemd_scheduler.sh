#!/usr/bin/env bash
set -euo pipefail

SERVICE_NAME="${1:-moneyball-tennis-scheduler}"
RUN_AS_USER="${2:-${SUDO_USER:-$USER}}"

if [[ "$EUID" -ne 0 ]]; then
  echo "Run as root: sudo ./install_systemd_scheduler.sh [service-name] [user]"
  exit 1
fi

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SERVICE_FILE="/etc/systemd/system/${SERVICE_NAME}.service"
SERVICE_LAUNCHER="${ROOT_DIR}/run_scheduler_service.sh"

if [[ ! -x "$SERVICE_LAUNCHER" ]]; then
  chmod +x "$SERVICE_LAUNCHER"
fi

cat >"$SERVICE_FILE" <<EOF
[Unit]
Description=Moneyball Tennis Betbot Scheduler
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=${RUN_AS_USER}
WorkingDirectory=${ROOT_DIR}
ExecStart=${SERVICE_LAUNCHER}
Restart=on-failure
RestartSec=15
TimeoutStopSec=60
KillSignal=SIGINT
Environment=PYTHONUNBUFFERED=1
Environment=FEATURES_SINCE_YEAR=2010
MemoryHigh=2500M
MemoryMax=3200M
OOMPolicy=stop

[Install]
WantedBy=multi-user.target
EOF

systemctl daemon-reload
systemctl enable --now "$SERVICE_NAME"
systemctl status "$SERVICE_NAME" --no-pager

echo "Installed and started ${SERVICE_NAME}.service"
echo "Launcher: ${SERVICE_LAUNCHER}"
