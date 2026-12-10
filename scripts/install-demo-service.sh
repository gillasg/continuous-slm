#!/usr/bin/env bash
# Install / refresh the Phase 5 demo as a systemd *user* service.
#   bash scripts/install-demo-service.sh [port]
# Requires a venv with fastapi+uvicorn (see reports/phase5-live-demo.md).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PORT="${1:-8770}"
UNIT_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
mkdir -p "$UNIT_DIR"
sed "s|^WorkingDirectory=.*|WorkingDirectory=$ROOT|;
     s|^Environment=PYTHONPATH=.*|Environment=PYTHONPATH=$ROOT/src|;
     s|^Environment=CONTINUOUS_SLM_DEMO_PORT=.*|Environment=CONTINUOUS_SLM_DEMO_PORT=$PORT|" \
  "$ROOT/scripts/continuous-slm-demo.service" > "$UNIT_DIR/continuous-slm-demo.service"
systemctl --user daemon-reload
systemctl --user enable --now continuous-slm-demo.service
sleep 1
systemctl --user --no-pager status continuous-slm-demo.service | head -12
echo "demo: http://127.0.0.1:$PORT/"
