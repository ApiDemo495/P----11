#!/usr/bin/env bash
# Optional Codespace / VPS helper to install an hourly cron entry for P----11
# headless shadow logging (`scripts/log_frontier_shadow.py`).
set -euo pipefail
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${REPO_DIR}/.venv/bin/python"
[ -x "$PY" ] || PY="python3"
LINE="5 * * * * cd '${REPO_DIR}' && '${PY}' scripts/log_frontier_shadow.py >> '${REPO_DIR}/data/shadow_cron.log' 2>&1"
(crontab -l 2>/dev/null | grep -v "log_frontier_shadow.py" || true; echo "$LINE") | crontab -
echo "Installed hourly shadow logger cron:"
echo "  $LINE"
