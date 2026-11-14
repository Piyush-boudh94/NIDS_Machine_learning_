#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
[ -x .venv/bin/python ] || ./setup.sh
echo "Open http://127.0.0.1:5050"
exec .venv/bin/python nids-prototype/backend/app.py
