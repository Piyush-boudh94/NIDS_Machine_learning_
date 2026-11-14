#!/usr/bin/env bash
# Creates .venv in the repository root and installs everything needed to run the project (macOS / Linux).
# Needs Python 3.10 - 3.13 (the pinned numpy / scikit-learn versions have no wheels for 3.14+).
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -x .venv/bin/python ]; then
  PY="${PYTHON:-}"
  if [ -z "$PY" ]; then
    for c in python3.12 python3.13 python3.11 python3.10 python3 python; do
      if command -v "$c" >/dev/null 2>&1 &&
         "$c" -c 'import sys; sys.exit(0 if (3,10) <= sys.version_info[:2] <= (3,13) else 1)' 2>/dev/null; then
        PY="$c"; break
      fi
    done
  fi
  if [ -z "$PY" ]; then
    echo "No supported Python (3.10 - 3.13) found. Install Python 3.12 and run ./setup.sh again" >&2
    echo "(or point to one explicitly: PYTHON=/path/to/python3.12 ./setup.sh)." >&2
    exit 1
  fi
  echo "Creating virtual environment .venv with $PY ..."
  "$PY" -m venv .venv
fi
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
echo
echo "Setup complete. Start the app with ./run_prototype.sh  (http://127.0.0.1:5050)"
echo "To re-run the notebook:  .venv/bin/python -m pip install -r requirements-notebooks.txt"
