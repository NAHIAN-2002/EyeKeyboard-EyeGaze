#!/usr/bin/env bash
# EyeKeyboard launcher for Linux / macOS: sets everything up the first time, then starts the keyboard.
#   ./start.sh --mock          try it with the mouse (no webcam)
#   ./start.sh                 real gaze
# Any options are passed on to keyboard_app.py (see ./start.sh --help).
set -e
cd "$(dirname "$0")"

PY=""
for cand in python3.12 python3.11 python3.10 python3; do
  if command -v "$cand" >/dev/null 2>&1 && "$cand" -c 'import sys; sys.exit(0 if (3,10) <= sys.version_info[:2] <= (3,12) else 1)'; then
    PY="$cand"; break
  fi
done
if [ -z "$PY" ]; then
  echo "EyeKeyboard needs Python 3.10, 3.11 or 3.12 (MediaPipe has no build for newer versions)." >&2
  exit 1
fi

if [ ! -d .venv ]; then
  echo "Creating the Python environment (first run only)..."
  "$PY" -m venv .venv
fi
. .venv/bin/activate

STAMP=".venv/.requirements-stamp"
SUM="$(python -c 'import hashlib,sys; print(hashlib.md5(open("requirements.txt","rb").read()).hexdigest())')"
if [ ! -f "$STAMP" ] || [ "$(cat "$STAMP")" != "$SUM" ]; then
  echo "Installing requirements (first run only, needs internet)..."
  python -m pip install -q --upgrade pip
  python -m pip install -q -r requirements.txt
  echo "$SUM" > "$STAMP"
fi
exec python keyboard_app.py "$@"
