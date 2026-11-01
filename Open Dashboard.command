#!/bin/bash
set -e
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"
PORT=8050
URL="http://127.0.0.1:${PORT}"
PYTHON="$ROOT/.venv/bin/python"

if [ ! -x "$PYTHON" ]; then
  python3 -m venv "$ROOT/.venv"
fi
if ! "$PYTHON" -c 'import dash, pandas, numpy, plotly, gunicorn' >/dev/null 2>&1; then
  "$PYTHON" -m pip install -r "$ROOT/requirements.txt"
fi

# Reuse the dashboard if it is already running.
if curl -fsS "$URL/_dash-layout" >/dev/null 2>&1; then
  open "$URL"
  exit 0
fi

nohup "$PYTHON" "$ROOT/app.py" >> "$ROOT/dashboard.log" 2>&1 &
echo $! > "$ROOT/.dashboard.pid"
for attempt in {1..60}; do
  if curl -fsS "$URL/_dash-layout" >/dev/null 2>&1; then
    open "$URL"
    echo "EV Charging Atlas is open at $URL"
    echo "Keep the local server running while you use the dashboard."
    exit 0
  fi
  sleep 1
done

echo "The dashboard did not start. Recent log output:"
tail -n 40 "$ROOT/dashboard.log"
exit 1
