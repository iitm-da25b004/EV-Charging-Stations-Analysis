#!/bin/bash
ROOT="$(cd "$(dirname "$0")" && pwd)"
PID_FILE="$ROOT/.dashboard.pid"
if [ -f "$PID_FILE" ]; then
  PID="$(cat "$PID_FILE")"
  if kill -0 "$PID" 2>/dev/null; then
    kill "$PID"
    echo "Stopped the local EV Charging Atlas server."
  else
    echo "The local dashboard server is not running."
  fi
  rm -f "$PID_FILE"
else
  echo "No dashboard process was recorded."
fi
