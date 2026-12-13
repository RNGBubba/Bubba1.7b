#!/usr/bin/env bash
# Thin Linux shell. The checks, prompts and install decisions live in
# TrainWebsite/setup_one_stop.py.
set -u

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SHARED="$ROOT/TrainWebsite/setup_one_stop.py"
PY=""

for candidate in python3.12 python3; do
  if command -v "$candidate" >/dev/null 2>&1; then
    if "$candidate" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 12) else 1)' >/dev/null 2>&1; then
      PY="$candidate"
      break
    fi
  fi
done

if [ -n "$PY" ]; then
  exec "$PY" "$SHARED" "$@"
fi

echo
echo "Python 3.12 or newer is missing."
echo "Exact install command (Debian/Ubuntu):"
echo "  sudo apt-get install -y python3.12 python3.12-venv"
echo "Administrator rights: yes. The command is not run silently."
printf 'Run it now? [y/N]: '
read -r answer
case "${answer:-}" in
  y|Y|yes|YES)
    sudo apt-get install -y python3.12 python3.12-venv
    code=$?
    if [ "$code" -ne 0 ]; then
      echo "Python install failed. Read the reason above."
      exit 1
    fi
    for candidate in python3.12 python3; do
      if command -v "$candidate" >/dev/null 2>&1; then
        if "$candidate" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 12) else 1)' >/dev/null 2>&1; then
          echo "Python install finished; continuing without a restart."
          exec "$candidate" "$SHARED" "$@"
        fi
      fi
    done
    echo "Python install finished. Run ./Setup.sh again."
    exit 0
    ;;
esac

URL="https://www.python.org/downloads/"
if command -v curl >/dev/null 2>&1 && curl -fsSI --max-time 10 "$URL" >/dev/null 2>&1; then
  echo "Vendor link checked: HTTP 200"
  echo "$URL"
elif command -v wget >/dev/null 2>&1 && wget --spider --timeout=10 "$URL" >/dev/null 2>&1; then
  echo "Vendor link checked: reachable"
  echo "$URL"
else
  echo "The vendor link could not be checked. No link was printed."
  exit 1
fi

printf 'Open the Python download page in your browser? [y/N]: '
read -r answer
case "${answer:-}" in
  y|Y|yes|YES)
    if command -v xdg-open >/dev/null 2>&1; then
      xdg-open "$URL" >/dev/null 2>&1 &
    else
      echo "No browser opener was found. Use the URL above."
    fi
    ;;
esac
exit 1
