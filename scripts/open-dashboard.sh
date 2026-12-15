#!/usr/bin/env bash
# Open this machine's dashboard in the browser, logged in (the token comes from .env; after the first visit the
# browser keeps a login cookie for a year, so the plain address http://127.0.0.1:8890 works too).
set -euo pipefail
cd "$(dirname "$0")/.."
tok=$(grep '^JUPYTER_TOKEN=' .env | cut -d= -f2)
url="http://127.0.0.1:8890/?token=$tok"
if grep -qi microsoft /proc/version 2>/dev/null; then     # WSL: open it in the Windows browser
  cmd.exe /c start "" "$url" >/dev/null 2>&1 || explorer.exe "$url" >/dev/null 2>&1 || true
elif command -v xdg-open >/dev/null; then
  xdg-open "$url" >/dev/null 2>&1 &
else
  echo "open this address in a browser on this machine: $url"
fi
