#!/bin/bash
# launchd 配下では PATH を継承しないため、mokuroku 抽出が subprocess で
# `claude` CLI を起動できるよう PATH を補強してから起動する。
SCRIPT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
export PATH="$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:$PATH"
exec "$SCRIPT_DIR/.venv/bin/kakolog-mcp"
