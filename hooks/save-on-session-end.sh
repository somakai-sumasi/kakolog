#!/bin/bash
# SessionEnd hook: MCPサーバーのHTTPエンドポイントに転送する
# mokuroku抽出LLMの子セッションは MOKUROKU_CHILD=1 で識別して自己再帰を止める
if [ "$MOKUROKU_CHILD" = "1" ]; then
  exit 0
fi
INPUT=$(cat)
curl -s -X POST http://127.0.0.1:7377/hook/save \
  -H "Content-Type: application/json" \
  -d "$INPUT" > /dev/null &
