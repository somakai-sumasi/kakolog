# セットアップガイド

hookは不要 (旧push型の名残でファイル名だけ残している)。保存はサーバー常駐時のfs watchが自動で行う。
前提環境 (Python 3.11.11 / MeCab) はREADME.mdを参照。

## 新規セットアップ

### 1. インストール

```bash
cd /path/to/kakolog
uv sync
```

### 2. サーバー自動起動 (macOS)

`~/Library/LaunchAgents/com.somakai-sumasi.kakolog.plist` を作成:

```xml
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>com.somakai-sumasi.kakolog</string>
    <key>ProgramArguments</key>
    <array>
        <string>/path/to/kakolog/hooks/start-server.sh</string>
    </array>
    <key>RunAtLoad</key>
    <true/>
    <key>KeepAlive</key>
    <true/>
    <key>StandardOutPath</key>
    <string>/tmp/kakolog-mcp.log</string>
    <key>StandardErrorPath</key>
    <string>/tmp/kakolog-mcp.log</string>
</dict>
</plist>
```

```bash
launchctl load ~/Library/LaunchAgents/com.somakai-sumasi.kakolog.plist
```

初回起動時に `~/.claude/projects/**/*.jsonl` の全transcriptを自動キャッチアップする
(過去分の一括インポート作業は不要)。スキーマは起動時に自動作成・自動migrationされる。

### 3. MCP登録

```bash
claude mcp add -s user --transport http kakolog http://127.0.0.1:7377/mcp
```

stdioで登録するとセッション起動時にポート競合して接続失敗するため、必ずhttpで登録する。

### 4. 動作確認

```bash
# MCPサーバー稼働確認
curl -s http://127.0.0.1:7377/mcp

# CLI検索
uv run kakolog search "検索キーワード"

# 統計
uv run kakolog stats
```

## 旧push型 (SessionEnd hook方式) からの移行

旧構成のまま新コードに更新すると、settings.jsonに残ったSessionEnd hookが
削除済みの `hooks/save-on-session-end.sh` を叩いて毎回失敗する。以下の手順で移行する。

### 1. 旧サーバーを停止

```bash
launchctl unload ~/Library/LaunchAgents/com.somakai-sumasi.kakolog.plist
```

### 2. DBをバックアップ

```bash
sqlite3 ~/.kakolog/memory.db ".backup ~/.kakolog/memory.db.backup-$(date +%Y%m%d)"
```

WALモードのため `cp` ではなく `sqlite3 .backup` を使う (未チェックポイント分の欠落を防ぐ)。

### 3. SessionEnd hookを撤去

`~/.claude/settings.json` の `hooks.SessionEnd` から
`save-on-session-end.sh` のエントリを削除する (バックアップを取ってから)。

サーバー再起動より先に行うこと (旧hookと新watcherの二重保存を防ぐ)。
この間に終了したセッションも起動時キャッチアップが拾うため欠損しない。

### 4. 新コードでサーバーを起動

```bash
cd /path/to/kakolog && git pull && uv sync
launchctl load ~/Library/LaunchAgents/com.somakai-sumasi.kakolog.plist
```

起動時にスキーマmigration (events / session_meta / ingest_cursor 等の追加) が自動適用され、
続けて全transcriptのキャッチアップが走る (数百セッションで数分程度)。
既存のmemoriesはそのまま残り、キャッチアップは境界 (取込済みuuid) を記録して二重保存しない。

MCP登録・launchd plistは変更不要。

### 5. 移行の確認

```bash
# キャッチアップ完了 (取込失敗が0件であること)
sqlite3 ~/.kakolog/memory.db "SELECT COUNT(*) FROM ingest_failures;"

# events取込済み件数
sqlite3 ~/.kakolog/memory.db "SELECT COUNT(*) FROM events;"

# ログにTracebackがないこと
grep -c Traceback /tmp/kakolog-mcp.log
```

会話してからtranscriptに追記された内容が `search_conversations` でヒットすれば、
ライブ取込も動いている。
