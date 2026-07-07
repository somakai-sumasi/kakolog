# mokuroku 動作確認手順

会話で発話された事実をカタログ化する `mokuroku` 層の動作確認手順。
設計の詳細は [`mokuroku-design.md`](./mokuroku-design.md) を参照。

## 前提

- リポジトリルートで作業する (`cd ~/ghq/github.com/somakai-sumasi/kakolog`)
- `uv sync` 済み
- launchd で `kakolog-mcp` を常駐させていれば B/C も使える

データ保存先:
- ノート本文: `~/.kakolog/mokuroku/<topic>.md`
- 検索インデックス: `~/.kakolog/mokuroku.db`

環境変数で上書き可能:
- `KAKOLOG_MOKUROKU_ROOT`: ノートディレクトリ
- `KAKOLOG_MOKUROKU_DB`: 検索インデックスDBのパス

```bash
KAKOLOG_MOKUROKU_ROOT=/tmp/bench-mokuroku \
KAKOLOG_MOKUROKU_DB=/tmp/bench-mokuroku.db \
  uv run python your_bench.py
```

## A. CLI で単体動作確認 (推奨スタート地点)

MCP もサーバー再起動も不要。最短で「ファイル+DB に書ける/検索できる」が確認できる。

### A-1. ノートを1件追加

```bash
uv run python -c "
from kakolog.mokuroku.service.add import add_note
from kakolog.mokuroku.models import ExtractedNote

n = ExtractedNote(
    type='feedback',
    topic='test/sample',
    tags=['demo'],
    content='全角ダッシュは使わない',
    source_excerpt='ユーザー: 全角ダッシュを使わないで',
)
saved = add_note(n, source_session_id='manual-test')
print('saved:', saved.id, saved.topic)
"
```

### A-2. ファイルが作られたか確認

```bash
find ~/.kakolog/mokuroku -type f -name '*.md'
cat ~/.kakolog/mokuroku/test/sample.md
```

frontmatter 付きで保存されていれば OK。

### A-3. 検索

```bash
uv run python -c "
from kakolog.mokuroku.service.search import search
for r in search(query='ダッシュ', limit=5):
    print(f'{r.score:.3f}  {r.entry.topic}  {r.entry.content[:40]}')
"
```

### A-4. topic/tag 一覧

```bash
uv run python -c "
from kakolog.mokuroku.service.topics import list_topics, list_tags
print('topics:', list_topics())
print('tags:  ', list_tags())
"
```

### A-5. 削除

ノート単位 (CLI):
```bash
uv run kakolog mokuroku remove --id <A-1で出たID>
```

topic prefix 一括削除 (テスト残骸の掃除に便利):
```bash
uv run kakolog mokuroku remove --topic-prefix bench/        # 確認プロンプトあり
uv run kakolog mokuroku remove --topic-prefix bench/ --yes  # 確認スキップ
```

全部初期化:
```bash
uv run kakolog mokuroku reset --yes
# あるいは手動で:
# rm -rf ~/.kakolog/mokuroku/ ~/.kakolog/mokuroku.db
```

その他のCLI:
```bash
uv run kakolog mokuroku list-topics                 # 全topic + 件数
uv run kakolog mokuroku list-topics --prefix bench  # prefix絞り込み
uv run kakolog mokuroku list-tags                   # 全tag + 使用回数
```

## B. MCP 経由で動作確認

`mcp_server.py` に `mokuroku_*` ツールを追加したので、launchd の常駐サーバーは
**古いコードを起動中**。一度リロードする。

### B-1. サーバー再起動

```bash
launchctl unload ~/Library/LaunchAgents/com.somakai-sumasi.kakolog.plist
launchctl load   ~/Library/LaunchAgents/com.somakai-sumasi.kakolog.plist
```

### B-2. サーバーが応答しているか確認

streamable-http MCP は session 初期化を必須とするので、`curl` で `tools/list` を直接叩くと
`Bad Request: Missing session ID` が返る。生 HTTP で確認したい場合はプロセスの存在だけ見る:

```bash
launchctl list | grep kakolog
# 上記が PID を返せば常駐起動できている
```

詳細な確認は B-3 (子claudeセッションで実呼び出し) で行う。

### B-3. 別 Claude Code セッションで実際に呼ぶ

現セッション (この会話) は起動時に MCP ツール一覧を取得済みなので、
**新ツールはこのセッションからは見えない**。別ターミナルで `claude` を起動するか、
このセッションを終了して再起動する。

新セッションで:

```
mokuroku_list_topics() を呼んで
```

`[{"topic": "test/sample", "count": 1}]` などが返れば成功。`mokuroku_add` / `mokuroku_search`
なども同様に試せる。エラーが返る場合は次の B-4 でログを見る。

### B-4. サーバーログの確認

```bash
tail -f /tmp/kakolog-mcp.log
```

`mokuroku extraction attempt N/3 failed: ...` のようなエラーが流れていれば、
それが原因。よくあるのは `FileNotFoundError: 'claude'` で、これは launchd 配下に
`claude` バイナリパスが通っていないケース (下記)。

## C. SessionEnd 抽出の動作確認

会話終了時に `claude -p` でハイクを呼んで自動抽出される、設計の本命フロー。

### C-1. 事前準備

- B-1 でサーバー再起動済みであること
- `~/.kakolog/mokuroku/` を空にしておくと差分が見やすい

```bash
rm -rf ~/.kakolog/mokuroku/ ~/.kakolog/mokuroku.db
launchctl unload ~/Library/LaunchAgents/com.somakai-sumasi.kakolog.plist
launchctl load   ~/Library/LaunchAgents/com.somakai-sumasi.kakolog.plist
```

### C-2. 別ターミナルで Claude Code セッションを開く

```bash
cd ~/ghq/github.com/somakai-sumasi/kakolog
claude
```

3〜5ターン程度、覚えてほしそうな発話をする (例: 「全角ダッシュは使わないで」「Pythonのバージョンは3.11.11」など)。

### C-3. セッション終了

```
/exit
```

### C-4. 結果確認

抽出はバックグラウンドtaskで動くので、Haiku応答に応じて数秒〜数十秒の遅延がある。

```bash
sleep 30
find ~/.kakolog/mokuroku -type f -name '*.md'
ls -la ~/.kakolog/mokuroku/
```

各 topic ごとに .md が生成されていれば成功。DB 側でも見える:

```bash
uv run python -c "
from kakolog.mokuroku.service.topics import list_topics, list_tags
print('topics:', list_topics())
print('tags:  ', list_tags())
"
```

## トラブルシュート

### `mokuroku_*` ツールが現セッションから見えない

このセッション起動時の MCP ツール一覧がキャッシュされている。
別ターミナルで `claude` を起動するか、`/exit` → 再起動。

### `launchctl load` で `Bootstrap failed: 5: Input/output error`

すでに load 済み。`unload` を先に走らせる。あるいは:
```bash
launchctl list | grep kakolog
```
で既存プロセスを確認。

### C で .md が生えない / 抽出が走らない

サブプロセスで `claude -p` を呼ぶ際のパス問題か認証問題の可能性が高い。
ログを直接見るのが速い:

```bash
tail -f /tmp/kakolog-mcp.log
```

該当ログのパスは `~/Library/LaunchAgents/com.somakai-sumasi.kakolog.plist` の
`StandardOutPath` / `StandardErrorPath` を参照。

#### `FileNotFoundError: [Errno 2] No such file or directory: 'claude'`

launchd 配下では PATH が継承されないため、`claude` バイナリが見つからない。
本リポジトリの `hooks/start-server.sh` は `~/.local/bin` などを PATH に明示追加して
いるが、ユーザー固有のインストール先がそこに無い場合は環境変数で上書きする:

```bash
launchctl setenv MOKUROKU_CLAUDE_BIN /path/to/your/claude
launchctl unload ~/Library/LaunchAgents/com.somakai-sumasi.kakolog.plist
launchctl load   ~/Library/LaunchAgents/com.somakai-sumasi.kakolog.plist
```

extractor は次の順で `claude` を探す:

1. `MOKUROKU_CLAUDE_BIN` 環境変数
2. PATH 上の `claude` (`shutil.which`)
3. `~/.local/bin/claude`

`mokuroku extraction attempt 1/3 failed: ...` のメッセージが続けて3回出てから
`gave up` で諦めるので、最初の attempt の error type と message を見て切り分ける。

### A で `RuntimeError: mokuroku repository write must be called inside ...`

mokuroku の `add_note` / `remove` を経由せず `repository.insert_entry` などを
直接呼んでいる。サービス層 (`service/add.py` 等) 経由で呼ぶ。

### ファイルは生えたが DB に乗ってない

`lazy_sync` は MCP ツール呼び出し時に走る。CLI で確認するなら手動で起動:
```bash
uv run python -c "
from kakolog.mokuroku.sync import lazy_sync
print(lazy_sync())
"
```

## 関連

- 設計: [`mokuroku-design.md`](./mokuroku-design.md)
- 実装: `src/kakolog/mokuroku/`
- テスト: `tests/mokuroku/` (44件)
- MCP登録: `mcp_server.py` の `mokuroku_*` ツール群
