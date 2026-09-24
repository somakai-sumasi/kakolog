# kakolog

Claude Code長期記憶エンジンの開発リポジトリ。

`~/.claude/projects/**/*.jsonl` をfs watchで常時追従し (pull型)、raw層 (events) と意味検索層 (memories) に増分取込する。このファイルはkakolog自体の開発・改善時の参照用。設計の経緯は `docs/pull-ingest-design.md` を参照。

## アーキテクチャ

MCPサーバー（streamable-http）方式。launchdで常駐起動し、Claude CodeはHTTPで接続する。保存はhookではなくfs watchによるpull型。

```
[Claude Code] --随時追記--> ~/.claude/projects/**/*.jsonl
                                  │ FSEvents (watchdog)
                                  v
[kakolog-mcp (launchd常駐, :7377)]
  ├── watcherスレッド ─ 変更検知 → Queue (dirtyフラグ方式)
  ├── ingestスレッド (1本) ─ uuidカーソル増分取込
  │     └─ parser → 除外判定 → 単一TX (events + session_meta + memories upsert + cursor)
  ├── 定期再走査 (毎時) ─ 起動時キャッチアップ兼用・FSEvents通知欠落の保険
  │
  ├── search                (memories 意味検索: FTS5 + vec → RRF → MMR → Reranking)
  ├── search_conversations / search_tools / search_files / list_session_timeline (events grep)
  ├── delete_session / restore_session (tombstone)
  ├── stats
  └── exclude_list/add/remove  (取込除外パス管理)
```

## 技術スタック

| 要素 | 選定 | 備考 |
|------|------|------|
| インターフェース | MCP (streamable-http) | `mcp[cli]` パッケージ、FastMCP、port 7377 |
| 埋め込みモデル | Ruri v3-30m (256次元) | CPU強制。30mでOpenAI text-embedding-3-largeを上回る |
| リランカー | japanese-reranker-tiny-v2 (ONNX int8) | RRF上位10件をcross-encoderで精査 |
| DB | SQLite (FTS5 trigram + sqlite-vec, WAL) | `~/.kakolog/memory.db`。memories + events + ingest_cursor 同居 |
| fs watch | watchdog (FSEvents) | pull型取込のトリガー |
| 形態素解析 | MeCab (IPAdic) | チャンクフィルタリング時の重要語判定 |
| Linter/Formatter | Ruff | `ruff check` + `ruff format` |
| テスト | pytest + pytest-cov | ユニットテスト (`uv run pytest` で全件実行) |
| CI | GitHub Actions | lint + test を自動実行 |
| Python | 3.11.11 | SQLite拡張対応ビルドが必要 |

## ファイル構成

```
src/kakolog/
├── mcp_server.py         # MCPサーバー (FastMCP, streamable-http, port 7377) + watcher起動
├── ingest/
│   ├── parser.py         # JSONLレコード → events行への分解 (純粋関数、DROP_TYPES allowlist)
│   ├── service.py        # 増分取込 (uuidカーソル・除外判定・memories upsert・poison隔離・retry_failures)
│   └── watcher.py        # fs watch (watchdog) + ingestスレッド + 毎時再走査
├── service/
│   ├── __init__.py       # サービス層共通処理 (touch_memories)
│   ├── search.py         # memories検索 (FTS5+vec → RRF → 時間減衰 → MMR → Reranking)
│   ├── search_events.py  # events検索 (search_conversations/search_tools/search_files/list_session_timeline)
│   ├── similarity.py     # ベクトル類似度による重複チェック (_find_similar)
│   └── delete.py         # delete_session / restore_session (tombstone)
├── models.py             # ドメインモデル (Memory, SearchResult, SearchScope, ConversationPair, Stats)
├── repository.py         # memoriesのデータ操作 (CRUD + FTS5検索 + ベクトル検索 + upsert)
├── events_repository.py  # events / session_meta / ingest_cursor / ingest_failures のデータ操作
├── db.py                 # SQLite接続 (thread-local, WAL, BEGIN IMMEDIATE) ・スキーマ・migration自動適用
├── db_util.py            # DB↔Model変換ユーティリティ (from_row, columns_of)
├── reranker.py           # japanese-reranker-tiny-v2 (ONNX int8, Cross-Encoder)
├── chunker.py            # 会話ペア→TurnChunk変換 (1ペア1チャンク、MeCab重要語判定)
├── cleaner.py            # テキストクリーニング・ノイズ除去
├── embedder.py           # Ruri v3-30m (CPU, 256次元) + cosine_similarity
├── cli.py                # 手動検索・stats用CLI
├── config.py             # ユーザー設定 + 除外ポリシー + SIMILARITY_THRESHOLD
└── migrations/           # スキーマ変更の記録 (db.pyが起動時に自動適用)
tests/
├── conftest.py           # 共通フィクスチャ (in-memory DB, embedderモック等)
├── test_ingest.py        # pull型取込テスト (parser / cursor / 除外 / upsert / watcher再走査)
├── test_chunker.py       # チャンク分割テスト
├── test_config.py        # 設定I/O、パス除外判定テスト
├── test_db.py            # スキーマ作成、冪等性テスト
├── test_embedder.py      # 埋め込みモデルモックテスト
├── test_repository.py    # CRUD操作、統計テスト
├── test_search.py        # RRF、MMR、時間減衰テスト
└── test_service.py       # touch_memories・類似度チェックテスト
.github/workflows/
└── ci.yml                # GitHub Actions (lint + test)
hooks/
└── start-server.sh       # launchd用サーバー起動スクリプト
```

## セットアップ

README.md を参照。Python 3.11.11 (SQLite拡張対応ビルド) + MeCab が必要。

## コマンド

```bash
uv run kakolog search "クエリ"      # 手動検索
uv run kakolog stats               # 統計

# 開発
uv run ruff check src/ tests/      # lint
uv run ruff format src/ tests/     # フォーマット
uv run pytest -v                   # テスト実行
uv run pytest -v --tb=short        # テスト実行 (短縮出力)
```

過去セッションの一括インポートは不要 (サーバー起動時のキャッチアップが自動取込)。
**注意: `rm ~/.kakolog/memory.db` での全再構築は禁止**。Claude Codeは古いtranscriptを
cleanupPeriodDaysで削除するため、ソースが消えたmemoriesは再構築で永久に失われる。

## MCP登録

launchdでサーバーを常駐させた上で、HTTPトランスポートで登録する:

```bash
# launchd登録 (初回のみ)
cp ~/Library/LaunchAgents/com.somakai-sumasi.kakolog.plist ~/Library/LaunchAgents/
launchctl load ~/Library/LaunchAgents/com.somakai-sumasi.kakolog.plist

# MCP登録
claude mcp add -s user --transport http kakolog http://127.0.0.1:7377/mcp
```

stdioで登録するとセッション起動時にポート競合して接続失敗する。

## チャンク分割・検索パイプライン

詳細はREADME.mdを参照。概要:

- **取込**: fs watch → uuidカーソル増分取込 → parser (1レコード→N events行、冪等キー UNIQUE(source_uuid, type, block_index)) → 除外判定 (record単位のcwd/sdk-cli/tombstone) → 単一TXで events + memories + cursor
- **memories upsert**: assistant応答検知 → parentUuid遡及で起点user決定 → eventsからペア再構成 → clean → 1ペア1チャンク (相槌フィルタ: MeCab wcost閾値6000) → embedding → `source_user_uuid` キーでupsert
- **検索**: FTS5(`content`) + sqlite-vec → RRF(k=60) × 時間減衰(30日半減期) → SearchScopeフィルタ(project_path/session_id) → MMR(λ=0.7) → [オプション] Reranking → アクセス追跡(last_accessed_at更新+access_countインクリメント)
- **保存時重複チェック**: 起点user uuidで既存行があればUPDATE。無ければ完全一致 (移行期safety net、同一sessionのみuuid紐付け) → ベクトル類似度チェック(同一project_path内、閾値0.96、新規INSERT時のみ) → 類似データはinsertスキップしaccess_count/last_accessed_atを更新

## データモデル

- ドメインモデル(`Memory`, `SearchResult`, `SearchScope`, `ConversationPair`, `Stats`)は `models.py` に集約。全て `frozen=True` の dataclass
- `SearchScope` は検索フィルタのValue Object（`project_path`, `session_id`）。`SearchScope.of()` ファクトリで全フィールドNoneならNoneを返す。MCP→Service→Repositoryの3層を `scope: SearchScope | None` で統一
- `SearchResult` は `Memory` のラッパー（`memory: Memory` + `score: float`）。`id`プロパティのみ委譲、他は`result.memory.*`でアクセス
- タイムスタンプは全て `datetime` 型に統一（`ConversationPair.timestamp`, `SessionMeta.first_timestamp`, `MemoryToSave.last_accessed_at`含む）。DBの `TIMESTAMP` カラムは `detect_types=PARSE_DECLTYPES` + カスタムコンバータで自動変換
- `db_util.from_row(row, ModelClass)` で汎用的にsqlite3.Row→dataclass変換。`columns_of(ModelClass)` でSELECT句を自動生成
- DB接続は `contextvars` で暗黙管理。`get_conn()` で自動取得、書き込み時のみ `with transaction():` を使用。transactionはネスト対応（最外側のみcommit/rollback）
- DBカラムは `session_id` / `user_turn`(表示用) / `agent_turn`(表示用) / `content`(embedding・FTS用全文) / `created_at` / `last_accessed_at` / `access_count`(検索ヒット回数)
- `content` のフォーマットは `U: {user}\nA: {agent}` で統一（`_format_content()` で生成）。統合チャンクは `\n\n` 区切りで複数ペアを連結
- `touch_memories()` は `service/__init__.py` に定義。トランザクション内で呼び出すこと。search/save両方から利用

## Gotchas

- pyenv 3.11.11必須。3.11.0は`enable_load_extension`非対応でsqlite-vecが動かない
- PyTorchはMPSを自動使用しようとする → `device="cpu"`で強制(embedder.py)
- ONNXモデルはプラットフォーム自動判定(ARM→qint8_arm64, x86→qint8_avx2)
- MeCabのmecabrcはchunker.pyが自動検出(`mecab-config` → フォールバックパス)
- DB接続はthread-local。`asyncio.to_thread` はcontextvarsをコピーするため、contextvars管理だと接続がスレッドを跨いで共有されてしまう
- transcriptのJSONLは追記専用と前提。未知のレコードtypeは `ingest_failures` に隔離される (新type検知)。パーサ修正後は `retry_failures()` で再処理
- launchdはこのリポジトリの `.venv/bin/kakolog-mcp` を直接実行する。ブランチを切り替えたまま再起動するとそのブランチのコードが本番で動く点に注意

## MCPツールのdescription指針

- **1〜2文が標準**（公式SDK例: `"""Add two numbers"""` `"""Get weather for a city."""`）
- パラメータ説明はdescriptionではなくスキーマ（型ヒント・引数）に任せる
- LLMの行動に影響する場合（クエリの書き方など）は2文目に補足してよい
- searchツールの場合: 「具体的な語を含む自然言語クエリ」がFTS5+ベクトル両方に効いて最も精度が高い（キーワード列挙はFTSにしか効かず、スコアが約半分になる）

## TODO

- [ ] チャンクのメタデータ抽出 (ファイルパス、コマンド等)
