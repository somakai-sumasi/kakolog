# kakolog

Claude Codeに長期記憶を持たせるエンジン。`~/.claude/projects/**/*.jsonl` をfs watchで常時追従して会話を自動取込し、ハイブリッド検索で過去の記憶を呼び出す。tool_result含む全イベントをraw層 (events) に残し、grep用途にも応える。

参考: [Claude Codeに長期記憶を持たせたら壁打ちの質が変わった](https://zenn.dev/noprogllama/articles/7c24b2c2410213)

## アーキテクチャ

### 全体構成

```
[Claude Code] ──随時追記──> ~/.claude/projects/**/*.jsonl
                                  │ FSEvents (watchdog)
                                  v
[kakolog-mcp :7377 (launchd常駐)]
  ├── watcherスレッド ── 変更検知 → Queue
  ├── ingestスレッド ── uuidカーソル増分取込 → events (raw層) + memories (意味検索層)
  ├── 定期再走査 (毎時) ── 起動時キャッチアップ兼用・通知欠落の保険
  │
  ├── search                (memories 意味検索)
  ├── search_conversations  (events: 発話の全文grep)
  ├── search_tools          (events: tool_use/tool_result検索)
  ├── search_files          (events: ファイル編集履歴)
  ├── list_session_timeline (events: セッション時系列)
  ├── delete_session/restore_session (削除・復元)
  ├── stats
  └── exclude_list/add/remove  (取込除外パス管理)
```

MCPサーバー（streamable-http）方式を採用。launchdで常駐起動し、モデルをメモリに保持。保存はhook不要のpull型で、transcriptに追記されるたびに増分取込する。

- **raw層 (`events`)**: 発話・tool_use・tool_result・ファイル編集履歴を全部残す (embedding無し、FTS5 trigramのみ)。エラーメッセージやBash出力の完全一致grepに使う
- **意味検索層 (`memories`)**: 会話ペアをチャンク化+embedding。FTS5 + ベクトル検索 → RRF統合 → スコープフィルタ → MMR多様性選択（`use_rerank=True`でcross-encoderリランキングも可能）
- **取込**: message uuidベースのカーソルで増分検知。AI応答は伸びるたびに同一ペアをupsert (起点user発言のuuidがキー)。冪等性キーで再読込しても二重登録しない
- **除外パス管理 (`exclude_list/add/remove`)**: `~/.kakolog/config.json` で取込しないプロジェクトパスを管理 (非遡及)。削除は `delete_session` (tombstoneで再取込も防ぐ)

## 検索パイプライン

3段階のパイプラインで検索精度を段階的に高める。

```
クエリ
  │
  ├── FTS5 (Trigramキーワード検索)
  │     └── クエリを単語分割して個別検索
  │         ヒットターム数でランキング
  │
  ├── sqlite-vec (ベクトル検索)
  │     └── Ruri v3-30m で埋め込み
  │         コサイン類似度で上位50件
  │
  v
RRF (Reciprocal Rank Fusion)
  │   └── 両検索の順位を統合 (k=60)
  │       ターム一致率でFTS5側をブースト
  │       時間減衰 (30日半減期) を乗算
  │
  v
スコープフィルタ (SearchScope)
  │   └── project_path / session_id で絞り込み (オプション)
  │
  v
MMR (Maximal Marginal Relevance)
  │   └── 関連性と多様性のバランスで選択 (λ=0.7)
  │       意味的に類似したチャンクの重複を削減
  v
結果 (スコア付き上位N件)
  │
  └── アクセス追跡
        last_accessed_at を現在時刻に更新
        access_count をインクリメント

[オプション: use_rerank=True]
  │
  v
Reranking (Cross-Encoder)
  │   └── japanese-reranker-tiny-v2 (ONNX int8)
  │       RRF上位10件をクエリと文書のペアで精査
  v
MMR → 結果
```

### 検索モード

| モード | 速度 | 精度 | 用途 |
|--------|------|------|------|
| デフォルト (FTS5 + vec → RRF → MMR) | ~15ms | 中 | 通常の検索 |
| リランキング有効 (`use_rerank=True`) | ~400ms | 高 | 精度が必要な時 |

FTS5とベクトル検索はそれぞれ異なる強みを持つ。FTS5は固有名詞やエラーコードの完全一致に強く、ベクトル検索は意味的な類似性を捉える。MMRはデフォルト有効で、類似した結果の重複を削減して多様な情報を返す。リランキングはオプションで、`use_rerank=True`を指定するとCross-Encoderがクエリと文書を直接比較して最終スコアを決定する。

### FTS5 Trigramの選択理由

日本語のキーワード検索にはMeCab等の形態素解析が必要になるが、FTS5のTrigramトークナイザ（3文字ずつの断片に分割）を使えば外部辞書なしで部分文字列検索が可能。プロジェクト固有のクラス名やAPI名の検索に強い。

## チャンク分割の工夫

Claude Codeの会話履歴(JSONL)からターンペアを抽出する際、複数のフィルタリングと統合を適用して検索品質を高めている。

### 1. assistant回答の結合

Claude Codeは1つの質問に対して複数回応答する（ツール実行を挟む）。

```
user:      "503エラーを無視するようにしたい"
assistant: "まず現在の実装を確認します。"     ← 前置き
           [tool_use: Grep, Read ...]
assistant: "ProductServiceでtry-catchを..."  ← 本回答
```

最初の「確認します」だけでなく、ツール実行後の本回答まで結合してチャンクにする。

### 2. MeCab wcostによる重要語判定

短いチャンク (Q+A合計50文字未満) は情報量が少ないことが多いが、プロジェクト固有の用語を含む場合は残す価値がある。

MeCabの単語コスト(wcost)で「珍しさ」を判定:

```
wcost ~4,000  : コミット、設定、テスト     → 一般語、スキップ
wcost ~9,000  : リファクタリング、デプロイ   → 技術専門語、採用
wcost ~13,000 : プロジェクト固有名詞       → 未知語/固有名詞、採用
```

閾値 `WCOST_THRESHOLD = 6000` 以上の名詞が1つでもあれば採用。

### 3. ノイズ除去

- XMLタグ (`<task-notification>`, `<system-reminder>` 等)
- 定型応答 (`No response requested`)
- トリビアル入力 (`y`, `ok`, `続けて` 等)
- 重複チャンクの排除 (完全一致: 同一content+project_pathは1件のみ保存、類似度: 同一project_path内でコサイン類似度≥0.96の既存データはスキップしaccess_count/last_accessed_atを更新)

### 4. 1ペア=1チャンク

チャンクは常に「user発言1つ + それに続くassistant応答の全結合」。pull型ではAI応答が伸びるたびに同一チャンクをupsertするため、境界が明確な1ペア=1チャンクとした (旧方式の短ターン統合mergeは廃止)。ピンポイントなやりとりの検索に強い。

## 技術スタック

| 要素 | 選定 | 備考 |
|------|------|------|
| 埋め込みモデル | [Ruri v3-30m](https://huggingface.co/cl-nagoya/ruri-v3-30m) (256次元) | 日本語特化。37Mパラメータで OpenAI text-embedding-3-large を上回る性能 |
| リランカー | [japanese-reranker-tiny-v2](https://huggingface.co/hotchpotch/japanese-reranker-tiny-v2) (ONNX int8) | Ruri v3ベースの日本語Cross-Encoder |
| DB | SQLite (FTS5 trigram + sqlite-vec) | 単一ファイル、外部サービス不要 |
| 形態素解析 | MeCab (IPAdic) | チャンクフィルタリング時の重要語判定 |
| Linter/Formatter | [Ruff](https://docs.astral.sh/ruff/) | `ruff check` + `ruff format` |
| テスト | pytest + pytest-cov | ユニットテスト79件 |
| CI | GitHub Actions | PR・push時にlint + testを自動実行 |
| Python | 3.11.11 | SQLite拡張対応ビルドが必要 |
| パッケージ管理 | uv | |

## セットアップ

### 前提条件

- macOS (Apple Silicon)
- Homebrew
- pyenv

### インストール

```bash
# MeCab
brew install mecab mecab-ipadic

# Python 3.11.11 (SQLite拡張対応ビルド)
PYTHON_CONFIGURE_OPTS="--enable-loadable-sqlite-extensions" \
LDFLAGS="-L/opt/homebrew/opt/sqlite/lib" \
CPPFLAGS="-I/opt/homebrew/opt/sqlite/include" \
pyenv install 3.11.11

# プロジェクト
git clone https://github.com/somakai-sumasi/kakolog.git
cd kakolog
pyenv local 3.11.11
uv sync
```

## 使い方

### MCP登録

```bash
# グローバルに登録（全プロジェクトで利用可能）
claude mcp add -s user --transport http kakolog http://127.0.0.1:7377/mcp
```

### CLI

```bash
uv run kakolog search "認証エラーの対応方法"   # 手動検索
uv run kakolog stats                          # 統計
```

過去セッションの取り込みは不要 (サーバー起動時のキャッチアップが全transcriptを自動取込する)。

### 開発

```bash
uv run ruff check src/ tests/      # lint
uv run ruff format src/ tests/     # フォーマット
uv run pytest -v                   # テスト実行
```

GitHub ActionsのCIでPR・push時にlint + testが自動実行される。

### launchd自動起動 (macOS)

`~/Library/LaunchAgents/com.somakai-sumasi.kakolog.plist` を作成してサーバーを常駐させる。詳細と旧push型 (SessionEnd hook方式) からの移行手順は [hooks-setup.md](hooks-setup.md) を参照。

## パフォーマンス

実測値 (2026-09-24 カットオーバー時):

| 観点 | 結果 |
|------|------|
| 検索レスポンス | ~15ms (リランキング有効時: ~400ms) |
| 初回キャッチアップ (245 transcript) | ~2.5分 |
| 増分取込 | 追記のたびに数十ms〜 (embedding含む) |
| 常駐メモリ | ~627MB |
| DBサイズ | ~150MB (events 25k件 + memories 5.4k件) |

## ファイル構成

```
src/kakolog/
├── mcp_server.py         # MCPサーバー (FastMCP, streamable-http, port 7377) + watcher起動
├── ingest/
│   ├── parser.py         # JSONLレコード → events行への分解 (純粋関数)
│   ├── service.py        # 増分取込 (uuidカーソル・除外判定・memories upsert・poison隔離)
│   └── watcher.py        # fs watch (watchdog) + ingestスレッド + 定期再走査
├── service/
│   ├── __init__.py       # サービス層共通処理 (touch_memories)
│   ├── search.py         # memories検索 (FTS5+vec → RRF → 時間減衰 → MMR → Reranking)
│   ├── search_events.py  # events検索 (grep系4種)
│   ├── similarity.py     # ベクトル類似度による重複チェック
│   └── delete.py         # セッション削除・復元 (tombstone)
├── models.py             # ドメインモデル (Memory, SearchResult, SearchScope, ConversationPair, Stats)
├── reranker.py           # japanese-reranker-tiny-v2 (ONNX int8, Cross-Encoder)
├── repository.py         # memoriesのデータ操作 (挿入・検索・統計・upsert)
├── events_repository.py  # events / session_meta / ingest_cursor / ingest_failures のデータ操作
├── db.py                 # SQLite接続 (thread-local, WAL) ・スキーマ管理
├── chunker.py            # 会話ペア→TurnChunk変換 (ノイズフィルタ+MeCab重要語判定)
├── embedder.py           # Ruri v3-30m (CPU, 256次元) + cosine_similarity
├── cli.py                # 手動検索・stats用CLI
├── config.py             # ユーザー設定 (~/.kakolog/config.json, 除外パス管理, 類似度閾値)
└── migrations/           # スキーマ変更の記録 (起動時に自動適用)
tests/
├── conftest.py           # 共通フィクスチャ (in-memory DB, embedderモック等)
├── test_ingest.py        # pull型取込テスト (parser / service / watcher)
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

## 設計判断

### MCP streamable-http + launchd常駐

MCPのstdioトランスポートはセッション中は常駐するが、プロセスが死んだ場合にセッション内で自動復帰しない。streamable-httpにしてlaunchdで常駐させることで、モデルロード（~30秒）は起動時1回のみとなり、プロセス死亡時もlaunchdが自動再起動する。

### Ruri v3-30m (310mではなく30m)

310mモデルは精度が高い (JMTEB 77.24 vs 74.51) が、常駐で1.2GB消費+エンコードが遅い。30mは37Mパラメータで256次元ながら、OpenAI text-embedding-3-large (JMTEB 73.97) を上回る。コストパフォーマンスで30mを選択。

### CPU強制 (MPSではなく)

Apple SiliconのMPS (Metal Performance Shaders) を使うと、バッチエンコード時にメモリ不足でPCがクラッシュした（62GBバッファ確保エラー）。`device="cpu"`を強制して安定動作を優先。

### LLM不使用のチャンク分割

LLMで要約・分割すればチャンク品質は上がるが、セッション終了のたびにAPIコストが発生する。MeCabのwcost判定やルールベースのノイズフィルタで、LLMなしでも実用的な品質を実現。

### 長いチャンクは分割しない

10,000文字超のチャンクもあるが、ルールベースで意味単位の分割は難しく、文脈が切れるリスクがある。FTS5がフルテキストをインデックスするため、キーワード検索で補完される。

## License

MIT
