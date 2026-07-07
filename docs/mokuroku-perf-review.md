# mokuroku 速度レビュー (実装側への確認事項)

`docs/mokuroku-quickstart.md` の手順A完走後に、追加で速度計測した結果と
実装側に確認したい点をまとめる。

実施日: 2026-06-30
環境: Python 3.11.11 (.venv 内)、`uv run pytest`、`uv run python -c "..."`、macOS Darwin 25.5.0

## 結果サマリ

通常運用は十分速い。気になる点は3つ。

### 良好

| 操作 | 速度 | 備考 |
|---|---|---|
| import + Ruri 初回ロード | 3253 ms | launchd常駐なら起動時1回のみ |
| add (cold, 初回embed込み) | 3989 ms | 同上 |
| add (warm, 1 topic 1 note) | 8.9 ms (avg) | |
| search warm (1〜151件) | 6.6〜7.5 ms (avg) | 件数増でも変わらず |
| search + `type_` filter | 6.9 ms | |
| search + `topic_prefix` filter | 6.3 ms | |
| search (no-query, filter only) | 0.3 ms | |
| list_topics / list_tags | 0.04〜0.05 ms | |
| lazy_sync (差分なし) | 0.45 ms | |
| lazy_sync (1 ファイル変更、20 notes) | 60 ms | embed 2.24 ms/件で妥当 |
| lazy_sync (5 ファイル変更、100 notes) | 339 ms | 同上 |

## 確認したい点 (3つ)

### 1. 同一 topic に notes を蓄積すると per-note add が線形劣化

#### 観測

50件を pattern A/B で投入して比較:

| パターン | per-note add (avg) |
|---|---|
| A. 50ファイルに1件ずつ分散 (`bench/scatter000` 〜 `bench/scatter049`) | 8.9 ms (一定) |
| B. 1ファイルに50件集約 (`bench/concentrate`) | 18.8 ms (1件目 7.7 ms → 50件目 26.6 ms) |

線形に劣化している。100件入れたら 50件目で 26.6 ms なので、
1ファイル100件で約 50 ms/件 までいくと推定。

#### 仮説

`file_io` の append 処理が「frontmatter付きで全 notes を読込 → 末尾に追加 → 全書出」
になっていて、ファイル内 notes 数 N に対して O(N) の I/O が発生している。
真の append (バイト末尾に frontmatter ブロックを追記するだけ) ではない実装に
なっているのではないか。

#### 確認してほしいこと

- 現状実装は append が O(N) で正しいか (全読込 → 全書出 になっているか)
- 同一topic多数notes運用 (例: `decision/auth` に20件以上) を想定しているか
  - 想定している場合、append 専用パス (純追記) に切り替える価値があるか
  - 想定していない場合、1ファイル当たり notes 数の上限とか提案できないか
- 過去ログ一括import (`kakolog-import` 相当を mokuroku でやる場合) の所要時間試算

### 2. lazy_sync が dirty mark 以上を upsert している疑い

#### 観測

```
lazy_sync (1 file dirty,  20 notes 入り): upserted=30
lazy_sync (5 files dirty, 100 notes 入り): upserted=151
```

`upserted` が dirty mark したファイル内の notes 数を超えている。
2回目の lazy_sync で 151 件は、bench/* 100 件 + 既存 51 件 (warmup + scatter +
concentrate の bench/_w 等の生き残り) を全件再 upsert している可能性が高い。

#### 仮説

dirty mark したファイルだけ再 embed する設計だったとすると、現状は
「mtime チェック → mtime 変更されたファイルを embed 再計算」ではなく、
「全ファイルの mtime をスキャン → file_mtime と比較 → 変わっていれば再計算」
になっていて、過去に削除した notes の痕跡(?)か、別の理由で全件処理されている。

embed 再計算自体は速い (2.24 ms/件 のバッチ) ので実害は薄いが、
**lazy_sync が「触ったファイルだけ処理する」想定なら挙動が違う**。

#### 確認してほしいこと

- lazy_sync の意図された動作は「mtime 変更ファイルだけ」か「全件チェック」か
- upserted カウントが dirty mark を超える理由 (実装の挙動を確認)
- 数千 notes 規模になった時の lazy_sync 全件処理コストの見積もり

### 3. テスト残骸を一掃する CLI/サブコマンドがほしい

#### 観測

ベンチスクリプトが例外で抜けると、`bench/*` topic と DB エントリが残る。
今回 51件残っていて、手動で以下を実行する必要があった:

```python
from kakolog.mokuroku.service.topics import list_topics
from kakolog.mokuroku.repository import list_entries
from kakolog.mokuroku.service.remove import remove
for t in list_topics():
    if t['topic'].startswith('bench/'):
        for e in list_entries(topic_prefix=t['topic']):
            remove(e.id)
import shutil; shutil.rmtree('/Users/ueki/.kakolog/mokuroku/bench')
```

#### 確認してほしいこと

- `mokuroku notes remove --topic-prefix bench/` のような bulk delete CLI を
  入れる価値はあるか (テスト・実験用)
- もしくは contextmanager 的に「テスト用 mokuroku ディレクトリ」を分けられる
  仕組みがあるとよりよい

## 再現手順

### 1 の再現 (per-note 線形劣化)

```bash
uv run python -c "
import time
from kakolog.mokuroku.service.add import add_note
from kakolog.mokuroku.service.remove import remove
from kakolog.mokuroku.models import ExtractedNote

# warmup
add_note(ExtractedNote(type='reference', topic='bench/_w', tags=[],
                       content='w', source_excerpt='x'), source_session_id='b')

# B: 1ファイルに50件
ids = []
times = []
for i in range(50):
    ts = time.perf_counter()
    n = add_note(
        ExtractedNote(type='reference', topic='bench/concentrate', tags=[],
                      content=f'集約{i}', source_excerpt='x'),
        source_session_id='b',
    )
    times.append((time.perf_counter()-ts)*1000)
    ids.append(n.id)
print(f'1件目: {times[0]:.1f}ms / 25件目: {times[24]:.1f}ms / 50件目: {times[49]:.1f}ms')
for i in ids:
    remove(i)
"
```

### 2 の再現 (lazy_sync の upserted 数)

```bash
uv run python -c "
import os, time
from kakolog.mokuroku.service.add import add_note
from kakolog.mokuroku.sync import lazy_sync
from kakolog.mokuroku.models import ExtractedNote
from kakolog.mokuroku.file_io import topic_to_file_path

# 20件入れて1ファイルだけdirty
ids = []
for i in range(20):
    n = add_note(
        ExtractedNote(type='reference', topic='bench/sync', tags=[],
                      content=f'sync{i}', source_excerpt='x'),
        source_session_id='b',
    )
    ids.append(n.id)
os.utime(topic_to_file_path('bench/sync'), None)
t0 = time.perf_counter()
res = lazy_sync()
print(f'lazy_sync: {(time.perf_counter()-t0)*1000:.1f}ms, upserted={res[\"upserted_notes\"]}')
"
```

## 実装側回答 (2026-06-30)

### 1 への回答: O(N) per-note add

設計通り (atomic rename + 同id置換 + fcntl 排他 を満たすには本質的に O(N))。
ただし「自動追加ルートは新規 ULID なので同id置換は不要」という観点で API を二系統に分離:

- `file_io.append_only(path, note)`: 純追記 O(1)。`add_note` / `extract_and_save` が使う高頻度ルート
- `file_io.update_file(path, mutate)`: 全パース→再シリアライズ O(N)。同id置換・削除が要る編集ルート

実機ベンチでは 100件入りファイルで 9〜10 ms/件まで改善。1ファイル数百件運用も実用域に。

加えて抽出LLMプロンプトに「件数付き既存topic一覧 + 30件超なら sub-topic 細分化」の指示を入れた
(`extractor.build_prompt`)。これにより自動細分化を促し、根本的な lake of growth を抑える。

### 2 への回答: lazy_sync 過剰 upsert

`content_hash` (SHA-256) カラムを `mokuroku` テーブルに追加。
`_resync_file` は file_mtime 変化を見たファイル内で note 単位 hash 比較し、

- 不変 note → `update_entry_location` で file_path/file_mtime のみ更新 (embed skip)
- 変更/新規 note → embed + upsert
- ファイルから消えた note → delete

戻り値も `dict` から `FileSyncReport` / `SyncReport` (dataclass) に型化。
旧 `upserted_notes` は `SyncReport.upserted_notes` プロパティで後方互換維持。

### 3 への回答: テスト残骸の掃除

両方入れた:

- 環境変数: `KAKOLOG_MOKUROKU_ROOT` / `KAKOLOG_MOKUROKU_DB` で完全分離可能
- CLI: `kakolog mokuroku remove --topic-prefix bench/` / `kakolog mokuroku reset`

## 追加で発覚したバグ (2026-06-30)

### C-1: launchd 配下で `claude` バイナリが見つからず抽出が無音失敗

#### 症状

`mokuroku extraction attempt 1/3 failed: FileNotFoundError: [Errno 2] No such file or directory: 'claude'`
が 3 回続いた後 `gave up`。`~/.kakolog/mokuroku/` にファイル生成されない。

#### 原因

launchd は親シェルの PATH を継承しないため、`subprocess.run(["claude", ...])` で
`claude` バイナリが解決できない。`launchctl getenv PATH` が空。

#### 修正

- `extractor._resolve_claude_bin()` を追加: `MOKUROKU_CLAUDE_BIN` env → `shutil.which("claude")`
  → `~/.local/bin/claude` の順で解決
- `hooks/start-server.sh` で PATH に `~/.local/bin:/opt/homebrew/bin:/usr/local/bin` を明示追加
- 解決失敗時は `FileNotFoundError("claude CLI not found. Set MOKUROKU_CLAUDE_BIN ...")` で
  抽出ループを止めて log に出す

これで launchd 配下でも抽出 subprocess が動くはず。実機再検証推奨。

### B-2: 手順書 curl の Bad Request

`docs/mokuroku-quickstart.md` の B-2 で curl を直接叩く手順を載せていたが、
streamable-http MCP は `initialize` → `tools/list` の二段階セッション初期化が必須で、
単純な `curl ... tools/list` は `Bad Request: Missing session ID` を返す。

手順書を「launchctl list で PID 存在確認 + B-3 で子claude実呼び出し」の流れに修正済み。

## 実機検証 第2弾 (2026-06-30, JSONログ強化後)

### 確認

- 子claudeセッション (00f3fa86) で 3発話 → 3 note の抽出再現
- source_excerpt が新フォーマット (`ユーザー: ... Claude: ...`) で verbatim 引用、補足
  情報 (256次元、ONNX int8 等) も Claude 応答内発話そのままで推測補完なし
- head/tail ログが機能し、JSON失敗時の応答本文が確認できるようになった

### 失敗パターンの正体 — プロンプト解釈ミス

JSON失敗時の本文を見ると、`claude -p` が「事実抽出してJSON返せ」を理解せず
**自然言語で応答**している。truncation や codefence ではなくプロンプト解釈問題:

```
len=147  head='こんにちは。システムが起動し...'        tail=''
len=26   head='システム起動完了です。次のタスクをお待ちしています。'
len=230  head='このドキュメントが何を意図し...'        tail='下のどれに該当しますか？\n\n'
len=404  head='了解しました。このシステムで...'        tail='に寄せて、30件以上の場合は細...'
len=396  head='このドキュメントは、kakolog...'         tail='スキーマ、既存topic/tag一覧'
```

パターン分類:
- 挨拶 / 状態報告
- ドキュメントの要約・解説 (プロンプト全体を「読んで欲しい文書」と誤解)
- 質問返し (「これは下のどれに該当しますか?」)
- 同意応答 (「了解しました」)

つまり抽出プロンプトが「ドキュメント or 相談文」と誤解されている。3回リトライしても
同じ自然言語応答が返るだけで効果が薄い。

## TODO 対応 (2026-06-30)

### 1. 抽出プロンプトの解釈ミス対策 [対応済]

- `_invoke_subprocess` の cmd に `--system-prompt _SYSTEM_PROMPT` を追加
  (「あなたは JSON 抽出 API です。説明文・挨拶・質問返し・解説・コードフェンスを一切返さず、
  指定スキーマの JSON オブジェクト 1個のみを返してください」)
- `_PROMPT_TEMPLATE` 冒頭の役割宣言も同じ趣旨で強化
- `extract_notes` のリトライループで attempt > 1 のとき `_RETRY_REINFORCEMENT` を
  プロンプト末尾に追記。3回同じプロンプトを送る無駄をなくす

### 2. 不明セッション源の確認 [対応済 + 自己再帰バグ修正]

調査の結果、mokuroku DB の `source_session_id` 11件のうち:

- 8件: 抽出LLM (`claude -p`) 自身の子セッション (先頭プロンプトが
  「あなたはClaude Codeの会話ログから...」で判別)
- 2件: 別プロジェクト (ecc-homunculus) の `-p` 起動
- 2件: 正規の手動検証セッション (4bcd5722, 00f3fa86)

**根因**: 子セッションの transcript jsonl が `~/.claude/projects/-/` に保存され、
親 Claude の SessionEnd hook 設定経由で `/hook/save` に流入していた。

**対応**:
- `_invoke_subprocess` の cmd に `--no-session-persistence` を追加 → 子セッションの
  jsonl 自体が作られなくなる
- 二重防御として subprocess.run に `env={**os.environ, "MOKUROKU_CHILD": "1"}` を
  渡し、`hooks/save-on-session-end.sh` 冒頭で `MOKUROKU_CHILD=1` なら早期 exit

**残課題**: 既に DB に蓄積された 8 セッション分の自己再帰ノートは残っている。
削除はユーザー判断に委ねる (`SELECT * FROM mokuroku WHERE source_session_id IN (...)`)。

### 3. 抽出 give up を目立たせる仕組み [対応済]

- `KAKOLOG_MOKUROKU_STATUS` env で上書き可能な
  `~/.kakolog/mokuroku-last-extraction.json` を導入
- `extract_and_save` の末尾で必ず status を書き出す (成功/0件/エラー全て)
  - フィールド: `timestamp`, `session_id`, `transcript_path`, `extracted`,
    `saved`, `rejected`, `error`
- CLI に `uv run kakolog mokuroku status` を追加。ファイルが無ければ
  「No extraction has run yet.」を表示

## 関連

- 設計: `docs/mokuroku-design.md`
- 動作確認手順: `docs/mokuroku-quickstart.md`
- 実装: `src/kakolog/mokuroku/`
- pytest: `tests/mokuroku/`
