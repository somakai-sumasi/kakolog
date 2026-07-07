# mokuroku層 設計メモ

kakologに追加する「事実カタログ層」(mokuroku, 目録) の設計議論メモ。
最終決定ではなく、議論で合意した内容と残論点を残す。

## 背景

- kakologは過去会話の全文検索ツール。毎回検索を投げるのは非効率な場面がある
- Claude Code標準の auto memory (`MEMORY.md` + 個別ファイル) は使い物にならないと判断
  - 推測される失敗要因: 更新が場当たり、ファイル散乱、起動時に全件ロードでcontext肥大、書き込み判定の甘さ
- 参考: [Flowers-of-Romance/ghost](https://github.com/Flowers-of-Romance/ghost) のcatalog層(raw_turnの上に整理された目録を置く)

## コンセプト

会話で実際に発話された内容を、推測なしで構造化して記録するレイヤー。
auto memoryの置き換えを目指す。kakologのsearch (会話全文の検索) とは別系統で並走する。
名前は「目録」から `mokuroku`。kakolog (過去ログ) / seiren (精錬) と同じ漢字熟語ローマ字読み路線。

| 層 | 目的 | 寿命 | アクセス |
|---|---|---|---|
| CLAUDE.md | 人間が書く規約・アーキ説明 | 長期 | 常時 |
| **mokuroku (新規)** | 会話で出た事実・嗜好・決定を構造化 | 中〜長期 | 必要時にpull |
| kakolog search | 過去会話の全文ベクトル検索 | 永続 | 必要時にpull |

## 「事実」の定義

- 事実 = 会話で実際に発話された内容
- LLMは抽出のみ。推測・補完・要約による情報追加は禁止
- 「会話に出たか否か」で機械的に決まる (主観的な真実判定ではない)
- 矛盾は LLM もしくはユーザーが気づく

抽出LLMへの指示の骨子:
- 会話で実際に発話された内容のみを出力
- 推測・補完・要約による情報追加は禁止
- 元発話を引用できないものは出力しない

## 確定した設計

### 抽出スコープ

**ユーザー発話 + Claude応答の両方**から事実を抽出する。
Claudeが説明した技術情報、調査結果、コマンド実行の解釈なども事実として記録対象になる。
記録量は多くなるが、Claudeから提供された有用な事実 (ライブラリの挙動、設定の場所、原因の特定など) を取りこぼさない。

### 抽出LLM

**Claude API (Haiku)** を使う。
既存kakologは完全ローカル動作だったが、抽出層で初めて外部API依存が入る。

- APIキー管理: 環境変数 `ANTHROPIC_API_KEY` (具体的な配置は実装時)
- コスト: SessionEnd時の抽出のみで発火、長期運用時の試算は実装着手時に行う
- オフライン時: 抽出をスキップし、次回SessionEnd時に持ち越し (詳細は実装時)
- 精度が問題になれば Sonnet への切り替えを後で検討

### MVP範囲

初版は**最小機能**にとどめる。

| MVP対象 | 後回し (Phase 2以降) |
|---|---|
| 抽出 (SessionEnd hook + 明示 `mokuroku_add`) | 矛盾検出 (`conflicts_with`、類似度判定) |
| 保存 (.md + DB) | リネーム系 (`rename_topic`, `rename_tag`) |
| 検索 (`mokuroku_search`, `list_topics`, `list_tags`) | 再編提案 (`suggest_reorganization`, `apply_reorganization`) |
| 明示削除 (`mokuroku_remove`) | 肥大化自動通知 |
| 同期 (lazy + 明示コマンド) | CLI/TUI |

理由: 素早く触って運用感覚を掴む。初期使用量が少ない前提でデータ汚染リスクは許容できる。
不便を感じたら Phase 2 で矛盾検出・整理ツールを追加する。

### 抽出LLM出力JSONスキーマ

抽出LLMには output_schema で構造化出力を強制する。

```python
from typing import Literal
from pydantic import BaseModel, Field

class ExtractedNote(BaseModel):
    type: Literal["user", "feedback", "project", "reference"]
    topic: str = Field(min_length=1, max_length=200)
    tags: list[str] = Field(default_factory=list)
    content: str = Field(min_length=1, max_length=500)
    source_excerpt: str = Field(min_length=1, max_length=1000)

class ExtractionResult(BaseModel):
    notes: list[ExtractedNote]
```

#### type の使い分け (プロンプトに含める)

| type | 用途 | 例 |
|---|---|---|
| `user` | ユーザーの役割・専門性・知識 | "ユーザーはPython 3.11.11を使っている" |
| `feedback` | ユーザーがClaudeの動作に対して出した指示 | "全角ダッシュは使わない" |
| `project` | プロジェクト固有の決定・スキーマ・実装 | "memoriesテーブルに access_count を追加した" |
| `reference` | 外部リソースへの参照 | "Linear project は INGEST" |

#### topic 命名規約

- スラッシュ区切りパス文字列 (例: `kakolog/schema/memories`)
- **日本語含む文字種許可** (英数字・ハイフン・アンダースコア・スラッシュ・日本語)
- 最大長 200 文字
- 既存topic への寄せを LLM に指示 (`mokuroku_list_topics()` 結果をプロンプトに含める)

#### id 生成方式

**ulid** (26文字、時系列ソート可、URL safe)。

- Python `python-ulid` ライブラリで生成
- 作成時刻順にソートできるため、frontmatter 上で見ても並びが意味を持つ
- 例: `01HXYZ1234ABCDEFGHJKMNPQRS`

### ノイズ除外ルール

「LLM任せ + 最小限のコードフィルタ」方針。

- **LLMへの指示**: yes/no のみの応答、雑談、エラーメッセージ、確認質問への単純応答は抽出対象外
  - Claudeへ与えられた実行時の運用指示 (実行モード、確認禁止、出力形式などのプロンプト定型文) も抽出対象外
- **コード側の保険**: 以下のみ機械的に弾く
  - `content` または `source_excerpt` が空白のみ
  - `content` が1文字未満
  - 抽出LLMがバリデーション失敗 (Pydantic 失敗) したnote
- ルールベースのフィルタを増やす方針は採らない (誤判定のリスクが高い)

### 自動セッション汚染への防御 (2026-07-08)

第三者製の自動実行ジョブ (ecc observer) のセッションが抽出対象になり、ジョブのプロンプト
定型文が言い換え違いで大量保存された (765件中536件が汚染) 事故を受けて追加した防御:

- **セッション除外**: `extract_and_save` が本体saveと同じ除外設定
  (`exclude_paths` / entrypoint) に従う。判定は `adapters/exclusion.py` に集約。
  除外時は `ExtractionReport.skipped=True` で返し、LLMは呼ばない
- **保存時の類似度dedup**: insert前に `search_vec` 上位5件とのcosine類似度を確認し、
  `SIMILARITY_THRESHOLD` (0.96) 以上の既存ノートがあればinsertせず `touch_entry` のみ。
  言い換え拡散を防ぐため、本体saveと違いproject/topicで絞らず全体から探す。
  スキップ件数は `ExtractionReport.deduped` に載る
- **プロンプト側の除外ルール**: 運用指示を事実として抽出しない指示を抽出ルールに明記
  (上のノイズ除外ルール参照)

### 削除時のファイル操作

1 note = 1 file なので `path.unlink()` 1本。空になった親 dir は上流に向けて掃除する。

- 対象ファイル `<topic>/<id>.md` を削除
- 親 dir が空になったら再帰的に rmdir (ROOT_DIR を超えない範囲)
- DB エントリも同じトランザクションで削除
- 中間状態が残らない (どちらか一方に成功して他方が失敗した場合の吸収は lazy_sync が行う)

frontmatter パースは PyYAML を直接使う。

### マイグレーション戦略

**空からスタート**。

- MVPリリース後の会話のみ抽出対象
- 過去会話 (kakolog内の1900件超) の一括抽出は実装しない
- 理由: 抽出LLMの精度を実機で確かめる前に大量にAPI呼ぶのはリスク。運用感覚を掴むのが先
- 後から手動抽出が欲しくなれば `kakolog mokuroku bootstrap` 的なCLIを Phase 2 で追加

### 設定ファイル仕様

**mokuroku専用 config (`src/kakolog/mokuroku/config.py`) + 環境変数**。

| 種別 | 置き場 | 例 |
|---|---|---|
| 非機密設定 | `src/kakolog/mokuroku/config.py` | 抽出LLMモデル名 (`claude-haiku-4-5-20251001`)、source_excerpt検証閾値 (0.85)、矛盾検出類似度閾値、肥大化通知閾値 |
| APIキー | 環境変数 | `ANTHROPIC_API_KEY` |

kakolog 本体の `config.py` は触らない (サブpackage方針と一致)。
ユーザーが設定変更する想定はほぼないので YAML 化はしない。必要になれば Phase 2 で検討。

### エラーハンドリング

3つのカテゴリで方針を定める。共通原則: **データを破壊しない、止まらない、ログを残す**。

#### 抽出LLM呼び出し失敗

- exponential backoff で**3回リトライ**
- それでも失敗ならその SessionEnd 分の抽出を**論理スキップ**
- debug log に失敗内容と元 SessionEnd の `session_id` を記録
- 会話データ自体は kakolog 本体側で保存されているため、後から手動で再抽出可能

#### ファイル I/O 失敗 (書き込み・sync中のクラッシュ)

- **atomic rename**: ファイル書き込みは一時ファイル → atomic rename で本ファイル置換
- **fcntl ロック不要**: 1 note = 1 ファイルなので、同id への並行書き込みは事実上発生しない (id は生成時に一意)。ファイル間の独立性でロックを不要にする
- **DB トランザクション**: DB更新は `transaction()` で括る。ファイル書き込みとDB更新が食い違った場合は次回 lazy_sync がファイル側を正として収束させる

#### frontmatter 破壊検出時 (ユーザー編集起因)

- 破壊された note は**スキップ + error log**
- 他のファイルは正常に処理を継続 (ファイル独立なので影響が伝搬しない)
- ユーザーは後で log を見て該当ファイルを手修正できる
- 自動修復 (推測で frontmatter を補う) は採らない (データ意味を変えるリスク)

### source_excerpt の検証 (推測補完禁止の機械的担保)

「会話で発話された内容のみ、推測補完禁止」原則を**機械的に検証**する。

抽出LLMが出力した各note の `source_excerpt` が元会話に実在することを確認し、実在しない note は reject する。

#### 検証フロー

```
元会話の全テキスト → 文/段落単位で分割 → 各セグメントを embedding
                                            ↓
ExtractedNote.source_excerpt → embedding ─┐
                                          ↓
                            最大コサイン類似度を計算
                                ↓
                  類似度 >= 閾値 (例: 0.85) → accept
                  類似度 <  閾値              → reject (幻覚扱い、ログ出力)
```

#### 実装方針

- **既存の Ruri v3-30m embedding 基盤を再利用** (新規ライブラリ不要)
- 文字列マッチ (正規化部分文字列, Levenshtein 等) は使わない。ベクトル類似度のみで判定
  - 理由: 表記揺れ・改行・微妙な書き換えに強く、kakolog既存基盤と思想が一致
- 閾値は実装時に試行錯誤で決める (初期値 0.85 程度を試す)
- reject された note は debug log に残し、抽出プロンプト改善の材料にする

### マスター = ファイル、DB = 検索インデックス

ノート本文は markdown ファイルに保存する。DB は検索のためのインデックス (メタ情報 + embedding) のみを持つ。

利点:
- ユーザーは普通のエディタで閲覧・編集できる
- git管理可能
- DBが壊れてもファイルから再構築できる
- 「DBとファイルどっちが正か」問題が起きない (ファイルが正)

### 実装方針 (kakologとの関係)

サブpackage方式で実装する。コードは責務単位で分離するが、プロセスとembedding基盤は kakolog 本体と共有する。

| 要素 | 方針 |
|---|---|
| コード配置 | `src/kakolog/mokuroku/` 配下 (kakolog本体の `service/`, `models.py` 等とは別) |
| MCPサーバー | kakolog本体と同一プロセス (port 7377)、`mokuroku_*` ツール群を追加 |
| embedding | kakolog本体の Ruri v3-30m インスタンスを共有 (二重ロード回避) |
| DB | 別ファイル (`~/.kakolog/mokuroku.db`)、kakolog本体の `memory.db` とは分離 |
| launchd | kakolog本体と同一plist (追加設定不要) |

理由:
- コンセプト的には別物 (会話全文検索 vs 事実カタログ)、responsibility は分離する
- ただし embedding モデル (数百MB) の二重ロードは現実的に避けたい → プロセス共有
- DBは責務が違うので物理ファイルから分ける (スキーマ変更の影響範囲を狭める)
- 将来「独立ツールにすべき」となれば、サブpackageを別repositoryに切り出すだけで済む
- 会話 × 事実 のクロス参照 (例: noteの根拠会話を引く) は `source_session_id` で繋げられる

### 抽出タイミング (両方)

1. **SessionEnd hook**: 既存の保存処理の後、小型モデル(Haiku等)で会話から事実を抽出してJSON配列で返す
2. **会話中の明示「覚えて」**: Claude Codeが `mcp__kakolog__mokuroku_add(...)` を直接呼ぶ

### 読み込み方法

MCPツール経由で必要な時に都度pull。起動時に全件contextに乗せる方式は採らない。
理由: 全件記録するためcontextは食わせられない。読み込みコストは検索インターフェース側で吸収する。

### 粒度

1 note = 1 ファクト。
段落単位ではなく、検証可能な最小単位の文で記録する。

### ファイル構成

**1 note = 1 md ファイル**。物理レイアウトは topic をディレクトリ階層に、note id をファイル名に写す。

- ルート: `~/.kakolog/mokuroku/`
- topic のスラッシュ区切りがそのまま dir 階層になる
- ファイル名は `<id>.md` (ULID そのまま)
  - 例: topic `kakolog/schema/memories`, id `01HXYZ...` → `~/.kakolog/mokuroku/kakolog/schema/memories/01HXYZ....md`
  - 例: topic `feedback`, id `01HABC...` → `~/.kakolog/mokuroku/feedback/01HABC....md`

topic は**ファイルパスから導出**する。frontmatter には持たない。ファイルの移動 (mv) がそのまま topic 変更として反映される。

LLM への命名指針:
- プロジェクトに紐付く事実は topic 先頭にプロジェクト名を入れる (例: `kakolog/...`, `seiren/...`)
- グローバル事実は先頭にプロジェクト名なし (例: `feedback`, `user-preferences`)
- 同名 topic の衝突は LLM の命名で回避する (ハードな制約は設けない)

ファイル例 (`~/.kakolog/mokuroku/kakolog/testing/01HXYZ1234ABCDEFGHJKMNPQRS.md`):

```markdown
---
id: 01HXYZ1234ABCDEFGHJKMNPQRS
type: feedback
tags: [testing]
created_at: 2026-06-29T10:30:00+09:00
source_session_id: def456
source_excerpt: |
  ユーザー: テストは実DBで
conflicts_with: []
---
ファクト本文をここに書く。1ファクトのみ。
```

プロジェクト紐付けは topic prefix (例: `kakolog/...`) で表現する。
独立した `project_path` フィールドは持たない (検証必要時は `source_session_id` 経由で kakolog 本体DBから逆引き)。

同 topic の note を俯瞰したい時は `ls <topic dir>` か `mokuroku_list_topics` を使う。

### タグ・topic の命名と整理

抽出時は既存タグ/topic に寄せる。LLM が抽出する際、既存一覧 (`mokuroku_list_topics()`, `mokuroku_list_tags()`) を参照し、寄せるか新規作成かを判断する。完全な制約は設けないが、乱立を防ぐ運用ルールを敷く。

粒度ズレ (細かすぎる/粗すぎる/階層構造を変えたい) には3段階の対処を用意する。

#### 段階1: 平時の個別整理

軽微な統廃合は MCP ツールで都度行う。

| ツール | 動作 |
|---|---|
| `mcp__kakolog__mokuroku_rename_topic(old, new)` | 旧topic dir を新topic dir に `mv` + DB `topic` カラム一括UPDATE。新topic dir が既存なら中身を merge |
| `mcp__kakolog__mokuroku_rename_tag(old, new)` | 全 note ファイルとDBから `old` タグを `new` に置換 (新タグが既存なら統合) |
| `mcp__kakolog__mokuroku_list_topics(prefix=None)` | topic一覧と各topicのnote数を返す。整理対象の洗い出しに使用 |
| `mcp__kakolog__mokuroku_list_tags()` | タグ一覧と使用回数を返す |

例:

```
mokuroku_rename_topic("kakolog/schema/memories", "kakolog/schema")
  → memories/ 配下の全 note を schema/ に mv、memories/ を rmdir、DB更新

mokuroku_rename_tag("auth", "authentication")
  → 全 note ファイルとDBから "auth" を "authentication" に一括置換
```

#### 段階2: ユーザー手動編集 → sync

ファイルがマスターなので、ユーザーが直接 .md を編集して再編できる。

- note を別 topic dir に `mv` (= topic 変更)
- 不要 note を `rm` (= 削除)
- note の content 本文修正
- 新しい dir 作成 (= 新階層追加)

編集後、次のMCPツール呼び出し (lazy同期) または `uv run kakolog mokuroku sync` (明示同期) で DB が追従する。
「ファイル=マスター」原則と整合し、`mv` / `rm` / エディタでの本文編集どれでも自由に扱える。

#### 段階3: LLM の提案ベース再編

肥大化が進んだ場合、LLM が現状を見て再編案を提案するMCPツールを用意する。

```
mcp__kakolog__mokuroku_suggest_reorganization(prefix=None)
```

出力例:

```json
{
  "splits": [
    {
      "topic": "kakolog/architecture",
      "note_count": 50,
      "reason": "ノート数過多、複数のサブテーマが混在",
      "suggested": [
        {"new_topic": "kakolog/architecture/embedding", "note_ids": ["1","3","5"]},
        {"new_topic": "kakolog/architecture/db", "note_ids": ["2","4","6"]}
      ]
    }
  ],
  "merges": [
    {
      "new_topic": "kakolog/schema",
      "old_topics": ["kakolog/schema/memories", "kakolog/schema/notes"],
      "reason": "ノート数少 (各3, 5)、関連性高"
    }
  ],
  "tag_unifications": [
    {"new_tag": "authentication", "old_tags": ["auth", "authn"]}
  ]
}
```

実行は別ツールで行う:

```
mcp__kakolog__mokuroku_apply_reorganization(plan)
```

**LLMが自動実行することはない**。必ず提案 → ユーザー承認 → `apply_reorganization` の人間判断を1段挟む。
理由: 一括整理ミスでファイルが壊れた時、被害が大きい。提案ベースなら誤った判断もユーザーが拒否できる。

肥大化の自動通知 (例: 1ファイル内のnote数が30件超など) は、次セッション起動時に Claude Code に「再編候補があります」と伝える形で補助する (これは別途未確定)。

### 書き込み主体

LLMは構造化JSONを出力する。コード側が以下を実施する:

1. `<topic>/<id>.md` に frontmatter 付きで書き出す
2. DB側のメタ情報・embeddingを更新

ファイル書き込みは **`write_note` (単一ファイル atomic write、O(1))** で行う。

- `add_note` / `extract_and_save` は常に新規 ULID を生成するため、既存ファイルとの衝突は事実上発生しない
- 一時ファイルに書いて `os.replace()` で atomic rename、書き込み中クラッシュでもファイルは前状態か新状態のどちらかに収束する
- 同id への上書き (`update_note` 相当) も同じ関数で完結。フルリライトも1ファイル1noteなのでO(1)

LLMにファイルを直接Editさせない。auto memoryの失敗要因のうち機械的に直せる部分をすべて直す。
ユーザーが直接 note ファイルを編集・移動・削除することは許容する (後述の同期で吸収)。

### 同期 (ファイル ↔ DB)

ユーザーが .md ファイルを編集する可能性があるため、DB とファイルの整合性を保つ仕組みが必要。

- **A. lazy同期**: MCPツール呼び出し時にmtimeチェック、変更されたファイルだけ再読み込み
- **B. 明示コマンド**: `uv run kakolog mokuroku sync` で全件強制再構築

両方提供する。Aで日常運用、Bで初回構築・強制再構築・整合性確認用。

embedding 再計算は **note 単位の差分検出 (content_hash) で抑制する**:

- DBに `content_hash` カラム (SHA-256 hex) を持つ
- `_resync_file` は各ファイル1noteをパースし、hashを既存DBと比較
- 不変 (hash 一致): `file_mtime` のみ更新 (embed skip)
- 変更/新規: embed + upsert
- ファイルが消えた: DBから削除

1 note = 1 file なので、hash 比較は per file = per note で自明に対応する。

### スキーマ案

DBは検索インデックスのみ。本文はファイル側にあるので持たない。

```
mokuroku (
  id,                   # frontmatterのidと同じ
  type,                 # user | feedback | project | reference
  topic,                # スラッシュ区切りパス文字列 (ファイルパスに対応、例: "kakolog/schema/memories")
  tags,                 # 自由なラベル配列
  content,              # ノート本文 (DB側にも保持、検索時のスニペット表示用)
  content_hash,         # SHA-256 hex。lazy_sync の note 単位差分検出に使う
  embedding,            # ベクトル (256次元、Ruri v3-30m、vec_mokuroku 仮想テーブル側)
  source_excerpt,       # 元発話の直接引用
  source_session_id,    # 抽出元セッション (検証可能性のため、ここから kakolog 本体の project_path を逆引き可能)
  file_path,            # 物理ファイルパス
  file_mtime,           # 最後にDB同期した時のファイルmtime
  conflicts_with,       # 矛盾検出時に他noteのidを記録 (Phase 2)
  created_at,
  last_accessed_at
)
```

`project_path` は持たない。プロジェクト紐付けは topic prefix (例: `kakolog/`) で表現。
プロジェクト単位で絞り込みたい場合は `topic="kakolog/"` の prefix 検索で代替する。

### 検索インターフェース

タグ + 構造化フィールド + ベクトルのハイブリッド。
構造化フィールドで絞り込んだ後にベクトル検索する。

```
mcp__kakolog__mokuroku_search(
  query: str | None,           # ベクトル検索クエリ
  type: str | None,            # type絞り込み
  topic: str | None,           # topic prefix絞り込み (例: "kakolog/" で kakolog配下全部)
  tags: list[str] | None,      # tags絞り込み
  limit: int = 10
)
```

プロジェクト単位の絞り込みは `topic` prefix で実現する。

階層navigateも可能にする (どんなトピックが記録されているか俯瞰用):

```
mcp__kakolog__mokuroku_list_topics(prefix=None)
mcp__kakolog__mokuroku_list_tags()
```

### 削除

ユーザー明示削除のMCPツールを用意する:

```
mcp__kakolog__mokuroku_remove(id)
```

「これ忘れて」とユーザーが言ったらClaude Codeがこれを呼ぶ。
加えて、ユーザーが `rm <topic>/<id>.md` でファイルを直接削除した場合も、次のsync時にDBから消える。

### ユーザー閲覧・編集

普通のエディタで note ファイルを開いて閲覧・編集できる。git管理を推奨。
1ファイル1事実なので、削除は `rm`、topic 変更は `mv`、内容書き換えはエディタで済む。

ユーザー編集による意図しない破壊を防ぐため、`id` フィールドだけは触らないこと (touch されると sync が別 note と認識する)。

## 残る論点

### 1. 矛盾検出時の挙動

- A. 古い方を自動削除
- B. 矛盾フラグを立てて両方残す (`conflicts_with: [id]`)、検索時に両方返す ← 暫定確定
- C. 削除候補を次セッション起動時にユーザー通知

B + 明示削除 (`mokuroku_remove`) で進める。自動削除はLLMの矛盾判定がそもそも間違えるリスクがある。
ユーザーは .md を直接見て裁定できるため、B方針との相性は良い。
運用後にうまくいかなければ A や C への変更も検討。

### 2. 矛盾検出フロー

実装の有力候補:

```
新note (候補) → 全mokurokuからベクトル類似上位N件取得
  (topic prefix が同じものを優先的に拾うスコア補正を入れてもよい)
  → LLMに「これらと矛盾するnoteのidを返せ」と問い合わせ
  → 矛盾あり: 該当noteの frontmatter に conflicts_with フラグを書き込む + DB更新
  → 重複: 既存noteの last_accessed_at を更新
  → 新規: ファイルに追記 + DB insert
```

上手く動かなければフロー自体を見直し。

### 3. 抽出LLMの精度担保

「会話に出た発話だけを抽出、補完するな」をプロンプトでどこまで強制できるかは未知数。
方針: **実装時に試行錯誤で詰める**。事前検討は深追いしない。

### 4. 議論で浮上したが未検討の論点

- **抽出スコープ**: ユーザー発話のみか、Claude Code応答も対象にするか
- **抽出時の取捨選択**: ノイズ (雑談、エラー、yes/noのみの応答) をどう除外するか
- **削除時のファイル操作**: コードがファイル中間セクションを削除する処理の実装方針
- **抽出LLMのコスト**: Haikuで毎SessionEnd抽出するコスト試算
- **並行書き込み**: 別Claude Codeセッションが同時に同じ.mdに書く場合のロック
- **抽出元会話の保証**: kakolog側のセッションが消えたら note も消すか
- **frontmatter破壊への耐性**: ユーザー編集で frontmatter が壊れた時のsync挙動
- **globalな note の置き場**: `project_path=NULL` の物理配置 (`~/.kakolog/mokuroku/_global/` 等)
- **CLI/TUI**: `uv run kakolog mokuroku list/show` のような閲覧コマンドを提供するか

特に「抽出スコープ」「取捨選択」「削除時のファイル操作」は実装に直接効くので早めに決める。

## 実装着手前チェックリスト

実装に入る前に確定すべき項目をまとめる。残論点と一部重複するが、こちらは「着手前にYes/Noを出す」観点で並べる。

### 最優先 (これがないとファイル1行も書けない)

- [x] **抽出スコープ**: **ユーザー発話 + Claude応答 の両方** で確定
- [x] **抽出LLMの選定**: **Claude API (Haiku)** で確定
- [x] **MVP範囲の線引き**: **抽出/保存/検索/明示削除のみ** で確定 (矛盾検出・rename・再編提案はPhase 2以降)
- [x] **抽出LLM出力JSONスキーマ**: **`ExtractedNote` (type/topic/tags/content/source_excerpt)** で確定
  - `source_excerpt` をベクトル類似度で検証して幻覚をreject (Ruri v3-30m 再利用)

### 次優先 (実装中に決めると手戻りが大きい)

- [x] **抽出時の取捨選択ルール**: **LLM任せ + 最小限のコードフィルタ** で確定
- [x] **削除時のファイル操作の実装方針**: **全体パース → リスト操作 → 再シリアライズ + atomic rename** で確定
- [x] **マイグレーション戦略**: **空からスタート** で確定 (一括抽出は Phase 2)
- [x] **設定ファイル仕様**: **`src/kakolog/mokuroku/config.py` + 環境変数 (`ANTHROPIC_API_KEY`)** で確定
- [x] **エラーハンドリング方針** で確定:
  - 抽出LLM失敗: **3回リトライ → 論理スキップ + ログ**
  - ファイルI/O失敗: **atomic rename + fcntlロック + DBトランザクション**
  - frontmatter破壊: **該当ノートをスキップ + エラーログ、残りは処理継続**

### データ仕様

- [x] **frontmatter YAMLスキーマ**: `ExtractedNote` Pydantic定義に準拠 (id追加)
- [x] **topic命名規約**: スラッシュ区切り、日本語含む文字種、最大200文字
- [x] **id 生成方式**: **ulid** (26文字、時系列ソート可)
- [x] **同期の atomicity**: エラーハンドリング (atomic rename + fcntlロック + DBトランザクション) で確定済

### 実装中に試行錯誤で詰めるもの (事前確定は不要)

- 抽出LLMのプロンプト品質 (残論点3)
- 矛盾検出の類似度閾値 (上位N件のN)
- 肥大化通知の閾値 (note数 / ファイルサイズ)
- 既存タグ/topic への寄せの強度

### テスト戦略

- [ ] **ユニットテスト対象**: frontmatterパース、ファイル↔DB同期、rename操作、矛盾検出
- [ ] **統合テスト**: 抽出 → 保存 → 検索のend-to-end (抽出LLMはモック)
- [ ] **抽出LLMのプロンプト評価**: 「推測補完してないか」を判定する評価セット (手動 or LLM-as-judge)
  - golden set として「会話と期待されるnote一覧」のペアを数十件用意
- [ ] **回帰テスト**: ユーザー編集後のsyncで意図しない削除/重複/embedding再計算漏れが起きないか
- [ ] **既存kakolog本体の回帰**: mokuroku追加で既存のsearch/saveパスに影響しないこと

### 既存システムへの影響確認

- [ ] **依存関係追加**: 抽出LLMクライアント (anthropic / ollama 等)、frontmatterパーサ
- [ ] **launchd plist**: 変更不要 (同一プロセス) のはずだが念のため確認
- [ ] **既存test suite**: 69件のユニットテストに影響しないこと

## 関連プロジェクト

既存のLLM agent memoryツール群と本設計の関係。完全な新規発明ではなく、既存パターンの選択 + 用途特化のカスタマイズ。

### 思想が近い系統

| ツール | 似ている点 | 異なる点 |
|---|---|---|
| [mem0](https://github.com/mem0ai/mem0) | 会話pair毎に事実抽出 → 自然言語memoryに圧縮。書き込み時にLLM呼び出し | 構造化フィールド (type/topic/tags) は弱め。矛盾検出は自動上書き |
| [LangMem SDK](https://www.digitalocean.com/community/tutorials/langmem-sdk-agent-long-term-memory) (LangChain) | semantic/episodic/proceduralの3区分、Memory Managerがstore/update/delete判定 | 本設計の `type` 4分類とほぼ同じ思想 |
| [Amazon Bedrock AgentCore](https://aws.amazon.com/blogs/machine-learning/building-smarter-ai-agents-agentcore-long-term-memory-deep-dive/) | 短期メモリに保存 → **非同期**で抽出処理 | SessionEnd後抽出と同じパターン |
| Karpathy LLM wiki | 永続wikiを外部記憶層、複数LLM callでfact抽出 + 要約 | 構造化スキーマあり |

### 別系統 (参考になるが方向性が違う)

| ツール | アプローチ |
|---|---|
| [Zep / Graphiti](https://github.com/getzep/zep) | 時系列ナレッジグラフ、エンティティ関係をグラフで保持、temporalクエリに強い |
| [Letta (旧MemGPT)](https://github.com/letta-ai/letta) | LLM自体が記憶を管理するOS的アーキ、main/recall/archival の3層 |
| [Cognee](https://github.com/topoteretes/cognee) | 非構造化ドキュメント取り込み、グラフ構築 |

### Claude Code直接の前例

| ツール | 中身 |
|---|---|
| Claude Code純正 auto memory | Tier1: `CLAUDE.md` (~150行、起動時自動ロード)、Tier2: `.memory/state.json` (無制限、MCP経由でmid-conversation、Haikuで自然言語クエリ) |
| [claude-mem](https://github.com/thedotmack/claude-mem) (thedotmack) | セッションをAI圧縮して未来セッションに注入 |
| [mcp-knowledge-graph](https://github.com/shaneholloman/mcp-knowledge-graph) (shaneholloman) | ローカルナレッジグラフ、MCP経由でClaude記憶 |
| [agentmemory](https://github.com/rohitg00/agentmemory) (rohitg00) | PostToolUseフックで**ツール実行ログ**を生観測 → LLM圧縮で structured facts + narrative + importance。**観測対象が会話発話ではなくツール実行ログのため、本設計とは目的が違う (補完関係)** |
| [jamjet-labs/engram](https://github.com/jamjet-labs/engram) | Pydantic fact model (text/scope/validity/confidence)、SQLite+FTS5+HNSW、`supersede(old_id,new_id)` で矛盾管理、MCP-native。**本設計と最も近い実装** |
| [Gentleman-Programming/engram](https://github.com/Gentleman-Programming/engram) | Go binary、SQLite+FTS5、MCP+HTTP+CLI+TUI、agent-agnostic。kakolog本体と技術スタックが近い |
| [199-biotechnologies/engram](https://github.com/199-biotechnologies/engram) | BM25+semantic+知識グラフ、Ebbinghaus忘却曲線による temporal decay、memory consolidation |
| [EvolvingLMMs-Lab/engram](https://github.com/EvolvingLMMs-Lab/engram) | Privacy-first、E2EE、local-first |
| SharedMemoryServer | Memory Bank (静的記憶) + Knowledge Graph (動的・関連記憶) の2層分離。複数AIエージェント間で共有される黒板 |
| [claude-code-evolutionary-memory](https://zenn.dev/tokium_dev/articles/claude-code-evolutionary-memory) (tokium_dev) | 「学習する記憶の3層構造」、「意識しなくてもできる」を実装 |
| [CogCanvas](https://github.com/tao-hpu/cog-canvas) (arxiv 2601.00821) | Verbatim-grounded artifact extraction (Decisions/Facts/Insights/Todos)、原文chunk保存。「verbatim chunks が抽出 artifacts より15.9pt勝る」と論文で報告 |

### Claude Code公式の最新動向 (2026年初頭)

| 機能 | 内容 |
|---|---|
| Auto Memory (v2.1.32〜) | `~/.claude/projects/<project>/memory/MEMORY.md` 自動更新、バックグラウンド読み書き、デフォルト有効 |
| AutoDream | 24時間ごとに記憶ファイルを自動統合・整理 (ghostの「夢・代謝」相当が既に公式に存在) |

`MEMORY.md` (auto memory) を「使い物にならない」と判断したのが v2.1.32 以前か含むかで再評価が必要かもしれない。

### Claude Code純正 auto memory との関係

Claude Code純正は既に **Tier2方式 (無制限 + MCP経由pull)** を持っている。本設計が目指す「必要時にpull」はまさにTier2と同じ思想。

ユーザーが純正 auto memory を「使い物にならない」と判断した要因は、おそらくTier1 (`MEMORY.md` 部分、常時ロード + 書き込み判定の甘さ) の振る舞いに起因。

本設計は **Tier1を捨てて Tier2 のみ** で構成し、書き込み判定を厳密化 (「会話で出た発話のみ、推測補完禁止」) するアプローチ。

## 差別化要素

調査した範囲で、以下は他のLLM agent memoryツールに見られない、または明文化されていない:

1. **「会話に出た発話のみ、推測補完禁止」を抽出LLMに強制する明文ルール**
   - mem0/LangMem等は要約・補完を許容するため、時間経過で内容がドリフトしがち
2. **矛盾を自動削除せずフラグで両方残す** (B案)
   - mem0は上書き、LangMemは判定モデル次第、本設計は両方残しユーザー削除待ち
3. **会話全文検索 (kakolog) と事実カタログ (mokuroku) を別系統で並走**
   - 多くのシステムは1本化。役割分担を明示するハイブリッドは珍しい
4. **type × topic階層 × tags × ベクトルの4軸検索**
   - mem0はベクトル中心、Zepはグラフ、本設計はフラットだが多軸
5. **マスター=markdownファイル、DB=検索インデックスのハイブリッド**
   - 多くのシステムはDB単独 (人間が見られない) かファイル単独 (検索が弱い)
   - 本設計はユーザー閲覧/編集/git管理性とベクトル検索性能を両立

## 思想が最も近い既存ツール

6軸 (観測対象 / 構造化記録 / MCP pull / 矛盾管理 / 推測補完 / マスター形式) で評価し直した結果:

| 順位 | ツール | 一致する点 | 外れる点 |
|---|---|---|---|
| **1** | **[jamjet-labs/engram](https://github.com/jamjet-labs/engram)** | 会話発話を観測、Pydantic fact構造、MCP-native (memory_record/recall/context)、`supersede`機構で矛盾管理、SQLite+FTS5+HNSW、temporal scoring | マスターがDB(.mdファイルではない)、推測補完禁止を明文化していない、type/topic階層検索なし |
| 2 | ghost (delusion + catalog) | delusionの「事実だけ・忘却なし・代謝なし」が推測禁止思想と一致、catalog層がpullの主入口、健全系と別系統で並走 | 全体が脳メタファ主体で周辺機能(夢・代謝・対立検出等)が膨大、事実カタログ専用なら過剰 |
| 3 | LangMem SDK | semantic/episodic/proceduralの3区分、Memory Manager方式 | 要約・補完を許容するため抽出方針で外れる |
| 4 | Claude Code純正 Tier2 | MCP経由pull、無制限ストア | 書き込み主体がLLM直Edit、Tier1常駐の影響を受ける |

agentmemory (rohitg00) は構造化抽出が近いが、**観測対象がツール実行ログのため本設計とは目的が違う** (両立可能な補完関係)。

### 実装方針の選択肢

| 案 | 内容 | コスト | リスク |
|---|---|---|---|
| A. **jamjet-labs/engram をそのまま使う** | MCP登録して終わり | 最小 | 推測補完禁止・ファイルマスター方針が満たせない可能性 |
| B. **engram を fork して改修** | engram の構造を出発点に、推測禁止ルールとファイルマスターを足す | 中 | upstream追従コスト |
| C. **kakolog に mokuroku として自作 (元案)** | engram の良いところ (supersede、Pydantic fact、HybridRetriever) を取り入れて自作 | 大 | 車輪の再発明 |
| D. **engram + ファイルマスター層** | DBは engram、抽出時にファイルにも書き出す | 中 | 二重管理 |

まず engram を実機で試して、推測補完の挙動・抽出プロンプトを確認した上で A/B/C/D を選ぶのが現実的。

## 要追加調査

- **jamjet-labs/engram** を実機で試し、抽出プロンプトと推測補完の挙動を確認
  - 確認できれば「自作する/しない」の判断ができる
- agentmemory の抽出LLMプロンプトは確認済み (compression.ts): facts は事実抽出だが narrative/importance/concepts に推測あり
- engram 群と kakolog 本体の機能重複度 (Gentleman-Programming版が最も近い構成)
- Claude Code純正 Auto Memory v2.1.32 / AutoDream の挙動を実機で確認した上で、不満点を再評価
- agentmemory から取り入れる候補: PreCompact フック、プライバシーフィルタ (秘密鍵・APIキー剥離)

## 関連メモ

- 既存のkakolog本体 (search, save) は変更しない。`src/kakolog/mokuroku/` サブpackageを追加する形
- DB は `~/.kakolog/mokuroku.db` (kakolog本体の `memory.db` とは別ファイル)
- ノート本文は `~/.kakolog/mokuroku/<topic>.md` のファイルとして保存 (DBは検索インデックスのみ)
  - topic にスラッシュを含めれば物理的にディレクトリ階層化される
- MCPサーバーは kakolog 本体と同一プロセス (port 7377) で `mokuroku_*` ツール群を追加
- embedding モデル (Ruri v3-30m) は kakolog 本体のインスタンスを共有
- 抽出用の小型LLM呼び出しの仕組みは現kakologにないので新規追加
