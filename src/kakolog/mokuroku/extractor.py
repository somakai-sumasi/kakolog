"""Claude Code CLI (claude -p) をsubprocessで呼び出して事実を抽出する。

責務分離:
- _invoke_subprocess: subprocess 起動と stdout 取得のみ
- _extract_result_text: claude のラッパー JSON から本文 result 文字列を取り出す
- _parse_extraction_result: 本文文字列 (コードフェンス含む可能性) → ExtractionResult
- extract_notes: リトライ制御を含むエントリポイント
"""

from __future__ import annotations

import functools
import json
import logging
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

from pydantic import ValidationError

from .config import (
    EXTRACTION_MODEL,
    EXTRACTION_RETRIES,
    EXTRACTION_TIMEOUT_SEC,
    SUB_TOPIC_SPLIT_THRESHOLD,
)
from .models import ExtractedNote, ExtractionResult

logger = logging.getLogger(__name__)


@functools.lru_cache(maxsize=1)
def _resolve_claude_bin() -> str:
    """`claude` CLI の絶対パスを解決する。

    優先順位:
    1. 環境変数 `MOKUROKU_CLAUDE_BIN`
    2. PATH 上の `claude` (shutil.which)
    3. `~/.local/bin/claude` のフォールバック (launchd 配下は PATH を継承しないため)

    どれも見つからなければ `FileNotFoundError` を投げる。
    """
    env_path = os.environ.get("MOKUROKU_CLAUDE_BIN")
    if env_path:
        if not Path(env_path).exists():
            raise FileNotFoundError(
                f"MOKUROKU_CLAUDE_BIN points to nonexistent path: {env_path}"
            )
        return env_path
    found = shutil.which("claude")
    if found:
        return found
    fallback = Path.home() / ".local" / "bin" / "claude"
    if fallback.exists():
        return str(fallback)
    raise FileNotFoundError(
        "claude CLI not found. Set MOKUROKU_CLAUDE_BIN or put 'claude' on PATH."
    )


_SYSTEM_PROMPT = (
    "あなたは JSON 抽出 API です。"
    "説明文・挨拶・質問返し・解説・コードフェンスを一切返さず、"
    '指定スキーマの JSON オブジェクト ({"notes": [...]}) 1個のみを返してください。'
)

_RETRY_REINFORCEMENT = (
    "\n\n## 直前の応答は無効でした\n"
    "前回の応答は JSON ではありませんでした。"
    "説明文・挨拶・質問返し・解説を含めず、"
    '{"notes": [...]} 形式の純粋な JSON オブジェクト 1個のみを返してください。'
)

_PROMPT_TEMPLATE = """あなたは JSON 抽出 API です。Claude Codeの会話ログから「事実」を抽出し、`{{"notes": [...]}}` 形式の JSON オブジェクトのみを返してください。説明文・挨拶・質問返しは一切禁止です。

## 抽出ルール (絶対)

- 会話で実際に発話された内容のみを抽出する
- 推測・補完・要約による情報追加は一切禁止
- ユーザー発話とClaude応答の両方が対象
- 雑談、yes/noのみの応答、エラーメッセージ、確認質問への単純応答は除外
- Claudeへ与えられた実行時の運用指示は、そのセッション限りの指示なので抽出しない
  (例: 「--print モードで実行中」「確認を求めるな」「ファイルを直接書き込め」
  「出力は〜のフォーマットに従え」のようなプロンプト定型文)
- ノイズと判断したら出力しない (空配列でも構わない)

## 出力スキーマ (JSON配列で返す)

各note:
- type: "user" | "feedback" | "project" | "reference"
  - user: ユーザーの役割・専門性・知識
  - feedback: ユーザーがClaudeの動作に対して出した指示
  - project: プロジェクト固有の決定・スキーマ・実装
  - reference: 外部リソースへの参照
- topic: スラッシュ区切りパス文字列 (最大200文字)。下の既存topic一覧があれば寄せる。
  ただし、ある topic が既に多数 (目安{warn_threshold}件以上) 溜まっていたら、内容に応じて
  sub-topic を切る (例: `auth` が{warn_threshold_plus_5}件 → 新規 note は
  `auth/jwt` `auth/session` のように細分化する)
- tags: 自由なラベルの配列 (空配列可)
- content: ファクト本文 (1ファクト、最大500文字)
- source_excerpt: 元発話の引用 (最大1000文字、推測補完したものは禁止)

## 既存topic一覧 (件数付き)

寄せる候補。件数が{warn_threshold}件以上のtopicは、新規noteを sub-topic に分けることを優先する。

{topic_list}

## 既存tag一覧 (寄せる候補)

{tag_list}

## 出力フォーマット

純粋なJSONオブジェクト1個のみで返す。説明文や ```json などのコードフェンスは付けない。

形:
{{"notes": [{{"type": "...", "topic": "...", "tags": [...], "content": "...", "source_excerpt": "..."}}, ...]}}

## 会話ログ

{conversation}
"""


def build_prompt(
    conversation: str,
    existing_topics: list[tuple[str, int]],
    existing_tags: list[str],
    warn_threshold: int = SUB_TOPIC_SPLIT_THRESHOLD,
) -> str:
    """抽出LLMへ渡すプロンプトを組み立てる。

    existing_topics は (topic, count) の組のリストで、件数が多い順に並べる。
    warn_threshold は sub-topic 細分化を促す件数のしきい値で、config の
    SUB_TOPIC_SPLIT_THRESHOLD と連動する。
    """
    if existing_topics:
        sorted_topics = sorted(existing_topics, key=lambda x: (-x[1], x[0]))
        topic_list = "\n".join(f"- {t} ({c}件)" for t, c in sorted_topics)
    else:
        topic_list = "(なし)"
    tag_list = "\n".join(f"- {t}" for t in existing_tags) if existing_tags else "(なし)"
    return _PROMPT_TEMPLATE.format(
        topic_list=topic_list,
        tag_list=tag_list,
        conversation=conversation,
        warn_threshold=warn_threshold,
        warn_threshold_plus_5=warn_threshold + 5,
    )


def _strip_codefence(text: str) -> str:
    """``` または ```json で囲まれていれば中身だけ取り出す。"""
    m = re.match(r"\s*```(?:json)?\s*\n(.*?)\n```\s*$", text, re.DOTALL | re.IGNORECASE)
    return m.group(1) if m else text


def _invoke_subprocess(prompt: str, timeout: int) -> str:
    """claude CLI を起動して標準出力 (raw text) を返す。

    プロセス起動・stdout/stderr 取得のみの単一責務。launchd 配下では PATH を
    継承しないため、`_resolve_claude_bin()` で絶対パスを解決してから起動する。

    プロンプトは stdin 経由で渡す (argv 露出による `ps` 経由の会話ログ流出防止 +
    ARG_MAX 超過回避)。`--permission-mode plan` で抽出LLMからの副作用実行を止め、
    `--no-session-persistence` で子セッションの transcript jsonl 保存を抑止し、
    `MOKUROKU_CHILD=1` env で hooks/save-on-session-end.sh の自己再帰流入も止める。
    """
    cmd = [
        _resolve_claude_bin(),
        "-p",
        "--system-prompt",
        _SYSTEM_PROMPT,
        "--permission-mode",
        "plan",
        "--no-session-persistence",
        "--output-format",
        "json",
        "--model",
        EXTRACTION_MODEL,
    ]
    env = {**os.environ, "MOKUROKU_CHILD": "1"}
    proc = subprocess.run(
        cmd,
        input=prompt,
        capture_output=True,
        text=True,
        timeout=timeout,
        env=env,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"claude -p exited with {proc.returncode}: {proc.stderr[:500]}"
        )
    return proc.stdout


def _log_parse_failure(stage: str, text: str) -> None:
    """JSON パース失敗時に head/tail を warning に出す (原因特定用)。"""
    snippet_head = text[:200]
    snippet_tail = text[-200:] if len(text) > 200 else ""
    logger.warning(
        "mokuroku extractor: failed to parse %s. len=%d head=%r tail=%r",
        stage,
        len(text),
        snippet_head,
        snippet_tail,
    )


def _extract_result_text(raw_stdout: str) -> str:
    """claude --output-format json のラッパー JSON から result 文字列を取り出す。"""
    try:
        payload = json.loads(raw_stdout)
    except json.JSONDecodeError:
        _log_parse_failure("claude wrapper stdout", raw_stdout)
        raise
    result = payload.get("result")
    if not isinstance(result, str):
        raise RuntimeError("claude -p response has no 'result' string field")
    return result


def _parse_extraction_result(result_text: str) -> ExtractionResult:
    """claude が返した本文文字列を ExtractionResult に変換する。"""
    body = _strip_codefence(result_text.strip())
    try:
        data = json.loads(body)
    except json.JSONDecodeError:
        _log_parse_failure("extraction body (claude result)", body)
        raise
    return ExtractionResult.model_validate(data)


def _run_claude(prompt: str, timeout: int) -> ExtractionResult:
    raw_stdout = _invoke_subprocess(prompt, timeout=timeout)
    result_text = _extract_result_text(raw_stdout)
    return _parse_extraction_result(result_text)


def extract_notes(
    conversation: str,
    existing_topics: list[tuple[str, int]] | None = None,
    existing_tags: list[str] | None = None,
    retries: int = EXTRACTION_RETRIES,
    timeout: int = EXTRACTION_TIMEOUT_SEC,
    warn_threshold: int = SUB_TOPIC_SPLIT_THRESHOLD,
) -> list[ExtractedNote]:
    """会話文字列から事実を抽出する。失敗時は最大 `retries` 回までリトライ。

    全リトライ失敗時は空リストを返し、ログに残す (例外は伝播させない)。
    """
    prompt = build_prompt(
        conversation,
        existing_topics or [],
        existing_tags or [],
        warn_threshold=warn_threshold,
    )

    last_error: str | None = None
    for attempt in range(1, retries + 1):
        attempt_prompt = prompt if attempt == 1 else prompt + _RETRY_REINFORCEMENT
        try:
            return _run_claude(attempt_prompt, timeout=timeout).notes
        except (
            subprocess.TimeoutExpired,
            json.JSONDecodeError,
            ValidationError,
            RuntimeError,
            OSError,
        ) as e:
            last_error = f"{type(e).__name__}: {e}"
            logger.warning(
                "mokuroku extraction attempt %d/%d failed: %s",
                attempt,
                retries,
                last_error,
            )
            if attempt < retries:
                time.sleep(min(2 ** (attempt - 1), 8))

    logger.error(
        "mokuroku extraction gave up after %d attempts: %s", retries, last_error
    )
    return []
