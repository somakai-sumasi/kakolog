"""mokuroku層の定数。

データ配置は環境変数で上書き可能:
- KAKOLOG_MOKUROKU_ROOT: ノートファイル群のディレクトリ
- KAKOLOG_MOKUROKU_DB:   検索インデックス DB のパス
"""

import os
from pathlib import Path
from typing import Literal

_DEFAULT_HOME = Path.home() / ".kakolog"


def _path_from_env(env_key: str, default: Path) -> Path:
    raw = os.environ.get(env_key)
    return Path(raw).expanduser() if raw else default


ROOT_DIR = _path_from_env("KAKOLOG_MOKUROKU_ROOT", _DEFAULT_HOME / "mokuroku")
DB_PATH = _path_from_env("KAKOLOG_MOKUROKU_DB", _DEFAULT_HOME / "mokuroku.db")
STATUS_FILE_PATH = _path_from_env(
    "KAKOLOG_MOKUROKU_STATUS", _DEFAULT_HOME / "mokuroku-last-extraction.json"
)

EXTRACTION_MODEL = "claude-haiku-4-5-20251001"
EXTRACTION_RETRIES = 3
EXTRACTION_TIMEOUT_SEC = 60

SOURCE_EXCERPT_SIMILARITY_THRESHOLD = 0.85

# 保存時の重複判定しきい値。既存ノートとのcosine類似度がこれ以上なら
# insertせず既存ノートのlast_accessed_atだけ更新する (本体saveと同じ方式)。
# 抽出LLMが同じ事実を毎回言い換えるため、完全一致 (content_hash) では検出できない。
SIMILARITY_THRESHOLD = 0.96

NoteType = Literal["user", "feedback", "project", "reference"]
NOTE_TYPES: tuple[NoteType, ...] = ("user", "feedback", "project", "reference")

MAX_TOPIC_LENGTH = 200
MAX_CONTENT_LENGTH = 500
MAX_SOURCE_EXCERPT_LENGTH = 1000

# 抽出LLMに sub-topic 細分化を促す件数のしきい値。
# topic あたり note 数がこれを超えたら、新規 note を sub-topic に切るよう指示する。
SUB_TOPIC_SPLIT_THRESHOLD = 30
