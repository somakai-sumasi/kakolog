"""保存除外判定のアダプタ。

kakolog 本体の除外設定 (config.is_excluded / is_excluded_session) を
mokuroku の境界で集約する。本体 save と同じ基準で抽出をスキップさせる。
"""

from __future__ import annotations

from ...config import is_excluded as _is_excluded
from ...config import is_excluded_session as _is_excluded_session
from ...extractor import read_session_meta as _read_session_meta


def is_excluded_source(transcript_path: str, cwd: str | None = None) -> bool:
    """このセッションが保存除外対象なら True を返す。

    entrypoint 由来の除外 (sdk-cli 等) と exclude_paths 由来の除外の両方を見る。
    cwd が渡されなければトランスクリプトの meta から解決する。
    """
    meta = _read_session_meta(transcript_path)
    if _is_excluded_session(transcript_path, meta.entrypoint):
        return True
    resolved = cwd if cwd is not None else meta.cwd
    return _is_excluded(resolved)
