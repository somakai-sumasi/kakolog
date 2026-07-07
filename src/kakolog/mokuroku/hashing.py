"""note 内容の安定ハッシュ。

差分検出にだけ使うピュア関数。DB アクセスやファイル I/O を持たず、
sync.py がここを import するだけで repository に依存しなくて済むようにする。
"""

import hashlib


def hash_content(content: str) -> str:
    """note の本文に対する SHA-256 hex ダイジェスト。"""
    return hashlib.sha256(content.encode("utf-8")).hexdigest()
