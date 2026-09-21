-- pull型インジェスト移行 (docs/pull-ingest-design.md)
-- events / session_meta / ingest_cursor / ingest_failures は _init_db が
-- IF NOT EXISTS で作成する。既存テーブルへのカラム追加のみここに記す。
-- (_init_db._migrate_existing が起動時に自動適用するため手動実行は不要)
ALTER TABLE memories ADD COLUMN source_user_uuid TEXT;
