"""SQL migrations (src/fidel/db/migrate.py, migrations/)."""

import hashlib

import pytest

from fidel.db.migrate import MIGRATIONS_DIR, migration_files, pending, render


def test_render_fills_placeholders():
    assert render("vector({{EMBED_DIM}})", {"EMBED_DIM": 256}) == "vector(256)"
    with pytest.raises(KeyError):
        render("vector({{EMBED_DIM}})", {})


def test_repo_migrations_render_completely():
    files = migration_files()
    assert files and files[0].name == "001_init.sql"
    for path in files:
        sql = render(path.read_text(encoding="utf-8"), {"EMBED_DIM": 768})
        assert "{{" not in sql
    init = render((MIGRATIONS_DIR / "001_init.sql").read_text(encoding="utf-8"), {"EMBED_DIM": 768})
    assert "vector(768)" in init and "USING hnsw (embedding vector_cosine_ops)" in init
    assert "CREATE TABLE embedding_models" in init


def test_pending_skips_applied_and_refuses_changed(tmp_path):
    (tmp_path / "001_a.sql").write_text("SELECT {{EMBED_DIM}};", encoding="utf-8")
    (tmp_path / "002_b.sql").write_text("SELECT 2;", encoding="utf-8")
    files = migration_files(tmp_path)
    applied = {"001_a": hashlib.sha256(b"SELECT 768;").hexdigest()}
    assert pending(applied, files, {"EMBED_DIM": 768}) == [("002_b", "SELECT 2;")]
    with pytest.raises(SystemExit, match="different SQL or parameters"):
        pending(applied, files, {"EMBED_DIM": 256})


def test_migration_names_are_checked(tmp_path):
    (tmp_path / "init.sql").write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match=r"001_init\.sql"):
        migration_files(tmp_path)


def test_bot_migration_never_stores_raw_user_ids():
    sql = (MIGRATIONS_DIR / "002_bot.sql").read_text(encoding="utf-8")
    assert "CREATE TABLE bot_questions" in sql and "CREATE TABLE feedback" in sql
    assert "user_hash" in sql and "UNIQUE (question_id, user_hash)" in sql
    code = "\n".join(line.split("--")[0] for line in sql.splitlines()).lower()
    for column in ("user_id", "username", "phone", "first_name", "chat_id"):
        assert column not in code
