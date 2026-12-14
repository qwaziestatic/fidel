"""Apply the SQL migrations in migrations/ in order, once each.

    uv run poe migrate

Each file NNN_name.sql runs in its own transaction and is recorded in schema_migrations with
the SHA-256 of the SQL as applied ({{EMBED_DIM}} filled in). A recorded migration whose file
has since changed is an error: write a new migration instead of editing an applied one.
"""

from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path

from fidel.settings import ROOT, embed_dim

MIGRATIONS_DIR = ROOT / "migrations"
NAME = re.compile(r"^(\d{3})_[a-z0-9_]+\.sql$")

CREATE_LEDGER = """
CREATE TABLE IF NOT EXISTS schema_migrations (
    version     text PRIMARY KEY,
    sha256      text NOT NULL,
    params      jsonb NOT NULL,
    applied_at  timestamptz NOT NULL DEFAULT now()
)
"""


def migration_files(directory: Path = MIGRATIONS_DIR) -> list[Path]:
    files = sorted(p for p in directory.glob("*.sql"))
    for path in files:
        if not NAME.match(path.name):
            raise ValueError(f"{path.name}: migration names look like 001_init.sql")
    versions = [NAME.match(p.name).group(1) for p in files]
    if len(set(versions)) != len(versions):
        raise ValueError("two migrations share a version number")
    return files


def render(sql: str, params: dict[str, object]) -> str:
    """Fill {{NAME}} placeholders; every placeholder must have a value."""

    def value(match: re.Match) -> str:
        name = match.group(1)
        if name not in params:
            raise KeyError(f"no value for {{{{{name}}}}}")
        return str(params[name])

    return re.sub(r"\{\{([A-Z_]+)\}\}", value, sql)


def pending(applied: dict[str, str], files: list[Path], params: dict) -> list[tuple[str, str]]:
    """(version, rendered SQL) of migrations not applied yet; error if an applied one changed."""
    todo = []
    for path in files:
        version = path.stem
        sql = render(path.read_text(encoding="utf-8"), params)
        digest = hashlib.sha256(sql.encode("utf-8")).hexdigest()
        if version in applied:
            if applied[version] != digest:
                raise SystemExit(
                    f"{path.name} was applied with different SQL or parameters "
                    f"(e.g. EMBED_DIM). Write a new migration instead of editing this one."
                )
            continue
        todo.append((version, sql))
    return todo


def main() -> None:
    import json

    from fidel.db import connect

    params = {"EMBED_DIM": embed_dim()}
    with connect(register_vector=False, autocommit=True) as conn:
        conn.execute(CREATE_LEDGER)
        applied = dict(conn.execute("SELECT version, sha256 FROM schema_migrations").fetchall())
        todo = pending(applied, migration_files(), params)
        for version, sql in todo:
            digest = hashlib.sha256(sql.encode("utf-8")).hexdigest()
            with conn.transaction():
                conn.execute(sql)
                conn.execute(
                    "INSERT INTO schema_migrations (version, sha256, params) VALUES (%s, %s, %s)",
                    (version, digest, json.dumps(params)),
                )
            print(f"applied {version}")
    if not todo:
        print("database is up to date")
    else:
        print(f"{len(todo)} migration(s) applied (EMBED_DIM={params['EMBED_DIM']})")


if __name__ == "__main__":
    sys.exit(main())
