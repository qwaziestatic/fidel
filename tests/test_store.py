"""Provenance merge for embedding_models settings (src/fidel/db/store.py), no database."""

from fidel.db.store import merge_model_settings, merge_settings

LOCAL = {"source": "local", "device": "cpu"}
IMPORTED = {"source": "imported", "device": "Tesla T4", "chunks_sha256": "f274", "x": 1}


def test_merge_takes_provenance_keys_from_the_import():
    assert merge_settings(LOCAL, IMPORTED) == {
        "source": "imported",
        "device": "Tesla T4",
        "chunks_sha256": "f274",
    }


def test_merge_keeps_other_keys_and_ignores_missing_ones():
    old = {"source": "local", "device": "cpu", "note": "kept"}
    assert merge_settings(old, {"source": "imported"}) == {
        "source": "imported",
        "device": "cpu",
        "note": "kept",
    }
    assert merge_settings({}, {}) == {}


class FakeConn:
    """Answers the SELECT with stored settings and records UPDATEs."""

    def __init__(self, settings):
        self.settings, self.updates = settings, []

    def execute(self, sql, params):
        if sql.lstrip().startswith("SELECT"):
            settings = self.settings

            class Result:
                def fetchone(self):
                    return (settings,)

            return Result()
        self.updates.append(params)
        return None


def test_merge_model_settings_updates_only_when_something_changed():
    conn = FakeConn(dict(LOCAL))
    merged = merge_model_settings(conn, 1, IMPORTED)
    assert merged["source"] == "imported" and len(conn.updates) == 1
    assert conn.updates[0][1] == 1
    conn = FakeConn(dict(merged))
    merge_model_settings(conn, 1, IMPORTED)
    assert conn.updates == []
