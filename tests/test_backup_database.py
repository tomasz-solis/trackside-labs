"""The backup copies every row, and a restore adds only what is gone."""

from types import SimpleNamespace

import pytest
from scripts import backup_database as backup


class _Query:
    """The few calls the script makes, on lists of rows."""

    def __init__(self, database, table):
        self.database, self.rows, self.keys, self.new = database, database.tables[table], [], None

    def select(self, columns, count):
        assert count == "exact"
        self.columns = None if columns == "*" else columns.split(",")
        return self

    def order(self, name):
        self.keys.append(name)
        return self

    def range(self, first, last):
        self.first, self.last = first, last
        return self

    def upsert(self, rows, on_conflict, ignore_duplicates):
        assert ignore_duplicates and on_conflict
        self.new = rows
        return self

    def execute(self):
        if self.new is not None:
            self.rows.extend(self.new)
            return None
        ordered = sorted(self.rows, key=lambda row: [row[key] for key in self.keys])
        page = ordered[self.first : self.last + 1]
        if self.columns:
            page = [{name: row[name] for name in self.columns} for row in page]
        return SimpleNamespace(data=page, count=len(self.rows) + self.database.arriving)


class _Database:
    arriving = 0

    def __init__(self):
        self.tables = {
            "artifacts": [{"id": f"{n:04}", "data": {"é": n}} for n in range(120)],
            "runtime_state": [{"namespace": "a", "state_key": str(n), "state": n} for n in (1, 2)],
            "forecast_record": [{"id": 1, "core": {}}],
        }

    def table(self, name):
        return _Query(self, name)


def test_a_backup_holds_every_row_and_puts_back_only_lost_ones(tmp_path):
    database = _Database()
    path = backup.back_up(database, tmp_path)
    assert backup.read_backup(path) == database.tables
    assert [file.name for file in tmp_path.iterdir()] == [path.name]

    whole = {name: list(rows) for name, rows in database.tables.items()}
    database.tables["artifacts"][:] = [{"id": "0000", "data": "changed since"}]
    database.tables["runtime_state"].pop()
    database.tables["forecast_record"].clear()
    lost = {"artifacts": 119, "runtime_state": 1}
    assert backup.restore(database, path, write=False) == lost
    assert len(database.tables["artifacts"]) == 1

    assert backup.restore(database, path, write=True) == lost
    assert database.tables["artifacts"][0]["data"] == "changed since"
    assert database.tables["artifacts"][1:] == whole["artifacts"][1:]
    assert database.tables["runtime_state"] == whole["runtime_state"]
    assert database.tables["forecast_record"] == []
    assert backup.restore(database, path, write=True) == {"artifacts": 0, "runtime_state": 0}


def test_a_copy_cut_short_or_empty_is_never_saved(tmp_path):
    database = _Database()
    database.arriving = 1
    with pytest.raises(RuntimeError, match="120 of 121"):
        backup.back_up(database, tmp_path)
    database.arriving = 0
    database.tables["artifacts"].clear()
    with pytest.raises(RuntimeError, match="nothing to back up"):
        backup.back_up(database, tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_a_backup_never_lands_in_the_public_repository(monkeypatch):
    monkeypatch.setattr(backup, "is_db_enabled", lambda: True)
    with pytest.raises(SystemExit):
        backup.main(["--out", str(backup.PROJECT_ROOT / "data")])
