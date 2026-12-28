"""A saved check can be read back, and a duplicate transaction ID or image is found."""

from __future__ import annotations

import sqlite3
from datetime import date, datetime
from pathlib import Path

import pytest

from core import db


def save(path: Path, **overrides) -> int:
    values = dict(image_sha256="a" * 64, trx_id="8471 2209 3315", amount="25.00 USD",
                  date_text="17 Nov 2026", bank_layout="ABA", result="GENUINE",
                  field_scores={"amount": 0.1, "trx_id": 0.05})
    values.update(overrides)
    return db.save_check(path=path, **values)


def test_table_created_without_image_columns(tmp_path: Path) -> None:
    path = tmp_path / "r.db"
    db.init_db(path)
    with sqlite3.connect(path) as conn:
        columns = [row[1] for row in conn.execute("PRAGMA table_info(checks)")]
    assert columns == ["id", "checked_at", "image_sha256", "trx_id", "amount", "date_text",
                       "bank_layout", "result", "max_score", "field_scores", "warnings"]


def test_older_database_file_gets_the_new_column(tmp_path: Path) -> None:
    path = tmp_path / "old.db"
    with sqlite3.connect(path) as conn:
        conn.executescript(db.SCHEMA.replace(",\n    warnings      TEXT    NOT NULL DEFAULT '[]'", ""))
        conn.execute("INSERT INTO checks (checked_at, image_sha256, result, max_score, field_scores) "
                     "VALUES ('2026-11-18T09:47:12', 'a', 'GENUINE', 0.1, '{}')")
    new = save(path, image_sha256="b" * 64, trx_id=None, warnings=["date and ID"])
    assert [(c.id, c.state, c.warnings) for c in db.list_checks(path=path)] == [
        (new, "CHECK", ("date and ID",)), (1, "GENUINE", ())]


def test_filter_please_check(tmp_path: Path) -> None:
    path = tmp_path / "r.db"
    good = save(path, trx_id="1")
    check = save(path, trx_id="2", warnings=["same amount"])
    edited = save(path, trx_id="3", result="EDITED", warnings=["same amount"])
    for state, expected in (("GENUINE", good), ("CHECK", check), ("EDITED", edited)):
        assert [c.id for c in db.list_checks(db.Filters(result=state), path=path)] == [expected]


def test_saved_check_reads_back(tmp_path: Path) -> None:
    path = tmp_path / "r.db"
    check_id = save(path, field_scores={"amount": 0.91, "date": 0.2}, result="EDITED",
                    checked_at=datetime(2026, 11, 18, 9, 47, 12, 500))
    [check] = db.list_checks(path=path)
    assert check.id == check_id
    assert check.result == "EDITED" and check.max_score == pytest.approx(0.91)
    assert check.field_scores == {"amount": 0.91, "date": 0.2}
    assert check.checked_at == datetime(2026, 11, 18, 9, 47, 12)


def test_invalid_result_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        save(tmp_path / "r.db", result="MAYBE")


def test_duplicate_found_by_transaction_id_ignoring_spaces(tmp_path: Path) -> None:
    path = tmp_path / "r.db"
    first = save(path)
    dup = db.find_duplicate("847122093315", "b" * 64, path=path)
    assert dup is not None and dup.check.id == first
    assert dup.same_trx and not dup.same_image


def test_duplicate_found_by_image(tmp_path: Path) -> None:
    path = tmp_path / "r.db"
    save(path, trx_id=None)
    dup = db.find_duplicate(None, "a" * 64, path=path)
    assert dup is not None and dup.same_image and not dup.same_trx


def test_no_duplicate(tmp_path: Path) -> None:
    path = tmp_path / "r.db"
    save(path)
    assert db.find_duplicate("999", "c" * 64, path=path) is None


def test_history_marks_repeats(tmp_path: Path) -> None:
    path = tmp_path / "r.db"
    first = save(path, checked_at=datetime(2026, 11, 12, 10, 5))
    second = save(path, image_sha256="d" * 64, checked_at=datetime(2026, 11, 13, 9, 55))
    other = save(path, image_sha256="e" * 64, trx_id="LW1", checked_at=datetime(2026, 11, 14, 8, 0))
    by_id = {c.id: c for c in db.list_checks(path=path)}
    assert by_id[first].duplicate_of is None
    assert by_id[second].duplicate_of == first
    assert by_id[other].duplicate_of is None
    only = db.list_checks(db.Filters(only_duplicates=True), path=path)
    assert [c.id for c in only] == [second]


def test_history_filters(tmp_path: Path) -> None:
    path = tmp_path / "r.db"
    a = save(path, image_sha256="1" * 64, trx_id="A1", result="EDITED", bank_layout="ABA",
             field_scores={"amount": 0.9}, checked_at=datetime(2026, 11, 10, 12, 0))
    b = save(path, image_sha256="2" * 64, trx_id="B2", bank_layout="WING",
             checked_at=datetime(2026, 11, 15, 23, 59))
    c = save(path, image_sha256="3" * 64, trx_id="C3", bank_layout="WING",
             checked_at=datetime(2026, 11, 18, 8, 0))

    def ids(**kw) -> list[int]:
        return [x.id for x in db.list_checks(db.Filters(**kw), path=path)]

    assert ids() == [c, b, a]
    assert ids(result="EDITED") == [a]
    assert ids(bank_layout="WING") == [c, b]
    assert ids(date_from=date(2026, 11, 15), date_to=date(2026, 11, 15)) == [b]
    assert ids(trx_query="b 2") == [b]


def test_delete_check(tmp_path: Path) -> None:
    path = tmp_path / "r.db"
    first = save(path, checked_at=datetime(2026, 11, 12, 10, 5))
    second = save(path, image_sha256="d" * 64, checked_at=datetime(2026, 11, 13, 9, 55))
    assert db.delete_check(first, path=path)
    [left] = db.list_checks(path=path)
    assert left.id == second and left.duplicate_of is None  # no longer a repeat
    assert not db.delete_check(first, path=path)  # already gone


def test_search_text_is_treated_as_data(tmp_path: Path) -> None:
    path = tmp_path / "r.db"
    tricky = "X'); DROP TABLE checks; --"
    save(path, trx_id=tricky)
    assert len(db.list_checks(db.Filters(trx_query=tricky), path=path)) == 1
    assert db.list_checks(db.Filters(trx_query="50%"), path=path) == []
    assert len(db.list_checks(path=path)) == 1
