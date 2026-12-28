"""SQLite database: save every check and find duplicates.

- init_db() -> create data/receipts.db and the "checks" table if missing
- save_check(...) -> store the extracted fields, image SHA-256, result and scores (never the image)
- find_duplicate(trx_id, image_sha256) -> the first earlier check with the same ID or the same image
- list_checks(filters) -> rows for the History page, each marked with the check it repeats
- delete_check(id) -> remove one check, e.g. a test check before the demo
Owners: Doung Rachana (history), Chhorn Roththida (duplicates).

Privacy: only the transaction ID, amount, date text, layout, result, scores and warnings are stored.
A warning is the name of a text rule or of a field ("date and ID", "not found: date"), never the text
from the receipt. No images, names or account numbers. Every query is parameterised.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from contextlib import closing
from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Sequence

from core import config

GENUINE, CHECK, EDITED = "GENUINE", "CHECK", "EDITED"
RESULTS = (GENUINE, EDITED)  # what is stored. CHECK = stored as GENUINE, but with warnings (see Check.state)

SCHEMA = """
CREATE TABLE IF NOT EXISTS checks (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    checked_at    TEXT    NOT NULL,
    image_sha256  TEXT    NOT NULL,
    trx_id        TEXT,
    amount        TEXT,
    date_text     TEXT,
    bank_layout   TEXT,
    result        TEXT    NOT NULL CHECK (result IN ('GENUINE', 'EDITED')),
    max_score     REAL    NOT NULL,
    field_scores  TEXT    NOT NULL,
    warnings      TEXT    NOT NULL DEFAULT '[]'
);
CREATE INDEX IF NOT EXISTS idx_checks_sha ON checks (image_sha256);
CREATE INDEX IF NOT EXISTS idx_checks_trx ON checks (trx_id);
"""


@dataclass(frozen=True)
class Check:
    """One saved check."""
    id: int
    checked_at: datetime
    image_sha256: str
    trx_id: str | None
    amount: str | None
    date_text: str | None
    bank_layout: str | None
    result: str
    max_score: float
    field_scores: dict[str, float]
    warnings: tuple[str, ...] = ()
    duplicate_of: int | None = None

    @property
    def state(self) -> str:
        """EDITED, CHECK ("Please check") or GENUINE."""
        return EDITED if self.result == EDITED else CHECK if self.warnings else GENUINE


@dataclass(frozen=True)
class Duplicate:
    """An earlier check that matches the receipt being checked now."""
    check: Check
    same_image: bool
    same_trx: bool


@dataclass(frozen=True)
class Filters:
    """History page filters. Empty values mean "any"."""
    result: str | None = None  # EDITED, CHECK or GENUINE
    bank_layout: str | None = None
    date_from: date | None = None
    date_to: date | None = None
    trx_query: str | None = None
    only_duplicates: bool = False


def image_sha256(data: bytes) -> str:
    """Fingerprint of the uploaded file. Stored instead of the image."""
    return hashlib.sha256(data).hexdigest()


def normalise_trx(trx_id: str | None) -> str | None:
    """Transaction ID without spaces, upper case; None if empty."""
    if not trx_id:
        return None
    cleaned = re.sub(r"\s+", "", trx_id).upper()
    return cleaned or None


def _connect(path: Path | None) -> sqlite3.Connection:
    path = path or config.DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA)
    if "warnings" not in {row["name"] for row in conn.execute("PRAGMA table_info(checks)")}:
        conn.execute("ALTER TABLE checks ADD COLUMN warnings TEXT NOT NULL DEFAULT '[]'")  # older database file
        conn.commit()
    return conn


def init_db(path: Path | None = None) -> None:
    """Create the database file and the checks table if they do not exist yet."""
    with closing(_connect(path)):
        pass


def _to_check(row: sqlite3.Row) -> Check:
    return Check(
        id=int(row["id"]),
        checked_at=datetime.fromisoformat(row["checked_at"]),
        image_sha256=row["image_sha256"],
        trx_id=row["trx_id"],
        amount=row["amount"],
        date_text=row["date_text"],
        bank_layout=row["bank_layout"],
        result=row["result"],
        max_score=float(row["max_score"]),
        field_scores={k: float(v) for k, v in json.loads(row["field_scores"]).items()},
        warnings=tuple(json.loads(row["warnings"])),
    )


def save_check(*, image_sha256: str, trx_id: str | None, amount: str | None, date_text: str | None,
               bank_layout: str | None, result: str, field_scores: dict[str, float],
               warnings: Sequence[str] = (), checked_at: datetime | None = None, path: Path | None = None) -> int:
    """Store one check and return its id."""
    if result not in RESULTS:
        raise ValueError(f"result must be one of {RESULTS}, not {result!r}")
    when = (checked_at or datetime.now()).replace(microsecond=0)
    max_score = max(field_scores.values()) if field_scores else 0.0
    with closing(_connect(path)) as conn, conn:
        cursor = conn.execute(
            "INSERT INTO checks (checked_at, image_sha256, trx_id, amount, date_text, bank_layout, "
            "result, max_score, field_scores, warnings) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (when.isoformat(), image_sha256, trx_id, amount, date_text, bank_layout, result,
             float(max_score), json.dumps({k: round(float(v), 4) for k, v in field_scores.items()}),
             json.dumps(list(warnings))),
        )
        return int(cursor.lastrowid)


def find_duplicate(trx_id: str | None, image_sha256: str,
                   path: Path | None = None) -> Duplicate | None:
    """The first earlier check with the same image fingerprint or the same transaction ID."""
    trx = normalise_trx(trx_id)
    with closing(_connect(path)) as conn:
        row = conn.execute(
            "SELECT * FROM checks WHERE image_sha256 = ? "
            "OR (? IS NOT NULL AND REPLACE(UPPER(trx_id), ' ', '') = ?) "
            "ORDER BY checked_at, id LIMIT 1",
            (image_sha256, trx, trx),
        ).fetchone()
    if row is None:
        return None
    earlier = _to_check(row)
    return Duplicate(check=earlier, same_image=earlier.image_sha256 == image_sha256,
                     same_trx=trx is not None and normalise_trx(earlier.trx_id) == trx)


def delete_check(check_id: int, path: Path | None = None) -> bool:
    """Remove one saved check. True if it existed.

    "Used before" marks are worked out when the history is read, so they update by themselves.
    """
    with closing(_connect(path)) as conn, conn:
        cursor = conn.execute("DELETE FROM checks WHERE id = ?", (int(check_id),))
        return cursor.rowcount > 0


def _duplicate_map(conn: sqlite3.Connection) -> dict[int, int]:
    """For each check that repeats an earlier one, the id of the first check it repeats."""
    first_by_sha: dict[str, int] = {}
    first_by_trx: dict[str, int] = {}
    repeats: dict[int, int] = {}
    for row in conn.execute("SELECT id, image_sha256, trx_id FROM checks ORDER BY checked_at, id"):
        trx = normalise_trx(row["trx_id"])
        earlier = [i for i in (first_by_sha.get(row["image_sha256"]),
                               first_by_trx.get(trx) if trx else None) if i is not None]
        if earlier:
            repeats[row["id"]] = min(earlier)
        first_by_sha.setdefault(row["image_sha256"], row["id"])
        if trx:
            first_by_trx.setdefault(trx, row["id"])
    return repeats


def list_checks(filters: Filters | None = None, path: Path | None = None) -> list[Check]:
    """Saved checks, newest first, filtered for the History page."""
    filters = filters or Filters()
    where: list[str] = []
    params: list[object] = []
    if filters.result:
        where.append("result = ?")
        params.append(EDITED if filters.result == EDITED else GENUINE)
        if filters.result != EDITED:
            where.append("warnings <> '[]'" if filters.result == CHECK else "warnings = '[]'")
    if filters.bank_layout:
        where.append("bank_layout = ?")
        params.append(filters.bank_layout)
    if filters.date_from:
        where.append("checked_at >= ?")
        params.append(filters.date_from.isoformat())
    if filters.date_to:
        where.append("checked_at < ?")
        params.append((filters.date_to + timedelta(days=1)).isoformat())
    query = normalise_trx(filters.trx_query)
    if query:
        escaped = query.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        where.append("REPLACE(UPPER(trx_id), ' ', '') LIKE ? ESCAPE '\\'")
        params.append(f"%{escaped}%")
    sql = "SELECT * FROM checks"
    if where:
        sql += " WHERE " + " AND ".join(where)
    sql += " ORDER BY checked_at DESC, id DESC"
    with closing(_connect(path)) as conn:
        rows = conn.execute(sql, params).fetchall()
        repeats = _duplicate_map(conn)
    checks = [replace(_to_check(r), duplicate_of=repeats.get(int(r["id"]))) for r in rows]
    if filters.only_duplicates:
        checks = [c for c in checks if c.duplicate_of is not None]
    return checks
