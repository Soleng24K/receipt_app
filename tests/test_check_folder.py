"""The folder check with a stand-in OCR reader and scorer."""

from __future__ import annotations

from pathlib import Path

import numpy as np

import check_folder
from core import db
from tests.test_pipeline import FULL, FakeReader, receipt_png


def test_every_picture_is_checked_and_no_receipt_text_is_kept(tmp_path: Path, app_dir: Path) -> None:
    (tmp_path / "ABA").mkdir()
    for name in ("aba_001_real.png", "aba_001_edit_amount.png"):
        (tmp_path / "ABA" / name).write_bytes(receipt_png())
    (tmp_path / "notes.txt").write_text("not a picture")
    scores = iter([*[0.9] * 5, 0.1])  # the edited picture comes first. The marked values are cut 4 more times

    def scorer(inputs: dict[str, np.ndarray]) -> dict[str, float]:
        return dict.fromkeys(inputs, next(scores))

    rows = check_folder.check_folder(tmp_path, FakeReader(FULL), scorer)
    assert [(r["picture"], r["bank"], r["edited"], r["result"]) for r in rows] == [
        ("aba_001_edit_amount.png", "ABA", True, db.EDITED), ("aba_001_real.png", "ABA", False, db.GENUINE)]
    assert "SOK DARA" not in str(rows) and "25.00" not in str(rows)
    assert not (app_dir / "receipts.db").exists()  # nothing in the History


def test_results_are_counted_for_each_bank() -> None:
    rows = [{"bank": bank, "edited": edited, "result": result} for bank, edited, result in (
        ("ABA", True, db.EDITED), ("ABA", True, db.CHECK), ("WING", True, db.GENUINE), ("WING", False, db.GENUINE),
        ("WING", False, "ERROR"))]
    lines = [line.split() for line in check_folder.count_table(rows).splitlines()]
    assert ["ABA", "1", "1", "0", "0", "0", "0"] in lines and ["WING", "0", "0", "1", "0", "0", "1"] in lines
    assert ["all", "1", "1", "1", "0", "0", "1"] in lines and lines[-1][0] == "1"  # one error
