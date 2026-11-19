"""The full check with a stand-in OCR reader and scorer (no EasyOCR or torch needed)."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from core import config, db, pipeline

ITEMS = [
    ("ABA Bank", (40, 30, 160, 52)),
    ("-25.00 USD", (180, 160, 420, 210)),
    ("Trx. ID:", (40, 260, 120, 282)), ("102938475610", (380, 260, 560, 282)),
    ("Transaction date:", (40, 300, 200, 322)), ("17 Nov 2026 14:32", (380, 300, 540, 322)),
]


class FakeReader:
    def __init__(self, items: list[tuple[str, tuple[int, int, int, int]]]) -> None:
        self.items = items

    def readtext(self, arr: np.ndarray) -> list:
        assert arr.ndim == 3 and arr.shape[2] == 3
        return [([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], text, 0.99)
                for text, (x0, y0, x1, y1) in self.items]


def receipt_png() -> bytes:
    img = Image.new("RGB", (600, 700), (250, 250, 248))
    draw = ImageDraw.Draw(img)
    for _, box in ITEMS:
        draw.rectangle(box, fill=(30, 35, 40))
    buffer = io.BytesIO()
    img.save(buffer, "PNG")
    return buffer.getvalue()


def scorer(amount: float):
    def score(inputs: dict[str, np.ndarray]) -> dict[str, float]:
        assert all(x.shape == (6, 128, 512) for x in inputs.values())
        assert set(inputs) <= set(config.SCORED_FIELDS)
        return {name: amount if name == "amount" else 0.05 for name in inputs}
    return score


def test_edited_receipt_is_flagged_and_saved(tmp_path: Path) -> None:
    path = tmp_path / "r.db"
    steps: list[str] = []
    result = pipeline.verify_receipt(receipt_png(), reader=FakeReader(ITEMS), scorer=scorer(0.91),
                                     receipt_cutoff=0.70, db_path=path, on_step=steps.append)
    assert result.result == "EDITED" and result.layout == "ABA"
    assert [f.name for f in result.flagged] == ["amount"]
    assert result.duplicate is None
    assert steps[0] == "Reading the receipt with OCR" and "ABA layout and 3 fields" in steps[1]
    assert steps[2] == "Scoring 2 fields with the two models"
    [saved] = db.list_checks(path=path)
    assert saved.id == result.check_id and saved.trx_id == "102938475610"
    assert saved.amount == "-25.00 USD" and saved.date_text == "17 Nov 2026 14:32"
    assert set(saved.field_scores) == {"amount", "date"}


def test_transaction_id_is_read_but_not_scored(tmp_path: Path) -> None:
    result = pipeline.verify_receipt(receipt_png(), reader=FakeReader(ITEMS), scorer=scorer(0.1),
                                     receipt_cutoff=0.70, db_path=tmp_path / "r.db")
    assert result.field("trx_id").text == "102938475610" and result.field("trx_id").score is None
    assert [f.name for f in result.scored] == ["amount", "date"]
    assert result.result == "GENUINE"


def test_receipt_without_scored_fields_gives_a_clear_error(tmp_path: Path) -> None:
    only_id = [i for i in ITEMS if i[0] in ("ABA Bank", "Trx. ID:", "102938475610")]
    with pytest.raises(pipeline.ReceiptError, match="amount, date or account"):
        pipeline.verify_receipt(receipt_png(), reader=FakeReader(only_id), scorer=scorer(0.1),
                                receipt_cutoff=0.70, db_path=tmp_path / "r.db")


def test_same_receipt_twice_is_reported_as_used_before(tmp_path: Path) -> None:
    path = tmp_path / "r.db"
    data = receipt_png()
    first = pipeline.verify_receipt(data, reader=FakeReader(ITEMS), scorer=scorer(0.05),
                                    receipt_cutoff=0.70, db_path=path)
    second = pipeline.verify_receipt(data, reader=FakeReader(ITEMS), scorer=scorer(0.05),
                                     receipt_cutoff=0.70, db_path=path)
    assert first.result == "GENUINE" and first.duplicate is None
    assert second.duplicate is not None and second.duplicate.check.id == first.check_id
    assert second.duplicate.same_image and second.duplicate.same_trx


def test_no_text_gives_a_clear_error(tmp_path: Path) -> None:
    with pytest.raises(pipeline.ReceiptError, match="No text"):
        pipeline.verify_receipt(receipt_png(), reader=FakeReader([]), scorer=scorer(0.1),
                                receipt_cutoff=0.42, db_path=tmp_path / "r.db")


def test_not_an_image_gives_a_clear_error(tmp_path: Path) -> None:
    with pytest.raises(pipeline.ReceiptError, match="not an image"):
        pipeline.verify_receipt(b"hello", reader=FakeReader(ITEMS), scorer=scorer(0.1),
                                receipt_cutoff=0.42, db_path=tmp_path / "r.db")


def test_field_boxes_drawn_on_a_copy() -> None:
    image = pipeline.open_image(receipt_png())
    fields = [pipeline.FieldResult("amount", "Amount", "-25.00 USD", (180, 160, 420, 210), 0.91),
              pipeline.FieldResult("date", "Date and time", "17 Nov 2026", (380, 300, 540, 322), 0.05),
              pipeline.FieldResult("trx_id", "Transaction ID", "102938475610", (380, 260, 560, 282), None)]
    out = pipeline.draw_field_boxes(image, fields, 0.70)
    assert out.size == image.size and out is not image
    assert np.asarray(out).tobytes() != np.asarray(image).tobytes()


def test_demo_receipts_lists_images_only(tmp_path: Path) -> None:
    (tmp_path / "b.png").write_bytes(b"x")
    (tmp_path / "a.JPG").write_bytes(b"x")
    (tmp_path / "README.md").write_text("x")
    assert [p.name for p in pipeline.demo_receipts(tmp_path)] == ["a.JPG", "b.png"]
    assert pipeline.demo_receipts(tmp_path / "missing") == []
