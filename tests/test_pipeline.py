"""The full check with a stand-in OCR reader and scorer (no EasyOCR or torch needed)."""

from __future__ import annotations

import io
import re
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from core import config, db, ocr, pipeline

ITEMS = [
    ("ABA Bank", (40, 30, 160, 52)),
    ("-25.00 USD", (180, 160, 420, 210)),
    ("Trx. ID:", (40, 260, 120, 282)), ("102938475610", (380, 260, 560, 282)),
    ("Transaction date:", (40, 300, 200, 322)), ("17 Nov 2026 14:32", (380, 300, 540, 322)),
]


class FakeReader:
    def __init__(self, items: list[tuple[str, tuple[int, int, int, int]]], unsure: str = "") -> None:
        self.items, self.unsure = items, unsure  # OCR is not sure about the text `unsure`

    def readtext(self, arr: np.ndarray) -> list:
        assert arr.ndim == 3 and arr.shape[2] == 3
        return [([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], text, 0.1 if text == self.unsure else 0.99)
                for text, (x0, y0, x1, y1) in self.items]


def receipt_png(width: int = 800, big_label: str = "") -> bytes:
    img = Image.new("RGB", (width, 700), (250, 250, 248))
    draw = ImageDraw.Draw(img)
    for text, (x0, y0, x1, y1) in {*ITEMS, *FULL}:
        extra = 4 if text == big_label else 0  # letters of a label that someone typed over
        draw.rectangle((x0, y0 - extra, x1, y1 + extra), fill=(30, 35, 40))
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
    assert steps[2] == "Scoring 3 fields with the model"
    [saved] = db.list_checks(path=path)
    assert saved.id == result.check_id and saved.trx_id == "102938475610"
    assert saved.amount == "-25.00 USD" and saved.date_text == "17 Nov 2026 14:32"
    assert set(saved.field_scores) == {"amount", "date", "trx_id"}


FULL = [  # all rows of an ABA transfer
    ("ABA Bank", (40, 30, 160, 52)), ("-25.00 USD", (180, 160, 420, 210)),
    ("SD", (60, 170, 110, 200)), ("Transfer to", (180, 220, 300, 240)), ("SOK DARA", (310, 220, 420, 240)),
    ("Trx. ID:", (40, 260, 120, 282)), ("102938475610", (380, 260, 560, 282)),
    ("From account:", (40, 300, 170, 322)), ("001 111 222", (420, 300, 560, 322)),
    ("Original amount:", (40, 340, 190, 362)), ("25.00 USD", (460, 340, 560, 362)),
    ("Reference #:", (40, 380, 150, 402)), ("100FT31111111", (420, 380, 560, 402)),
    ("To account:", (40, 420, 150, 442)), ("003 333 444", (420, 420, 560, 442)),
    ("Transaction date:", (40, 460, 200, 482)), ("17 Nov 2026 14:32", (380, 460, 540, 482)),
]


def check(items: list, path: Path, amount: float = 0.1) -> pipeline.CheckResult:
    return pipeline.verify_receipt(receipt_png(), reader=FakeReader(items), scorer=scorer(amount),
                                   receipt_cutoff=0.70, db_path=path)


def test_every_value_is_scored(tmp_path: Path) -> None:
    result = check(FULL, tmp_path / "r.db")
    assert {f.name for f in result.scored} == {"amount", "amount2", "name_top", "trx_id", "id2", "date", "from_account",
                                               "to_account"}
    assert result.state == "GENUINE" and not result.warnings and [g.status for g in result.rows] == ["ok"] * 6


WING = [("Transaction Details", (40, 30, 300, 52)), ("$8.50", (180, 100, 300, 140))] + [
    item for n, (label, value) in enumerate([
        ("Date and Time:", "15-03-2026 | 09:10:11 AM"), ("From Account:", "100 200 300"), ("Merchant Name:", "SOK DARA"),
        ("Merchant ID:", "001112223"), ("Merchant Bank:", "ABA Bank"), ("Payment Amount:", "- $8.50"), ("Fee:", "Free"),
        ("Transaction ID:", "111111126074ABCD"), ("Transaction Hash:", "a1b2c3d4")])
    for item in ((label, (40, 200 + 40 * n, 200, 222 + 40 * n)), (value, (380, 200 + 40 * n, 560, 222 + 40 * n)))]


@pytest.mark.parametrize("fee, scored", [("Free", False), ("Frec", False), ("$0.10", True), ("Free $0.10", True), ("Paid", True)])
def test_fee_is_scored_only_when_it_is_not_the_word_free(tmp_path: Path, fee: str, scored: bool) -> None:
    items = [(fee if text == "Free" else text, box) for text, box in WING]

    def score(inputs: dict[str, np.ndarray]) -> dict[str, float]:  # the model marks every fee, also a real one
        return {name: 0.62 if name == "fee" else 0.02 for name in inputs}
    result = pipeline.verify_receipt(receipt_png(), reader=FakeReader(items), scorer=score, receipt_cutoff=0.36,
                                     db_path=tmp_path / "r.db")
    assert result.layout == "WING"
    assert result.field("fee").text == fee and (result.field("fee").score is not None) == scored
    assert result.result == ("EDITED" if scored else "GENUINE")
    assert {"amount", "amount2", "date", "from_account", "trx_id", "hash"} <= {f.name for f in result.scored}


def test_missing_value_means_please_check(tmp_path: Path) -> None:
    result = check([i for i in FULL if i[0] not in ("Transfer to", "SOK DARA")], tmp_path / "r.db")
    assert result.result == "GENUINE" and result.state == "CHECK" and result.missing == ["name_top"]
    [saved] = db.list_checks(path=tmp_path / "r.db")
    assert saved.state == "CHECK" and saved.warnings == ("not found: name_top",)


def test_text_that_does_not_fit_means_please_check(tmp_path: Path) -> None:
    items = [("CHAN BOPHA", box) if text == "SOK DARA" else (text, box) for text, box in FULL]
    result = check(items, tmp_path / "r.db")
    assert result.state == "CHECK" and [r.name for r in result.problems] == ["circle and name"]
    [saved] = db.list_checks(path=tmp_path / "r.db")
    assert saved.warnings == ("circle and name",)  # the name of the rule, not the name on the receipt
    assert check(items, tmp_path / "r2.db", amount=0.9).state == "EDITED"  # the model comes first


def relabel(old: str, new: str) -> list:
    return [(new, box) if text == old else (text, box) for text, box in FULL]


def test_changed_label_makes_the_receipt_edited(tmp_path: Path) -> None:
    def run(items: list, big_label: str = "") -> pipeline.CheckResult:
        return pipeline.verify_receipt(receipt_png(big_label=big_label), reader=FakeReader(items), scorer=scorer(0.1),
                                       receipt_cutoff=0.70, db_path=tmp_path / "r.db")

    changed = run(relabel("Reference #:", "Vra"), "Reference #:")
    assert changed.state == "EDITED" and not changed.flagged and changed.warnings == ["label of row 4"]
    [row] = changed.wrong_rows
    assert (row.label, row.expected, row.status) == ("Vra", "Reference #", "edited")
    assert changed.field("id2").text == "100FT31111111"  # the value still gets a score
    same_size = run(relabel("Reference #:", "Vra"))      # could also be a new layout, so not sure
    assert same_size.state == "CHECK" and 'should be "Reference #"' in same_size.wrong_rows[0].message
    assert np.asarray(pipeline.draw_group_boxes(pipeline.open_image(receipt_png()), changed.rows)).shape == (700, 800, 3)


def test_missing_row_means_please_check(tmp_path: Path) -> None:
    result = check([i for i in FULL if i[0] not in ("To account:", "003 333 444")], tmp_path / "r.db")
    assert result.state == "CHECK" and result.warnings == ["rows or title do not fit"]
    assert '"To account"' in result.layout_problems[0]
    [saved] = db.list_checks(path=tmp_path / "r.db")
    assert saved.warnings == ("rows or title do not fit",)


def test_small_picture_is_never_edited_or_genuine(tmp_path: Path) -> None:
    for amount in (0.1, 0.9):
        result = pipeline.verify_receipt(receipt_png(600), reader=FakeReader(FULL), scorer=scorer(amount),
                                         receipt_cutoff=0.70, db_path=tmp_path / f"{amount}.db")
        assert result.small and result.state == "CHECK" and not result.flagged
        assert result.warnings == ["small picture", "not sure: amount"][:1 if amount < 0.7 else 2]
    everything = pipeline.verify_receipt(receipt_png(600), reader=FakeReader(FULL), receipt_cutoff=0.70,
                                         scorer=lambda inputs: dict.fromkeys(inputs, 0.9), db_path=tmp_path / "all.db")
    assert everything.state == "CHECK"


def test_flagged_khmer_date_means_please_check(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    items = [(ocr.KHMER_DATE_TEXT, box) if text == "17 Nov 2026 14:32" else (text, box) for text, box in FULL]
    monkeypatch.setattr(ocr, "_DIGIT", re.compile("."))  # the stand-in text has no digit
    result = pipeline.verify_receipt(receipt_png(), reader=FakeReader(items), receipt_cutoff=0.70,
                                     scorer=lambda inputs: {n: 0.9 if n == "date" else 0.1 for n in inputs},
                                     db_path=tmp_path / "r.db")
    assert result.unsure == ["date"] and result.state == "CHECK" and not result.flagged


def test_flagged_khmer_name_means_please_check(tmp_path: Path) -> None:
    items = [("Paid by", (40, 160, 120, 182)), ("8821 n", (130, 160, 240, 182))]
    items = [*[i for i in FULL if not (i[1][1] < 200 and i[1][3] > 150)], *items]
    def run(unsure: str) -> pipeline.CheckResult:
        return pipeline.verify_receipt(receipt_png(), reader=FakeReader(items, unsure), receipt_cutoff=0.70, db_path=tmp_path / f"{unsure}.db",
                                       scorer=lambda inputs: {n: 0.9 if n == "name_top" else 0.1 for n in inputs})
    for unsure in ("8821 n", ""):  # a few digits in the place of the name: Khmer, also when OCR is sure about them
        assert run(unsure).unsure == ["name_top"] and run(unsure).state == "CHECK"  # the model saw few Khmer names


def test_numbers_that_do_not_fit_are_edited(tmp_path: Path) -> None:
    """The date and the ID, and the two amounts, are the same on every real receipt. Names are only "please check"."""
    amount = check([("-52.00 USD", box) if text == "-25.00 USD" else (text, box) for text, box in FULL], tmp_path / "a.db")
    assert amount.state == "EDITED" and [r.name for r in amount.broken] == ["same amount"] and not amount.flagged
    wing = [("16-03-2026 | 09:10:11 AM" if "|" in text else text, box) for text, box in WING]
    date = check(wing, tmp_path / "w.db")
    assert date.state == "EDITED" and [r.name for r in date.broken] == ["date and ID"]
    real = check(WING, tmp_path / "w2.db")
    assert real.result == "GENUINE" and not real.broken and "date and ID" not in real.warnings
    [saved] = db.list_checks(path=tmp_path / "w.db")
    assert saved.state == "EDITED" and "date and ID" in saved.warnings
    small = pipeline.verify_receipt(receipt_png(600), reader=FakeReader(wing), scorer=scorer(0.1), receipt_cutoff=0.7,
                                    db_path=tmp_path / "s.db")
    assert small.state == "CHECK" and not small.broken  # OCR makes more mistakes on a small picture


def test_amount_that_ocr_read_badly_is_only_please_check(tmp_path: Path) -> None:
    items = [("-52.00 USD", box) if text == "-25.00 USD" else (text, box) for text, box in FULL]
    result = pipeline.verify_receipt(receipt_png(), reader=FakeReader(items, "-52.00 USD"), scorer=scorer(0.1), receipt_cutoff=0.7,
                                     db_path=tmp_path / "r.db")
    assert result.state == "CHECK" and not result.broken and [r.name for r in result.problems] == ["same amount"]


@pytest.mark.parametrize("sender, state", [("SOK DARA AND CHAN BOPHA AND LY MONY", "GENUINE"), ("KIM SREY AND LONG VANNAK AND CO", "CHECK")])
def test_long_name_at_the_top_is_compared_and_not_scored(tmp_path: Path, sender: str, state: str) -> None:
    """ABA fades out the end of a long name, and the model takes that for an edit."""
    top = [("SOK DARA AND CHAN", (310, 220, 520, 240)), ("BOPHA AND LY", (180, 243, 330, 256))]
    row = [("Sender:", (40, 420, 130, 442)), (sender, (300, 420, 560, 442))]
    items = [i for i in FULL if i[0] not in ("SOK DARA", "To account:", "003 333 444")]
    items = [("Received from", box) if text == "Transfer to" else ("25.00 USD", box) if text == "-25.00 USD" else
             ("SM", box) if text == "SD" else (text, box) for text, box in items] + top + row
    result = check(items, tmp_path / "r.db")
    assert result.field("name_top").score is None and result.field("sender").score is not None
    assert ("not sure: name_top" in result.warnings) == (state == "CHECK") and "circle and name" not in result.warnings


class CutScorer:
    """Gives every value its scores one by one: first for the normal cut, then for the cuts of the second look."""

    def __init__(self, **scores: list[float]) -> None:
        self.scores, self.calls = scores, []

    def __call__(self, inputs: dict[str, np.ndarray]) -> dict[str, float]:
        self.calls.append(set(inputs))
        return {name: self.scores[name][len(self.calls) - 1] if name in self.scores else 0.05 for name in inputs}


def second_look(path: Path, **scores: list[float]) -> tuple[pipeline.CheckResult, CutScorer]:
    score = CutScorer(**scores)
    return pipeline.verify_receipt(receipt_png(), reader=FakeReader(FULL), scorer=score, receipt_cutoff=0.36, db_path=path), score


@pytest.mark.parametrize("cuts", [[0.8, 0.36, 0.7, 0.9], [0.9, 0.1, 0.9, 0.35], [0.0, 0.0, 0.4, 0.4]])
def test_marked_on_most_cuts_is_edited(tmp_path: Path, cuts: list[float]) -> None:
    result, score = second_look(tmp_path / "r.db", amount=[0.9, *cuts])
    assert result.state == "EDITED" and [f.name for f in result.flagged] == ["amount"] and not result.moving
    assert score.calls[1:] == [{"amount"}] * 4 and result.max_score == 0.9  # only the marked value is cut again


@pytest.mark.parametrize("cuts", [[0.35, 0.9, 0.1, 0.1], [0.0, 0.0, 0.0, 0.0]])
def test_marked_on_one_or_two_cuts_is_please_check_and_never_genuine(tmp_path: Path, cuts: list[float]) -> None:
    result, _ = second_look(tmp_path / "r.db", name_top=[0.6, *cuts])
    assert result.state == "CHECK" and not result.flagged and result.moving == ["name_top"] and not result.unsure
    assert result.field("name_top").score == 0.6 and result.warnings == ["not sure: name_top"]


def test_one_sure_value_is_enough_for_edited(tmp_path: Path) -> None:
    result, score = second_look(tmp_path / "r.db", amount=[0.9] * 5, date=[0.5, 0.1, 0.1, 0.1, 0.9])
    assert result.state == "EDITED" and [f.name for f in result.flagged] == ["amount"] and result.moving == ["date"]
    assert score.calls[1:] == [{"amount", "date"}] * 4


def test_no_second_look_when_nothing_is_marked_or_the_picture_is_small(tmp_path: Path) -> None:
    result, score = second_look(tmp_path / "r.db", amount=[0.35])
    assert result.state == "GENUINE" and len(score.calls) == 1
    score = CutScorer(amount=[0.9])
    small = pipeline.verify_receipt(receipt_png(600), reader=FakeReader(FULL), scorer=score, receipt_cutoff=0.36,
                                    db_path=tmp_path / "s.db")
    assert small.state == "CHECK" and small.unsure == ["amount"] and not small.moving and len(score.calls) == 1


def test_acleda_receipt_in_khmer_is_never_edited_or_genuine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The model learned only a few of them and marks many real ones."""
    monkeypatch.setattr(ocr, "detect_layout", lambda items: "ACLEDA")  # no label can be read
    items = [("8.50 $", (180, 160, 420, 210)), ("SOK DARA", (180, 120, 300, 140)), ("097 111 222", (380, 300, 560, 322))]
    for name, amount in (("a", 0.9), ("b", 0.1)):
        result = check(items, tmp_path / f"{name}.db", amount=amount)
        assert result.khmer_rows and result.state == "CHECK" and not result.flagged and "ACLEDA in Khmer" in result.warnings


def test_unknown_layout_means_please_check(tmp_path: Path) -> None:
    items = [("Date:", (40, 300, 200, 322)) if text == "Transaction date:" else (text, box) for text, box in ITEMS
             if text not in ("ABA Bank", "Trx. ID:")]
    result = check(items, tmp_path / "r.db")
    assert result.layout is None and result.result == "GENUINE" and result.state == "CHECK"
    [saved] = db.list_checks(path=tmp_path / "r.db")
    assert saved.warnings == ("layout not known",)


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


def test_score_tag_does_not_cover_another_value() -> None:
    amount, name, size = (100, 20, 300, 60), (100, 70, 300, 100), (150, 30)
    x, y = pipeline._tag_place(size, name, [amount], 600, 700, 2)
    assert y >= name[3]                                                    # below: above is the amount
    assert pipeline._tag_place(size, name, [], 600, 700, 2)[1] < name[1]   # above when there is room
    row_below = (100, 110, 300, 140)
    x, y = pipeline._tag_place((80, 30), name, [amount, row_below], 600, 700, 2)
    assert x + 80 <= name[0]                                               # left: no room above or below


def test_demo_receipts_lists_images_only(tmp_path: Path) -> None:
    (tmp_path / "b.png").write_bytes(b"x")
    (tmp_path / "a.JPG").write_bytes(b"x")
    (tmp_path / "README.md").write_text("x")
    assert [p.name for p in pipeline.demo_receipts(tmp_path)] == ["a.JPG", "b.png"]
    assert pipeline.demo_receipts(tmp_path / "missing") == []


def test_the_saved_amount_has_the_right_sign(tmp_path: Path) -> None:
    items = [("S8.50" if text == "$8.50" else "- S8.50" if text == "- $8.50" else text, box) for text, box in WING]
    result = check(items, tmp_path / "r.db")
    assert result.field("amount").text == "$8.50" and result.field("amount2").text == "- $8.50"
    [saved] = db.list_checks(path=tmp_path / "r.db")
    assert saved.amount == "$8.50"
