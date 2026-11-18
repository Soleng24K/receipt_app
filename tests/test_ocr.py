"""Field finding works on OCR text items, so these tests do not need EasyOCR."""

from __future__ import annotations

from core.ocr import TextItem, detect_layout, find_fields


def item(text: str, x0: int, y0: int, x1: int, y1: int) -> TextItem:
    return TextItem(text, (x0, y0, x1, y1))


# Labels on the left, values on the right, big amount at the top.
LABEL_RIGHT = [
    item("ABA Bank", 40, 30, 160, 52),
    item("-25.00 USD", 180, 160, 420, 210),
    item("Trx. ID:", 40, 260, 120, 282), item("102938475610", 380, 260, 560, 282),
    item("Transaction date:", 40, 300, 200, 322), item("17 Nov 2026", 380, 300, 480, 322),
    item("14:32", 488, 300, 540, 322),
    item("To:", 40, 340, 70, 362), item("CHAN SOPHEA", 400, 340, 560, 362),
    item("To account:", 40, 380, 150, 402), item("*** *** 482", 440, 380, 560, 402),
    item("Reference #", 40, 420, 150, 442), item("FT26321AB7Q", 420, 420, 560, 442),
]

# Labels above values, in two columns.
LABEL_ABOVE = [
    item("Wing Bank", 30, 20, 150, 44),
    item("You paid", 30, 100, 110, 120), item("USD 12.50", 30, 126, 190, 170),
    item("Transaction ID", 30, 220, 160, 238), item("Date", 300, 220, 340, 238),
    item("LW5520194871", 30, 244, 170, 264), item("11 Nov 2026, 18:22", 300, 244, 470, 264),
    item("Paid to", 30, 290, 90, 308), item("Account", 300, 290, 370, 308),
    item("KEO MALIS", 30, 314, 130, 334), item("*** 7741", 300, 314, 370, 334),
    item("Reference", 30, 360, 120, 378), item("88210554", 30, 384, 110, 404),
]


def texts(items: list[TextItem]) -> dict[str, str]:
    return {name: f.text for name, f in find_fields(items).items()}


def test_values_to_the_right_of_labels() -> None:
    assert texts(LABEL_RIGHT) == {
        "amount": "-25.00 USD", "trx_id": "102938475610", "date": "17 Nov 2026 14:32",
        "receiver": "CHAN SOPHEA", "account": "*** *** 482", "reference": "FT26321AB7Q",
    }


def test_values_below_labels() -> None:
    assert texts(LABEL_ABOVE) == {
        "amount": "USD 12.50", "trx_id": "LW5520194871", "date": "11 Nov 2026, 18:22",
        "receiver": "KEO MALIS", "account": "*** 7741", "reference": "88210554",
    }


def test_value_box_is_the_value_not_the_label() -> None:
    fields = find_fields(LABEL_RIGHT)
    assert fields["trx_id"].box == (380, 260, 560, 282)
    assert fields["date"].box == (380, 300, 540, 322)


def test_label_and_value_in_one_item() -> None:
    fields = find_fields([item("Trx. ID: 102938475610", 40, 100, 400, 122)])
    assert fields["trx_id"].text == "102938475610"
    x0, _, x1, _ = fields["trx_id"].box
    assert 40 < x0 < x1 == 400


def test_longer_label_wins() -> None:
    fields = find_fields([item("Total amount", 40, 100, 160, 120), item("30.00 USD", 300, 100, 400, 120)])
    assert fields["amount"].text == "30.00 USD"
    assert "receiver" not in fields


def test_date_found_without_a_label() -> None:
    fields = find_fields([item("Thanks", 10, 10, 80, 30), item("17/11/2026", 40, 100, 140, 120),
                          item("09:47", 150, 100, 200, 120)])
    assert fields["date"].text == "17/11/2026 09:47"


def test_detect_layout() -> None:
    assert detect_layout(LABEL_RIGHT) == "ABA"
    assert detect_layout(LABEL_ABOVE) == "WING"
    assert detect_layout([item("ACLEDA Bank", 0, 0, 100, 20)]) == "ACLEDA"
    assert detect_layout([item("Hello", 0, 0, 50, 20)]) is None
    assert detect_layout([item("Following", 0, 0, 80, 20)]) is None
