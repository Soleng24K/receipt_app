"""Field finding works on OCR text items, so these tests do not need EasyOCR.

tests/ocr_samples/ holds what EasyOCR read on one synthetic demo receipt of each v4 template.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from core.ocr import KHMER_DATE_TEXT, TextItem, detect_layout, find_fields

SAMPLES = Path(__file__).parent / "ocr_samples"

# What the app must read on each template (synthetic receipts, fake values).
EXPECTED = {
    "wing_genuine": ("WING", {
        "amount": "$19.98", "amount2": "$19.98", "trx_id": "926870568LOFN",
        "date": "13-08-2025 11:17.38 AM", "from_account": "079 030 673"}),
    "aba_received_genuine": ("ABA", {
        "amount": "17,500.00 KHR", "amount2": "17,500.00 KHR", "trx_id": "217043030548",
        "date": "Sep 4,2026 12.23 AM", "from_account": "687 403 450",
        "to_account": "VANHENG NITH (4511 544 796)"}),
    "aba_transfer_genuine": ("ABA", {
        "amount": "-567.76 USD", "amount2": "2,327,800.00 KHR", "trx_id": "1OOFT68018242253",
        "date": "Nov 11, 2025 6:54 AM", "from_account": "THY BOVAN (778 528 922)"}),
    "acleda_khqr_genuine": ("ACLEDA", {
        "amount": "444,000 i", "amount2": "+444,000 KHR", "trx_id": "19ff903d",
        "date": "12-Feb-2026 11.17 PM", "from_account": "655***852 (KHR)",
        "to_account": "506 098 358 (KHR)"}),
    "acleda_qr_genuine": ("ACLEDA", {
        "amount": "7,900 $", "amount2": "7,900 KHR", "trx_id": "826773454019",
        "date": "08-Feb-2026 05.08 AM", "from_account": "301 657 120", "to_account": "848 421 993"}),
    "acleda_khmer_genuine": ("ACLEDA", {
        "amount": "360,000 $", "amount2": "360,000 ia", "trx_id": "012770632424",
        "date": KHMER_DATE_TEXT, "from_account": "929 750 017", "to_account": "751 863 637"}),
}


def load_sample(name: str) -> list[TextItem]:
    data = json.loads((SAMPLES / f"{name}.json").read_text(encoding="utf-8"))
    return [TextItem(r["text"], tuple(r["box"]), r["conf"]) for r in data["items"]]


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_demo_templates_are_read(name: str) -> None:
    layout, fields = EXPECTED[name]
    items = load_sample(name)
    assert detect_layout(items) == layout
    assert {k: f.text for k, f in find_fields(items).items()} == fields


def test_split_label_words_are_joined() -> None:
    # WING: "Date and Time:" comes back as three words; "Time:" must not be taken as the date.
    found = find_fields(load_sample("wing_genuine"))
    assert found["date"].box[0] > 200
    # ABA: "From" + "account:" is the from account, not a plain "account:" (to account).
    found = find_fields(load_sample("aba_transfer_genuine"))
    assert "from_account" in found and "to_account" not in found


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
    item("From account:", 40, 380, 170, 402), item("*** *** 115", 440, 380, 560, 402),
    item("To account:", 40, 420, 150, 442), item("*** *** 482", 440, 420, 560, 442),
    item("Original amount:", 40, 460, 190, 482), item("25.00 USD", 460, 460, 560, 482),
    item("Reference #", 40, 500, 150, 522), item("FT26321AB7Q", 420, 500, 560, 522),
]

# Labels above values, in two columns.
LABEL_ABOVE = [
    item("Wing Bank", 30, 20, 150, 44),
    item("You paid", 30, 100, 110, 120), item("USD 12.50", 30, 126, 190, 170),
    item("Transaction ID", 30, 220, 160, 238), item("Date", 300, 220, 340, 238),
    item("LW5520194871", 30, 244, 170, 264), item("11 Nov 2026, 18:22", 300, 244, 470, 264),
    item("Paid to", 30, 290, 90, 308), item("Account", 300, 290, 370, 308),
    item("KEO MALIS", 30, 314, 130, 334), item("*** 7741", 300, 314, 370, 334),
    item("From account", 30, 360, 150, 378), item("Amount", 300, 360, 370, 378),
    item("*** 1102", 30, 384, 110, 404), item("12.50 USD", 300, 384, 390, 404),
]


def texts(items: list[TextItem]) -> dict[str, str]:
    return {name: f.text for name, f in find_fields(items).items()}


def test_values_to_the_right_of_labels() -> None:
    # Names and the reference number are not read: they are not scored or stored.
    assert texts(LABEL_RIGHT) == {
        "amount": "-25.00 USD", "amount2": "25.00 USD", "trx_id": "102938475610",
        "date": "17 Nov 2026 14:32", "from_account": "*** *** 115", "to_account": "*** *** 482",
    }


def test_values_below_labels() -> None:
    assert texts(LABEL_ABOVE) == {
        "amount": "USD 12.50", "amount2": "12.50 USD", "trx_id": "LW5520194871",
        "date": "11 Nov 2026, 18:22", "from_account": "*** 1102", "to_account": "*** 7741",
    }


def test_second_labelled_amount_is_amount2() -> None:
    fields = texts([item("Amount", 40, 100, 120, 120), item("30.00 USD", 300, 100, 400, 120),
                    item("Total amount", 40, 140, 160, 160), item("30.00 USD", 300, 140, 400, 160)])
    assert fields == {"amount": "30.00 USD", "amount2": "30.00 USD"}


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
    assert set(fields) == {"amount"}
    fields = find_fields([item("To account:", 40, 100, 150, 120), item("*** 482", 300, 100, 400, 120)])
    assert set(fields) == {"to_account"}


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
