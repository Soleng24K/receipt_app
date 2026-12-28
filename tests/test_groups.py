"""The groups: every row must have the label that the bank prints there. All values are made up."""

from __future__ import annotations

import pytest
from PIL import Image, ImageDraw, ImageFont

from core import config, ocr
from core.groups import EDITED, NOT_CHECKED, OK, PROBLEM, Group, find_groups, layout_problems, new_values, top_box
from core.ocr import TextItem

VALUES = {"Date and Time:": "15-03-2026 | 09:10:11 AM", "From Account:": "100 200 300", "Merchant Name:": "SOK DARA",
          "Merchant ID:": "001112223", "Merchant Bank:": "ABA Bank", "Payment Amount:": "- $8.50", "Fee:": "Free",
          "Transaction ID:": "111111126074ABCD", "Transaction Hash:": "a1b2c3d4"}
ABA = {"(Qeawiauzm:": "61111111111", "From account:": "001 111 222", "Original amount:": "8.50 USD",
       "Reference #:": "100FT31111111111", "To account:": "003 333 444", "Transaction date:": "Mar 15, 2026 09:10 AM"}
Receipt = tuple[Image.Image, list[TextItem]]


def receipt(rows: list[tuple[str, str]], big: str = "", title: str = "Transaction Details", unsure: str = "") -> Receipt:
    """Draw the rows and return the picture with the items OCR would find. The label `big` gets larger letters."""
    image = Image.new("RGB", (900, 200 + 45 * len(rows)), "white")
    draw, items = ImageDraw.Draw(image), []

    def write(x: int, y: int, text: str, size: int, confidence: float = 0.95) -> None:
        font = ImageFont.load_default(size=size)
        draw.text((x, y), text, fill=(90, 90, 90), font=font, anchor="lm")
        items.append(TextItem(text, tuple(int(v) for v in draw.textbbox((x, y), text, font=font, anchor="lm")), confidence))

    write(60, 40, title, 26)
    write(200, 100, "$8.50", 40)
    for n, (label, value) in enumerate(rows):
        if label:
            write(30, 180 + 45 * n, label, 28 if label == big else 20, 0.1 if label == unsure else 0.95)
        if value:
            write(300, 180 + 45 * n, value, 20)
    return image, items


def changed(old: str, new: str) -> list[tuple[str, str]]:
    return [(new if label == old else label, value) for label, value in VALUES.items()]


def statuses(groups: list[Group]) -> list[str]:
    return [g.status for g in groups]


def test_all_rows_of_a_real_receipt_are_right() -> None:
    image, items = receipt(list(VALUES.items()))
    groups = find_groups(image, items, "WING")
    assert statuses(groups) == [OK] * 9 and [g.value for g in groups] == list(VALUES.values())
    assert layout_problems(items, groups, "WING") == []


def test_changed_label_with_other_letters_is_edited() -> None:
    [group] = [g for g in find_groups(*receipt(changed("Merchant ID:", "Vra"), big="Vra"), "WING") if g.status != OK]
    assert (group.status, group.label, group.expected) == (EDITED, "Vra", "Merchant ID")
    assert group.value == "001112223" and "Merchant ID" in group.message


def test_one_sign_alone_means_please_check() -> None:
    [new_label] = [g for g in find_groups(*receipt(changed("Merchant ID:", "Vra")), "WING") if g.status != OK]
    assert new_label.status == PROBLEM and new_label.expected == "Merchant ID"
    [big] = [g for g in find_groups(*receipt(list(VALUES.items()), big="Fee:"), "WING") if g.status != OK]
    assert big.status == PROBLEM and big.known == "Fee"


def test_erased_label_and_erased_value() -> None:
    [group] = [g for g in find_groups(*receipt(changed("Merchant ID:", "")), "WING") if g.status != OK]
    assert group.status == PROBLEM and group.expected == "Merchant ID" and "has no label" in group.message
    rows = [(label, "" if label == "Fee:" else value) for label, value in VALUES.items()]
    [group] = [g for g in find_groups(*receipt(rows), "WING") if g.status != OK]
    assert group.status == PROBLEM and group.message == 'The label "Fee" has no value.'


@pytest.mark.parametrize("rows", [
    [row for row in VALUES.items() if row[0] != "Merchant Bank:"],                     # a row is gone
    [*list(VALUES.items())[:3], *list(VALUES.items())[4:7], ("Merchant ID:", "001112223"), *list(VALUES.items())[7:]],
])
def test_missing_or_moved_row(rows: list[tuple[str, str]]) -> None:
    image, items = receipt(rows)
    groups = find_groups(image, items, "WING")
    assert set(statuses(groups)) == {OK}
    [problem] = layout_problems(items, groups, "WING")
    assert "missing or in another place" in problem and "Merchant" in problem


def test_changed_title() -> None:
    image, items = receipt(list(VALUES.items()), title="Hello")
    [problem] = layout_problems(items, find_groups(image, items, "WING"), "WING")
    assert "Transaction Details" in problem


def test_labels_in_khmer_are_not_checked() -> None:
    image, items = receipt(list(ABA.items()), unsure="(Qeawiauzm:")  # OCR cannot read Khmer
    groups = find_groups(image, items, "ABA")
    assert statuses(groups) == [NOT_CHECKED] + [OK] * 5 and layout_problems(items, groups, "ABA") == []
    image, items = receipt([(f"(Q8ann{n}", value) for n, value in enumerate(VALUES.values())])
    assert find_groups(image, items, "WING") == [] and layout_problems(items, [], "WING") == []
    assert find_groups(image, items, None) == []


def test_groups_of_an_acleda_receipt_in_khmer() -> None:
    values = ["CHAN BOPHA", "010 111 222 (4nun)", "8.50 #Q48", "SOK DARA", "097 111 2222 (4ou1)", "60741234567", "98 n{1"]
    rows = [(f"(Q8ann{n}", value) for n, value in enumerate(values)]
    image, items = receipt([*rows, ("023 994 444 | 015 999 233", "")])
    items = [TextItem(i.text, i.box, 0.2) if i.text.startswith("(Q8") else i for i in items]
    groups = find_groups(image, items, "ACLEDA")
    assert statuses(groups) == [NOT_CHECKED] * 7 and [g.value for g in groups] == values
    assert layout_problems(items, groups, "ACLEDA") == []
    items = [TextItem("Vra", i.box, 0.99) if i.text == "(Q8ann3" else i for i in items]
    assert statuses(find_groups(image, items, "ACLEDA")).index(PROBLEM) == 3


def test_value_of_a_changed_row_is_still_found() -> None:
    image, items = receipt(changed("Merchant ID:", "Vra"), big="Vra")
    fields = ocr.find_fields(items)
    assert "merchant_id" not in fields
    found = new_values(find_groups(image, items, "WING"), fields)
    assert {name: f.text for name, f in found.items()} == {"merchant_id": "001112223"}


def test_top_group_holds_the_amount_and_the_lines_next_to_it() -> None:
    image, items = receipt(list(VALUES.items()))
    items += [TextItem("KHQR", (200, 128, 260, 145)), TextItem("ABA", (60, 95, 100, 115))]
    groups, amount = find_groups(image, items, "WING"), ocr.find_fields(items)["amount"]
    x0, y0, x1, y1 = top_box(items, amount, groups, "WING")
    assert x0 <= 30 and x1 >= 260 and y1 == 145 and y0 > 60  # with the circle and "KHQR", without the title
    assert top_box(items, None, groups, "WING") is None and top_box(items, amount, [], "WING") is None


def test_every_label_has_a_field() -> None:
    labels = {label for layouts in config.ROW_LABELS.values() for rows in layouts for label in rows if label}
    assert all(ocr._label_of(label) for label in labels)
