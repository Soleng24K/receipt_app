"""The groups: every row must have the label that the bank prints there. All values are made up."""

from __future__ import annotations

from dataclasses import replace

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


def test_wing_transfer_to_another_bank() -> None:
    rows = [("Date and Time:", "15-03-2026 | 09:10:11 AM"), ("From Account:", "100 200 300"), ("Recipient Name:", "SOK DARA"),
            ("Recipient Account:", "001 222 333"), ("Recipient Bank:", "ABA Bank"), ("Payment Amount:", "- $8.50"), ("Fee:", "Free"),
            ("Transaction ID:", "111111126074ABCD"), ("Transaction Hash:", "a1b2c3d4")]
    image, items = receipt(rows)
    groups = find_groups(image, items, "WING")
    assert statuses(groups) == [OK] * 9 and layout_problems(items, groups, "WING") == []


def test_logo_above_the_rows_is_not_a_label() -> None:
    image, items = receipt(list(VALUES.items()))
    logo = TextItem("SAMPLE BANK", (42, 107, 130, 125), 1.0)  # in the circle, 1.4 rows above the first label
    assert statuses(find_groups(image, [*items, logo], "WING")) == [OK] * 9
    [group] = [g for g in find_groups(*receipt(changed("Date and Time:", "Vra"), big="Vra"), "WING") if g.status != OK]
    assert (group.status, group.expected) == (EDITED, "Date and Time")  # a changed first label is still found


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
    assert all(ocr._label_of(label) or label in config.ROW_ONLY_LABELS for label in labels)


KHQR = [("External Txn Ref", "a1b2c3d4"), ("Date", "15-Mar-2026 09.10 AM"), ("Receiver", "CHAN BOPHA"), ("Account No.", "010 111 222 (USD)"),
        ("Amount", "+8.50 USD"), ("Paid From", "SOK DARA"), ("Account No.", "097 111 222 (USD)"), ("From Bank", "ABA Bank"),
        ("Purpose", "SAMPLE TEXT"), ("Reference No.", "20260315091011123")]


def test_acleda_purpose_can_have_two_lines() -> None:
    def check(rows: list[tuple[str, str]], lines: int, gap: int = 30) -> list[Group]:
        """The Purpose row gets `lines` more lines, `gap` px under each other. The other rows are 45 px apart."""
        image, items = receipt([*rows[:-1], *[("", "")] * lines, rows[-1]], title="Transaction KHQR from")
        [(x0, y0, x1, y1)] = [i.box for i in items if i.text == "SAMPLE TEXT"]
        items += [TextItem("1234 MORE", (x0, y0 + gap * n, x1, y1 + gap * n), 0.95) for n in range(1, lines + 1)]
        found = find_groups(image, items, "ACLEDA")
        if lines < 2 and gap < 45:
            assert layout_problems(items, found, "ACLEDA") == []
        return found

    assert statuses(check(KHQR, 0)) == [OK] * 10
    groups = check(KHQR, 1)
    assert statuses(groups) == [OK] * 11 and new_values(groups, {})["other"].text == "1234 MORE"  # the model scores it too
    assert PROBLEM in statuses(check(KHQR, 1, gap=45))  # as far away as a row of its own: a value without a label
    assert PROBLEM in statuses(check(KHQR, 2))          # only one more line is scored, so another one is not fine


def test_acleda_paid_with_debit_amount() -> None:
    rows = [("Paid From", "SOK DARA"), ("Account No.", "010 111 222 (USD)"), ("Debit Amount", "-8.50 USD"), ("Receiver", "CHAN BOPHA"),
            ("Amount", "34,000 KHR"), ("Reference No.", "60741234567"), ("Date", "15-Mar-2026 09.10 AM")]
    image, items = receipt(rows, title="Transaction QR from")
    groups = find_groups(image, items, "ACLEDA")
    assert statuses(groups) == [OK] * 7 and layout_problems(items, groups, "ACLEDA") == []


def test_acleda_paid_with_khqr() -> None:
    rows = [("External Txn Ref", "1a2b3c4d"), ("Date", "Dec 29, 2026 04:25 PM"), ("From Account", "CHAN BOPHA"),
            ("Account No.", "011 222 333 (USD)"), ("Debit Amount", "-0.50 USD"), ("To Account", "SOK DARA"),
            ("Beneficiary Bank", "ABA Bank"), ("Reference No.", "63631112223")]
    image, items = receipt(rows, title="Transaction KHQR to")
    groups = find_groups(image, items, "ACLEDA")
    assert statuses(groups) == [OK] * 8 and layout_problems(items, groups, "ACLEDA") == []
    image, items = receipt([row for row in rows if row[0] != "To Account"], title="Transaction KHQR to")
    assert '"To Account"' in layout_problems(items, find_groups(image, items, "ACLEDA"), "ACLEDA")[0]  # a missing row is still seen


@pytest.mark.parametrize("first, unsure", [("Trx. ID:", ""), ("(Qeawiauzm:", "(Qeawiauzm:")])  # in English, or in Khmer
def test_aba_shop_payment(first: str, unsure: str) -> None:
    rows = [(first, "61111111111"), ("APV:", "123456"), ("From account:", "001 111 222"), ("Original amount:", "8.50 USD"),
            ("Purchase #:", "111122223333444"), ("Reference #:", "100FT31111111111"), ("Seller:", "SAMPLE SHOP"),
            ("Transaction date:", "Mar 15, 2026 09:10 AM")]
    image, items = receipt(rows, unsure=unsure)
    groups = find_groups(image, items, "ABA")
    assert statuses(groups) == [NOT_CHECKED if unsure else OK] + [OK] * 7 and layout_problems(items, groups, "ABA") == []
    fields = ocr.find_fields(items)
    assert (fields["apv"].text, fields["purchase"].text) == ("123456", "111122223333444")  # so the model scores both
    assert new_values(groups, {})["purchase"].text == "111122223333444"
    image, items = receipt([(label, value) if label != "APV:" else ("Vra:", value) for label, value in rows], unsure=unsure)
    [wrong] = [g for g in find_groups(image, items, "ABA") if g.status == PROBLEM]
    assert wrong.label == "Vra:" and wrong.expected == ("" if unsure else "APV")  # a changed label is still found


def test_new_value_knows_how_sure_ocr_was() -> None:
    image, items = receipt(list(ABA.items()), unsure="CHAN BOPHA")
    items = [TextItem("61088", i.box, 0.4) if i.text == "003 333 444" else i for i in items]
    assert new_values(find_groups(image, items, "ABA"), {})["to_account"].confidence == 0.4


SHOP = [("Trx. ID:", "61111111111"), ("Bank:", "ABA Bank"), ("Original amount:", "8.50 USD"), ("Outlet:", "SAMPLE SHOP"), ("Payer:", "SOK DARA"),
        ("Reference #:", "KHQR_1111222233334"), ("To account:", "SAMPLE SHOP (001 111 222)"), ("Transaction #:", "KHQR_5555666677778"),
        ("Transaction date:", "Mar 15, 2026 09:10 AM"), ("Transaction hash #:", "a1b2c3d4")]


@pytest.mark.parametrize("first, unsure", [("Trx. ID:", ""), ("(Qeawiauzm:", "(Qeawiauzm:")])
def test_aba_payment_received_by_a_shop(first: str, unsure: str) -> None:
    image, items = receipt([(first, "61111111111"), *SHOP[1:]], unsure=unsure)
    groups = find_groups(image, items, "ABA")
    assert statuses(groups) == [NOT_CHECKED if unsure else OK] + [OK] * 9 and layout_problems(items, groups, "ABA") == []
    items = [replace(i, box=(i.box[0] + 300, i.box[1], 850, i.box[3])) if i.box[0] == 300 else i for i in items]  # at the right edge
    fields = ocr.find_fields(items)
    assert fields["trx_id"].text == "61111111111" and fields["id2"].text == "KHQR_1111222233334"
    assert new_values(groups, fields)["trx_no"].text == "KHQR_5555666677778"  # the model scores it


def test_letters_in_the_aba_circle_are_not_a_row() -> None:
    image, items = receipt(list(ABA.items()), title="", unsure="(Qeawiauzm:")
    circle = TextItem("PV", (32, 84, 70, 114), 0.95)  # looks like the label "APV", next to the big amount
    groups = find_groups(image, [circle, *items], "ABA")
    assert len(groups) == 6 and PROBLEM not in statuses(groups) and EDITED not in statuses(groups)


def test_long_value_on_two_lines_with_the_label_between_them() -> None:
    rows = {k.replace("(Qeawiauzm:", "Trx. ID:"): v for k, v in ABA.items() if k != "To account:"}
    image, items = receipt([*list(rows.items())[:4], ("Sender:", ""), ("To account:", "SOK DARA (001222333)"), *list(rows.items())[4:]])
    label = next(i for i in items if i.text == "Sender:")
    first, second = (TextItem(text, (400, int(label.cy + move - 8), 700, int(label.cy + move + 8)), 0.9)
                     for text, move in (("SOK DARA AND CHAN BOPHA", -11), ("AND LY MONY", 11)))
    items += [first, second]
    groups = find_groups(image, items, "ABA")
    sender = next(n for n, g in enumerate(groups) if g.label == "Sender:")
    assert groups[sender].value == first.text and groups[sender + 1].value == second.text and groups[sender + 1].second_line
    assert PROBLEM not in statuses(groups)
    fields = ocr.find_fields(items)
    fields = {**fields, **new_values(groups, fields)}
    assert fields["sender"].text == first.text and fields["other"].text == second.text  # both lines get a score


def test_label_on_two_lines() -> None:
    """On a narrow screen ABA prints "Transaction hash" and "#:" under each other, and the value next to both."""
    image, items = receipt([*SHOP[:-1], ("Transaction hash", ""), ("#:", "")], unsure="#:")
    label, sign = items[-2:]
    label, sign = (replace(i, box=(i.box[0], i.box[1] - up, i.box[2], i.box[3] - up)) for i, up in ((label, 0), (sign, 28)))
    middle = (label.box[1] + sign.box[3]) // 2
    items = [*items[:-2], label, sign, TextItem("a1b2c3d4", (300, middle - 9, 390, middle + 9), 0.9)]
    groups = find_groups(image, items, "ABA")
    assert statuses(groups) == [OK] * 10 and layout_problems(items, groups, "ABA") == []
    assert new_values(groups, {})["hash"].text == "a1b2c3d4"


def test_every_aba_layout_can_have_a_khmer_first_label() -> None:
    layouts = config.ROW_LABELS["ABA"]
    assert {rows[1:] for rows in layouts if rows[0] == "Trx. ID"} == {rows[1:] for rows in layouts if rows[0] == ""}
    bill = ("Consumer ID", "External #", "From account", "Original amount", "Reference #", "Transaction date")
    shop = tuple(label.rstrip(":") for label, _ in SHOP[1:] if label != "Transaction #:")  # not on every receipt
    assert ("", *bill) in layouts and ("", *shop) in layouts


def test_erased_first_row_of_an_aba_receipt() -> None:
    image, items = receipt(SHOP[1:])  # a label in Khmer can hide nothing here: the whole row is not there
    assert any('"Trx. ID"' in p for p in layout_problems(items, find_groups(image, items, "ABA"), "ABA"))
