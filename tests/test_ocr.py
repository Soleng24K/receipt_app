"""Field finding works on OCR text items, so these tests do not need EasyOCR.

tests/ocr_samples/ holds what EasyOCR read on one synthetic demo receipt of each v4 template.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from core.ocr import (KHMER_DATE_TEXT, Field, TextItem, detect_layout, find_circle, find_fields, read_text,
                      unreadable_name)

SAMPLES = Path(__file__).parent / "ocr_samples"

# What the app must read on each template (synthetic receipts, fake values).
EXPECTED = {
    "wing_genuine": ("WING", {
        "amount": "$19.98", "amount2": "$19.98", "trx_id": "926870568LOFN",
        "date": "13-08-2025 11:17.38 AM", "from_account": "079 030 673", "receiver": "Shoes by GTHY",
        "bank": "Sample Bank", "merchant_id": "439599534283644", "hash": "f7794e1d"}),
    "aba_received_genuine": ("ABA", {
        "amount": "17,500.00 KHR", "amount2": "17,500.00 KHR", "trx_id": "217043030548",
        "date": "Sep 4,2026 12.23 AM", "from_account": "687 403 450",
        "to_account": "VANHENG NITH (4511 544 796)", "name_top": "POV NEANGVEA", "sender": "SOKMENG MENGVAN",
        "id2": "100FT54156676527"}),
    "aba_transfer_genuine": ("ABA", {
        "amount": "-567.76 USD", "amount2": "2,327,800.00 KHR", "trx_id": "3237058957",
        "date": "Nov 11, 2025 6:54 AM", "from_account": "THY BOVAN (778 528 922)", "id2": "1OOFT68018242253",
        "name_top": "ix fuignimn", "receiver": "Qni%tSu", "bank": "Star Bank", "hash": "4229cfdd"}),
    "acleda_khqr_genuine": ("ACLEDA", {
        "amount": "444,000 i", "amount2": "+444,000 KHR", "trx_id": "19ff903d",
        "date": "12-Feb-2026 11.17 PM", "from_account": "655***852 (KHR)",
        "to_account": "506 098 358 (KHR)", "name_top": "Lyvea Van", "receiver": "Phea Phatsrey",
        "sender": "Vansrey Phatnith", "bank": "Star Bank", "id2": "0002578729825952"}),
    "acleda_qr_genuine": ("ACLEDA", {
        "amount": "7,900 $", "amount2": "7,900 KHR", "trx_id": "826773454019",
        "date": "08-Feb-2026 05.08 AM", "from_account": "301 657 120", "to_account": "848 421 993",
        "name_top": "SREYPOV PHATMENG", "receiver": "BOPHEA CHANPOV", "sender": "SOBO"}),
    "acleda_khmer_genuine": ("ACLEDA", {
        "amount": "360,000 $", "amount2": "360,000 ia", "trx_id": "012770632424",
        "date": KHMER_DATE_TEXT, "from_account": "929 750 017", "to_account": "751 863 637",
        "name_top": "PICH BOHENG", "receiver": "PHAT TEP", "sender": "MEYPOV MEYNITH"}),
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
    assert texts(LABEL_RIGHT) == {
        "amount": "-25.00 USD", "amount2": "25.00 USD", "trx_id": "102938475610", "id2": "FT26321AB7Q",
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


def test_the_name_of_another_bank_is_not_a_layout() -> None:
    """An ACLEDA screen in Khmer, with a list of payments and their ABA logos behind it. OCR cannot read the Khmer."""
    logos = [item("ABA", 40, 294, 86, 318), item("BANK", 40, 318, 86, 330), item("ABA", 40, 412, 86, 436)]
    screen = [*logos, item("500,000$", 185, 582, 319, 619), item("63600000000", 238, 988, 386, 1014)]
    assert detect_layout(screen) is None
    assert detect_layout([*screen, item("ABA Bank", 238, 940, 386, 960)]) is None
    assert detect_layout([*screen, item("ABA Bank", 238, 940, 386, 960), item("ACLEDA Bank", 40, 1100, 200, 1120)]) == "ACLEDA"
    assert detect_layout([item("Wing Bank", 0, 0, 100, 20)]) is None  # also printed as the bank of the other person
    assert detect_layout([*logos, item("Trx. ID:", 40, 500, 120, 520)]) == "ABA"  # one label is enough


# An ABA receipt with "Received from". Made-up names and numbers.
ABA_RECEIVED = [
    item("SD", 88, 110, 160, 160),
    item("5.00 USD", 242, 72, 607, 162),
    item("Received from", 244, 184, 560, 234), item("SOK DARA", 580, 184, 800, 234),
    item("Trx. ID:", 43, 435, 185, 478), item("61111111111", 919, 435, 1179, 477),
    item("From account:", 47, 532, 327, 574), item("001 111 222", 937, 529, 1179, 569),
    item("Original amount:", 44, 622, 368, 672), item("5.00 USD", 997, 623, 1179, 663),
    item("Reference #:", 46, 717, 293, 762), item("100FT31111111111", 795, 717, 1179, 757),
    item("Sender:", 44, 811, 199, 853), item("SOK DARA", 879, 819, 1171, 857),
    item("To account:", 47, 908, 273, 948), item("CHAN BOPHA (001222333)", 530, 902, 1180, 952),
    item("Transaction date:", 44, 999, 383, 1041), item("Jan 05, 2026 10:30 AM", 731, 997, 1180, 1049),
    item("ABA", 391, 1175, 491, 1215), item("BANK", 507, 1173, 645, 1217), item("GROUP", 708, 1182, 836, 1212),
]


def test_names_and_both_ids_are_read() -> None:
    fields = find_fields(ABA_RECEIVED)
    assert {k: f.text for k, f in fields.items()} == {
        "amount": "5.00 USD", "amount2": "5.00 USD", "name_top": "SOK DARA", "trx_id": "61111111111",
        "id2": "100FT31111111111", "date": "Jan 05, 2026 10:30 AM", "sender": "SOK DARA",
        "from_account": "001 111 222", "to_account": "CHAN BOPHA (001222333)"}  # and not BANK in the logo
    assert find_circle(ABA_RECEIVED, fields) == "SD"


def test_value_in_the_same_item_as_its_label_can_go_on() -> None:
    fields = find_fields([item("Sender: SOK", 40, 100, 200, 130), item("DARA", 210, 100, 290, 130),
                          item("Trx. ID: 6111", 40, 160, 200, 190), item("1111111", 206, 160, 320, 190)])
    assert fields["sender"].text == "SOK DARA" and fields["sender"].box[2] == 290
    assert fields["trx_id"].text == "6111 1111111" and fields["trx_id"].box[2] == 320


def test_labels_with_a_wrong_letter_are_understood() -> None:
    rows = [("Dare and Time:", "15-03-2026"), ("Transaction [D;", "111111126074ABCD"), ("Transaction Hash;", "a1b2c3d4"),
            ("Fee;", "Free")]
    items = [item("Transaction Detalls", 48, 36, 264, 60)]  # the title is not a label
    for n, (label, value) in enumerate(rows):
        items += [item(label, 21, 235 + 40 * n, 141, 255 + 40 * n), item(value, 239, 235 + 40 * n, 329, 255 + 40 * n)]
    items.append(item("11;55.34 AM", 341, 235, 443, 255))
    assert texts(items) == {"date": "15-03-2026 11;55.34 AM", "trx_id": "111111126074ABCD", "hash": "a1b2c3d4", "fee": "Free"}


def test_small_amount_at_the_top_is_found() -> None:
    # "5.00 USD" is mostly letters without spaces, so amounts below 10 USD used to be skipped.
    assert find_fields(ABA_RECEIVED)["amount"].box == (242, 72, 607, 162)


def test_id_with_an_unreadable_label_is_found() -> None:
    khmer = [item("(Qeawiauzm::", 43, 435, 385, 478) if i.text == "Trx. ID:" else i for i in ABA_RECEIVED]
    fields = find_fields(khmer)
    assert (fields["trx_id"].text, fields["id2"].text) == ("61111111111", "100FT31111111111")  # as in English
    assert fields["trx_id"].name == "trx_id" and fields["id2"].name == "id2"


def khmer_receipt(rows: list[str]) -> list[TextItem]:
    items = [item("[auzmi QR", 330, 110, 680, 182), item("SOK DARA", 339, 217, 700, 279), item("24.50 $", 337, 327, 571, 395)]
    for n, value in enumerate(rows):
        items += [item("(Q8ann?", 91, 510 + 100 * n, 272, 560 + 100 * n), item(value, 498, 510 + 100 * n, 850, 560 + 100 * n)]
    y = 560 + 100 * len(rows)
    return items + [item("miune881 (24/7)", 98, y, 670, y + 50), item("023 994 444 | 015 999 233", 98, y + 90, 666, y + 140),
                    item("ACLEDA BANK", 825, y + 100, 933, y + 120), item("6596402", 690, y + 20, 943, y + 130)]


def test_khmer_acleda_receipts_are_read_by_row_order() -> None:
    received = find_fields(khmer_receipt(["CHAN BOPHA", "010 111 222 (4nun)", "24.50 #Q48", "SOK DARA",
                                          "097 111 2222 (4ou1)", "60051111111", "98 n{1"]))
    assert received["to_account"].text.startswith("010") and received["from_account"].text.startswith("097")
    assert received["amount2"].text == "24.50 #Q48" and received["date"].text == KHMER_DATE_TEXT
    paid = find_fields(khmer_receipt(["CHAN BOPHA", "010 111 222 (4nun)", "-24.50 #448", "SOK DARA",
                                      "24.50 4Q45", "60051111111", "98 n{1"]))
    assert paid["from_account"].text.startswith("010") and paid["debit"].text == "-24.50 #448"
    assert paid["amount2"].text == "24.50 4Q45" and paid["receiver"].text == "SOK DARA"
    assert paid["amount"].text == "24.50 $"  # not the number in the logo


def test_khmer_acleda_orders_with_the_same_number_of_rows() -> None:
    start = ["CHAN BOPHA", "010 111 222 (4nun)", "-24.50 #448", "SOK DARA"]  # 8 rows each: the values show which one it is
    rate = find_fields(khmer_receipt([*start, "98,000 iBnu", ":1 #448 4,000 iBnu", "60051111111", "98 n{1"]))
    assert rate["amount2"].text == "98,000 iBnu" and rate["exchange_rate"].text.startswith("1 #448")
    account = find_fields(khmer_receipt([*start, "097 111 2222 (4ou1)", "98,000 iBnu", "60051111111", "98 n{1"]))
    assert account["to_account"].text.startswith("097") and account["amount2"].text == "98,000 iBnu"
    for paid in (rate, account):
        assert paid["sender"].text == "CHAN BOPHA" and paid["from_account"].text.startswith("010")
        assert paid["debit"].text == "-24.50 #448" and paid["receiver"].text == "SOK DARA"
        assert paid["trx_id"].text == "60051111111" and paid["date"].text == KHMER_DATE_TEXT
    khqr = find_fields(khmer_receipt(["a1b2c3d4", "98 n{1", *start, "ABA Bank", "20260315091011123"]))
    assert khqr["trx_id"].text == "a1b2c3d4" and khqr["sender"].text == "CHAN BOPHA" and khqr["bank"].text == "ABA Bank"


def test_khmer_acleda_received_by_khqr() -> None:
    found = find_fields(khmer_receipt(["a1b2c3d4", "98 n{1", "CHAN BOPHA", "010 111 222 (4nun)", "+24.50 #Q48", "SOK DARA",
                                       "097***222 (4ou1)", "ABA Bank", "20260315091011123"]))
    assert {k: found[k].text for k in ("trx_id", "receiver", "amount2", "sender", "bank", "id2")} == {
        "trx_id": "a1b2c3d4", "receiver": "CHAN BOPHA", "amount2": "+24.50 #Q48", "sender": "SOK DARA", "bank": "ABA Bank",
        "id2": "20260315091011123"}
    assert found["to_account"].text.startswith("010") and found["from_account"].text.startswith("097***")


def test_text_in_the_footer_is_not_a_value() -> None:
    top = [item("Transaction Details", 60, 40, 240, 66), item("$8.50", 155, 125, 273, 167),
           item("Date and Time:", 30, 270, 130, 290), item("15-03-2026 09.10.11 AM", 270, 270, 470, 290)]
    footer = [item("DISCLAIMER: This document is for information", 29, 1139, 433, 1154),
              item("Bank (Cambodia) Plc: call us", 29, 1221, 303, 1241)]
    bank = [item("Recipient Bank:", 30, 316, 140, 336), item("ABA Bank", 270, 316, 340, 336)]
    assert "bank" not in find_fields(top + footer)
    assert find_fields(top + bank + footer)["bank"].text == "ABA Bank"


def test_name_line_is_cut_into_label_and_name() -> None:
    image = Image.new("RGB", (900, 120), "white")
    font, draw = ImageFont.load_default(size=36), ImageDraw.Draw(image)
    draw.text((20, 40), "Received from", fill=(80, 80, 80), font=font)
    end = draw.textbbox((20, 40), "Received from", font=font)[2]
    draw.text((end + 16, 40), "SOK DARA", fill=(80, 80, 80), font=font)
    x0, y0, x1, y1 = draw.textbbox((end + 16, 40), "SOK DARA", font=font)

    class Reader:
        def readtext(self, arr: np.ndarray) -> list:
            return [([[14, y0 - 5], [x1 + 5, y0 - 5], [x1 + 5, y1 + 5], [14, y1 + 5]], "Received from SOK DARA", 0.9)]

    label, name = read_text(Reader(), image)
    assert (label.text, name.text) == ("Received from", "SOK DARA")
    assert end - 3 <= label.box[2] <= end + 3 and abs(name.box[0] - x0) <= 3 and name.box[2] == x1 + 5


def test_account_belongs_to_the_person_above_it() -> None:
    def rows(*labels: str) -> dict[str, str]:
        values = {"Paid From": "SOK DARA", "Receiver": "CHAN BOPHA", "Debit Amount": "-8.50 USD", "Amount": "8.50 USD"}
        found, account = [], iter(("010 111 222", "097 111 222"))
        for n, label in enumerate(labels):
            value = next(account) if label == "Account No." else values[label]
            found += [item(label, 40, 100 + 50 * n, 180, 122 + 50 * n), item(value, 320, 100 + 50 * n, 520, 122 + 50 * n)]
        return texts(found)

    paid = rows("Paid From", "Account No.", "Debit Amount", "Receiver", "Amount")
    assert paid["from_account"] == "010 111 222" and "to_account" not in paid and paid["debit"] == "-8.50 USD"
    received = rows("Receiver", "Account No.", "Amount", "Paid From", "Account No.")
    assert (received["to_account"], received["from_account"]) == ("010 111 222", "097 111 222")


def test_a_field_knows_how_sure_ocr_was() -> None:
    fields = find_fields([item("Receiver", 40, 100, 180, 122), TextItem("SOK", (320, 100, 380, 122), 0.9),
                          TextItem("8 n", (390, 100, 430, 122), 0.1)])
    assert fields["receiver"].confidence == 0.1


def test_long_name_at_the_top_on_two_lines() -> None:
    long = [i for i in ABA_RECEIVED if i.text != "SOK DARA" or i.box[1] > 400] + [
        item("SOK DARA AND CHAN", 580, 184, 1000, 234), item("BOPHA AND LY MONY", 244, 246, 700, 296)]
    name = find_fields(long)["name_top"]
    assert name.text == "SOK DARA AND CHAN BOPHA AND LY MONY" and name.two_lines and name.box == (580, 184, 1000, 234)
    assert not find_fields(ABA_RECEIVED)["name_top"].two_lines


def test_khmer_names_on_aba_are_found_but_not_read() -> None:
    """OCR reads a Khmer name as digits, and it is not sure about it."""
    rows = [i for i in ABA_RECEIVED if i.box[1] > 240 or i.text in ("SD", "5.00 USD")]
    khmer = [TextItem("610", (242, 184, 290, 232), 0.15), TextItem("882n1", (292, 164, 455, 256), 0.1)]
    name = find_fields(rows + khmer)["name_top"]
    assert name.box == (242, 164, 455, 256) and unreadable_name(name)
    tall = [TextItem("88216 nb", (242, 164, 490, 262), 0.26)]  # higher than the big amount, but it is not an amount
    fields = find_fields(rows + tall)
    assert fields["amount"].text == "5.00 USD" and fields["name_top"].text == "88216 nb"
    sure = [TextItem("20,000", (242, 184, 455, 232), 0.95)]  # a real number under the amount is not a name
    assert "name_top" not in find_fields(rows + sure)
    digits = [TextItem("6480 38", (242, 184, 375, 232), 0.95)]  # a few digits without a point: a Khmer name, OCR is just sure
    assert unreadable_name(find_fields(rows + digits)["name_top"])
    paid = [TextItem("Paid by", (240, 184, 330, 232), 0.9), TextItem("6488", (326, 178, 420, 240), 0.9), TextItem("{8", (418, 184, 470, 232), 0.3)]
    name = find_fields(rows + paid)["name_top"]  # its box can touch the label
    assert name.box == (326, 178, 470, 240) and unreadable_name(name)
    assert not unreadable_name(find_fields(ABA_RECEIVED)["name_top"])
    for text, confidence, khmer_name in (("SOK DARA", 0.26, False), ("HIU 8nQ", 0.12, True), ("6u8u {s", 0.29, True), ("SHOP 168", 0.9, False), ("61088", 0.4, True), ("61088", 0.95, False)):
        assert unreadable_name(Field("receiver", text, (0, 0, 9, 9), confidence)) is khmer_name, text
    assert not unreadable_name(Field("trx_id", "61088", (0, 0, 9, 9), 0.1))  # only names


def test_text_of_a_shop_logo_is_not_the_circle() -> None:
    logo = [item("GE", 130, 125, 158, 150) if i.text == "SD" else i for i in ABA_RECEIVED]
    assert find_circle(logo, find_fields(logo)) is None


# ACLEDA, paid with KHQR, in English. Made-up names and numbers.
ACLEDA_PAID_KHQR = [
    item("Transaction KHQR to", 336, 131, 770, 185), item("ABA", 128, 222, 252, 274), item("SOK DARA", 340, 226, 835, 274),
    item("B A N K", 126, 278, 252, 304), item("0.50 $", 338, 322, 525, 390),
    *[part for n, (label, value) in enumerate([
        ("External Txn Ref", "1a2b3c4d"), ("Date", "Dec 29, 2026 04:25 PM"), ("From Account", "CHAN BOPHA"),
        ("Account No.", "011 222 333 (USD)"), ("Debit Amount", "-0.50 USD"), ("To Account", "SOK DARA"),
        ("Beneficiary Bank", "ABA Bank"), ("Reference No.", "63631112223")])
      for part in (item(label, 101, 519 + 95 * n, 340, 559 + 95 * n), item(value, 497, 519 + 95 * n, 890, 559 + 95 * n))],
    item("Call center", 98, 1374, 326, 1426), item("(24/7)", 353, 1373, 488, 1430), item("ACLEDA BANK", 825, 1487, 933, 1503),
]


def test_acleda_paid_with_khqr_has_names_next_to_from_and_to_account() -> None:
    assert detect_layout(ACLEDA_PAID_KHQR) == "ACLEDA"
    fields = {name: f.text for name, f in find_fields(ACLEDA_PAID_KHQR).items()}
    assert fields == {
        "amount": "0.50 $", "debit": "-0.50 USD", "name_top": "SOK DARA", "trx_id": "1a2b3c4d", "id2": "63631112223",
        "date": "Dec 29, 2026 04:25 PM", "sender": "CHAN BOPHA", "from_account": "011 222 333 (USD)", "receiver": "SOK DARA",
        "bank": "ABA Bank"}


def test_from_account_with_a_number_is_still_an_account() -> None:
    items = [item("From Account", 101, 719, 340, 759), item("011 222 333 (USD)", 497, 719, 890, 759),
             item("Beneficiary", 101, 819, 300, 859)]
    assert detect_layout(items) == "ACLEDA" and find_fields(items)["from_account"].text == "011 222 333 (USD)"
