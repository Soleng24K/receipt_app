"""The text rules. All names, numbers and dates here are made up."""

from __future__ import annotations

from datetime import date

import pytest

from core import config, text_rules
from core.ocr import KHMER_DATE_TEXT
from core.text_rules import (check_text, day_in_id, day_of_aba_id, fits_label, minutes_in_id, problems, read_amount,
                             read_day, read_minutes, same_amount, same_name)

ABA = {"name_top": "SOK DARA", "sender": "SOK DARA", "amount": "8.50 USD", "amount2": "8.50 USD", "trx_id": "50742123456",
       "date": "Mar 15, 2026 09:10 AM"}
WING = {"amount": "$8.50", "amount2": "- $8.50", "date": "15-03-2026 | 09:10:11 AM", "trx_id": "111111126074ABCD"}
KHQR = {"name_top": "SOK DARA", "sender": "SOK DARA", "receiver": "CHAN BOPHA", "amount": "12,000 $",
        "amount2": "+12,000 KHR", "date": "15-Mar-2026 09.10 AM", "trx_id": "a1b2c3d4", "id2": "20260315091011123"}
QR = {**KHQR, "trx_id": "60741234567", "id2": ""}


def status(layout: str, texts: dict[str, str], name: str, circle: str | None = None) -> str:
    return next(r.status for r in check_text(layout, texts, circle) if r.name == name)


@pytest.mark.parametrize("layout, texts, circle", [("ABA", ABA, "SD"), ("WING", WING, None), ("ACLEDA", KHQR, None),
                                                   ("ACLEDA", QR, None)])
def test_a_real_receipt_has_no_problem(layout: str, texts: dict[str, str], circle: str | None) -> None:
    assert {r.status for r in check_text(layout, texts, circle)} == {"ok"}


VALUES = {  # field: values as OCR reads them, also with wrong letters
    "amount": ["-12.44 USD", "17,500.00 KHR", "25,000 $", "S177.59", "0.61USD", "99,OO0KHR", "90s"],
    "amount2": ["+25,000 KHR", "24.50 #Q48", "24.50 4Q45", "- $8.50"],
    "trx_id": ["61111111111", "111111126074ABCD", "a1b2c3d4", "1OOFT38368352463"],
    "id2": ["100FT31111111111", "20260315091011123", "KHQR_1111222233334"],
    "date": ["Mar 15, 2026 06.45 PM", "15-3-2026 | 08.42.38 PM", "15-Mar-2026 | 03:14 PM", KHMER_DATE_TEXT],
    "from_account": ["001 111 222", "011 *## 560 (KHR)", "012***887(USD)"],
    "to_account": ["CHAN BOPHA (001222333)", "010 111 222 (4nun)"],
    "name_top": ["SOK DARA", "n 0181n"],
    "bank": ["ABA Bank"],
    "apv": ["123456"],
    "purchase": ["111122223333444", "1-112233", "1122A3B444CD5E6F"],
}


def test_every_value_must_fit_its_label() -> None:
    assert all(fits_label(field, text) for field, texts in VALUES.items() for text in texts)
    for text in ("14.50 $", "14.50$", "15-Mar-2026", "15-03-2026", "SOK DARA"):
        assert not any(fits_label(field, text) for field in ("trx_id", "apv", "purchase"))
    kinds = {"amount": "amount", "amount2": "amount", "trx_id": "id", "id2": "id", "date": "date",
             "from_account": "account", "to_account": "account", "name_top": "name", "bank": "name"}
    typical = {"amount": "14.50 USD", "date": "15-Mar-2026 09:10 AM", "id": "61111111111"}
    for field, kind in kinds.items():
        for other, text in typical.items():
            if other != kind and (other, kind) != ("id", "account"):  # an ID and an account number look the same
                assert not fits_label(field, text), (field, text)
    [problem] = problems(check_text("ABA", {**ABA, "trx_id": "14.50 $"}, "SD"))
    assert problem.name == "kind of value" and problem.fields == ("trx_id",) and "Transaction ID" in problem.message


def test_merchant_id_and_hash_of_real_receipts() -> None:
    for text in ("001112223", "0011122233@1112223", "sokdara@abcd"):
        assert fits_label("merchant_id", text), text
    assert fits_label("hash", "a1b2c3d4") and fits_label("hash", "abFAcbde")  # OCR can read the digits as letters
    for field in ("merchant_id", "hash"):
        assert not fits_label(field, "14.50 $") and not fits_label(field, "15-Mar-2026") and not fits_label(field, "SOK")
    assert not fits_label("merchant_id", "SOK DARA") and not fits_label("trx_id", "abFAcbde")


def test_circle_must_fit_the_name() -> None:
    assert status("ABA", {**ABA, "name_top": "CHAN BOPHA"}, "circle and name", "SD") == "problem"
    assert status("ABA", {**ABA, "name_top": "SOK DARA CHAN"}, "circle and name", "SC") == "ok"
    assert not any(r.name == "circle and name" for r in check_text("ABA", ABA, None))


def test_both_amounts_must_be_the_same() -> None:
    assert status("ABA", {**ABA, "amount": "98.50 USD"}, "same amount") == "problem"
    assert status("ABA", {**ABA, "amount2": "34,000.00 KHR"}, "same amount") == "not checked"  # other currency
    assert same_amount("30 $", "30.00 #Q48") is True and same_amount("S177.59", "5177.59") is True  # $ read as 5
    assert same_amount("5.00 USD", "55.00 USD") is False and same_amount("5.00 $", "55.00 #Q48") is False
    assert status("ACLEDA", {"amount": "24.95 $", "debit": "-24.95 USD"}, "same amount") == "ok"
    assert status("ACLEDA", {"amount": "24.95 $", "debit": "-101,000 KHR"}, "same amount") == "not checked"


def test_zero_read_as_the_letter_o() -> None:
    assert same_amount("-2o,000.00 KHR", "20,000.00 KHR") is True and same_amount("1O.00 USD", "10.00 USD") is True
    assert same_amount("-2o,000.00 KHR", "30,000.00 KHR") is False


def test_long_name_that_is_cut_off_is_the_same_name() -> None:
    assert same_name("SOK DARA AND CHAN BOPHA AND LY", "SOK DARA AND CHAN BOPHA AND LY MONY") is True
    assert same_name("SOK DARA AND CHAN BOPHA", "SOK DARA AND LY MONY AND CHAN") is False


def test_amount_with_a_lost_digit_is_not_compared() -> None:
    for a, b in (("-7.4 USD", "7.14 USD"), ("7.14 USD", "7.1 USD")):  # a bank prints two decimals: OCR lost one of them
        assert same_amount(a, b) is None, (a, b)
    assert same_amount("-7.4 USD", "7.40 USD") is True
    for a, b in (("-7.4 USD", "7.15 USD"), ("-17.4 USD", "7.14 USD"), ("-7.14 USD", "7.15 USD"), ("714 USD", "7.14 USD")):
        assert same_amount(a, b) is False, (a, b)


def test_both_names_must_be_the_same() -> None:
    assert status("ABA", {**ABA, "sender": "CHAN BOPHA"}, "same name") == "problem"
    assert status("ABA", {**ABA, "sender": "S0K DARA"}, "same name") == "ok"  # one letter read wrong
    assert same_name("SOK DARA", "@ 8 n") is None  # a Khmer name that OCR cannot read
    khmer = {**KHQR, "name_top": "HIU 8nQ", "sender": "Baun ESf"}  # letters, but only by chance
    assert status("ACLEDA", khmer, "same name") == "problem"
    [rule] = [r for r in check_text("ACLEDA", khmer, unreadable={"name_top", "sender"}) if r.name == "same name"]
    assert rule.status == "not checked"
    names = {**ABA, "name_top": "6 n1", "receiver": "61088"}  # a Khmer name that is read as digits
    assert "kind of value" in {r.name for r in problems(check_text("ABA", names, "SD"))}
    assert problems(check_text("ABA", names, "SD", unreadable={"name_top", "receiver"})) == []
    assert "problem" in {r.status for r in check_text("ACLEDA", {**KHQR, "name_top": "LY MONY"}, unreadable={"trx_id"})}


@pytest.mark.parametrize("layout, texts", [("WING", WING), ("ACLEDA", KHQR), ("ACLEDA", QR)])
def test_date_must_fit_the_id(layout: str, texts: dict[str, str]) -> None:
    edited = {**texts, "date": texts["date"].replace("15", "18", 1)}
    [problem] = problems(check_text(layout, edited))
    assert problem.name == "date and ID" and "15 Mar 2026" in problem.message
    assert status(layout, {**texts, "date": "Khmer date (not read)"}, "date and ID") == "not checked"


def aba_id(day: date) -> str:
    """A made-up ABA ID of this day, from the known points."""
    known = [(date(*d).toordinal(), n) for d, n in config.ABA_ID_POINTS.items()]
    (d0, n0), (d1, n1) = next((a, b) for a, b in zip(known, known[1:]) if a[0] <= day.toordinal() <= b[0])
    return f"{n0 + (n1 - n0) * (day.toordinal() + .5 - d0) / (d1 - d0):.0f}123456"


def test_aba_id_shows_about_which_day_it_is() -> None:
    texts = {**ABA, "trx_id": aba_id(date(2026, 3, 15)), "date": "Mar 15, 2026 09:10 AM"}
    assert status("ABA", texts, "date and ID") == "ok" and problems(check_text("ABA", texts, "SD")) == []
    for near in ("Mar 14", "Mar 16"):  # the ID is not exact, so a day more or less is fine
        assert status("ABA", {**texts, "date": f"{near}, 2026 09:10 AM"}, "date and ID") == "ok", near
    for far in ("Mar 10, 2026", "Mar 20, 2026", "Mar 15, 2025", "Feb 15, 2026"):
        [problem] = problems(check_text("ABA", {**texts, "date": f"{far} 09:10 AM"}, "SD"))
        assert problem.name == "date and ID" and "about 15 Mar 2026" in problem.message, far
    for text in ("111122223333", "1OOFT31111111111", "KHQR_1111222233334", "none"):  # another kind of ID
        assert status("ABA", {**texts, "trx_id": text}, "date and ID") == "not checked", text
    assert status("ABA", {**texts, "date": "Khmer date (not read)"}, "date and ID") == "not checked"
    assert day_of_aba_id(texts["trx_id"].replace("1", "I").replace("0", "O")) == day_of_aba_id(texts["trx_id"])


def test_aba_id_outside_the_known_points_is_less_exact() -> None:
    points = config.ABA_ID_POINTS
    assert list(points) == sorted(points) and list(points.values()) == sorted(points.values())  # the ID always goes up
    first, last = date(*min(points)), date(*max(points))
    assert day_of_aba_id(f"{points[max(points)]}000000") == (pytest.approx(last.toordinal()), config.ABA_ID_DAYS_OFF)
    # After the last point the app goes on with the speed of the last three months, and allows more days.
    speed = (points[max(points)] - points[(last.year, last.month - 3, last.day)]) / 91
    about, off = day_of_aba_id(f"{points[max(points)] + 80 * speed:.0f}000000")
    assert about == pytest.approx(last.toordinal() + 80, abs=0.5) and off == pytest.approx(config.ABA_ID_DAYS_OFF + 10, abs=0.1)
    # Before the first point: old IDs are not known, but a new date on an old receipt is still found.
    old = {**ABA, "trx_id": "20000123456"}
    assert status("ABA", {**old, "date": f"Jan 05, {first.year - 2} 10:30 AM"}, "date and ID") == "not checked"
    assert status("ABA", {**old, "date": "Dec 10, 2026 10:30 AM"}, "date and ID") == "problem"


def test_time_must_fit_a_khqr_id() -> None:
    assert status("ACLEDA", {**KHQR, "date": "15-Mar-2026 09.12 AM"}, "date and ID") == "ok"  # up to 2 minutes later
    [problem] = problems(check_text("ACLEDA", {**KHQR, "date": "15-Mar-2026 09.10 PM"}))
    assert problem.name == "date and ID" and "09:10" in problem.message
    assert minutes_in_id("ACLEDA", "20260315091011123") == read_minutes("09:10 AM") == 550
    assert read_minutes("12.05 AM") == 5 and read_minutes("03.14 PM") == 914 and read_minutes("none") is None
    assert minutes_in_id("ACLEDA", "60741234567") is None and minutes_in_id("WING", "111111126074ABCD") is None


def test_reading() -> None:
    assert read_day("Mar 15, 2026 09.10 AM") == read_day("15-3-2026") == date(2026, 3, 15)
    assert read_day("14.50$") is None and read_day("45-Mar-2026") is None
    assert read_amount("-12.44 USD") == 12.44 and read_amount("17,500.00 KHR") == 17500 and read_amount("none") is None
    assert day_in_id("WING", "1111111260740BCD") == day_in_id("WING", "111111126O74ABCD") == date(2026, 3, 15)
    assert day_in_id("ABA", "61111111111") is None and day_in_id("WING", "short") is None
    assert day_in_id("WING", "111111199001ABCD") is None  # 1999: another kind of ID, not a date
    assert day_in_id("ACLEDA", "20990101091011123") is None  # a day that is not here yet
    last = date.today().replace(month=1, day=2)
    assert day_in_id("ACLEDA", f"{last.year % 10}0021234567") == last  # the ID has only one digit of the year


def test_money_gets_the_right_sign() -> None:
    """OCR does not know the riel sign and reads it as "$", and it often reads "$" as "S". All shapes are from real receipts."""
    def clean(layout: str | None, **texts: str) -> dict[str, str]:
        return text_rules.clean_money(layout, texts)

    assert clean("ACLEDA", amount="20,000 $", amount2="+20,000 KHR") == {"amount": "20,000 \u17db", "amount2": "+20,000 KHR"}
    assert clean("ACLEDA", amount="444,000 i", amount2="444,000 iJau") == {"amount": "444,000 \u17db", "amount2": "444,000 \u17db"}
    assert clean("ACLEDA", amount="900 $", debit="-900 !ja") == {"amount": "900 \u17db", "debit": "-900 \u17db"}
    assert clean("ACLEDA", amount="30 $", amount2="30.00 #q48") == {"amount": "30 $", "amount2": "30.00 $"}  # whole dollars
    assert clean("ACLEDA", amount="1,000 $", amount2="+1,000.00 USD")["amount"] == "1,000 $"
    assert clean("ACLEDA", amount="24.95 $", debit="-101,000 KHR") == {"amount": "24.95 $", "debit": "-101,000 KHR"}
    assert clean("WING", amount="S8.50", amount2="- S8.50", fee="Free") == {"amount": "$8.50", "amount2": "- $8.50", "fee": "Free"}
    assert clean("WING", amount="$8.50", total="S1,250.00") == {"amount": "$8.50", "total": "$1,250.00"}
    aba = {"amount": "-25.00 USD", "amount2": "17,500.00 KHR"}
    assert clean("ABA", **aba) == aba  # ABA prints the word


def test_money_without_a_sure_sign_has_no_sign() -> None:
    def amount(layout: str | None, **texts: str) -> str:
        return text_rules.clean_money(layout, texts)["amount"]

    assert amount(None, amount="500,000$") == "500,000"                          # a layout that the app does not know
    assert amount("ACLEDA", amount="1,000 $") == "1,000"                         # no row to compare with
    assert amount("ACLEDA", amount="1,000 $", amount2="+2,000 KHR") == "1,000"   # another number
    assert amount("ACLEDA", amount="8.50 $", amount2="850 #q48") == "8.50 $"     # OCR lost the point in the row
    assert text_rules.clean_money("ACLEDA", {"amount": "8.50 $", "amount2": "850 #q48"})["amount2"] == "850"
    assert amount(None, amount="S8.50") == "$8.50" and amount(None, amount="not a number") == "not a number"
    assert [text_rules.has_currency(t) for t in ("500,000", "500,000 \u17db", "8.50 $", "-25.00 USD")] == [False, True, True, True]
