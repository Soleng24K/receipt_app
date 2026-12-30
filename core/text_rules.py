"""Text rules: does the text on the receipt agree with itself?

- check_text(layout, texts) -> one Rule for each check: ok, problem or not checked
- problems(rules) -> only the ones with a problem
- clean_money(layout, texts) -> the amounts with the right currency sign, for the page and the History

The model looks at the pixels of one value. These rules look at the text of the whole receipt, so they
also work when the picture is too small to see the marks of an edit:
1. Every value fits its label: "14.50 $" is not a transaction ID.
2. ABA: the two letters in the circle are the first letters of the name at the top.
3. The big amount at the top is the same as the amount in the rows.
4. The name at the top is also in the rows (ACLEDA, and ABA receipts with "Received from").
5. ACLEDA and WING write the day of the payment inside the ID. It is the same as the date. ACLEDA KHQR
   receipts have the time in the ID too.
6. ABA has no date in the ID, but the number always goes up. So the ID shows about which day it is from, and the
   date must be close to it.

A problem means "please check this by eye". It is not proof, because OCR can read a letter wrong.
"Not checked" means that a value is missing or could not be read well enough to compare it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from difflib import SequenceMatcher
from typing import Collection

from core import config

OK, PROBLEM, NOT_CHECKED = "ok", "problem", "not checked"

_MONTHS = {m: n + 1 for n, m in enumerate(
    "jan feb mar apr may jun jul aug sep oct nov dec".split())}


@dataclass(frozen=True)
class Rule:
    name: str
    fields: tuple[str, ...]  # keys of config.FIELDS that were compared
    status: str              # OK, PROBLEM or NOT_CHECKED
    message: str             # what to tell the user when there is a problem


def read_day(text: str | None) -> date | None:
    """The day on the receipt: "Jul 19, 2026", "29-Oct-2026" or "04-10-2026" (day first, WING)."""
    t = str(text or "")
    try:
        if m := re.search(r"([A-Za-z]{3})[a-z]*[ .]*(\d{1,2})[ ,.]*(20\d{2})", t):
            return date(int(m[3]), _MONTHS[m[1].lower()], int(m[2]))
        if m := re.search(r"(\d{1,2})[ -]*([A-Za-z]{3})[a-z]*[ -]*(20\d{2})", t):
            return date(int(m[3]), _MONTHS[m[2].lower()], int(m[1]))
        if m := re.search(r"(\d{1,2}) ?[-/] ?(\d{1,2}) ?[-/] ?(20\d{2})", t):
            return date(int(m[3]), int(m[2]), int(m[1]))
    except (KeyError, ValueError):
        pass
    return None


def read_minutes(text: str | None) -> int | None:
    """The time on the receipt in minutes after midnight: "03:14 PM" or "03.14 PM" -> 914."""
    m = re.search(r"(\d{1,2}) ?[:.] ?(\d{2})(?:[:.]\d{2})? ?(AM|PM)", str(text or ""), re.I)
    if not m or int(m[1]) > 12 or int(m[2]) > 59:
        return None
    return int(m[1]) % 12 * 60 + int(m[2]) + (720 if m[3].upper() == "PM" else 0)


def minutes_in_id(layout: str | None, trx_id: str | None) -> int | None:
    """The time inside an ACLEDA KHQR ID (year, month, day, hour, minute, ...). Other IDs do not have it."""
    t = _digits(re.sub(r"\s", "", str(trx_id or "")).upper())
    if layout != "ACLEDA" or not re.fullmatch(r"20\d{14,17}", t) or int(t[8:10]) > 23 or int(t[10:12]) > 59:
        return None
    return int(t[8:10]) * 60 + int(t[10:12])


def fits_label(name: str, text: str) -> bool:
    """Is this the kind of value that belongs to the field? Not strict, because OCR can read a letter wrong."""
    t = re.sub(r"\s", "", text)
    money = re.fullmatch(r"[-+]?(S|\$|USD|KHR)?\d[\d,]*\.\d{2}(\$|USD|KHR)?", t, re.I) is not None
    if name in ("trx_id", "id2", "apv", "trx_no"):  # ABA has IDs like KHQR_1111222233334
        return re.fullmatch(r"(?=.*\d)[A-Za-z0-9_]{6,}", t) is not None
    if name == "purchase":  # every shop has its own kind of number, with letters or a "-" in it
        return re.fullmatch(r"(?=.*\d)[A-Za-z0-9_-]{6,}", t) is not None and read_day(text) is None
    if name == "merchant_id":  # a number, or a Bakong ID like 0011122233@1112223
        return re.fullmatch(r"(?=.*[\d@])[A-Za-z0-9@._]{6,}", t) is not None and not money
    if name == "hash":  # letters a-f and digits. OCR can read every digit as a letter
        return re.fullmatch(r"[A-Za-z0-9]{6,}", t) is not None
    if name in ("amount", "amount2", "debit"):  # a sign or currency, the number, at most 4 more characters
        return re.fullmatch(r"\W?(S|\$|USD|KHR)?\d[\dO.,]*.{0,4}", t, re.I) is not None and not re.search(r"\d{8}", t)
    if name == "date":
        return read_day(text) is not None or re.search(r"\d", t) is None or re.search(r"20\d\d", t) is not None
    if name in ("from_account", "to_account"):
        return len(re.findall(r"[\d*#]", t)) >= 5 and not money and read_day(text) is None
    if name in ("name_top", "sender", "receiver", "bank"):
        return not money and read_day(text) is None and re.fullmatch(r"[\d.,-]+", t) is None
    return True


def day_in_id(layout: str | None, trx_id: str | None) -> date | None:
    """The day of the payment that ACLEDA and WING write inside the ID. For ABA see day_of_aba_id()."""
    t, today = re.sub(r"\s", "", str(trx_id or "")).upper(), date.today()
    day = None
    try:
        if layout == "WING" and len(t) == 16:                 # 7 characters, year (2), day of the year (3), 4 characters
            day = datetime.strptime(_digits(t[7:12]), "%y%j").date()
        elif layout == "ACLEDA":
            t = _digits(t)
            if 16 <= len(t) <= 19 and t.startswith("20"):     # KHQR: year, month, day and time
                day = datetime.strptime(t[:8], "%Y%m%d").date()
            elif len(t) == 11:                                # QR: last digit of the year, day of the year (3)
                year = today.year - (today.year - int(t[0])) % 10  # the last year that ends with this digit
                day = datetime.strptime(f"{year}{t[1:4]}", "%Y%j").date()
    except ValueError:
        return None
    # A day that is not possible means that this is another kind of ID, without the day inside.
    return day if day and date(2015, 1, 1) <= day <= today + timedelta(days=1) else None


def day_of_aba_id(trx_id: str | None) -> tuple[float, float] | None:
    """About which day an ABA ID is from (as in date.toordinal(), .5 = midday), and how many days this can be wrong."""
    t = _digits(re.sub(r"\s", "", str(trx_id or "")).upper())
    if not re.fullmatch(r"\d{11}", t):  # another kind of ID
        return None
    number = int(t) / 1e6
    known = [(date(*day).toordinal(), value) for day, value in sorted(config.ABA_ID_POINTS.items())]
    last = known[-1][0]
    if number > known[-1][1]:            # newer than the last point: go on with the speed of the last three months
        a, b = [p for p in known if p[0] <= last - 90][-1], known[-1]
    else:                                # between two points, or older than the first one
        a, b = next(((p, q) for p, q in zip(known, known[1:]) if number <= q[1]))
    about = a[0] + (number - a[1]) * (b[0] - a[0]) / (b[1] - a[1])
    return about, config.ABA_ID_DAYS_OFF + max(0.0, about - last) * config.ABA_ID_DRIFT


def _aba_date_rule(texts: dict[str, str]) -> Rule:
    """Is the date of an ABA receipt close to the day of its ID?"""
    day, found = read_day(texts.get("date")), day_of_aba_id(texts.get("trx_id"))
    good, when = None, ""
    if day and found:
        about, off = found
        minutes = read_minutes(texts.get("date"))
        printed = day.toordinal() + (720 if minutes is None else minutes) / 1440
        first = date(*min(config.ABA_ID_POINTS))
        if about < first.toordinal():    # an old ID: we only know that it is from before the first point
            good, when = None if printed <= first.toordinal() + off else False, f"before {first.day} {first:%b %Y}"
        else:
            guess = date.fromordinal(int(about))
            good, when = abs(printed - about) <= off, f"about {guess.day} {guess:%b %Y}"
    return _rule("date and ID", ("date", "trx_id"), good, f"The date does not fit the ID: the ID is from {when}.")


def _digits(text: str) -> str:
    """OCR often reads 0 as O and 1 as I or L. Other letters stay, so the text no longer looks like an ID."""
    return text.translate(str.maketrans("OQIL", "0011"))


def read_amount(text: str | None) -> float | None:
    """The number in an amount: "-12.44 USD" -> 12.44, "17,500.00 KHR" -> 17500.0."""
    m = re.search(r"\d[\d,.]*", re.sub(r"(?<=[\d,.])[oO]|[oO](?=[\d,.])", "0", str(text or "")))  # "2o,000" is 20,000
    if not m:
        return None
    t = m[0].rstrip(".,")
    whole, point, cents = t.rpartition(".")
    if not point or len(cents) > 2:                           # "15,500", or a comma that was read as a point
        whole, cents = t, "0"
    return float(re.sub(r"\D", "", whole) + "." + cents)


def same_amount(a: str | None, b: str | None) -> bool | None:
    """True or False for two amounts, None when they cannot be compared."""
    x, y = read_amount(a), read_amount(b)
    if x is None or y is None:
        return None
    if x == y:
        return True
    for one, other in ((a, y), (b, x)):  # "7.4" and "7.14": banks print two decimals, so OCR lost one of them
        lost, (whole, cents) = re.search(r"(\d[\d,]*)\.(\d)(?!\d)", str(one)), f"{other:.2f}".split(".")
        if lost and lost[1].replace(",", "") == whole and lost[2] in cents:
            return None
    small, big = sorted((x, y))
    if f"{big:.2f}" in (f"5{small:.2f}", f"8{small:.2f}"):    # OCR can read the $ in front as 5 or 8
        return re.fullmatch(r"\W*[\d.,]+", str(a if x == big else b).strip()) is not None  # then no other sign is left
    return False


def same_name(a: str, b: str) -> bool | None:
    """True or False for two names, None when one has no letters. A few wrong letters are allowed."""
    pairs = [(_letters(x), _letters(y)) for x in (a, re.sub(r"\(.*", "", a))
             for y in (b, re.sub(r"\(.*", "", b))]
    pairs = [(x, y) for x, y in pairs if len(x) >= 3 and len(y) >= 3]
    for x, y in pairs:  # a long name is cut off at the top, or goes on on a second line in the row
        short = min(len(x), len(y))
        if short >= 12 and SequenceMatcher(None, x[:short], y[:short]).ratio() >= 0.85:
            return True
    return any(SequenceMatcher(None, x, y).ratio() >= 0.75 for x, y in pairs) if pairs else None


def _letters(text: str) -> str:
    return re.sub(r"[^A-Z]", "", text.upper().translate(str.maketrans("015", "OIS")))


def _rule(name: str, fields: tuple[str, ...], good: bool | None, message: str) -> Rule:
    return Rule(name, fields, NOT_CHECKED if good is None else OK if good else PROBLEM, message)


def check_text(layout: str | None, texts: dict[str, str], circle: str | None = None,
               unreadable: Collection[str] = ()) -> list[Rule]:
    """Compare the texts of the fields (keys of config.FIELDS). `circle` = the letters in the ABA circle.

    `unreadable` = names that OCR could not read, like a name in Khmer. They are not compared with anything.
    """
    texts = {f: text for f, text in texts.items() if f in config.FIELDS and text.strip()}
    wrong = tuple(f for f in texts if f not in unreadable and not fits_label(f, texts[f]))
    rules = [_rule("kind of value", wrong or tuple(texts), not wrong,
                   "Another kind of value than expected: " + ", ".join(config.FIELDS[f] for f in wrong) + ".")]
    if layout == "ABA" and circle and "name_top" not in unreadable:
        whole = [texts[f] for f in ("sender", "receiver") if f in texts and same_name(texts.get("name_top", ""), texts[f])]
        words = re.findall(r"[A-Z]+", " ".join([texts.get("name_top", ""), *whole]).upper())  # the last word can be cut off
        first = {w[0] + v[0] for w in words[:1] for v in words[1:]}  # first word with any later word
        rules.append(_rule("circle and name", ("name_top",), circle in first if first else None,
                           f"The circle says {circle}, but that is not how the name at the top starts."))

    top, row = texts.get("amount"), texts.get("amount2")
    other = layout == "ABA" and _currency(top) != _currency(row)  # paid in USD from a KHR account
    good = None if other else same_amount(top, row)
    if row is None and same_amount(top, texts.get("debit")):  # a debit can be in another currency, so it can only agree
        good = True
    rules.append(_rule("same amount", ("amount", "amount2"), good,
                       "The big amount at the top is not the same as the amount in the rows."))

    names = [f for f in ("sender", "receiver") if f in texts]
    if layout in ("ABA", "ACLEDA") and names:
        same = [None if {"name_top", f} & set(unreadable) else same_name(texts.get("name_top", ""), texts[f]) for f in names]
        rules.append(_rule("same name", ("name_top", *names),
                           True if True in same else None if None in same else False,
                           "The name at the top is not the same as the names in the rows."))

    if layout == "ABA":
        rules.append(_aba_date_rule(texts))
    if layout in ("ACLEDA", "WING"):
        day = read_day(texts.get("date"))
        found = [(f, d) for f in ("trx_id", "id2") if (d := day_in_id(layout, texts.get(f)))]
        field, inside = found[0] if found else ("trx_id", None)
        good, clock = None if not day or not inside else day == inside, ""
        now, then = read_minutes(texts.get("date")), minutes_in_id(layout, texts.get(field))
        if inside and then is not None:
            clock = f", {then // 60:02d}:{then % 60:02d}"
            if good and now is not None:
                good = abs(now - then) <= 2
        rules.append(_rule("date and ID", ("date", field), good, "The date does not fit the ID: "
                           + (f"the ID is from {inside.day} {inside:%b %Y}{clock}." if inside else "")))
    return rules


def _currency(text: str | None) -> str:
    m = re.search(r"USD|KHR", str(text or "").upper())
    return m[0] if m else ""


# The number in an amount, with what OCR read before and after it: "- S8.50", "20,000 $", "24.50 #Q48".
_MONEY = re.compile(r"(?P<minus>[-+]?\s*)(?P<front>S|\$)?\s*(?P<number>\d[\d,]*(?:\.\d+)?)(?P<back>\s*\D.{0,5})?", re.I)
_MONEY_FIELDS = ("amount", "amount2", "debit", "fee", "total")
SIGNS = {"USD": "$", "KHR": "\u17db"}


def has_currency(text: str) -> bool:
    """Does the amount say which currency it is?"""
    return bool(_currency(text)) or any(sign in text for sign in SIGNS.values())


def clean_money(layout: str | None, texts: dict[str, str]) -> dict[str, str]:
    """The texts of the fields, with the right currency sign in the amounts.

    OCR does not know the riel sign and reads it as "$", "f" or "i", and it often reads "$" as "S". So the sign
    comes from the number: an amount with two decimals is in dollars, and a row of an ACLEDA receipt without
    decimals is in riel. The big amount of ACLEDA can be "30 $", so it takes the currency of the row with the same
    number. When nothing shows the currency, the text has no sign: a wrong sign is worse.
    """
    if layout == "ABA":  # it prints USD or KHR
        return texts
    top = texts.get("amount")

    def row_currency(name: str) -> str:
        text = texts.get(name, "")
        if _currency(text) or not (m := _MONEY.fullmatch(text.strip())):
            return _currency(text)
        if re.fullmatch(r"[\d,]+\.\d{2}", m["number"]):
            known = layout or m["front"] or (m["back"] or "").strip() == "$"
            return "USD" if known else ""
        riel = layout == "ACLEDA" and name in ("amount2", "debit") and re.fullmatch(r"\d{1,3}(,\d{3})*", m["number"])
        return "KHR" if riel and same_amount(top, text) else ""

    def clean(name: str) -> str:
        text = texts[name].strip()
        m = _MONEY.fullmatch(text)
        if name not in _MONEY_FIELDS or _currency(text) or not m:
            return texts[name]
        currency = row_currency(name)
        if not currency and name == "amount":
            currency = next((row_currency(row) for row in ("amount2", "debit") if same_amount(top, texts.get(row))), "")
        if not currency:
            return m["minus"] + m["number"]
        if m["front"]:
            return m["minus"] + SIGNS[currency] + m["number"]
        return f"{m['minus']}{m['number']} {SIGNS[currency]}"

    return {name: clean(name) for name in texts}


def problems(rules: list[Rule]) -> list[Rule]:
    return [r for r in rules if r.status == PROBLEM]
