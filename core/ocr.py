"""Find and read the fields on a receipt.

- ocr_problem() -> why OCR cannot run yet, or None
- load_reader() -> EasyOCR reader (slow to create: the page caches it)
- read_text(reader, image) -> every text item on the receipt with its box
- detect_layout(items) -> which of the 3 receipt layouts it is, or None
- find_fields(items) -> box and text for every value: amounts, date, names, accounts, IDs, bank
- find_circle(items, fields) -> the two letters in the circle on an ABA receipt, for the text rules
Owner: Thy Sovanrina.

How fields are found:
- The amount is the big number at the top (or the first labelled amount); a second labelled
  amount becomes "amount2".
- Other fields: a label ("Trx ID:", "From account:") and the value to its right or below it.
  OCR sometimes splits a label into words ("From" + "account:"), so neighbouring words are joined.
  Names and banks are words (config.WORD_FIELDS). Every other value contains a digit, so text
  without one is never taken for them.
- The name at the top comes after "Transfer to" or "Received from" (ABA), or is the line next to the
  big amount (ACLEDA, ABA payments). read_text() cuts "Received from SOK DARA" into label and name.
- ACLEDA receipts in Khmer have labels EasyOCR cannot read; their values are taken by row order.

find_fields only needs the text items, so it is tested without EasyOCR. Labels and layout words
live in core/config.py (FIELD_LABELS, LAYOUT_KEYWORDS, KHMER_ACLEDA_ROWS).
"""

from __future__ import annotations

import importlib.util
import re
import statistics
from dataclasses import dataclass, replace
from difflib import SequenceMatcher
from typing import Any

import numpy as np
from PIL import Image

from core import config

Box = tuple[int, int, int, int]  # x0, y0, x1, y1


@dataclass(frozen=True)
class TextItem:
    """One piece of text found by OCR."""
    text: str
    box: Box
    confidence: float = 1.0

    @property
    def height(self) -> int:
        return max(1, self.box[3] - self.box[1])

    @property
    def cy(self) -> float:
        return (self.box[1] + self.box[3]) / 2


@dataclass(frozen=True)
class Field:
    """A receipt field: its key (see config.FIELDS), the text read and where it is."""
    name: str
    text: str
    box: Box
    confidence: float = 1.0  # how sure OCR was about the text
    two_lines: bool = False  # a long name at the top (ABA): the text is of both lines, the box of the first one


def ocr_problem() -> str | None:
    """A plain-English reason OCR cannot run yet, or None when it can."""
    if importlib.util.find_spec("easyocr") is None:
        return "EasyOCR is not installed. Run `python -m pip install -r requirements.txt`."
    return None


def load_reader(gpu: bool = False) -> Any:
    """Create the EasyOCR reader (downloads its models on first use)."""
    import easyocr

    return easyocr.Reader(list(config.OCR_LANGUAGES), gpu=gpu, verbose=False)


_NAME_LINE = re.compile(r"\s*(transfer\s+to|received\s+from|paid\s+by)[\s:]+(\S.*)", re.I)


def _word_starts(grey: np.ndarray) -> list[tuple[int, int]]:
    """(end of a word, start of the next word) for every wide gap in one line of text, in pixels."""
    edge = np.concatenate([grey[0], grey[-1], grey[:, 0], grey[:, -1]])
    ink = np.abs(grey.astype(np.int16) - int(np.median(edge))) > config.INK_THRESHOLD
    rows, cols = np.flatnonzero(ink.any(axis=1)), np.flatnonzero(ink.any(axis=0))
    if len(cols) < 2:
        return []
    space = max(3, 0.22 * (rows[-1] - rows[0] + 1))  # the gap between letters is much smaller
    return [(int(a) + 1, int(b)) for a, b in zip(cols[:-1], cols[1:]) if b - a - 1 >= space]


def _split_name_line(rgb: np.ndarray, item: TextItem) -> list[TextItem]:
    """Cut "Received from SOK DARA" into "Received from" and "SOK DARA", so the name gets its own box.

    The model learned names without the words before them. The cut is made in the second wide gap of
    the line, because "Transfer to", "Received from" and "Paid by" all have two words.
    """
    match = _NAME_LINE.fullmatch(item.text)
    if not match:
        return [item]
    x0, y0, x1, y1 = item.box
    gaps = _word_starts(rgb[max(0, y0):y1, max(0, x0):x1].mean(axis=2)) if y1 - y0 > 2 and x1 - x0 > 2 else []
    if len(gaps) >= 2:
        end, start = (max(0, x0) + g for g in gaps[1])
    else:  # no clear gap: guess it from the number of letters
        end = start = x0 + int((x1 - x0) * match.start(2) / len(item.text))
    return [TextItem(match[1], (x0, y0, end, y1), item.confidence),
            TextItem(match[2].strip(), (start, y0, x1, y1), item.confidence)]


def read_text(reader: Any, image: Image.Image) -> list[TextItem]:
    """Run OCR on the full receipt and return each text item with a straight box."""
    rgb = np.asarray(image if image.mode == "RGB" else image.convert("RGB"))
    items = []
    for points, text, confidence in reader.readtext(rgb):
        text = str(text).strip()
        if not text:
            continue
        xs = [float(p[0]) for p in points]
        ys = [float(p[1]) for p in points]
        box = (int(min(xs)), int(min(ys)), int(np.ceil(max(xs))), int(np.ceil(max(ys))))
        items += _split_name_line(rgb, TextItem(text, box, float(confidence)))
    return items


# --- Layout ------------------------------------------------------------------------------------

def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def detect_layout(items: list[TextItem]) -> str | None:
    """The layout whose keywords appear most often, or None if none appear. Without any label, the name of a bank
    is not enough: other banks print it too (config.BANK_NAMES)."""
    text = " ".join(_clean(i.text) for i in items)
    labels = [found[0] for i in items if (found := _label_of(i.text))]
    counts, no_label = {}, not set(labels) - {"bank"}  # "BANK" is also a word in the ABA logo
    for layout, words in config.LAYOUT_KEYWORDS.items():
        found = {w for w in words if re.search(rf"(?<![a-z0-9]){re.escape(w)}(?![a-z0-9])", text)}
        counts[layout] = 0 if no_label and found <= set(config.BANK_NAMES) else len(found)
    best = max(counts, key=counts.get)
    return best if counts[best] > 0 else None


# --- Fields ------------------------------------------------------------------------------------

KHMER_DATE_TEXT = "Khmer date (not read)"

_TRAILING = re.compile(r"[\s:;#._\-]+$")
_SEPARATORS = " \t:;#._-"   # "_" and ";" too: OCR reads "Account No." as "Account No_" and "Fee:" as "Fee;"


def _label_pattern(label: str) -> re.Pattern[str]:
    return re.compile(r"\s*".join(re.escape(word) for word in label.split()), re.I)


# Longest labels first, so "to account" wins over "account".
_LABELS = [(field, _label_pattern(label)) for field, label in sorted(
    {(field, _TRAILING.sub("", label)) for field, labels in config.FIELD_LABELS.items()
     for label in labels}, key=lambda fl: (-len(fl[1]), fl[1]))]
_DIGIT = re.compile(r"\d")
_MONEY = re.compile(r"\d[\d,]*\.\d{2}(?!\d)|(?:usd|khr|\$|៛)\s*-?\d|\d\s*(?:usd|khr|៛|riel)", re.I)
# A number with at most a short sign or currency around it: "444,000 ៛", "$19.98", "-567.76 USD".
_AMOUNT = re.compile(r"[^\d]{0,4}\d[\d,]*(?:\.\d+)?\s*[^\d\s]{0,4}")
_DATE = re.compile(r"\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{4}-\d{2}-\d{2}|"
                   r"\d{1,2}\s+[a-z]{3,9}\.?,?\s+\d{4}|[a-z]{3,9}\.?\s+\d{1,2},?\s+\d{4}", re.I)
_TIME = re.compile(r"^\d{1,2}:\d{2}(:\d{2})?\s*(am|pm)?$", re.I)


def _label_of(text: str) -> tuple[str, str] | None:
    """(field, rest) when the text starts with a whole field label; rest is any text after it."""
    text = text.strip()
    for field, pattern in _LABELS:
        match = pattern.match(text)
        if not match:
            continue
        rest = text[match.end():]
        if not rest.strip(_SEPARATORS):
            return field, ""
        if rest[0] in _SEPARATORS:
            return field, rest.lstrip(_SEPARATORS).strip()
    return None


def alike(a: str, b: str) -> float:
    """How much two labels are the same, from 0 to 1. Only the letters count."""
    return SequenceMatcher(None, *(re.sub(r"[^a-z]", "", t.lower()) for t in (a, b))).ratio()


def _label_like(text: str) -> tuple[str, str] | None:
    """The field of a long label that OCR read with a wrong letter: "Transaction [D;" is "Transaction ID"."""
    if "#" in text and any(alike(text, label) == 1 for label in config.ROW_ONLY_LABELS):
        return None  # "Transaction #" is not the transaction ID
    size = len(re.sub(r"[^a-z]", "", text.lower()))
    near = [(alike(text, label), field) for field, labels in config.FIELD_LABELS.items() for label in labels
            if size >= 6 and abs(len(re.sub(r"[^a-z]", "", label)) - size) <= 2]
    score, field = max(near, default=(0, ""))
    return (field, "") if score >= 0.85 else None


def _mostly_numeric(text: str) -> bool:
    """At least 60% digits and number punctuation: values, not words or misread Khmer labels.

    The currency does not count. "5.00 USD" has more than 40% letters, so the big amount of ABA
    receipts below 10 USD used to be skipped.
    """
    chars = [c for c in re.sub(r"USD|KHR", "", text, flags=re.I) if not c.isspace()]
    numeric = sum(c.isdigit() or c in ",.-+:/" for c in chars)
    return bool(chars) and _DIGIT.search(text) is not None and numeric >= 0.6 * len(chars)


def _same_line(a: TextItem, b: TextItem) -> bool:
    overlap = min(a.box[3], b.box[3]) - max(a.box[1], b.box[1])
    return overlap >= 0.5 * min(a.height, b.height)


def _union(boxes: list[Box]) -> Box:
    return (min(b[0] for b in boxes), min(b[1] for b in boxes),
            max(b[2] for b in boxes), max(b[3] for b in boxes))


def _join_line(first: TextItem, pool: list[TextItem]) -> list[TextItem]:
    """`first` plus the items that continue it on the same line (small gaps only)."""
    parts = [first]
    for item in sorted((i for i in pool if i is not first and _same_line(first, i)
                        and i.box[0] >= first.box[2] - 0.3 * first.height), key=lambda i: i.box[0]):
        if item.box[0] - parts[-1].box[2] > 1.5 * first.height:
            break
        parts.append(item)
    return parts


def _find_labels(items: list[TextItem]) -> tuple[list[tuple[TextItem, str, str]], set[int]]:
    """Every label as (label item, field, value in the same item), and the indexes of label items.

    OCR sometimes splits a label into words ("From" + "account:", "Date" + "and" + "Time:"), so up
    to three words that touch on one line are tried together; the longest label wins. A value in
    the same item ("Trx ID: 1029") is kept only if it has a digit.
    """
    used: set[int] = set()
    labels: list[tuple[TextItem, str, str]] = []
    label_edge = 0.35 * max((i.box[2] for i in items), default=0)  # labels are printed at the left
    for i in sorted(range(len(items)), key=lambda k: (items[k].box[1], items[k].box[0])):
        if i in used:
            continue
        run = [i]
        while len(run) < 3:
            last = items[run[-1]]
            nxt = [k for k in range(len(items)) if k not in used and k not in run
                   and _same_line(last, items[k])
                   and -0.5 * last.height <= items[k].box[0] - last.box[2] <= last.height]
            if not nxt:
                break
            run.append(min(nxt, key=lambda k: items[k].box[0]))
        for n in range(len(run), 0, -1):
            parts = [items[k] for k in run[:n]]
            joined = parts[0] if n == 1 else TextItem(
                " ".join(p.text.strip() for p in parts), _union([p.box for p in parts]), min(p.confidence for p in parts))
            found = _label_of(joined.text) or (_label_like(joined.text) if joined.box[0] < label_edge else None)
            if found is None or (n > 1 and found[1]):  # joined words must be all label
                continue
            field, rest = found
            labels.append((joined, field, rest if _DIGIT.search(rest) or field in config.WORD_FIELDS else ""))
            used.update(run[:n])
            break
    return labels, used


def _words_right_of(label: TextItem, pool: list[TextItem], at_top: bool = False) -> list[TextItem]:
    """The name or bank printed to the right of a label. It needs at least two letters, or it is a Khmer name (see below)."""
    space = 0.2 * label.height if at_top else 2  # the box of a Khmer name is wide and can touch the label
    right = sorted((i for i in pool if _same_line(label, i) and i.box[0] >= label.box[2] - space),
                   key=lambda i: i.box[0])
    parts = _join_line(right[0], pool) if right else []
    letters = len(re.findall(r"[^\W\d_]", " ".join(p.text for p in parts)))
    khmer = any(_like_digits(p) for p in parts) or (at_top and _short_number(" ".join(p.text for p in parts)))
    return parts if letters >= 2 or khmer else []


def _like_digits(item: TextItem) -> bool:
    """Digits that OCR is not sure about: this is how it reads some names in Khmer."""
    return _mostly_numeric(item.text) and item.confidence < config.DIGIT_NAME_READABLE


def _short_number(text: str) -> bool:
    """A few digits in the place of the name at the top: OCR reads a Khmer name like this, also when it is sure."""
    return _mostly_numeric(text) and not re.search(r"[,.]", text) and len(_DIGIT.findall(text)) <= config.KHMER_NAME_DIGITS


def _value_near(label: TextItem, pool: list[TextItem]) -> list[TextItem]:
    """The value printed to the right of a label, or else just below it. Values contain a digit."""
    right = sorted((i for i in pool if _same_line(label, i) and i.box[0] >= label.box[2] - 2),
                   key=lambda i: i.box[0])
    below = sorted((i for i in pool if i.box[1] >= label.box[3] - 2
                    and i.box[1] - label.box[3] <= 2 * label.height
                    and abs(i.box[0] - label.box[0]) <= 3 * label.height),
                   key=lambda i: (i.box[1], abs(i.box[0] - label.box[0])))
    for start in right or below:
        parts = _join_line(start, pool)
        if any(_DIGIT.search(p.text) for p in parts):
            return parts
    return []


def lines_below(items: list[TextItem], top: int) -> list[list[TextItem]]:
    """The lines of an ACLEDA receipt between `top` and the footer, each from left to right."""
    lines: list[list[TextItem]] = []
    for item in sorted((i for i in items if i.box[1] >= top), key=lambda i: i.cy):
        line = next((ln for ln in lines if _same_line(ln[0], item)), None)
        if line is None:
            lines.append([item])
        else:
            line.append(item)
    footer = next((n for n, line in enumerate(lines)
                   if any(word in " ".join(i.text for i in line) for word in config.ACLEDA_FOOTER)), len(lines))
    return [sorted(line, key=lambda i: i.box[0]) for line in lines[:footer]]


def _rows_by_order(pool: list[TextItem], top: int,
                   orders: tuple[tuple[str, ...], ...]) -> dict[str, list[TextItem]]:
    """Values of a receipt whose labels cannot be read (ACLEDA in Khmer), taken by row.

    Rows are the lines between `top` and the footer: the first item is the label, the rest is the
    value. Used only when the number of rows fits one of the orders; otherwise nothing is returned.
    """
    rows = []
    for row in lines_below(pool, top):
        if len(row) == 1 and " " in row[0].text.strip():  # label and value read as one item
            value = row[0].text.split()[-1]
            row = [row[0], TextItem(value, _tail_box(row[0], value), row[0].confidence)]
        rows.append(row)
    if any(len(r) < 2 for r in rows):
        return {}
    fitting = [order for order in orders if len(order) == len(rows)]

    def is_account(text: str) -> bool:  # "010 111 222 (USD)", "097***222" or "010 111 222"
        return "(" in text or re.search(r"\d{3}[ *]+\d{3}", text) is not None

    def wrong(order: tuple[str, ...]) -> int:  # how many accounts and amounts are not in the right row
        texts = {name: " ".join(i.text for i in row[1:]) for name, row in zip(order, rows)}
        return sum(is_account(text) != name.endswith("account") for name, text in texts.items()
                   if name.endswith("account") or name in ("amount2", "debit"))

    order = min(fitting, key=wrong, default=())
    return {name: row[1:] for name, row in zip(order, rows)}


def _tail_box(item: TextItem, rest: str) -> Box:
    """Approximate box of the value part of a "Label: value" item."""
    x0, y0, x1, y1 = item.box
    share = len(rest) / max(1, len(item.text.strip()))
    return x1 - int((x1 - x0) * share), y0, x1, y1


def _hero_amount(items: list[TextItem]) -> TextItem | None:
    """The big amount at the top: the tallest amount, clearly taller than the other numbers.

    OCR boxes around Khmer text are tall. So the first amount from the top also counts when it is a
    little taller than the other amounts.
    """
    numbers = [i for i in items if _mostly_numeric(i.text)]
    bottom = max((i.box[3] for i in items), default=0)
    amounts = [i for i in numbers if (_MONEY.search(i.text) or _AMOUNT.fullmatch(i.text.strip()))
               and i.box[1] <= bottom / 2]  # not a logo at the bottom that was read as a number
    amounts = [i for i in amounts if _MONEY.search(i.text) or not _like_digits(i)] or amounts  # not a Khmer name
    if not amounts:
        return None
    biggest = max(amounts, key=lambda i: i.height)
    others = [i.height for i in numbers if i is not biggest]
    if others and biggest.height >= 1.3 * statistics.median(others):
        return biggest
    first = min(amounts, key=lambda i: i.box[1])
    rest = [i.height for i in numbers if i is not first and _MONEY.search(i.text)]
    return first if rest and first.height >= 1.15 * statistics.median(rest) else None


def _name_next_to(hero: TextItem, pool: list[TextItem], above: bool) -> list[TextItem]:
    """The line just above (ACLEDA) or below (ABA payments) the big amount, starting at the same place."""
    lines = [i for i in pool if abs(i.box[0] - hero.box[0]) <= hero.height
             and (above or not _mostly_numeric(i.text) or _like_digits(i) or _short_number(i.text))  # a Khmer name
             and 0 < (hero.cy - i.cy if above else i.cy - hero.cy) <= 2 * hero.height]
    return _join_line(min(lines, key=lambda i: abs(i.cy - hero.cy)), pool) if lines else []


def _loose_id(pool: list[TextItem], items: list[TextItem]) -> TextItem | None:
    """An ID in a row whose label could not be read. On some ABA receipts the first label is in Khmer."""
    width = max(i.box[2] for i in items)
    ids = [i for i in pool if re.fullmatch(r"\d{8,}", i.text.replace(" ", "")) and i.box[2] >= 0.9 * width]
    return min(ids, key=lambda i: i.box[1]) if ids else None


def unreadable_name(field: Field) -> bool:
    """Is this a name that OCR could not read, like a name in Khmer?"""
    if field.name == "name_top" and _short_number(field.text):
        return True
    strange = _mostly_numeric(field.text) or re.search(r"[\d{}\[\]|~^]", field.text)  # like "6u8u {s"
    limit = config.DIGIT_NAME_READABLE if strange else config.NAME_READABLE
    return field.name in ("name_top", "sender", "receiver") and field.confidence < limit


def find_circle(items: list[TextItem], fields: dict[str, Field]) -> str | None:
    """The letters in the circle to the left of the big amount (ABA), or None."""
    hero = fields.get("amount")
    if hero is None:
        return None
    x0, y0, _, y1 = hero.box
    near = [i for i in items if i.box[2] <= x0 and y0 - (y1 - y0) <= i.cy <= y1 + (y1 - y0)
            and i.height >= config.CIRCLE_SIZE * (y1 - y0) and re.fullmatch(r"[A-Za-z]{2}", i.text.strip())]
    return near[0].text.strip().upper() if len(near) == 1 else None


def find_fields(items: list[TextItem]) -> dict[str, Field]:
    """Find each field in config.FIELDS. Missing fields are left out of the result."""
    layout = detect_layout(items) if items else None
    labels, label_idx = _find_labels(items)
    right_edge = max((i.box[2] for i in items), default=0)
    pool = [item for idx, item in enumerate(items) if idx not in label_idx]
    fields: dict[str, Field] = {}

    def take(name: str, parts: list[TextItem]) -> None:
        text = " ".join(p.text.strip() for p in parts).lstrip(":").strip()  # Khmer rows: ":751 863"
        fields[name] = Field(name, text, _union([p.box for p in parts]), min(p.confidence for p in parts))
        for p in parts:
            if p in pool:
                pool.remove(p)

    def take_rest(name: str, label: TextItem, rest: str) -> None:
        """A value in the same item as its label ("Trx ID: 1029"). It can go on in the next item."""
        take(name, [TextItem(rest, _tail_box(label, rest), label.confidence), *_join_line(label, pool)[1:]])

    footer = min((i.box[1] for i in items if any(word in i.text.lower() for word in config.FOOTER_WORDS)), default=None)
    labels = [lb for lb in labels if footer is None or lb[0].box[1] < footer]  # "Bank (Cambodia) Plc" is not a row

    hero = _hero_amount(items)
    if hero is not None and hero in pool:
        take("amount", _join_line(hero, pool))

    person = ""  # the last "Receiver" or "Paid From" above the row
    for label_item, name, rest in sorted(labels, key=lambda lb: (lb[0].box[1], lb[0].box[0])):
        if layout == "ACLEDA" and name in ("from_account", "to_account"):
            # A payment with KHQR has the name in these rows. The number is below it, next to "Account No."
            value = " ".join(p.text for p in _words_right_of(label_item, pool))
            if value and len(_DIGIT.findall(value)) < 5:
                name = "sender" if name == "from_account" else "receiver"
        if name in ("sender", "receiver"):
            person = name
        if name == "amount" and "amount" in fields:
            name = "amount2"
        if name == "account":  # "Account No." without from / to: it belongs to the person above it
            name = {"sender": "from_account", "receiver": "to_account"}.get(person, "")
            if not name or name in fields:  # no person: receiver first, then payer
                name = "from_account" if "to_account" in fields else "to_account"
        if name == "trx_id" and "trx_id" in fields:
            name = "id2"
        if name in fields:
            continue
        if name in config.WORD_FIELDS:
            # Labels start at the left. This skips the word BANK in the ABA logo at the bottom.
            if name != "name_top" and label_item.box[0] > 0.3 * right_edge:
                continue
            if rest:
                take_rest(name, label_item, rest)
            elif parts := _words_right_of(label_item, pool, at_top=name == "name_top"):
                take(name, parts)
            continue
        if rest:
            take_rest(name, label_item, rest)
            continue
        parts = _value_near(label_item, pool)
        if parts:
            take(name, parts)

    if not labels:  # no label could be read: maybe an ACLEDA receipt in Khmer
        top = hero.box[3] if hero is not None else 0
        for name, parts in _rows_by_order(pool, top, config.KHMER_ACLEDA_ROWS).items():
            if name not in fields:
                take(name, parts)
                if name == "date":  # Khmer numerals: the box is right, the text is not readable
                    fields[name] = replace(fields[name], text=KHMER_DATE_TEXT)

    if "name_top" not in fields and hero is not None and layout in ("ABA", "ACLEDA"):
        if parts := _name_next_to(hero, pool, above=layout == "ACLEDA"):
            take("name_top", parts)
    if layout == "ABA" and hero is not None and "name_top" in fields:
        name = fields["name_top"]
        middle, high = (name.box[1] + name.box[3]) / 2, name.box[3] - name.box[1]
        below = [i for i in pool if abs(i.box[0] - hero.box[0]) <= 0.5 * hero.height and 0.5 * high < i.cy - middle <= 1.6 * high]
        if below:
            more = _join_line(min(below, key=lambda i: i.cy), pool)
            fields["name_top"] = replace(name, text=" ".join([name.text, *(p.text.strip() for p in more)]), two_lines=True)
            pool = [i for i in pool if i not in more]
    if layout == "ABA" and not {"trx_id", "id2"} <= set(fields):
        if loose := _loose_id(pool, items):
            take("id2" if "trx_id" in fields else "trx_id", [loose])
            if "id2" in fields and fields["id2"].box[1] < fields["trx_id"].box[1]:  # Trx. ID is above Reference #
                first, second = fields["id2"], fields["trx_id"]
                fields["trx_id"], fields["id2"] = replace(first, name="trx_id"), replace(second, name="id2")

    if "amount" not in fields:
        money = [i for i in pool if _MONEY.search(i.text)]
        if money:
            take("amount", [max(money, key=lambda i: i.height)])
    if "date" not in fields:
        dated = [i for i in pool if _DATE.search(i.text)]
        if dated:
            first = min(dated, key=lambda i: (i.box[1], i.box[0]))
            parts = [first] + [i for i in pool if i is not first and _same_line(first, i)
                               and i.box[0] >= first.box[2] and _TIME.match(i.text.strip())][:1]
            take("date", parts)

    return {name: fields[name] for name in config.FIELDS if name in fields}
