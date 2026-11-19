"""Find and read the fields on a receipt.

- ocr_problem() -> why OCR cannot run yet, or None
- load_reader() -> EasyOCR reader (slow to create: the page caches it)
- read_text(reader, image) -> every text item on the receipt with its box
- detect_layout(items) -> which of the 3 receipt layouts it is, or None
- find_fields(items) -> box and text for amount, second amount, date, accounts, transaction ID
Owner: Thy Sovanrina.

How fields are found:
- The amount is the big number at the top (or the first labelled amount); a second labelled
  amount becomes "amount2".
- Other fields: a label ("Trx ID:", "From account:") and the value to its right or below it.
  OCR sometimes splits a label into words ("From" + "account:"), so neighbouring words are joined.
  Every value the app reads contains a digit, so text without one is never taken as a value.
- ACLEDA receipts in Khmer have labels EasyOCR cannot read; their values are taken by row order.

find_fields only needs the text items, so it is tested without EasyOCR. Labels and layout words
live in core/config.py (FIELD_LABELS, LAYOUT_KEYWORDS, KHMER_ACLEDA_ROWS).
"""

from __future__ import annotations

import importlib.util
import re
import statistics
from dataclasses import dataclass, replace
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


def ocr_problem() -> str | None:
    """A plain-English reason OCR cannot run yet, or None when it can."""
    if importlib.util.find_spec("easyocr") is None:
        return "EasyOCR is not installed. Run `python -m pip install -r requirements.txt`."
    return None


def load_reader(gpu: bool = False) -> Any:
    """Create the EasyOCR reader (downloads its models on first use)."""
    import easyocr

    return easyocr.Reader(list(config.OCR_LANGUAGES), gpu=gpu, verbose=False)


def read_text(reader: Any, image: Image.Image) -> list[TextItem]:
    """Run OCR on the full receipt and return each text item with a straight box."""
    rgb = image if image.mode == "RGB" else image.convert("RGB")
    items = []
    for points, text, confidence in reader.readtext(np.asarray(rgb)):
        text = str(text).strip()
        if not text:
            continue
        xs = [float(p[0]) for p in points]
        ys = [float(p[1]) for p in points]
        box = (int(min(xs)), int(min(ys)), int(np.ceil(max(xs))), int(np.ceil(max(ys))))
        items.append(TextItem(text, box, float(confidence)))
    return items


# --- Layout ------------------------------------------------------------------------------------

def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def detect_layout(items: list[TextItem]) -> str | None:
    """The layout whose keywords appear most often, or None if none appear."""
    text = " ".join(_clean(i.text) for i in items)
    counts = {}
    for layout, words in config.LAYOUT_KEYWORDS.items():
        counts[layout] = sum(
            1 for w in words if re.search(rf"(?<![a-z0-9]){re.escape(w)}(?![a-z0-9])", text))
    best = max(counts, key=counts.get)
    return best if counts[best] > 0 else None


# --- Fields ------------------------------------------------------------------------------------

KHMER_DATE_TEXT = "Khmer date (not read)"

_TRAILING = re.compile(r"[\s:#._\-]+$")
_SEPARATORS = " \t:#._-"   # "_" too: OCR reads "Account No." as "Account No_"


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


def _mostly_numeric(text: str) -> bool:
    """At least 60% digits and number punctuation: values, not words or misread Khmer labels."""
    chars = [c for c in text if not c.isspace()]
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
                        and i.box[0] >= first.box[2] - 2), key=lambda i: i.box[0]):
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
                " ".join(p.text.strip() for p in parts), _union([p.box for p in parts]))
            found = _label_of(joined.text)
            if found is None or (n > 1 and found[1]):  # joined words must be all label
                continue
            field, rest = found
            labels.append((joined, field, rest if _DIGIT.search(rest) else ""))
            used.update(run[:n])
            break
    return labels, used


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


def _rows_by_order(pool: list[TextItem], top: int,
                   order: tuple[str | None, ...]) -> dict[str, list[TextItem]]:
    """Values of a receipt whose labels cannot be read (ACLEDA in Khmer), taken by row.

    Rows are the lines below `top`: the first item is the label, the rest is the value. Used only
    when the number of rows is exactly len(order); otherwise nothing is returned.
    """
    lines: list[list[TextItem]] = []
    for item in sorted((i for i in pool if i.box[1] >= top), key=lambda i: i.cy):
        line = next((ln for ln in lines if _same_line(ln[0], item)), None)
        if line is None:
            lines.append([item])
        else:
            line.append(item)
    rows = [sorted(ln, key=lambda i: i.box[0]) for ln in lines]
    if len(rows) != len(order) or any(len(r) < 2 for r in rows):
        return {}
    return {name: row[1:] for name, row in zip(order, rows) if name}


def _tail_box(item: TextItem, rest: str) -> Box:
    """Approximate box of the value part of a "Label: value" item."""
    x0, y0, x1, y1 = item.box
    share = len(rest) / max(1, len(item.text.strip()))
    return x1 - int((x1 - x0) * share), y0, x1, y1


def _hero_amount(items: list[TextItem]) -> TextItem | None:
    """The big amount at the top: the tallest amount, clearly taller than the other numbers."""
    numbers = [i for i in items if _mostly_numeric(i.text)]
    amounts = [i for i in numbers if _MONEY.search(i.text) or _AMOUNT.fullmatch(i.text.strip())]
    if not amounts:
        return None
    biggest = max(amounts, key=lambda i: i.height)
    others = [i.height for i in numbers if i is not biggest]
    return biggest if others and biggest.height >= 1.3 * statistics.median(others) else None


def find_fields(items: list[TextItem]) -> dict[str, Field]:
    """Find each field in config.FIELDS. Missing fields are left out of the result."""
    labels, label_idx = _find_labels(items)
    pool = [item for idx, item in enumerate(items) if idx not in label_idx]
    fields: dict[str, Field] = {}

    def take(name: str, parts: list[TextItem]) -> None:
        text = " ".join(p.text.strip() for p in parts).lstrip(":").strip()  # Khmer rows: ":751 863"
        fields[name] = Field(name, text, _union([p.box for p in parts]))
        for p in parts:
            if p in pool:
                pool.remove(p)

    hero = _hero_amount(items)
    if hero is not None and hero in pool:
        take("amount", _join_line(hero, pool))

    for label_item, name, rest in sorted(labels, key=lambda lb: (lb[0].box[1], lb[0].box[0])):
        if name == "amount" and "amount" in fields:
            name = "amount2"
        if name == "account":  # "Account No." without from / to: receiver first, then payer
            name = "from_account" if "to_account" in fields else "to_account"
        if name in fields:
            continue
        if rest:
            fields[name] = Field(name, rest, _tail_box(label_item, rest))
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
