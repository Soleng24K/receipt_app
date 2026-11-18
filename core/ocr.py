"""Find and read the fields on a receipt.

- ocr_problem() -> why OCR cannot run yet, or None
- load_reader() -> EasyOCR reader (slow to create: the page caches it)
- read_text(reader, image) -> every text item on the receipt with its box
- detect_layout(items) -> which of the 3 receipt layouts it is, or None
- find_fields(items) -> box and text for amount, date, transaction ID, ...
Owner: Thy Sovanrina.

find_fields only needs the text items, so it is tested without EasyOCR. Labels and layout words
live in core/config.py (FIELD_LABELS, LAYOUT_KEYWORDS).
"""

from __future__ import annotations

import importlib.util
import re
import statistics
from dataclasses import dataclass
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
        return "EasyOCR is not installed. Run `pip install -r requirements.txt`."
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

_TRAILING = re.compile(r"[\s:#.\-]+$")
_SEPARATORS = " \t:#.-"


def _label_pattern(label: str) -> re.Pattern[str]:
    return re.compile(r"\s*".join(re.escape(word) for word in label.split()), re.I)


# Longest labels first, so "to account" wins over "to".
_LABELS = [(field, _label_pattern(label)) for field, label in sorted(
    {(field, _TRAILING.sub("", label)) for field, labels in config.FIELD_LABELS.items()
     for label in labels}, key=lambda fl: (-len(fl[1]), fl[1]))]
_MONEY = re.compile(r"\d[\d,]*\.\d{2}(?!\d)|(?:usd|khr|\$|៛)\s*-?\d|\d\s*(?:usd|khr|៛|riel)", re.I)
_DATE = re.compile(r"\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{4}-\d{2}-\d{2}|"
                   r"\d{1,2}\s+[a-z]{3,9}\.?,?\s+\d{4}|[a-z]{3,9}\.?\s+\d{1,2},?\s+\d{4}", re.I)
_TIME = re.compile(r"^\d{1,2}:\d{2}(:\d{2})?\s*(am|pm)?$", re.I)


def _label_of(item: TextItem) -> tuple[str, str] | None:
    """(field, rest) when the item starts with a field label; rest is any text after the label."""
    text = item.text.strip()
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


def _value_near(label: TextItem, pool: list[TextItem]) -> list[TextItem]:
    """The value printed to the right of a label, or else just below it."""
    right = [i for i in pool if _same_line(label, i) and i.box[0] >= label.box[2] - 2]
    if right:
        return _join_line(min(right, key=lambda i: i.box[0]), pool)
    below = [i for i in pool if i.box[1] >= label.box[3] - 2
             and i.box[1] - label.box[3] <= 2 * label.height
             and abs(i.box[0] - label.box[0]) <= 3 * label.height]
    if below:
        return _join_line(min(below, key=lambda i: (i.box[1], abs(i.box[0] - label.box[0]))), pool)
    return []


def _tail_box(item: TextItem, rest: str) -> Box:
    """Approximate box of the value part of a "Label: value" item."""
    x0, y0, x1, y1 = item.box
    share = len(rest) / max(1, len(item.text.strip()))
    return x1 - int((x1 - x0) * share), y0, x1, y1


def _hero_amount(items: list[TextItem]) -> TextItem | None:
    """The biggest money-looking text, when it is clearly larger than normal text."""
    money = [i for i in items if _MONEY.search(i.text)]
    if not money:
        return None
    biggest = max(money, key=lambda i: i.height)
    median = statistics.median(i.height for i in items)
    return biggest if biggest.height >= 1.3 * median else None


def find_fields(items: list[TextItem]) -> dict[str, Field]:
    """Find each field in config.FIELDS. Missing fields are left out of the result."""
    labels: dict[int, tuple[str, str]] = {}
    for idx, item in enumerate(items):
        found = _label_of(item)
        if found:
            labels[idx] = found
    pool = [item for idx, item in enumerate(items) if idx not in labels]
    fields: dict[str, Field] = {}

    def take(name: str, parts: list[TextItem]) -> None:
        fields[name] = Field(name, " ".join(p.text.strip() for p in parts), _union([p.box for p in parts]))
        for p in parts:
            if p in pool:
                pool.remove(p)

    hero = _hero_amount(items)
    if hero is not None and hero in pool:
        take("amount", _join_line(hero, pool))

    for idx in sorted(labels, key=lambda i: (items[i].box[1], items[i].box[0])):
        name, rest = labels[idx]
        if name in fields:
            continue
        label_item = items[idx]
        if rest:
            fields[name] = Field(name, rest, _tail_box(label_item, rest))
            continue
        parts = _value_near(label_item, pool)
        if parts:
            take(name, parts)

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
