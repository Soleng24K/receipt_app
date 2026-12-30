"""Groups: one row of a receipt is one group, a label and its value.

- find_groups(image, items, layout) -> every row from top to bottom, with a status
- layout_problems(items, groups, layout) -> rows that are missing or in another place, and a changed title
- new_values(groups, fields) -> values of rows that core/ocr.py did not find, so the model can score them too
- top_box(items, amount, groups, layout) -> the box of the group at the top (circle, name and big amount), for the preview

A bank always prints the same labels, in the same order and in the same letters (config.ROW_LABELS). So a row is
not right when
- its label is not on the receipts of this bank ("Vra" in the place of "Merchant ID"),
- the letters of its label are bigger or smaller than those of the other labels,
- a value has no label, or a label has no value.
A long "Purpose" (ACLEDA) goes on on a second line. That line is a group too, so the model scores it, but it needs no label.
The model cannot check the labels: it learned only values, and it calls every label edited.

EDITED needs two signs at the same time: a label that the bank does not print, in letters of another size.
One sign alone can also be a new layout that we do not know yet, so it is a PROBLEM ("please check").
"""

from __future__ import annotations

import re
import statistics
from dataclasses import dataclass, replace
from difflib import SequenceMatcher
from typing import Callable

import numpy as np
from PIL import Image

from core import config, ocr
from core.ocr import Box, Field, TextItem

OK, PROBLEM, EDITED, NOT_CHECKED = "ok", "problem", "edited", "not checked"


@dataclass(frozen=True)
class Group:
    """One row. `known` is the label of the bank that it looks like, `expected` the label that belongs here."""
    label: str
    value: str
    label_box: Box | None
    value_box: Box | None
    known: str = ""
    expected: str = ""
    status: str = OK
    message: str = ""  # what to tell the user when the row is not right
    second_line: bool = False  # the value of the row above goes on here
    confidence: float = 1.0    # how sure OCR was about the value

    @property
    def box(self) -> Box:
        return ocr._union([b for b in (self.label_box, self.value_box) if b])


def _letter_height(image: np.ndarray, box: Box) -> int:
    """Height of the first letter of a label, in pixels. It is a capital, so all labels have the same."""
    x0, y0, x1, y1 = box
    grey = image[max(0, y0 - 2):y1 + 2, max(0, x0 - 2):x1 + 2].mean(axis=2)
    edge = np.concatenate([grey[0], grey[-1], grey[:, 0], grey[:, -1]])
    ink = np.abs(grey - np.median(edge)) > 1.5 * config.INK_THRESHOLD
    cols = np.flatnonzero(ink.any(axis=0))
    if not len(cols):
        return 0
    gaps = np.flatnonzero(np.diff(cols) > 1)
    end = cols[gaps[0]] + 1 if len(gaps) else cols[-1] + 1
    rows = np.flatnonzero(ink[:, cols[0]:end].any(axis=1))
    return int(rows[-1] - rows[0] + 1)


def _rows(items: list[TextItem], labels: list[str]) -> list[tuple[list[TextItem], list[TextItem]]]:
    """(label items, value items) of every row. Empty when fewer than 3 labels can be read (labels in Khmer)."""
    hero = ocr._hero_amount(items)  # the letters in the ABA circle ("PV") are above the rows, and look like the label "APV"
    left = [i for i in items if i.box[0] < 0.3 * max(j.box[2] for j in items) and (hero is None or i.cy > hero.box[3])]
    sure = [i for i in left if max(ocr.alike(i.text, label) for label in labels) >= config.LABEL_ALIKE]
    if len(sure) < 3:
        return []
    edge, height = statistics.median(i.box[0] for i in sure), statistics.median(i.height for i in sure)
    column = sorted((i for i in left if abs(i.box[0] - edge) <= height), key=lambda i: i.cy)
    centres = [i.cy for i in column if i in sure]
    if len(centres) < 3:
        return []
    step = statistics.median(b - a for a, b in zip(centres, centres[1:]))
    column = [i for i in column if centres[0] - config.ROWS_ABOVE * step <= i.cy <= centres[-1] + 1.5 * step
              and not any(word in i.text.lower() for word in config.FOOTER_WORDS)]

    rows, used = [], set()
    for first in column:
        if first in used:
            continue
        label = [first]  # OCR can split a label: "From" + "account:"
        for item in sorted((i for i in items if ocr._same_line(first, i) and i.box[0] > first.box[0]),
                           key=lambda i: i.box[0]):
            if item.box[0] - label[-1].box[2] > 0.7 * first.height:
                break
            label.append(item)
        end, line = label[-1].box[2], first
        sign = next((i for i in column if i not in label and re.fullmatch(r"[#:;. ]+", i.text)
                     and 0 <= i.cy - first.cy <= 1.5 * first.height), None)
        if sign:  # a long label on two lines: "Transaction hash" and "#:". The value is next to both
            label.append(sign)
            line = replace(first, box=ocr._union([first.box, sign.box]))
        value = sorted((i for i in items if i not in label and ocr._same_line(line, i) and i.box[0] >= end - 2),
                       key=lambda i: i.box[0])
        rows.append((label, value))
        used.update(label + value)
    for n, (label, value) in enumerate(rows):
        if not value:  # a long value on two lines, with the label between them. The second line becomes a row of its own
            at = label[0]
            near = [i for i in items if i not in used and i.box[0] >= label[-1].box[2] and 0 < at.cy - i.cy <= 1.3 * at.height]
            if near:
                line = sorted((i for i in near if ocr._same_line(near[0], i)), key=lambda i: i.box[0])
                rows[n] = (label, line)
                used.update(line)
    top, bottom = column[0].box[1], column[-1].box[3]
    for item in sorted((i for i in items if i not in used and top <= i.cy <= bottom), key=lambda i: i.box[0]):
        if item not in used:  # a value on a line without a label
            line = [i for i in items if i not in used and ocr._same_line(item, i)]
            rows.append(([], line))
            used.update(line)
    return sorted(rows, key=lambda r: (r[0] or r[1])[0].cy)


def _expected(layouts: tuple[tuple[str, ...], ...], known: list[str], place: int) -> list[str]:
    """The labels that can belong in this row, worked out from the labels above and below it."""
    fits = [(layout, SequenceMatcher(None, known, layout, autojunk=False).get_matching_blocks()) for layout in layouts]
    best = max(sum(block.size for block in blocks) for _, blocks in fits)
    found = []
    for layout, blocks in fits:
        if sum(block.size for block in blocks) < best:
            continue
        pairs = [(b.a + n, b.b + n) for b in blocks for n in range(b.size)]
        above, start = max((p for p in pairs if p[0] < place), default=(-1, -1))
        end = min((p[1] for p in pairs if p[0] > place), default=len(layout))
        here = layout[start + 1:end]
        if place - above - 1 < len(here):
            found.append(here[place - above - 1])
    return found


def find_groups(image: Image.Image, items: list[TextItem], layout: str | None) -> list[Group]:
    """Every row of the receipt. Empty when the layout is not known or fewer than 3 labels can be read.

    The rows of ACLEDA receipts in Khmer are found too, but their labels are not checked: OCR cannot read them.
    """
    layouts = config.ROW_LABELS.get(layout or "", ())
    labels = sorted({label for rows in layouts for label in rows if label})
    if not items or not labels:
        return []

    def text(parts: list[TextItem]) -> str:
        return " ".join(p.text.strip() for p in parts)

    rows = _rows(items, labels)
    if not rows:
        return _khmer_groups(items, text) if layout == "ACLEDA" else []
    groups, sizes = [], []
    pixels = np.asarray(image.convert("RGB")).astype(np.int16)
    for label, value in rows:
        score, name = max((ocr.alike(text(label), known), known) for known in labels) if label else (0, "")
        groups.append(Group(text(label), text(value), ocr._union([i.box for i in label]) if label else None,
                            ocr._union([i.box for i in value]) if value else None,
                            known=name if score >= config.LABEL_ALIKE else "", confidence=min((i.confidence for i in value), default=1.0)))
        sizes.append((_letter_height(pixels, label[0].box) if label else 0, min((i.confidence for i in label), default=0)))
    usual = statistics.median([size for size, _ in sizes if size] or [0])
    centres = [(g.label_box[1] + g.label_box[3]) / 2 for g in groups if g.known]
    step = statistics.median([b - a for a, b in zip(centres, centres[1:])] or [0])
    for n in range(1, len(groups)):
        above, group = groups[n - 1], groups[n]
        if (above.known in config.TWO_LINE_LABELS and above.value_box and not group.label
                and abs(group.value_box[0] - above.value_box[0]) <= 0.5 * step
                and group.value_box[1] - above.value_box[1] < config.TWO_LINE_GAP * step):
            groups[n] = replace(group, second_line=True)
        if (above.label_box and above.value_box and not group.label  # the label is between the two lines
                and above.value_box[1] + above.value_box[3] < above.label_box[1] + above.label_box[3]
                < group.value_box[1] + group.value_box[3] and group.value_box[1] - above.value_box[1] < config.TWO_LINE_GAP * step):
            groups[n] = replace(group, second_line=True)
    sizes = [size for size, g in zip(sizes, groups) if not g.second_line]
    whole = [g for g in groups if not g.second_line]

    def check(place: int, group: Group) -> Group:
        size, sure = sizes[place]
        other_size = size > 0 and abs(size - usual) > max(1, config.LABEL_SIZE_DIFFERENCE * usual)
        name = group.label.rstrip(" :;")
        if group.known:
            if not group.value:
                return replace(group, status=PROBLEM, message=f'The label "{name}" has no value.')
            if other_size:
                return replace(group, status=PROBLEM,
                               message=f'The letters of the label "{name}" are not as big as the other labels.')
            return group
        here = _expected(layouts, [g.known for g in whole], place)
        if group.label and sure < config.LABEL_READABLE and "" in here:  # this layout has a label in Khmer here
            return replace(group, status=NOT_CHECKED)
        expected = next((label for label in here if label), "")
        should = f' It should be "{expected}".' if expected else ""
        if not group.label:
            return replace(group, expected=expected, status=PROBLEM, message=f'The value "{group.value}" has no label.{should}')
        if other_size and sure >= config.LABEL_READABLE:
            return replace(group, expected=expected, status=EDITED,
                           message=f'The label "{name}" was changed. {layout} does not print it, and its letters have '
                                   f"another size than the other labels.{should}")
        return replace(group, expected=expected, status=PROBLEM,
                       message=f'The app does not know the label "{name}" on {layout} receipts.{should}')

    return [g if g.second_line else check(whole.index(g), g) for g in groups]


def _khmer_groups(items: list[TextItem], text: Callable[[list[TextItem]], str]) -> list[Group]:
    """The rows of an ACLEDA receipt in Khmer: the lines between the big amount and the footer."""
    amount = ocr.find_fields(items).get("amount")
    rows = ocr.lines_below(items, amount.box[3]) if amount else []
    if len(rows) not in {len(order) for order in config.KHMER_ACLEDA_ROWS}:
        return []
    groups = []
    for row in rows:
        group = Group(text(row[:1]), text(row[1:]), row[0].box, ocr._union([i.box for i in row[1:]]) if row[1:] else None,
                      status=NOT_CHECKED)
        if row[0].confidence >= config.LABEL_READABLE_IN_KHMER and len(re.findall(r"[A-Za-z]", group.label)) >= 3:
            group = replace(group, status=PROBLEM, message=f'The label "{group.label}" is not in Khmer like the other labels.')
        groups.append(group)
    return groups


def layout_problems(items: list[TextItem], groups: list[Group], layout: str | None) -> list[str]:
    """What does not fit the layouts of this bank: a changed title, and rows that are missing or in another place."""
    if layout is None or not any(g.known for g in groups):
        return []
    found = []
    titles = config.TITLES.get(layout, ())
    top = [i.text for i in items if i.box[3] <= groups[0].box[1]]
    if titles and max((ocr.alike(text, title) for text in top for title in titles), default=0) < config.LABEL_ALIKE:
        found.append(f'The title at the top is not right. It should be "{titles[0]}".')

    known = [g.known for g in groups if not g.second_line]  # "" for a label in Khmer or a label that find_groups() already complains about
    layouts = config.ROW_LABELS[layout]
    if any(len(rows) == len(known) and all(k in ("", label) for k, label in zip(known, rows)) for rows in layouts):
        return found
    blocks = {rows: SequenceMatcher(None, known, rows, autojunk=False).get_matching_blocks() for rows in layouts}
    rows = max(layouts, key=lambda r: (sum(b.size for b in blocks[r]), -len(r)))
    here = {b.b + n for b in blocks[rows] for n in range(b.size)}
    expected = [g.expected for g in groups if g.expected]
    missing = [label for n, label in enumerate(rows) if n not in here and label and label not in expected]
    if missing:
        names = ", ".join(f'"{label}"' for label in missing)
        found.append(f"{'This row is' if len(missing) == 1 else 'These rows are'} missing or in another place: {names}.")
    return found


def new_values(groups: list[Group], fields: dict[str, Field]) -> dict[str, Field]:
    """Values of rows that are not in `fields` yet, named after the label that belongs in the row."""
    names = {"amount": ("amount2",), "trx_id": ("trx_id", "id2"), "account": ("to_account", "from_account")}
    found: dict[str, Field] = {}
    for group in groups:
        if not group.value_box or any(_inside(group.value_box, f.box) for f in fields.values()):
            continue
        known = group.known or group.expected
        label = (config.ROW_ONLY_LABELS[known], "") if known in config.ROW_ONLY_LABELS else ocr._label_of(known)
        possible = (*names.get(label[0], (label[0],)), "other") if label else ("other",)
        name = next((n for n in possible if n not in fields and n not in found), "other")
        found.setdefault(name, Field(name, group.value, group.value_box, group.confidence))
    return found


def top_box(items: list[TextItem], amount: Field | None, groups: list[Group], layout: str | None) -> Box | None:
    """The group at the top: the big amount and every line that is close to it, with the circle at the left."""
    if amount is None or not groups:
        return None
    box, near = amount.box, 0.8 * (amount.box[3] - amount.box[1])
    top = 0 if layout == "ACLEDA" else amount.box[1]  # only ACLEDA prints the name above the amount
    rest = [i.box for i in items if i.box[3] <= groups[0].box[1] and i.box[3] > top]
    while close := [b for b in rest if b[1] - box[3] <= near and box[1] - b[3] <= near]:
        box, rest = ocr._union([box, *close]), [b for b in rest if b not in close]
    return min(box[0], *(g.label_box[0] for g in groups if g.label_box)), box[1], box[2], box[3]


def _inside(value: Box, field: Box) -> bool:
    """Does the field box already hold (most of) this value?"""
    width = min(value[2], field[2]) - max(value[0], field[0])
    height = min(value[3], field[3]) - max(value[1], field[1])
    return width > 0 and height > 0 and width * height >= 0.5 * (value[2] - value[0]) * (value[3] - value[1])
