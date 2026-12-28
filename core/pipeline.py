"""Check one receipt from start to end. The Verify page calls verify_receipt().

1. OCR finds the layout and the fields             (core.ocr)
2. ELA on the full image, then crops of the scored fields (core.preprocess)
3. The model scores each field                       (core.detector)
4. Does the text agree with itself?                  (core.text_rules)
5. Look for an earlier check, then save this one     (core.db)

The result is EDITED when the model flags a value. When no value is flagged, but there is a warning, the
state is CHECK ("Please check"): a text rule has a problem, a value was not found, the layout is not known,
or the picture is too small for the model. The green result is only for receipts where every value of
config.MUST_FIND was found and nothing looks wrong.

The OCR reader and the scoring function are passed in, so tests can use stand-ins and the page
can cache the real ones. draw_field_boxes() makes the receipt preview.
"""

from __future__ import annotations

import io
from dataclasses import dataclass, replace
from dataclasses import field as dc_field
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont, UnidentifiedImageError

from core import config, db, detector, ocr, preprocess, text_rules

Box = tuple[int, int, int, int]
Scorer = Callable[[dict[str, np.ndarray]], dict[str, float]]


class ReceiptError(Exception):
    """The receipt cannot be checked. The message is shown to the user as is."""


@dataclass(frozen=True)
class FieldResult:
    name: str
    label: str
    text: str
    box: Box             # OCR box of the value
    score: float | None  # None for a field that is read but not scored


@dataclass(frozen=True)
class CheckResult:
    check_id: int
    layout: str | None
    fields: list[FieldResult]
    result: str
    max_score: float
    receipt_cutoff: float
    image_sha256: str
    duplicate: db.Duplicate | None
    rules: list[text_rules.Rule] = dc_field(default_factory=list)
    missing: list[str] = dc_field(default_factory=list)  # values that every receipt of this bank has
    unsure: list[str] = dc_field(default_factory=list)   # flagged, but it is a Khmer date or a small picture
    small: bool = False                                  # less wide than config.MIN_WIDTH

    @property
    def problems(self) -> list[text_rules.Rule]:
        """Text rules that found a problem."""
        return text_rules.problems(self.rules)

    @property
    def warnings(self) -> list[str]:
        """Why this is not a clear Genuine. Only names of rules and fields, so it can be saved."""
        return (["small picture"] if self.small else []) + ([] if self.layout else ["layout not known"]) + [
            r.name for r in self.problems] + [f"not found: {name}" for name in self.missing] + [
            f"not sure: {name}" for name in self.unsure]

    @property
    def state(self) -> str:
        """EDITED, CHECK or GENUINE: what the page shows."""
        return db.EDITED if self.result == detector.EDITED else db.CHECK if self.warnings else db.GENUINE

    @property
    def scored(self) -> list[FieldResult]:
        """Fields the model scored."""
        return [f for f in self.fields if f.score is not None]

    @property
    def flagged(self) -> list[FieldResult]:
        """Fields at or above the receipt cut-off (the ones that make it EDITED)."""
        return [f for f in self.scored if f.score >= self.receipt_cutoff and f.name not in self.unsure]

    def field(self, name: str) -> FieldResult | None:
        return next((f for f in self.fields if f.name == name), None)


def demo_receipts(folder: Path | None = None) -> list[Path]:
    """Synthetic demo receipts in data/demo/, sorted by name."""
    folder = folder or config.DEMO_DIR
    if not folder.is_dir():
        return []
    suffixes = {f".{t}" for t in config.IMAGE_TYPES}
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in suffixes)


def open_image(data: bytes) -> Image.Image:
    """Open uploaded bytes as an RGB image, or raise ReceiptError."""
    try:
        image = Image.open(io.BytesIO(data))
        image.load()
    except (UnidentifiedImageError, OSError) as err:
        raise ReceiptError("This file is not an image the app can open. "
                           "Upload a PNG or JPG screenshot of the receipt.") from err
    return preprocess.to_rgb(image)


def verify_receipt(data: bytes, *, reader: Any, scorer: Scorer, receipt_cutoff: float,
                   db_path: Path | None = None,
                   on_step: Callable[[str], None] | None = None) -> CheckResult:
    """Run the full check on one uploaded file and save it to the database."""
    step = on_step or (lambda _message: None)
    image = open_image(data)
    sha = db.image_sha256(data)

    step("Reading the receipt with OCR")
    items = ocr.read_text(reader, image)
    if not items:
        raise ReceiptError("No text was found on this image. "
                           "Upload a clear screenshot of the whole receipt.")
    layout = ocr.detect_layout(items)
    fields = ocr.find_fields(items)
    to_score = {name: f.box for name, f in fields.items() if name in config.SCORED_FIELDS}
    if not {"amount", "date", "from_account", "to_account"} & set(to_score):
        raise ReceiptError("The app could not find the amount, date or account numbers on this "
                           "receipt. Make sure this is a full screenshot from ABA, ACLEDA or WING.")
    count = f"{len(fields)} field{'s' if len(fields) != 1 else ''}"
    step(f"Found the {layout} layout and {count}" if layout else f"Found {count} (layout not recognised)")

    inputs = preprocess.prepare_fields(image, to_score)
    n = len(inputs)
    step(f"Scoring {n} field{'s' if n != 1 else ''} with the model")
    scores = scorer(inputs)
    # The model is often wrong on small pictures, and the app cannot read a Khmer date. So a flagged value is
    # "please check" there and not "edited".
    small = image.width < config.MIN_WIDTH
    unsure = [name for name, score in scores.items()
              if score >= receipt_cutoff and (small or fields[name].text == ocr.KHMER_DATE_TEXT)]
    sure = {name: score for name, score in scores.items() if name not in unsure}
    result = detector.decide(sure, receipt_cutoff) if sure else detector.GENUINE

    step("Comparing the text")
    rules = text_rules.check_text(layout, {name: f.text for name, f in fields.items()},
                                  ocr.find_circle(items, fields))
    missing = [name for name in config.MUST_FIND.get(layout or "", ())
               if name not in fields and not (name == "amount2" and "debit" in fields)]

    def text(name: str) -> str | None:
        found = fields.get(name)
        return found.text if found else None

    checked = CheckResult(
        check_id=0,
        layout=layout,
        fields=[FieldResult(name, config.FIELDS[name], f.text, f.box, scores.get(name))
                for name, f in fields.items()],
        result=result,
        max_score=max(scores.values()),
        receipt_cutoff=receipt_cutoff,
        image_sha256=sha,
        duplicate=db.find_duplicate(text("trx_id"), sha, path=db_path),
        rules=rules,
        missing=missing,
        unsure=unsure,
        small=small,
    )
    check_id = db.save_check(image_sha256=sha, trx_id=text("trx_id"), amount=text("amount"),
                             date_text=text("date"), bank_layout=layout, result=result,
                             field_scores=scores, warnings=checked.warnings, path=db_path)
    return replace(checked, check_id=check_id)


def _font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow older than 10.1
        return ImageFont.load_default()


def _tag_place(size: tuple[int, int], area: Box, others: list[Box], width: int, height: int,
               gap: int) -> tuple[int, int]:
    """Where to put a score tag: above, below, left or right of its box, the first place that covers no other value."""
    (w, h), (x0, y0, x1, y1) = size, area
    x, y = min(max(0, x1 - w), max(0, width - w)), (y0 + y1 - h) // 2
    above, below = (x, y0 - h - gap), (x, y1 + gap)
    for px, py in (above, below, (x0 - w - gap, y), (x1 + gap, y)):
        inside = px >= 0 and py >= 0 and px + w <= width and py + h <= height
        if inside and not any(px < b[2] and b[0] < px + w and py < b[3] and b[1] < py + h for b in others):
            return px, py
    return above if above[1] >= 0 else below


def draw_field_boxes(image: Image.Image, fields: list[FieldResult], cutoff: float,
                     unsure: Sequence[str] = ()) -> Image.Image:
    """Copy of the receipt with the area the model read for each scored field outlined.

    Fields at or above the cut-off get a red box and a score tag, or an orange one when their name is in
    `unsure`; the others a thin green box.
    """
    rgb = preprocess.to_rgb(image)
    scored = [f for f in fields if f.score is not None]
    areas = [preprocess.crop_box(rgb, f.box) for f in scored]  # from the clean image, before drawing
    out = rgb.copy()
    draw = ImageDraw.Draw(out)
    line = max(2, round(out.width / 360))
    font = _font(max(12, round(out.width / 30)))
    for f, (x0, y0, x1, y1) in zip(scored, areas):
        flagged = f.score >= cutoff
        colour = (config.BOX_UNSURE_RGB if f.name in unsure else config.BOX_FLAG_RGB) if flagged else config.BOX_OK_RGB
        draw.rectangle((x0, y0, x1, y1), outline=colour, width=line * (2 if flagged else 1))
        if not flagged:
            continue
        tag = f"{f.label} {f.score:.2f}"
        left, top, right, bottom = draw.textbbox((0, 0), tag, font=font)
        pad = 2 * line
        tag_w, tag_h = right - left + 2 * pad, bottom - top + 2 * pad
        others = [a for g, a in zip(scored, areas) if g is not f]
        tx, ty = _tag_place((tag_w, tag_h), (x0, y0, x1, y1), others, out.width, out.height, line)
        draw.rectangle((tx, ty, tx + tag_w, ty + tag_h), fill=colour)
        draw.text((tx + pad - left, ty + pad - top), tag, fill=(255, 255, 255), font=font)
    return out
