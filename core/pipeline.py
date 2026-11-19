"""Check one receipt from start to end. The Verify page calls verify_receipt().

1. OCR finds the layout and the fields             (core.ocr)
2. ELA on the full image, then crops of the scored fields (core.preprocess)
3. The two models score each field (average)       (core.detector)
4. Look for an earlier check, then save this one     (core.db)

Only config.SCORED_FIELDS are scored. Other fields (the transaction ID) are read but not scored.

The OCR reader and the scoring function are passed in, so tests can use stand-ins and the page
can cache the real ones. draw_field_boxes() makes the receipt preview.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image, ImageDraw, ImageFont, UnidentifiedImageError

from core import config, db, detector, ocr, preprocess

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

    @property
    def scored(self) -> list[FieldResult]:
        """Fields the model scored."""
        return [f for f in self.fields if f.score is not None]

    @property
    def flagged(self) -> list[FieldResult]:
        """Fields at or above the receipt cut-off (the ones that make it EDITED)."""
        return [f for f in self.scored if f.score >= self.receipt_cutoff]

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
    if not to_score:
        raise ReceiptError("The app could not find the amount, date or account numbers on this "
                           "receipt. Make sure this is a full screenshot from ABA, ACLEDA or WING.")
    count = f"{len(fields)} field{'s' if len(fields) != 1 else ''}"
    step(f"Found the {layout} layout and {count}" if layout else f"Found {count} (layout not recognised)")

    inputs = preprocess.prepare_fields(image, to_score)
    n = len(inputs)
    step(f"Scoring {n} field{'s' if n != 1 else ''} with the two models")
    scores = scorer(inputs)
    result = detector.decide(scores, receipt_cutoff)

    def text(name: str) -> str | None:
        found = fields.get(name)
        return found.text if found else None

    duplicate = db.find_duplicate(text("trx_id"), sha, path=db_path)
    check_id = db.save_check(image_sha256=sha, trx_id=text("trx_id"), amount=text("amount"),
                             date_text=text("date"), bank_layout=layout, result=result,
                             field_scores=scores, path=db_path)
    return CheckResult(
        check_id=check_id,
        layout=layout,
        fields=[FieldResult(name, config.FIELDS[name], f.text, f.box, scores.get(name))
                for name, f in fields.items()],
        result=result,
        max_score=max(scores.values()),
        receipt_cutoff=receipt_cutoff,
        image_sha256=sha,
        duplicate=duplicate,
    )


def _font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow older than 10.1
        return ImageFont.load_default()


def draw_field_boxes(image: Image.Image, fields: list[FieldResult], cutoff: float) -> Image.Image:
    """Copy of the receipt with the area the model read for each scored field outlined.

    Fields at or above the cut-off get a red box and a score tag; the others a thin green box.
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
        colour = config.BOX_FLAG_RGB if flagged else config.BOX_OK_RGB
        draw.rectangle((x0, y0, x1, y1), outline=colour, width=line * (2 if flagged else 1))
        if not flagged:
            continue
        tag = f"{f.label} {f.score:.2f}"
        left, top, right, bottom = draw.textbbox((0, 0), tag, font=font)
        pad = 2 * line
        tag_w, tag_h = right - left + 2 * pad, bottom - top + 2 * pad
        tx = min(max(0, x1 - tag_w), out.width - tag_w)
        ty = y0 - tag_h - line if y0 - tag_h - line >= 0 else y1 + line
        draw.rectangle((tx, ty, tx + tag_w, ty + tag_h), fill=colour)
        draw.text((tx + pad - left, ty + pad - top), tag, fill=(255, 255, 255), font=font)
    return out
