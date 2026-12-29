"""ELA image and field cropping, the same way as in training (model v5).

- ela_image(image) -> ELA computed on the FULL image
- value_box(image, box, sign) -> the OCR box without the ":" in front of the value, and with the whole "-"
- ink_box(image, box) -> the OCR box tightened to the text (OCR boxes are loose)
- crop_box(image, box) -> the area cut out for the model: ink box + padding, inside the image
- fit(crop, fill) -> crop resized to 128 x 512 without stretching (same as make_data.py)
- crop_field(image, ela, box) -> RGB and ELA crops, each fitted to 128 x 512
- to_input(rgb_crop, ela_crop) -> 6-channel normalised input (numpy, so no torch is needed here)
- prepare_fields(image, boxes, margins) -> model input for every field box
Owner: Thy Sovanrina.

The v5 model reads the RGB channels only. The ELA channels are still made, the same way as in
training, so an RGB + ELA model can be used again.

crop_box() and fit() do the same as cut() and fit() in the v5 training code. ink_box() comes from
v4: v5 was trained on tight boxes, and ink_box() gives those. tests/test_preprocess.py checks them
against the training code, so do not change them without retraining. `margins` (left, top, right,
bottom, as parts of the padding) is only for the second look of core/pipeline.py: see config.SECOND_LOOK.
"""

from __future__ import annotations

import io

import numpy as np
from PIL import Image

from core import config

Box = tuple[int, int, int, int]  # x0, y0, x1, y1 in pixels, x1/y1 exclusive
Margins = tuple[float, float, float, float]  # left, top, right, bottom, as parts of the padding
NORMAL: Margins = (1, 1, 1, 1)

_MEAN = np.array(config.IMAGENET_MEAN, dtype=np.float32).reshape(3, 1, 1)
_STD = np.array(config.IMAGENET_STD, dtype=np.float32).reshape(3, 1, 1)


def to_rgb(image: Image.Image) -> Image.Image:
    """Return the image in RGB mode (drops an alpha channel)."""
    return image if image.mode == "RGB" else image.convert("RGB")


def ela_image(image: Image.Image, quality: int = config.ELA_QUALITY,
              scale: int = config.ELA_SCALE) -> Image.Image:
    """Error Level Analysis of the full image: |image - JPEG(image)| * scale, clipped to 0-255."""
    rgb = to_rgb(image)
    buffer = io.BytesIO()
    rgb.save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)
    with Image.open(buffer) as resaved:
        resaved_arr = np.asarray(resaved.convert("RGB"), dtype=np.int16)
    diff = np.abs(np.asarray(rgb, dtype=np.int16) - resaved_arr) * scale
    return Image.fromarray(np.clip(diff, 0, 255).astype(np.uint8))


def ink_box(image: Image.Image, box: tuple, pad: int = config.INK_PAD_PX,
            threshold: int = config.INK_THRESHOLD) -> tuple:
    """Shrink a loose OCR box to the text inside it.

    Looks `pad` px around the box; the background is the median of the border pixels, and ink is
    any pixel that differs from it by more than `threshold`. Returns the box unchanged if there
    is no ink or the area is too small.
    """
    x0, y0 = max(0, int(box[0]) - pad), max(0, int(box[1]) - pad)
    x1, y1 = min(image.width, int(box[2]) + pad + 1), min(image.height, int(box[3]) + pad + 1)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return box
    a = np.asarray(image.crop((x0, y0, x1, y1)).convert("L")).astype(np.int16)
    edge = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
    background = np.median(edge)
    ys, xs = np.where(np.abs(a - background) > threshold)
    if len(xs) == 0:
        return box
    return (x0 + int(xs.min()), y0 + int(ys.min()), x0 + int(xs.max()) + 1, y0 + int(ys.max()) + 1)


def value_box(image: Image.Image, box: Box, sign: bool = False) -> Box:
    """Move the left side of an OCR box to where the value starts in the training boxes.

    ACLEDA prints ": value" and OCR sometimes takes the ":" with it. The training boxes never have it inside.
    WING prints "- $8.50" and OCR often leaves the "-" out or cuts through it. The training boxes have all of
    it. So with `sign` (amounts) the box also takes the "-" to the left of the number.
    """
    x0, y0, x1, y1 = (int(v) for v in ink_box(image, box))
    height = y1 - y0
    start = max(0, x0 - int(1.2 * height)) if sign else x0  # how far to look to the left
    if height < 5 or x1 - start < 5:
        return box
    grey = np.asarray(image.crop((start, y0, x1, y1)).convert("L")).astype(np.int16)
    edge = np.concatenate([grey[0], grey[-1], grey[:, 0], grey[:, -1]])
    ink = np.abs(grey - np.median(edge)) > config.INK_THRESHOLD
    letters = _pieces(ink.any(axis=0))
    first = next((n for n, (_, end) in enumerate(letters) if start + end > x0), None)
    if first is None:
        return box

    def parts(n: int) -> list[int]:  # the heights of the parts of a letter: two dots for ":", one line for "-"
        return [b - a for a, b in _pieces(ink[:, letters[n][0]:letters[n][1]].any(axis=1))]

    left, right = letters[first]
    if len(parts(first)) == 2 and max(*parts(first), right - left) <= 0.3 * height and first + 1 < len(letters):
        return start + letters[first + 1][0], box[1], box[2], box[3]
    if not sign:
        return box
    if start + left < x0 and left > 0:  # OCR cut through the first letter
        x0 = start + left
    before = first - 1
    if (before >= 0 and letters[before][0] > 0 and left - letters[before][1] <= 0.6 * height
            and len(parts(before)) == 1 and parts(before)[0] <= 0.25 * height):
        x0 = start + letters[before][0]
    return min(x0, box[0]), box[1], box[2], box[3]


def _pieces(filled: np.ndarray) -> list[tuple[int, int]]:
    """(start, end) of every run of True values."""
    at = np.flatnonzero(filled)
    if not len(at):
        return []
    cuts = np.flatnonzero(np.diff(at) > 1)
    return [(int(a), int(b) + 1) for a, b in zip([at[0], *at[cuts + 1]], [*at[cuts], at[-1]])]


def field_padding(image_width: int) -> float:
    """Padding around a field box: 10 px at 1200 px wide, scaled to the image width (not rounded)."""
    return config.FIELD_PAD_PX * (image_width / config.PAD_REF_WIDTH)


def padded_box(box: tuple, image_size: tuple[int, int], margins: Margins = NORMAL) -> tuple[float, float, float, float]:
    """Grow a box by the padding and keep it inside the image."""
    width, height = image_size
    pad = field_padding(width)
    x0, y0, x1, y1 = box
    left, top, right, bottom = (pad * m for m in margins)
    return max(0, x0 - left), max(0, y0 - top), min(width, x1 + right), min(height, y1 + bottom)


def crop_box(image: Image.Image, box: tuple, margins: Margins = NORMAL) -> Box:
    """The area cut out for the model: ink box + padding, cut to whole pixels with int() as in v5."""
    x0, y0, x1, y1 = padded_box(ink_box(image, box), image.size, margins)
    return int(x0), int(y0), int(x1), int(y1)


def fit(crop: Image.Image, fill: tuple[int, int, int]) -> Image.Image:
    """Resize to fit 128 x 512 without stretching; paste at the left edge, centred vertically."""
    s = min(config.CROP_H / crop.height, config.CROP_W / crop.width)
    resized = crop.resize((max(1, int(crop.width * s)), max(1, int(crop.height * s))),
                          Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (config.CROP_W, config.CROP_H), fill)
    canvas.paste(resized, (0, (config.CROP_H - resized.height) // 2))
    return canvas


def crop_field(image: Image.Image, ela: Image.Image, box: tuple,
               margins: Margins = NORMAL) -> tuple[Image.Image, Image.Image]:
    """Cut one field from the RGB and ELA images, each fitted to 128 x 512.

    RGB padding uses the crop's pixel at (1, 1); ELA padding is black.
    """
    rgb = to_rgb(image)
    if rgb.size != ela.size:
        raise ValueError("The ELA image must be the same size as the receipt image.")
    area = crop_box(rgb, box, margins)
    if area[2] <= area[0] or area[3] <= area[1]:
        raise ValueError(f"Field box {box} is empty or outside the image.")
    rgb_crop, ela_crop = rgb.crop(area), ela.crop(area)
    fill = rgb_crop.getpixel((min(1, rgb_crop.width - 1), min(1, rgb_crop.height - 1)))
    return fit(rgb_crop, fill), fit(ela_crop, (0, 0, 0))


def _normalise(img: Image.Image) -> np.ndarray:
    arr = np.asarray(img, dtype=np.float32).transpose(2, 0, 1) / 255.0
    return (arr - _MEAN) / _STD


def to_input(rgb_crop: Image.Image, ela_crop: Image.Image) -> np.ndarray:
    """Stack RGB then ELA into a 6 x 128 x 512 float32 array, ImageNet-normalised per channel.

    An RGB + ELA model reads all 6 channels; the v5 model reads the first 3.
    """
    return np.concatenate([_normalise(rgb_crop), _normalise(ela_crop)], axis=0).astype(np.float32)


def prepare_fields(image: Image.Image, boxes: dict[str, Box], margins: Margins = NORMAL) -> dict[str, np.ndarray]:
    """Model input for every field box. ELA is computed once on the full image, before cropping."""
    ela = ela_image(image)
    return {name: to_input(*crop_field(image, ela, box, margins)) for name, box in boxes.items()}
