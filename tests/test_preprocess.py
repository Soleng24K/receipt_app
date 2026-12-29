"""ELA and crops must match the v5 training code exactly (see CLAUDE.md)."""

from __future__ import annotations

import io

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from core import config, preprocess


# --- Copied from the training code. Do not edit: the app must give the same pixels. --------------
# train_fit() and train_crops() are fit() and cut(..., exact=True) from the v5 make_data.py.
# train_ink_box() is from v4: it turns a loose OCR box into the tight kind of box v5 was trained on.

def train_ink_box(img, b, pad=4):
    x0, y0 = max(0, int(b[0]) - pad), max(0, int(b[1]) - pad)
    x1, y1 = min(img.width, int(b[2]) + pad + 1), min(img.height, int(b[3]) + pad + 1)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return b
    a = np.asarray(img.crop((x0, y0, x1, y1)).convert("L")).astype(np.int16)
    edge = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
    bg = np.median(edge)
    ys, xs = np.where(np.abs(a - bg) > 40)
    if len(xs) == 0:
        return b
    return (x0 + xs.min(), y0 + ys.min(), x0 + xs.max() + 1, y0 + ys.max() + 1)


def train_fit(im, fill):
    s = min(128 / im.height, 512 / im.width)
    im = im.resize((max(1, int(im.width * s)), max(1, int(im.height * s))), Image.BILINEAR)
    canvas = Image.new("RGB", (512, 128), fill)
    canvas.paste(im, (0, (128 - im.height) // 2))
    return canvas


def train_crops(img, ela, box):
    """Ink box, then v5: padding, corners cut with int(), clamped to the image, crop RGB + ELA, fit()."""
    b = train_ink_box(img, box)
    pad = 10 * img.width / 1200
    area = (max(0, int(b[0] - pad)), max(0, int(b[1] - pad)),
            min(img.width, int(b[2] + pad)), min(img.height, int(b[3] + pad)))
    rgb_crop, ela_crop = img.crop(area), ela.crop(area)
    return train_fit(rgb_crop, rgb_crop.getpixel((1, 1))), train_fit(ela_crop, (0, 0, 0))


# --- Test images ---------------------------------------------------------------------------------

def receipt_image(width: int = 600, height: int = 900) -> Image.Image:
    img = Image.new("RGB", (width, height), (250, 250, 248))
    draw = ImageDraw.Draw(img)
    draw.rectangle((0, 0, width, 40), fill=(62, 92, 118))
    for i in range(12):
        draw.rectangle((40, 60 + i * 60, 240 + (i * 37) % 300, 82 + i * 60), fill=(30, 35, 40))
    return img


def text_receipt(width: int, height: int) -> tuple[Image.Image, list[tuple]]:
    """A receipt with real text, and loose OCR-like boxes around each piece of text."""
    img = Image.new("RGB", (width, height), (247, 248, 250))
    draw = ImageDraw.Draw(img)
    draw.rectangle((0, 0, width, height // 10), fill=(18, 62, 112))
    font = ImageFont.load_default(size=max(14, width // 28))
    big = ImageFont.load_default(size=max(24, width // 12))
    texts = [
        ((width * 0.06, height * 0.03), "Sample Bank", big, (255, 255, 255)),
        ((width * 0.20, height * 0.16), "-25.00 USD", big, (20, 24, 30)),
        ((width * 0.06, height * 0.32), "Trx. ID:", font, (110, 110, 120)),
        ((width * 0.52, height * 0.32), "102938475610", font, (20, 24, 30)),
        ((width * 0.06, height * 0.40), "From account:", font, (110, 110, 120)),
        ((width * 0.55, height * 0.40), "000 123 456", font, (20, 24, 30)),
        ((width * 0.06, height * 0.48), "Transaction date:", font, (110, 110, 120)),
        ((width * 0.48, height * 0.48), "17 Nov 2026 14:32", font, (20, 24, 30)),
        ((width * 0.70, height * 0.97), "edge", font, (20, 24, 30)),  # runs off the bottom
    ]
    boxes = []
    for i, ((x, y), text, f, colour) in enumerate(texts):
        draw.text((x, y), text, fill=colour, font=f)
        x0, y0, x1, y1 = draw.textbbox((x, y), text, font=f)
        loose = (3 + i) % 9 + 2  # OCR boxes are a few pixels too big, by different amounts
        boxes.append((int(x0) - loose, int(y0) - loose + 1, int(np.ceil(x1)) + loose, int(np.ceil(y1)) + loose))
    boxes.append((int(width * 0.3), int(height * 0.7), int(width * 0.6), int(height * 0.74)))  # no ink
    boxes.append((width - 40, 5, width + 30, 60))  # past the right edge
    return img, boxes


# --- Tests ---------------------------------------------------------------------------------------

def test_settings_match_training() -> None:
    assert config.ELA_QUALITY == 90
    assert config.ELA_SCALE == 20
    assert config.INK_PAD_PX == 4 and config.INK_THRESHOLD == 40
    assert (config.CROP_H, config.CROP_W) == (128, 512)
    assert config.FIELD_PAD_PX == 10 and config.PAD_REF_WIDTH == 1200
    assert config.IMAGENET_MEAN == (0.485, 0.456, 0.406)
    assert config.IMAGENET_STD == (0.229, 0.224, 0.225)


@pytest.mark.parametrize("size", [(1179, 1600), (720, 1280), (1200, 900)])
def test_crops_match_the_training_code(size: tuple[int, int]) -> None:
    img, boxes = text_receipt(*size)
    ela = preprocess.ela_image(img)
    for box in boxes:
        got_rgb, got_ela = preprocess.crop_field(img, ela, box)
        want_rgb, want_ela = train_crops(img, ela, box)
        assert np.array_equal(np.asarray(got_rgb), np.asarray(want_rgb)), box
        assert np.array_equal(np.asarray(got_ela), np.asarray(want_ela)), box


def test_ink_box_matches_the_training_code() -> None:
    img, boxes = text_receipt(1179, 1600)
    for box in boxes:
        assert tuple(map(int, preprocess.ink_box(img, box))) == tuple(map(int, train_ink_box(img, box)))


def test_ink_box_tightens_to_the_text() -> None:
    img = Image.new("RGB", (400, 200), (255, 255, 255))
    ImageDraw.Draw(img).rectangle((100, 50, 199, 69), fill=(0, 0, 0))  # ink: x 100-199, y 50-69
    assert preprocess.ink_box(img, (90, 45, 215, 80)) == (100, 50, 200, 70)


def test_ink_box_without_ink_keeps_the_box() -> None:
    img = Image.new("RGB", (400, 200), (255, 255, 255))
    assert preprocess.ink_box(img, (90, 45, 215, 80)) == (90, 45, 215, 80)


def test_ela_matches_manual_computation() -> None:
    img = receipt_image()
    buffer = io.BytesIO()
    img.save(buffer, "JPEG", quality=90)
    buffer.seek(0)
    resaved = np.asarray(Image.open(buffer).convert("RGB"), dtype=np.int16)
    expected = np.clip(np.abs(np.asarray(img, dtype=np.int16) - resaved) * 20, 0, 255).astype(np.uint8)
    assert np.array_equal(np.asarray(preprocess.ela_image(img)), expected)


def test_ela_drops_alpha_and_keeps_size() -> None:
    img = receipt_image(300, 200).convert("RGBA")
    ela = preprocess.ela_image(img)
    assert ela.mode == "RGB" and ela.size == (300, 200)


def test_padding_scales_with_width_and_is_not_rounded() -> None:
    assert preprocess.field_padding(1200) == 10
    assert preprocess.field_padding(600) == 5
    assert preprocess.field_padding(1000) == pytest.approx(25 / 3)


def test_second_look_cuts_with_other_margins_that_the_model_knows() -> None:
    assert len(set(config.SECOND_LOOK)) == 4 and (1, 1, 1, 1) not in config.SECOND_LOOK
    assert all(0.5 <= m <= 1.7 for margins in config.SECOND_LOOK for m in margins)  # the range in the training code
    img, boxes = text_receipt(1200, 900)
    x0, y0, x1, y1 = preprocess.ink_box(img, boxes[0])  # the normal padding is 10 px here
    assert preprocess.crop_box(img, boxes[0]) == (x0 - 10, y0 - 10, x1 + 10, y1 + 10)
    assert preprocess.crop_box(img, boxes[0], (0.6, 1.6, 1.0, 0.5)) == (x0 - 6, y0 - 16, x1 + 10, y1 + 5)
    normal = preprocess.prepare_fields(img, {"amount": boxes[0]})["amount"]
    assert np.array_equal(normal, preprocess.prepare_fields(img, {"amount": boxes[0]}, (1, 1, 1, 1))["amount"])
    assert not np.array_equal(normal, preprocess.prepare_fields(img, {"amount": boxes[0]}, config.SECOND_LOOK[0])["amount"])


def test_padded_box_stays_inside_image() -> None:
    assert preprocess.padded_box((2, 3, 1195, 790), (1200, 800)) == (0, 0, 1200, 800)
    assert preprocess.padded_box((100, 100, 200, 120), (1200, 800)) == (90, 90, 210, 130)


def test_crop_keeps_aspect_ratio_and_pads_with_pixel_colour_and_black() -> None:
    background = (12, 34, 56)
    img = Image.new("RGB", (1200, 800), background)
    ImageDraw.Draw(img).rectangle((100, 100, 399, 119), fill=(240, 240, 240))
    ela = preprocess.ela_image(img)
    rgb_crop, ela_crop = preprocess.crop_field(img, ela, (100, 100, 400, 120))
    assert rgb_crop.size == ela_crop.size == (512, 128)
    # Padded box is 320 x 40, so it fits as 512 x 64, centred vertically: rows 0-31 and 96-127 are padding.
    rgb = np.asarray(rgb_crop)
    assert (rgb[0] == background).all() and (rgb[127] == background).all()
    assert (np.asarray(ela_crop)[0] == 0).all() and (np.asarray(ela_crop)[127] == 0).all()
    assert (rgb[64] != background).any()


def test_short_crop_sits_at_the_left_edge() -> None:
    white = (255, 255, 255)
    img = Image.new("RGB", (1200, 800), white)
    ImageDraw.Draw(img).rectangle((100, 100, 139, 139), fill=(0, 0, 0))
    ela = preprocess.ela_image(img)
    rgb_crop, ela_crop = preprocess.crop_field(img, ela, (100, 100, 140, 140))
    rgb, ela_arr = np.asarray(rgb_crop), np.asarray(ela_crop)
    assert (rgb[64, 40:90] < 50).all()               # the black square is on the left
    assert (rgb[:, 200:] == white).all()             # the right side is padding
    assert (ela_arr[:, 200:] == 0).all()


def test_input_is_six_channels_rgb_then_ela_normalised() -> None:
    white = Image.new("RGB", (512, 128), (255, 255, 255))
    black = Image.new("RGB", (512, 128), (0, 0, 0))
    x = preprocess.to_input(white, black)
    assert x.shape == (6, 128, 512) and x.dtype == np.float32
    for c in range(3):
        mean, std = config.IMAGENET_MEAN[c], config.IMAGENET_STD[c]
        assert np.allclose(x[c], (1 - mean) / std, atol=1e-5)
        assert np.allclose(x[3 + c], (0 - mean) / std, atol=1e-5)


def test_ela_is_computed_on_full_image_before_cropping() -> None:
    img = receipt_image()
    box = (40, 60, 240, 82)
    got = preprocess.prepare_fields(img, {"amount": box})["amount"]
    full_ela = preprocess.ela_image(img)
    expected = preprocess.to_input(*preprocess.crop_field(img, full_ela, box))
    assert np.array_equal(got, expected)


def test_value_starts_after_the_colon_and_with_the_whole_minus() -> None:
    """Like the training boxes: the ":" of ACLEDA is never inside, and a WING amount starts with the whole "-"."""
    img = Image.new("RGB", (900, 200), "white")
    draw, font = ImageDraw.Draw(img), ImageFont.load_default(size=32)

    def write(x: int, y: int, text: str) -> tuple:
        draw.text((x, y), text, fill=(40, 40, 40), font=font)
        return tuple(int(v) for v in draw.textbbox((x, y), text, font=font))

    colon, number = write(300, 20, ":"), write(325, 20, "102938")
    minus, amount = write(300, 100, "-"), write(324, 100, "$8.50")
    with_colon = (colon[0] - 2, number[1], number[2], number[3])
    assert preprocess.crop_box(img, preprocess.value_box(img, with_colon)) == preprocess.crop_box(img, number)
    whole = (minus[0], amount[1], amount[2], amount[3])
    for x0 in (minus[0] + (minus[2] - minus[0]) // 2, amount[0]):  # OCR cuts through the "-", or leaves it out
        cut = (x0, amount[1], amount[2], amount[3])
        assert preprocess.crop_box(img, preprocess.value_box(img, cut, sign=True)) == preprocess.crop_box(img, whole)
        assert preprocess.value_box(img, cut) == cut  # only amounts have a sign
    assert preprocess.value_box(img, number, sign=True) == number  # the ":" is not a sign
