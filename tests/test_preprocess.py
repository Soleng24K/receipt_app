"""ELA and crops must use the same settings as training (see CLAUDE.md)."""

from __future__ import annotations

import io

import numpy as np
from PIL import Image, ImageDraw

from core import config, preprocess


def receipt_image(width: int = 600, height: int = 900) -> Image.Image:
    img = Image.new("RGB", (width, height), (250, 250, 248))
    draw = ImageDraw.Draw(img)
    draw.rectangle((0, 0, width, 40), fill=(62, 92, 118))
    for i in range(12):
        draw.rectangle((40, 60 + i * 60, 240 + (i * 37) % 300, 82 + i * 60), fill=(30, 35, 40))
    return img


def test_settings_match_training() -> None:
    assert config.ELA_QUALITY == 90
    assert config.ELA_SCALE == 20
    assert (config.CROP_H, config.CROP_W) == (128, 512)
    assert config.FIELD_PAD_PX == 10 and config.PAD_REF_WIDTH == 1200
    assert config.IMAGENET_MEAN == (0.485, 0.456, 0.406)
    assert config.IMAGENET_STD == (0.229, 0.224, 0.225)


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


def test_padding_scales_with_width() -> None:
    assert preprocess.field_padding(1200) == 10
    assert preprocess.field_padding(600) == 5
    assert preprocess.field_padding(2400) == 20


def test_padded_box_stays_inside_image() -> None:
    assert preprocess.padded_box((2, 3, 1195, 790), (1200, 800)) == (0, 0, 1200, 800)
    assert preprocess.padded_box((100, 100, 200, 120), (1200, 800)) == (90, 90, 210, 130)


def test_crop_keeps_aspect_ratio_and_pads_with_corner_colour_and_black() -> None:
    background = (12, 34, 56)
    img = Image.new("RGB", (1200, 800), background)
    ImageDraw.Draw(img).rectangle((100, 100, 399, 119), fill=(240, 240, 240))
    ela = preprocess.ela_image(img)
    rgb_crop, ela_crop = preprocess.crop_field(img, ela, (100, 100, 400, 120))
    assert rgb_crop.size == ela_crop.size == (512, 128)
    # Padded box is 320 x 40, so it fits as 512 x 64, centred: rows 0-31 and 96-127 are padding.
    rgb = np.asarray(rgb_crop)
    assert (rgb[0] == background).all() and (rgb[127] == background).all()
    assert (np.asarray(ela_crop)[0] == 0).all() and (np.asarray(ela_crop)[127] == 0).all()
    assert (rgb[64] != background).any()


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
