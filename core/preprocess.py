"""ELA image and field cropping, the same way as in training.

- ela_image(image) -> ELA computed on the FULL image
- crop_field(image, ela, box) -> RGB and ELA crops resized to 128 x 512 without stretching
- to_input(rgb_crop, ela_crop) -> 6-channel normalised input (numpy, so no torch is needed here)
- prepare_fields(image, boxes) -> model input for every field box
Owner: Thy Sovanrina.

Every setting comes from core/config.py and must match make_dataset.py / common.py.
"""

from __future__ import annotations

import io

import numpy as np
from PIL import Image

from core import config

Box = tuple[int, int, int, int]  # x0, y0, x1, y1 in pixels, x1/y1 exclusive

_RESAMPLE = {
    "nearest": Image.Resampling.NEAREST,
    "bilinear": Image.Resampling.BILINEAR,
    "bicubic": Image.Resampling.BICUBIC,
    "lanczos": Image.Resampling.LANCZOS,
}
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


def field_padding(image_width: int) -> int:
    """Padding around a field box: 10 px at 1200 px wide, scaled to the image width."""
    return round(config.FIELD_PAD_PX * image_width / config.PAD_REF_WIDTH)


def padded_box(box: Box, image_size: tuple[int, int]) -> Box:
    """Grow a field box by the padding and keep it inside the image."""
    width, height = image_size
    pad = field_padding(width)
    x0, y0, x1, y1 = box
    return max(0, x0 - pad), max(0, y0 - pad), min(width, x1 + pad), min(height, y1 + pad)


def fit_crop(crop: Image.Image, fill: tuple[int, int, int]) -> Image.Image:
    """Resize a crop to fit 128 x 512 without stretching, and pad the rest with `fill`."""
    w, h = crop.size
    scale = min(config.CROP_W / w, config.CROP_H / h)
    new_w = min(config.CROP_W, max(1, round(w * scale)))
    new_h = min(config.CROP_H, max(1, round(h * scale)))
    resized = crop.resize((new_w, new_h), _RESAMPLE[config.CROP_RESAMPLE])
    canvas = Image.new("RGB", (config.CROP_W, config.CROP_H), fill)
    if config.CROP_ALIGN == "center":
        offset = ((config.CROP_W - new_w) // 2, (config.CROP_H - new_h) // 2)
    else:
        offset = (0, 0)
    canvas.paste(resized, offset)
    return canvas


def crop_field(image: Image.Image, ela: Image.Image, box: Box) -> tuple[Image.Image, Image.Image]:
    """Cut one field (box + padding) from the RGB and ELA images, each fitted to 128 x 512.

    RGB padding uses the crop's top-left corner colour; ELA padding is black.
    """
    rgb = to_rgb(image)
    if rgb.size != ela.size:
        raise ValueError("The ELA image must be the same size as the receipt image.")
    x0, y0, x1, y1 = padded_box(box, rgb.size)
    if x1 <= x0 or y1 <= y0:
        raise ValueError(f"Field box {box} is empty or outside the image.")
    rgb_crop = rgb.crop((x0, y0, x1, y1))
    ela_crop = ela.crop((x0, y0, x1, y1))
    corner = rgb_crop.getpixel((0, 0))
    return fit_crop(rgb_crop, corner), fit_crop(ela_crop, (0, 0, 0))


def _normalise(img: Image.Image) -> np.ndarray:
    arr = np.asarray(img, dtype=np.float32).transpose(2, 0, 1) / 255.0
    return (arr - _MEAN) / _STD


def to_input(rgb_crop: Image.Image, ela_crop: Image.Image) -> np.ndarray:
    """Stack RGB then ELA into a 6 x 128 x 512 float32 array, ImageNet-normalised per channel."""
    return np.concatenate([_normalise(rgb_crop), _normalise(ela_crop)], axis=0).astype(np.float32)


def prepare_fields(image: Image.Image, boxes: dict[str, Box]) -> dict[str, np.ndarray]:
    """Model input for every field box. ELA is computed once on the full image, before cropping."""
    ela = ela_image(image)
    return {name: to_input(*crop_field(image, ela, box)) for name, box in boxes.items()}
