"""Load the two trained models and score receipt fields (model v4).

- model_problem() -> why the models cannot be used yet (missing package or weights), or None
- build_model(in_ch) -> EfficientNet-B0 with `in_ch` input channels and one output
- load_models() -> both.pt (RGB + ELA, 6 channels) and rgb.pt (RGB only, 3 channels)
- score_fields(models, inputs) -> per field: the average of the two models' probabilities
- decide(scores, receipt_cutoff) -> GENUINE / EDITED (cut-off: config.RECEIPT_CUTOFF)
Owner: Thy Sovanrina.

torch is imported inside the functions that need it, so the rest of the app and the tests work
without it.
"""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from core import config

GENUINE = "GENUINE"
EDITED = "EDITED"


class ModelError(Exception):
    """The models cannot be loaded or used."""


@dataclass(frozen=True)
class Models:
    """The two v4 models. Their field scores are averaged."""
    both: Any  # 6 channels: RGB + ELA
    rgb: Any   # 3 channels: RGB only


def model_problem(both_path: Path | None = None, rgb_path: Path | None = None) -> str | None:
    """A plain-English reason the models cannot run yet, or None when they can."""
    both_path = both_path or config.BOTH_WEIGHTS_PATH
    rgb_path = rgb_path or config.RGB_WEIGHTS_PATH
    missing = [name for name in ("torch", "torchvision") if importlib.util.find_spec(name) is None]
    if missing:
        return (f"PyTorch is not installed ({', '.join(missing)} missing). "
                "Run `python -m pip install -r requirements.txt`.")
    sources = [(both_path, "runs_v4/both/best.pt"), (rgb_path, "runs_v4/rgb/best.pt")]
    absent = [f"`{source}` as `{path.name}`" for path, source in sources if not path.exists()]
    if absent:
        return ("The model files are not in the model folder yet. Copy them from Google Drive: "
                + " and ".join(absent) + ".")
    return None


def build_model(in_ch: int, dropout: float = 0.2) -> Any:
    """EfficientNet-B0 as in training: a new first conv only when in_ch != 3, Dropout + Linear(1)."""
    import torch.nn as nn
    from torchvision.models import efficientnet_b0

    model = efficientnet_b0(weights=None)
    old = model.features[0][0]
    if in_ch != 3:
        model.features[0][0] = nn.Conv2d(in_ch, old.out_channels, old.kernel_size, old.stride,
                                         old.padding, bias=False)
    model.classifier[0] = nn.Dropout(p=dropout)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, 1)
    return model


def _state_dict(checkpoint: Any, name: str) -> dict[str, Any]:
    """Accept a bare state_dict or a training checkpoint that wraps one."""
    if isinstance(checkpoint, dict):
        for key in ("model_state_dict", "state_dict", "model"):
            if isinstance(checkpoint.get(key), dict):
                checkpoint = checkpoint[key]
                break
    if not isinstance(checkpoint, dict):
        raise ModelError(f"{name} does not contain model weights (a state_dict).")
    return {str(k).removeprefix("module."): v for k, v in checkpoint.items()}


def load_model(path: Path, in_ch: int) -> Any:
    """Build one network and load its trained weights. Runs on CPU."""
    import torch

    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as err:  # noqa: BLE001 - any load failure gets the same plain message
        raise ModelError(f"Could not read {path.name}: {err}") from err
    model = build_model(in_ch)
    try:
        model.load_state_dict(_state_dict(checkpoint, path.name))
    except RuntimeError as err:
        raise ModelError(f"{path.name} does not match EfficientNet-B0 with {in_ch} input channels "
                         f"and one output. Details: {err}") from err
    model.eval()
    return model


def load_models(both_path: Path | None = None, rgb_path: Path | None = None) -> Models:
    """Load both.pt (6 channels) and rgb.pt (3 channels)."""
    both_path = both_path or config.BOTH_WEIGHTS_PATH
    rgb_path = rgb_path or config.RGB_WEIGHTS_PATH
    problem = model_problem(both_path, rgb_path)
    if problem:
        raise ModelError(problem)
    return Models(both=load_model(both_path, 6), rgb=load_model(rgb_path, 3))


def score_fields(models: Models, inputs: dict[str, np.ndarray]) -> dict[str, float]:
    """Per field: (sigmoid(both(RGB + ELA)) + sigmoid(rgb(RGB))) / 2.

    Each input is 6 x 128 x 512 (RGB then ELA); the RGB-only model gets the first 3 channels.
    """
    import torch

    if not inputs:
        return {}
    names = list(inputs)
    x6 = torch.from_numpy(np.stack([inputs[name] for name in names]).astype(np.float32))
    x3 = x6[:, :3].contiguous()
    with torch.inference_mode():
        p_both = torch.sigmoid(models.both(x6).reshape(-1))
        p_rgb = torch.sigmoid(models.rgb(x3).reshape(-1))
    probs = ((p_both + p_rgb) / 2).tolist()
    return {name: float(p) for name, p in zip(names, probs)}


def decide(scores: dict[str, float], receipt_cutoff: float) -> str:
    """EDITED if the highest field score is at or above the receipt cut-off, else GENUINE."""
    if not scores:
        raise ValueError("There are no field scores to decide on.")
    return EDITED if max(scores.values()) >= receipt_cutoff else GENUINE
