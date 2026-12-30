"""Load the trained model and score receipt fields (model v6).

- model_problem() -> why the model cannot be used yet (missing package or weights), or None
- build_model(in_ch) -> EfficientNet-B0 with `in_ch` input channels and one output
- load_model() -> rgb.pt (RGB only, 3 channels), ready to score
- score_fields(model, inputs) -> per field: the probability that it was edited
- decide(scores, receipt_cutoff) -> GENUINE / EDITED (cut-off: config.RECEIPT_CUTOFF)
Owner: Thy Sovanrina.

torch is imported inside the functions that need it, so the rest of the app and the tests work
without it.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import numpy as np

from core import config

GENUINE = "GENUINE"
EDITED = "EDITED"


class ModelError(Exception):
    """The model cannot be loaded or used."""


def model_problem(path: Path | None = None) -> str | None:
    """A plain-English reason the model cannot run yet, or None when it can."""
    path = path or config.RGB_WEIGHTS_PATH
    missing = [name for name in ("torch", "torchvision") if importlib.util.find_spec(name) is None]
    if missing:
        return (f"PyTorch is not installed ({', '.join(missing)} missing). "
                "Run `python -m pip install -r requirements.txt`.")
    if not path.exists():
        return ("The model file is not in the model folder yet. Copy `runs_v6/from_v5/best.pt` "
                f"from Google Drive as `{path.name}`.")
    return None


def build_model(in_ch: int = 3, dropout: float = 0.2) -> Any:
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


def load_model(path: Path | None = None) -> Any:
    """Build the RGB model and load its trained weights. Runs on CPU."""
    path = path or config.RGB_WEIGHTS_PATH
    problem = model_problem(path)
    if problem:
        raise ModelError(problem)
    import torch

    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as err:  # noqa: BLE001 - any load failure gets the same plain message
        raise ModelError(f"Could not read {path.name}: {err}") from err
    model = build_model(3)
    try:
        model.load_state_dict(_state_dict(checkpoint, path.name))
    except RuntimeError as err:
        raise ModelError(f"{path.name} does not match EfficientNet-B0 with 3 input channels "
                         f"and one output. Details: {err}") from err
    model.eval()
    return model


def score_fields(model: Any, inputs: dict[str, np.ndarray]) -> dict[str, float]:
    """Per field: sigmoid(model(RGB crop)), the probability that the field was edited.

    Each input is 6 x 128 x 512 (RGB then ELA). The v6 model reads the 3 RGB channels only.
    """
    import torch

    if not inputs:
        return {}
    names = list(inputs)
    x = torch.from_numpy(np.stack([inputs[name][:3] for name in names]).astype(np.float32))
    with torch.inference_mode():
        probs = torch.sigmoid(model(x).reshape(-1)).tolist()
    return dict(zip(names, probs))


def decide(scores: dict[str, float], receipt_cutoff: float) -> str:
    """EDITED if the highest field score is at or above the receipt cut-off, else GENUINE."""
    if not scores:
        raise ValueError("There are no field scores to decide on.")
    return EDITED if max(scores.values()) >= receipt_cutoff else GENUINE
