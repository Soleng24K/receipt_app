"""Load the trained model and score receipt fields.

- model_problem() -> why the model cannot be used yet (missing package or weights), or None
- load_model() -> EfficientNet-B0 with 6 input channels, weights from model/best.pt
- score_fields(model, inputs) -> probability "edited" for each field
- decide(scores, receipt_cutoff) -> GENUINE / EDITED (cut-off comes from model/metrics.json)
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


def model_problem(weights_path: Path | None = None) -> str | None:
    """A plain-English reason the model cannot run yet, or None when it can."""
    weights_path = weights_path or config.WEIGHTS_PATH
    missing = [name for name in ("torch", "torchvision") if importlib.util.find_spec(name) is None]
    if missing:
        return (f"PyTorch is not installed ({', '.join(missing)} missing). "
                "Run `pip install -r requirements.txt`.")
    if not weights_path.exists():
        return (f"The model weights ({weights_path.name}) are not in the model folder yet. "
                "Copy them from Google Drive (runs_final/both/).")
    return None


def build_model() -> Any:
    """torchvision EfficientNet-B0 with a 6-channel first conv and one output."""
    import torch.nn as nn
    from torchvision.models import efficientnet_b0

    model = efficientnet_b0(weights=None)
    first = model.features[0][0]
    model.features[0][0] = nn.Conv2d(6, first.out_channels, kernel_size=first.kernel_size,
                                     stride=first.stride, padding=first.padding, bias=False)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, 1)
    return model


def _state_dict(checkpoint: Any) -> dict[str, Any]:
    """Accept a bare state_dict or a training checkpoint that wraps one."""
    if isinstance(checkpoint, dict):
        for key in ("model_state_dict", "state_dict", "model"):
            if isinstance(checkpoint.get(key), dict):
                checkpoint = checkpoint[key]
                break
    if not isinstance(checkpoint, dict):
        raise ModelError("best.pt does not contain model weights (a state_dict).")
    return {str(k).removeprefix("module."): v for k, v in checkpoint.items()}


def load_model(weights_path: Path | None = None) -> Any:
    """Build the network and load the trained weights. Runs on CPU."""
    weights_path = weights_path or config.WEIGHTS_PATH
    problem = model_problem(weights_path)
    if problem:
        raise ModelError(problem)
    import torch
    import torch.nn as nn

    try:
        checkpoint = torch.load(weights_path, map_location="cpu", weights_only=True)
    except Exception as err:  # noqa: BLE001 - any load failure gets the same plain message
        raise ModelError(f"Could not read {weights_path.name}: {err}") from err
    state = _state_dict(checkpoint)
    model = build_model()
    if "classifier.weight" in state:  # trained with a plain Linear head instead of Dropout + Linear
        model.classifier = nn.Linear(model.classifier[-1].in_features, 1)
    try:
        model.load_state_dict(state)
    except RuntimeError as err:
        raise ModelError("best.pt does not match EfficientNet-B0 with 6 input channels and one "
                         f"output. Details: {err}") from err
    model.eval()
    return model


def score_fields(model: Any, inputs: dict[str, np.ndarray]) -> dict[str, float]:
    """Probability that each field was edited (sigmoid of the model output)."""
    import torch

    if not inputs:
        return {}
    names = list(inputs)
    batch = torch.from_numpy(np.stack([inputs[name] for name in names]).astype(np.float32))
    with torch.inference_mode():
        probs = torch.sigmoid(model(batch).reshape(-1)).tolist()
    return {name: float(p) for name, p in zip(names, probs)}


def decide(scores: dict[str, float], receipt_cutoff: float) -> str:
    """EDITED if the highest field score is at or above the receipt cut-off, else GENUINE."""
    if not scores:
        raise ValueError("There are no field scores to decide on.")
    return EDITED if max(scores.values()) >= receipt_cutoff else GENUINE
