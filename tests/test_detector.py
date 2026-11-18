"""The model loads and returns one probability per field. Model tests need torch."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from core import detector


def test_decide_uses_the_highest_field_score() -> None:
    assert detector.decide({"amount": 0.91, "date": 0.1}, 0.42) == detector.EDITED
    assert detector.decide({"amount": 0.42}, 0.42) == detector.EDITED
    assert detector.decide({"amount": 0.41, "date": 0.2}, 0.42) == detector.GENUINE


def test_decide_needs_scores() -> None:
    with pytest.raises(ValueError):
        detector.decide({}, 0.42)


def test_model_problem_explains_what_is_missing(tmp_path: Path) -> None:
    problem = detector.model_problem(tmp_path / "best.pt")
    if importlib.util.find_spec("torch") is None:
        assert "PyTorch" in problem
    else:
        assert "best.pt" in problem


def test_network_takes_six_channels_and_gives_one_output() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    model = detector.build_model().eval()
    with torch.inference_mode():
        out = model(torch.zeros(2, 6, 128, 512))
    assert tuple(out.shape) == (2, 1)


def test_load_model_and_score(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    path = tmp_path / "best.pt"
    torch.save({"model": detector.build_model().state_dict(), "epoch": 3}, path)
    model = detector.load_model(path)
    scores = detector.score_fields(model, {"amount": np.zeros((6, 128, 512), np.float32),
                                           "date": np.ones((6, 128, 512), np.float32)})
    assert set(scores) == {"amount", "date"}
    assert all(0.0 <= p <= 1.0 for p in scores.values())
