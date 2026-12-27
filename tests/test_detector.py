"""The v5 model loads and scores each field from its RGB crop. Model tests need torch."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from core import config, detector


def test_decide_uses_the_highest_field_score() -> None:
    assert detector.decide({"amount": 0.91, "date": 0.1}, 0.36) == detector.EDITED
    assert detector.decide({"amount": 0.36}, 0.36) == detector.EDITED
    assert detector.decide({"amount": 0.35, "date": 0.2}, 0.36) == detector.GENUINE


def test_decide_needs_scores() -> None:
    with pytest.raises(ValueError):
        detector.decide({}, 0.36)


def test_receipt_cutoff_is_the_one_chosen_with_the_v5_model() -> None:
    assert config.RECEIPT_CUTOFF == 0.36


def test_model_problem_names_the_missing_file(tmp_path: Path) -> None:
    path = tmp_path / "rgb.pt"
    if importlib.util.find_spec("torch") is None:
        assert "PyTorch" in detector.model_problem(path)
        return
    assert "rgb.pt" in detector.model_problem(path)
    with pytest.raises(detector.ModelError, match="rgb.pt"):
        detector.load_model(path)
    path.write_bytes(b"x")
    assert detector.model_problem(path) is None


def test_networks_match_the_training_architecture() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    six, three = detector.build_model(6).eval(), detector.build_model(3).eval()
    assert six.features[0][0].in_channels == 6 and three.features[0][0].in_channels == 3
    assert "classifier.1.weight" in six.state_dict()
    with torch.inference_mode():
        assert tuple(six(torch.zeros(2, 6, 128, 512)).shape) == (2, 1)
        assert tuple(three(torch.zeros(2, 3, 128, 512)).shape) == (2, 1)


def test_field_score_is_the_probability_from_the_rgb_channels(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    torch.manual_seed(0)
    torch.save(detector.build_model(3).state_dict(), tmp_path / "rgb.pt")  # a plain state_dict, as in training
    model = detector.load_model(tmp_path / "rgb.pt")

    rng = np.random.default_rng(0)
    inputs = {name: rng.normal(size=(6, 128, 512)).astype(np.float32) for name in ("amount", "date")}
    scores = detector.score_fields(model, inputs)

    rgb = torch.from_numpy(np.stack([inputs["amount"], inputs["date"]]))[:, :3]
    with torch.inference_mode():
        want = torch.sigmoid(model(rgb)).reshape(-1).tolist()
    assert [scores["amount"], scores["date"]] == pytest.approx(want, abs=1e-6)
    assert all(0.0 <= p <= 1.0 for p in scores.values())

    other_ela = {name: np.concatenate([x[:3], -x[3:]]) for name, x in inputs.items()}
    assert detector.score_fields(model, other_ela) == pytest.approx(scores, abs=1e-6)  # ELA is not used


def test_wrong_model_file_gives_a_clear_error(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    torch.save(detector.build_model(6).state_dict(), tmp_path / "rgb.pt")  # an RGB + ELA model by mistake
    with pytest.raises(detector.ModelError, match="rgb.pt does not match EfficientNet-B0 with 3"):
        detector.load_model(tmp_path / "rgb.pt")
