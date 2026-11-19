"""The two v4 models load and their field scores are averaged. Model tests need torch."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from core import config, detector


def test_decide_uses_the_highest_field_score() -> None:
    assert detector.decide({"amount": 0.91, "date": 0.1}, 0.70) == detector.EDITED
    assert detector.decide({"amount": 0.70}, 0.70) == detector.EDITED
    assert detector.decide({"amount": 0.69, "date": 0.2}, 0.70) == detector.GENUINE


def test_decide_needs_scores() -> None:
    with pytest.raises(ValueError):
        detector.decide({}, 0.70)


def test_receipt_cutoff_is_the_one_chosen_on_real_receipts() -> None:
    assert config.RECEIPT_CUTOFF == 0.70


def test_model_problem_names_the_missing_files(tmp_path: Path) -> None:
    both, rgb = tmp_path / "both.pt", tmp_path / "rgb.pt"
    if importlib.util.find_spec("torch") is None:
        assert "PyTorch" in detector.model_problem(both, rgb)
        return
    problem = detector.model_problem(both, rgb)
    assert "both.pt" in problem and "rgb.pt" in problem
    both.write_bytes(b"x")
    problem = detector.model_problem(both, rgb)
    assert "rgb.pt" in problem and "both.pt" not in problem
    rgb.write_bytes(b"x")
    assert detector.model_problem(both, rgb) is None


def test_networks_match_the_training_architecture() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    six, three = detector.build_model(6).eval(), detector.build_model(3).eval()
    assert six.features[0][0].in_channels == 6 and three.features[0][0].in_channels == 3
    assert "classifier.1.weight" in six.state_dict()
    with torch.inference_mode():
        assert tuple(six(torch.zeros(2, 6, 128, 512)).shape) == (2, 1)
        assert tuple(three(torch.zeros(2, 3, 128, 512)).shape) == (2, 1)


def test_field_score_is_the_average_of_the_two_models(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    torch.manual_seed(0)
    torch.save(detector.build_model(6).state_dict(), tmp_path / "both.pt")  # plain state_dicts,
    torch.save(detector.build_model(3).state_dict(), tmp_path / "rgb.pt")   # as saved in training
    models = detector.load_models(tmp_path / "both.pt", tmp_path / "rgb.pt")

    rng = np.random.default_rng(0)
    inputs = {name: rng.normal(size=(6, 128, 512)).astype(np.float32) for name in ("amount", "date")}
    scores = detector.score_fields(models, inputs)

    x = torch.from_numpy(np.stack([inputs["amount"], inputs["date"]]))
    with torch.inference_mode():
        both = torch.sigmoid(models.both(x)).reshape(-1)
        rgb = torch.sigmoid(models.rgb(x[:, :3])).reshape(-1)  # RGB-only model: first 3 channels
    assert [scores["amount"], scores["date"]] == pytest.approx(((both + rgb) / 2).tolist(), abs=1e-6)
    assert all(0.0 <= p <= 1.0 for p in scores.values())


def test_swapped_model_files_give_a_clear_error(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    torch.save(detector.build_model(3).state_dict(), tmp_path / "both.pt")
    torch.save(detector.build_model(6).state_dict(), tmp_path / "rgb.pt")
    with pytest.raises(detector.ModelError, match="both.pt does not match EfficientNet-B0 with 6"):
        detector.load_models(tmp_path / "both.pt", tmp_path / "rgb.pt")
