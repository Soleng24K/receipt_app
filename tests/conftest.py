"""Shared test setup: import path and a temporary app folder."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core import config  # noqa: E402


@pytest.fixture
def app_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point the database, model files and demo folder at an empty temporary folder."""
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "receipts.db")
    monkeypatch.setattr(config, "METRICS_PATH", tmp_path / "metrics.json")
    monkeypatch.setattr(config, "CUTOFF_TABLE_PATH", tmp_path / "cutoff_table.csv")
    monkeypatch.setattr(config, "RGB_WEIGHTS_PATH", tmp_path / "rgb.pt")
    monkeypatch.setattr(config, "DEMO_DIR", tmp_path / "demo")
    return tmp_path


def write_results(folder: Path, receipt: float = 0.42, field: float = 0.5) -> None:
    """Small metrics.json and cutoff_table.csv in the expected format."""
    (folder / "metrics.json").write_text(json.dumps({
        "field_level": {"threshold": field, "roc_auc": 0.952, "recall": 0.88, "false_alarm_rate": 0.07},
        "receipt_level": {"threshold": receipt, "roc_auc": 0.935, "recall": 0.871, "false_alarm_rate": 0.084},
        "notes": ["Tested on 10 receipts."],
        "weak_point": "Misses edits in < 5 px text.",
    }), encoding="utf-8")
    rows = ["threshold,recall,precision,false_alarm_rate"]
    for t, r, fa in [(0.05, 0.978, 0.715), (0.2, 0.926, 0.287), (0.4, 0.876, 0.091),
                     (0.45, 0.863, 0.074), (0.6, 0.805, 0.039), (0.8, 0.638, 0.013), (0.95, 0.315, 0.002)]:
        rows.append(f"{t},{r},0.9,{fa}")
    (folder / "cutoff_table.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
