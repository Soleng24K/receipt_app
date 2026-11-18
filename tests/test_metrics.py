"""Cut-offs and results come from model/metrics.json and model/cutoff_table.csv."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from core import metrics
from tests.conftest import write_results


def test_cutoffs_read_from_file(tmp_path: Path) -> None:
    write_results(tmp_path, receipt=0.37, field=0.55)
    cutoffs = metrics.get_cutoffs(metrics.load_metrics(tmp_path / "metrics.json"))
    assert cutoffs == metrics.Cutoffs(field=0.55, receipt=0.37)


def test_missing_file_gives_a_clear_error(tmp_path: Path) -> None:
    with pytest.raises(metrics.MetricsError, match="metrics.json"):
        metrics.load_metrics(tmp_path / "metrics.json")


def test_missing_threshold_gives_a_clear_error() -> None:
    with pytest.raises(metrics.MetricsError, match="receipt_level.threshold"):
        metrics.get_cutoffs({"field_level": {"threshold": 0.5}})


def test_summary_finds_nested_keys_and_percentages() -> None:
    data = {"receipt_level": {"threshold": 0.42, "test": {"roc_auc": 0.935, "recall": 87.1, "fpr": 0.084}}}
    summary = metrics.level_summary(data, "receipt")
    assert summary["roc_auc"] == pytest.approx(0.935)
    assert summary["recall"] == pytest.approx(0.871)
    assert summary["false_alarm_rate"] == pytest.approx(0.084)
    assert summary["precision"] is None


def test_cutoff_table_accepts_other_column_names_and_percentages(tmp_path: Path) -> None:
    path = tmp_path / "cutoff_table.csv"
    path.write_text("level,Cutoff,TPR,FPR\nfield,0.5,90,5\nreceipt,0.6,80,4\nreceipt,0.2,95,30\n",
                    encoding="utf-8")
    table = metrics.load_cutoff_table(path)
    assert list(table["cutoff"]) == [0.2, 0.6]
    assert list(table["recall"]) == pytest.approx([0.95, 0.8])
    assert list(table["false_alarm_rate"]) == pytest.approx([0.3, 0.04])


def test_cutoff_table_without_needed_columns(tmp_path: Path) -> None:
    path = tmp_path / "cutoff_table.csv"
    path.write_text("a,b\n1,2\n", encoding="utf-8")
    with pytest.raises(metrics.MetricsError, match="cutoff, recall, false_alarm_rate"):
        metrics.load_cutoff_table(path)


def test_rates_between_rows_are_interpolated(tmp_path: Path) -> None:
    write_results(tmp_path)
    table = metrics.load_cutoff_table(tmp_path / "cutoff_table.csv")
    recall, false_alarm = metrics.rates_at(table, 0.42)
    assert recall == pytest.approx(0.8708)
    assert false_alarm == pytest.approx(0.0842)


def test_metrics_file_is_plain_json(tmp_path: Path) -> None:
    write_results(tmp_path)
    assert json.loads((tmp_path / "metrics.json").read_text())["receipt_level"]["threshold"] == 0.42
