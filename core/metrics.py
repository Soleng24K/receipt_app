"""Read the training results: model/metrics.json and model/cutoff_table.csv.

- load_metrics() -> the parsed metrics.json
- get_cutoffs(metrics) -> field and receipt cut-offs (never hard-coded anywhere)
- level_summary(metrics, "receipt") -> ROC-AUC, recall, precision, false alarm rate if present
- load_cutoff_table() -> cut-off, recall, false_alarm_rate (and precision) as fractions 0-1
- rates_at(table, cutoff) -> recall and false alarm rate at any cut-off
Owner: Thy Sovanrina. Expected file formats are described in model/README.md.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from core import config


class MetricsError(Exception):
    """A results file is missing or does not contain what the app needs."""


@dataclass(frozen=True)
class Cutoffs:
    field: float
    receipt: float


def load_metrics(path: Path | None = None) -> dict[str, Any]:
    """Parse metrics.json."""
    path = path or config.METRICS_PATH
    if not path.exists():
        raise MetricsError(f"{path.name} is not in the model folder yet. Copy it from Google Drive "
                           "(runs_final/both/).")
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def get_cutoffs(metrics: dict[str, Any]) -> Cutoffs:
    """Field and receipt cut-offs from metrics.json."""
    try:
        return Cutoffs(field=float(metrics["field_level"]["threshold"]),
                       receipt=float(metrics["receipt_level"]["threshold"]))
    except (KeyError, TypeError, ValueError) as err:
        raise MetricsError("metrics.json must contain field_level.threshold and "
                           "receipt_level.threshold.") from err


_SUMMARY_KEYS: dict[str, tuple[str, ...]] = {
    "roc_auc": ("roc_auc", "auc", "test_auc", "test_roc_auc"),
    "recall": ("recall", "test_recall", "tpr"),
    "precision": ("precision", "test_precision"),
    "false_alarm_rate": ("false_alarm_rate", "fpr", "false_positive_rate", "test_fpr"),
}


def _find(block: Any, names: tuple[str, ...]) -> float | None:
    """First matching key in a dict, looking one level into nested dicts (e.g. "test")."""
    if not isinstance(block, dict):
        return None
    lowered = {str(k).lower(): v for k, v in block.items()}
    for name in names:
        value = lowered.get(name)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
    for value in block.values():
        if isinstance(value, dict):
            found = _find(value, names)
            if found is not None:
                return found
    return None


def level_summary(metrics: dict[str, Any], level: str) -> dict[str, float | None]:
    """ROC-AUC, recall, precision and false alarm rate for "field" or "receipt" (fractions 0-1)."""
    block = metrics.get(f"{level}_level", {})
    summary = {name: _find(block, keys) for name, keys in _SUMMARY_KEYS.items()}
    for name in ("recall", "precision", "false_alarm_rate"):
        value = summary[name]
        if value is not None and value > 1:  # stored as a percentage
            summary[name] = value / 100
    return summary


_TABLE_COLUMNS: dict[str, tuple[str, ...]] = {
    "cutoff": ("threshold", "cutoff", "cut_off", "cut-off"),
    "recall": ("recall", "tpr"),
    "false_alarm_rate": ("false_alarm_rate", "fpr", "false_positive_rate", "false_alarms"),
    "precision": ("precision",),
}


def load_cutoff_table(path: Path | None = None, level: str = "receipt") -> pd.DataFrame:
    """Cut-off trade-off table, sorted by cut-off, with rates as fractions 0-1."""
    path = path or config.CUTOFF_TABLE_PATH
    if not path.exists():
        raise MetricsError(f"{path.name} is not in the model folder yet. Copy it from Google Drive "
                           "(runs_final/both/).")
    raw = pd.read_csv(path)
    columns = {str(c).lower().strip(): c for c in raw.columns}
    if "level" in columns:
        raw = raw[raw[columns["level"]].astype(str).str.lower().str.startswith(level)]
    picked: dict[str, pd.Series] = {}
    for name, options in _TABLE_COLUMNS.items():
        for option in options:
            if option in columns:
                picked[name] = pd.to_numeric(raw[columns[option]], errors="coerce")
                break
    missing = [n for n in ("cutoff", "recall", "false_alarm_rate") if n not in picked]
    if missing:
        raise MetricsError(f"{path.name} needs these columns: {', '.join(missing)}. "
                           f"It has: {', '.join(map(str, raw.columns))}.")
    table = (pd.DataFrame(picked).dropna(subset=["cutoff", "recall", "false_alarm_rate"])
             .sort_values("cutoff").reset_index(drop=True))
    if table.empty:
        raise MetricsError(f"{path.name} has no usable rows.")
    for name in ("recall", "false_alarm_rate", "precision"):
        if name in table and table[name].max() > 1:  # stored as percentages
            table[name] = table[name] / 100
    return table


def rates_at(table: pd.DataFrame, cutoff: float) -> tuple[float, float]:
    """Recall and false alarm rate at a cut-off, interpolated between table rows."""
    xs = table["cutoff"].to_numpy(dtype=float)
    recall = float(np.interp(cutoff, xs, table["recall"].to_numpy(dtype=float)))
    false_alarm = float(np.interp(cutoff, xs, table["false_alarm_rate"].to_numpy(dtype=float)))
    return recall, false_alarm
