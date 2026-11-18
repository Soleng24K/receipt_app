# Model files

Copy these from Google Drive (`MyDrive/receipt_project/runs_final/both/`) after training:

| File | What it is |
|---|---|
| `best.pt` | trained weights (~16 MB) |
| `metrics.json` | test results and the chosen cut-offs (the app reads the cut-offs from here) |
| `cutoff_table.csv` | recall / precision / false-alarm rate at different cut-offs (shown on the Model page) |

`MODEL_CARD.md` describes the model, its training data and its limits.

## What the app expects

`core/metrics.py` reads these files. Until they are here, the Verify page shows "Setup needed" and the
Model page says the results are missing.

**`best.pt`**: a `state_dict` of torchvision EfficientNet-B0 with a 6-channel first conv and one output.
A bare `state_dict` works, and so does a checkpoint dict that holds it under `model`, `state_dict` or
`model_state_dict`. A `module.` prefix (from DataParallel) is removed.

**`metrics.json`**: the two cut-offs are required. The other numbers are shown on the Model page if
present (fractions or percentages; they may also sit one level down, e.g. under `"test"`).

```json
{
  "field_level":   {"threshold": 0.50, "roc_auc": 0.952, "recall": 0.88, "false_alarm_rate": 0.07},
  "receipt_level": {"threshold": 0.42, "roc_auc": 0.935, "recall": 0.871, "false_alarm_rate": 0.084}
}
```

Also accepted: `auc` / `test_auc` for ROC-AUC, `tpr` for recall, `fpr` / `false_positive_rate` for the
false alarm rate.

**`cutoff_table.csv`**: one row per cut-off, receipt level. Column names are not case-sensitive.
If there is a `level` column, only `receipt` rows are used.

```csv
threshold,recall,precision,false_alarm_rate
0.40,0.876,0.91,0.091
0.45,0.863,0.92,0.074
```

Also accepted: `cutoff` for the cut-off, `tpr` for recall, `fpr` for the false alarm rate. Rates may be
fractions or percentages.
