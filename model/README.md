# Model file

Model **v6** is one file. Copy it from Google Drive (`MyDrive/receipt_project/`) and rename it:

| Copy from Drive | Save here as | What it is |
|---|---|---|
| `runs_v6/from_v5/best.pt` | `rgb.pt` | RGB model, 3 input channels |

Until it is here, the Verify page shows "Setup needed".

Every model in Drive is called `best.pt`, so make sure you take the one from `runs_v6/from_v5`. The app
refuses a file from a `both` folder, but it cannot tell this model and `from_new` or v5 apart.

`MODEL_CARD.md` describes the model, its training data and its limits.

## What the app expects

**`rgb.pt`**: a `state_dict` of torchvision EfficientNet-B0 with one output, built like this in training:

```python
m = efficientnet_b0(weights=None)
m.classifier[1] = nn.Linear(m.classifier[1].in_features, 1)
```

A checkpoint dict that holds the `state_dict` under `model`, `state_dict` or `model_state_dict` also
works, and a `module.` prefix (from DataParallel) is removed.

## The cut-off

A receipt is EDITED when its highest field score is at least **0.58**. This is `RECEIPT_CUTOFF` in
`core/config.py`. It belongs to this model file: it is the `cutoff` in `runs_v6/from_v5/metrics.json`,
chosen on 41 real and 26 hand-edited receipts. A new model needs its own cut-off, so always change
both together.

## Optional: results for the Model page

These two files are only shown on the Model page. The app works without them. They now hold the final
test of v6 (`new_final_test`, the model alone, with the boxes of the app). A new model needs new ones.

Do **not** copy `metrics.json` from `runs_v6`: the training writes it in another format, and the page
would show only dashes. Write one in the format below.

**`metrics.json`**: test results. Any of these numbers are shown if present (fractions or
percentages; they may also sit one level down, e.g. under `"test"`):

```json
{
  "field_level":   {"roc_auc": 0.952, "recall": 0.88, "false_alarm_rate": 0.07},
  "receipt_level": {"roc_auc": 0.935, "recall": 0.871, "false_alarm_rate": 0.084}
}
```

Also accepted: `auc` / `test_auc` for ROC-AUC, `tpr` for recall, `fpr` / `false_positive_rate` for the
false alarm rate. Two optional texts are shown under the numbers: `"notes"` (a list of sentences, for
example what was tested) and `"weak_point"` (one text, shown as a warning).

**`cutoff_table.csv`**: one row per cut-off, receipt level. Column names are not case-sensitive.
If there is a `level` column, only `receipt` rows are used.

```csv
threshold,recall,precision,false_alarm_rate
0.65,0.876,0.91,0.091
0.70,0.863,0.92,0.074
```

Also accepted: `cutoff` for the cut-off, `tpr` for recall, `fpr` for the false alarm rate. Rates may be
fractions or percentages. For the chart to match the Verify page, this table must be made with the
model in `rgb.pt`.

(The numbers above only show the format. They are not v5 results.)
