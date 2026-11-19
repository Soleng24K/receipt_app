# Model files

Model **v4** is two models whose field scores are averaged. Copy them from Google Drive
(`MyDrive/receipt_project/runs_v4/`) and rename them:

| Copy from Drive | Save here as | What it is |
|---|---|---|
| `runs_v4/both/best.pt` | `both.pt` | RGB + ELA model, 6 input channels |
| `runs_v4/rgb/best.pt` | `rgb.pt` | RGB-only model, 3 input channels |

Both are needed. Until they are here, the Verify page shows "Setup needed".
If the two files are swapped, the app says which one does not match.

`MODEL_CARD.md` describes the models, their training data and their limits.

## What the app expects

**`both.pt` / `rgb.pt`**: a `state_dict` of torchvision EfficientNet-B0 built like this in training:

```python
def build_model(in_ch, dropout=0.2):
    m = efficientnet_b0(weights=None)
    old = m.features[0][0]
    if in_ch != 3:   # only the 6-channel model changes the first conv
        m.features[0][0] = nn.Conv2d(in_ch, old.out_channels, old.kernel_size, old.stride, old.padding, bias=False)
    m.classifier[0] = nn.Dropout(p=dropout)
    m.classifier[1] = nn.Linear(m.classifier[1].in_features, 1)
    return m
```

A checkpoint dict that holds the `state_dict` under `model`, `state_dict` or `model_state_dict` also
works, and a `module.` prefix (from DataParallel) is removed.

## The cut-off

A receipt is EDITED when its highest field score is at least **0.70**. This is `RECEIPT_CUTOFF` in
`core/config.py`, chosen on 28 real receipts. It is **not** read from `metrics.json`: the cut-offs
there were chosen on synthetic data.

## Optional: results for the Model page

These two files are only shown on the Model page. The app works without them.

**`metrics.json`**: test results. Any of these numbers are shown if present (fractions or
percentages; they may also sit one level down, e.g. under `"test"`):

```json
{
  "field_level":   {"roc_auc": 0.952, "recall": 0.88, "false_alarm_rate": 0.07},
  "receipt_level": {"roc_auc": 0.935, "recall": 0.871, "false_alarm_rate": 0.084}
}
```

Also accepted: `auc` / `test_auc` for ROC-AUC, `tpr` for recall, `fpr` / `false_positive_rate` for the
false alarm rate.

**`cutoff_table.csv`**: one row per cut-off, receipt level. Column names are not case-sensitive.
If there is a `level` column, only `receipt` rows are used.

```csv
threshold,recall,precision,false_alarm_rate
0.65,0.876,0.91,0.091
0.70,0.863,0.92,0.074
```

Also accepted: `cutoff` for the cut-off, `tpr` for recall, `fpr` for the false alarm rate. Rates may be
fractions or percentages. For the chart to match the Verify page, this table should be for the
**averaged** v4 score, not one model on its own.
