# Model files

Copy these from Google Drive (`MyDrive/receipt_project/runs_final/both/`) after training:

| File | What it is |
|---|---|
| `best.pt` | trained weights (~16 MB) |
| `metrics.json` | test results and the chosen cut-offs (the app reads the cut-offs from here) |
| `cutoff_table.csv` | recall / precision / false-alarm rate at different cut-offs (shown on the Model page) |

`MODEL_CARD.md` describes the model, its training data and its limits.
