# Payment Receipt Verification

A Streamlit app that checks whether a payment receipt screenshot was **edited**.
Upload a screenshot from ABA, ACLEDA or WING and the app answers **Genuine** or **Edited**,
shows a score for each field, and warns if the same receipt was already used.

> Class M1 · Team leader: Niem Vannara · Members: Niem Vannara, Thy Sovanrina, Doung Rachana, Chhorn Roththida

---

## The problem

People pay through bank apps and send a screenshot as proof of payment. Screenshots are easy to
edit, so sellers can be cheated, and checking by eye is slow and misses good fakes.

**Target users:** shops, online sellers, and staff who check payment receipts every day.

## Features

| # | Feature | Priority | The user can … | Owner |
|---|---|---|---|---|
| 1 | Verify a receipt | Must have | upload a receipt and get a **Genuine / Edited** result, with a score for each field | Niem Vannara |
| 2 | Read receipt details | Must have | have the amount, date and transaction ID read automatically | Thy Sovanrina |
| 3 | Verification history | Must have | view past checks saved in the database | Doung Rachana |
| 4 | Duplicate receipt warning | Should have | be warned when the same transaction ID or image was used before | Chhorn Roththida |
| 5 | Model results | Could have | see the model's accuracy and how the cut-off balances catching fakes vs false alarms | Thy Sovanrina |

## Pages

| Page | File | Features |
|---|---|---|
| Verify (home) | `app.py` | 1, 2, 4 |
| History | `pages/1_History.py` | 3 |
| Model | `pages/2_Model.py` | 5 |

## How it works

```
Receipt screenshot
   │
   ├─► OCR finds and reads the fields (amount, date, transaction ID, …)
   │       └─► transaction ID + image fingerprint ─► SQLite ─► duplicate warning
   │
   ├─► ELA image (re-save as JPEG, measure the difference)
   │
   ├─► crop each field from RGB + ELA ─► 6-channel input (128 × 512)
   │
   └─► EfficientNet-B0 ─► probability "edited" per field
            └─► any field above the cut-off? ─► EDITED, otherwise GENUINE
```

The model was trained only on **synthetic receipts** (fictional banks, fake data) with four kinds of
edits: retype, font shift, splice and copy-move. See `model/MODEL_CARD.md`.

## Project structure

```
receipt_app/
├── app.py                  # Page: Verify (home)
├── pages/
│   ├── 1_History.py        # Page: verification history
│   └── 2_Model.py          # Page: model results + cut-off
├── core/                   # all logic; no Streamlit code in here
│   ├── config.py           # paths and constants (must match training)
│   ├── preprocess.py       # ELA + field cropping
│   ├── detector.py         # load the model, score each field
│   ├── ocr.py              # find and read fields
│   └── db.py               # SQLite: save checks, find duplicates
├── model/
│   ├── best.pt             # trained weights (copy from Google Drive)
│   ├── metrics.json        # results of the training run (copy from Drive)
│   ├── cutoff_table.csv    # cut-off trade-off table (copy from Drive)
│   └── MODEL_CARD.md       # what the model is, how it was trained, limits
├── data/
│   ├── demo/               # synthetic demo receipts ONLY (no real data)
│   └── receipts.db         # created by the app at runtime (not in git)
├── docs/
│   ├── project_scope.md    # scope, features, out of scope
│   ├── decisions.md        # important decisions and why
│   └── progress/           # bi-weekly progress reports
├── tests/                  # checks that preprocessing matches training
├── .streamlit/config.toml  # theme
├── requirements.txt
├── CLAUDE.md               # notes for AI coding assistants
└── README.md
```

## Setup

1. **Python 3.10 or newer.** Create a virtual environment:
   ```bash
   python -m venv .venv
   # Windows
   .venv\Scripts\activate
   # macOS / Linux
   source .venv/bin/activate
   ```
2. **Install the packages:**
   ```bash
   pip install -r requirements.txt
   ```
3. **Copy the model files** from Google Drive (`MyDrive/receipt_project/runs_final/both/`) into `model/`:
   `best.pt`, `metrics.json`, `cutoff_table.csv`.
4. **Run the app:**
   ```bash
   streamlit run app.py
   ```

## Team and responsibilities

| Member | Responsible for |
|---|---|
| Niem Vannara | Verify page, connecting all parts (`app.py`) |
| Thy Sovanrina | Model and field reading (`core/detector.py`, `core/preprocess.py`, `core/ocr.py`), Model page |
| Doung Rachana | Database and History page (`core/db.py`, `pages/1_History.py`) |
| Chhorn Roththida | Duplicate warning (`core/db.py` duplicate check, on the Verify page) |

## Privacy

- Real receipts are **never** committed to git and **never** stored by the app.
- The database stores only the extracted details and an image fingerprint (SHA-256), not the image.
- `data/demo/` holds **synthetic** receipts only.

## Limitations

- Detects **edited** receipts only. A receipt made from scratch, or a real receipt sent twice,
  has no edit traces; the duplicate warning covers the second case.
- Copy-move edits (a digit copied from the same image) are the hardest to detect.
- Trained on synthetic receipts, so accuracy on real receipts may be lower.
- Supports the three receipt layouts we collected (ABA, ACLEDA, WING).

## Status

| Part | Status |
|---|---|
| Model training | In progress |
| OCR / field reading | Not started |
| Database | Not started |
| Streamlit pages | Not started |
