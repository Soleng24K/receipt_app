# Payment Receipt Verification

A Streamlit app that checks whether a payment receipt screenshot was **edited**.
Upload a screenshot from ABA, ACLEDA or WING and the app answers **Genuine** or **Edited**,
shows a score for each field, and warns if the same receipt was already used.

> Class M1 · Team leader: Niem Vannara 
> Members: Niem Vannara, Thy Sovanrina, Doung Rachana, Chhorn Roththida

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
   ├─► tighten each field box to the text, crop it from the screenshot (128 × 512)
   │
   └─► EfficientNet-B0 model ─► a score from 0 to 1 for each field
            └─► highest field score ≥ 0.36? ─► EDITED, otherwise GENUINE
```

The model scores the amount, second amount, date and the two account numbers. The transaction ID
is read for the used-before warning but not scored. The 0.36 cut-off was chosen on 9 real and 12
hand-edited receipts.

The model (version 5) was trained on small pictures of **single values**: values from 29 real
receipts of our own team, and random values typed in each bank's own font. The edits were made by
hand and by code. See `model/MODEL_CARD.md`.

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
│   ├── rgb.pt              # the trained model (copy from Google Drive, runs_v5/rgb_aug/best.pt)
│   ├── metrics.json        # final test results for the Model page (optional)
│   ├── cutoff_table.csv    # cut-off trade-off table for the Model page (optional)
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
   python -m pip install -r requirements.txt
   ```
3. **Copy the model file** from Google Drive into `model/` and rename it:
   `MyDrive/receipt_project/runs_v5/rgb_aug/best.pt` → `model/rgb.pt`
   (details in `model/README.md`).
4. **Run the app:**
   ```bash
   python -m streamlit run app.py
   ```

Use `python -m pip` and `python -m streamlit`, not `pip` / `streamlit` on their own: on some Windows
PCs, security settings block the separate `pip.exe` and `streamlit.exe` files.

## Team and responsibilities

| Member | Responsible for |
|---|---|
| Niem Vannara | Verify page, connecting all parts (`app.py`) |
| Thy Sovanrina | Model and field reading (`core/detector.py`, `core/preprocess.py`, `core/ocr.py`), Model page |
| Doung Rachana | Database and History page (`core/db.py`, `pages/1_History.py`) |
| Chhorn Roththida | Duplicate warning (`core/db.py` duplicate check, on the Verify page) |

## Branches

| Branch | What it is for | Who works on it |
|---|---|---|
| `main` | The stable version that works. Used for demos and the final submission. | Only updated from `develop` |
| `develop` | Finished features are joined here and tested together. | Everyone, through pull requests |
| `feature/verify-page` | Verify page, connecting all parts (`app.py`) | Niem Vannara |
| `feature/model-detector` | ELA, field crops, model scoring (`core/preprocess.py`, `core/detector.py`) | Thy Sovanrina |
| `feature/ocr` | Find and read fields (`core/ocr.py`) | Thy Sovanrina |
| `feature/model-page` | Model page (`pages/2_Model.py`) | Thy Sovanrina |
| `feature/database-history` | Database and History page (`core/db.py`, `pages/1_History.py`) | Doung Rachana |
| `feature/duplicate-warning` | Duplicate check (`core/db.py`) and the warning on the Verify page | Chhorn Roththida |

### How to work on your branch

1. Switch to your branch and bring in what others have finished:
   ```bash
   git fetch
   git switch feature/ocr          # use your own branch name
   git merge origin/develop
   ```
2. Commit small steps with a clear message, then `git push`.
3. When your feature works, open a **pull request** on GitHub from your branch into `develop`.
   Another member reviews it, then it is merged.
4. When `develop` works as a whole (the app runs and the tests pass), the team leader opens a
   pull request from `develop` into `main`.

### Rules

- Never push straight to `main`.
- New work that is not in the table gets its own branch from `develop`:
  `git switch -c feature/<short-name> origin/develop` (or `fix/<short-name>` for a bug fix).
- `feature/database-history` and `feature/duplicate-warning` both change `core/db.py`.
  Merge `develop` into your branch often so you do not get large conflicts.
- Never commit real receipts or `data/receipts.db` (see Privacy below).

## Privacy

- Real receipts are **never** committed to git and **never** stored by the app.
- The database stores only the extracted details and an image fingerprint (SHA-256), not the image.
- `data/demo/` holds **synthetic** receipts only.

## Limitations

- Detects **edited** receipts only. A receipt made from scratch, or a real receipt sent twice,
  has no edit traces; the duplicate warning covers the second case.
- A perfect edit (same font, colour and sharpness as the original) cannot be detected.
- Names are not checked, because the app does not read them.
- Most WING edits are missed when the picture was made smaller (1 of 10 caught at 900 px wide). Check
  the original screenshot.
- All real receipts used for training and checking came from our own team, so accuracy on other
  people's receipts may be lower.
- Supports the three receipt layouts we collected (ABA, ACLEDA, WING). If a bank changes its font,
  the model needs new training.

## Status

| Part | Status |
|---|---|
| Model | v5 (one model, `rgb.pt`, cut-off 0.36). Final test: 37 of 37 edited receipts caught, 1 of 18 real ones flagged (in the app: 34 of 37 and 2 of 18); weak on small WING pictures (see `model/MODEL_CARD.md`) |
| OCR / field reading | Reads all six synthetic templates, including ACLEDA in Khmer |
| Database | Done (history, used-before warning) |
| Streamlit pages | Done (Verify, History, Model) |
