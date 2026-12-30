# Payment Receipt Verification

A Streamlit app that checks whether a payment receipt screenshot was **edited**.
Upload a screenshot from ABA, ACLEDA or WING and the app answers **Genuine**, **Please check** or
**Edited**, shows a score for each field, and warns if the same receipt was already used.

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
| 1 | Verify a receipt | Must have | upload a receipt and get a **Genuine / Please check / Edited** result, with a score for each field | Niem Vannara |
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
   ├─► OCR finds and reads the fields (amounts, date, names, accounts, IDs, …)
   │       ├─► transaction ID + image fingerprint ─► SQLite ─► duplicate warning
   │       ├─► groups: does every row have the label this bank prints there?
   │       └─► text rules: does the text fit together?
   │
   ├─► tighten each field box to the text, crop it from the screenshot (128 × 512)
   │
   └─► EfficientNet-B0 model ─► a score from 0 to 1 for each field

a field score ≥ 0.36, also when the field is cut
a little larger or smaller, or a label was
changed? ────────────────────────────────────────► EDITED
no, but a score ≥ 0.36 on some cuts only, a row
or the text does not fit, a field
was not found, or the picture is too small? ─────► PLEASE CHECK
otherwise ───────────────────────────────────────► GENUINE
```

The model scores every value the app reads, except a WING fee that only says "Free". The 0.36 cut-off was chosen on 9 real and 12 hand-edited
receipts.

The model checks the values. The labels are checked by **layout and groups**: one row is one group, a label
and its value. The app knows the labels of the layouts we collected (`config.ROW_LABELS`), so it sees a changed
label ("Vra" in the place of "Merchant ID"), a missing label or row, and a changed title. Turn on "Show groups"
on the Verify page to see them.

The text rules compare the words and numbers on the receipt:

| Rule | Banks |
|---|---|
| Every value fits its label ("14.50 $" is not a transaction ID) | all |
| The two letters in the circle are the first letters of the name at the top | ABA |
| The big amount at the top is the same as the amount in the rows | all |
| The name at the top is also in the rows | ACLEDA, ABA ("Received from") |
| The date is the same as the date inside the ID (KHQR: the time too) | ACLEDA, WING |
| The date is close to the day that the ID shows (the ID goes up with time) | ABA |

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
│   ├── groups.py           # layout and groups: does every row have the right label?
│   ├── text_rules.py       # does the text on the receipt fit together?
│   ├── pipeline.py         # one check from start to end
│   └── db.py               # SQLite: save checks, find duplicates
├── check_folder.py         # check a whole folder of pictures and count the results (for testing)
├── model/
│   ├── rgb.pt              # the trained model (copy from Google Drive, runs_v5/rgb_aug/best.pt)
│   ├── metrics.json        # final test results for the Model page (optional)
│   ├── cutoff_table.csv    # cut-off trade-off table for the Model page (optional)
│   └── MODEL_CARD.md       # what the model is, how it was trained, limits
├── data/
│   ├── demo/               # demo receipts, synthetic ONLY (no real data). Empty now
│   └── receipts.db         # created by the app at runtime (not in git)
├── docs/
│   ├── project_scope.md    # scope, features, out of scope
│   ├── decisions.md        # important decisions and why
│   ├── known_issues.md     # open problems to work on later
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

**Test a whole folder of pictures** (nothing is saved in the History; pictures with "edit" in the name
count as edited):

```bash
python check_folder.py "C:/path/to/pictures"
```

Use `python -m pip` and `python -m streamlit`, not `pip` / `streamlit` on their own: on some Windows
PCs, security settings block the separate `pip.exe` and `streamlit.exe` files.

## Team and responsibilities

| Member | Responsible for |
|---|---|
| Niem Vannara | Verify page, connecting all parts (`app.py`) |
| Thy Sovanrina | Model and field reading (`core/detector.py`, `core/preprocess.py`, `core/ocr.py`, `core/groups.py`, `core/text_rules.py`), Model page |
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
- The app cannot read Khmer. The model still looks at a Khmer name or date, but the text rules cannot
  compare it, and labels in Khmer are not checked.
- A real receipt with rows we have not seen yet gets Please check, until its labels are added to
  `config.ROW_LABELS`.
- Some real receipts, most often from ACLEDA, get Please check (12 of 60) or Edited (3 of 60), because the model is not
  sure about a value. Compare the payment with the bank app.
- Small pictures (less than 700 px wide) are always Please check, because the model is often wrong on them.
  In Telegram, ask for the screenshot as a file, not as a photo.
- Text outside the groups is not checked: the logo, the footer, and the kind of transfer on WING receipts.
- The model misses most WING edits when the picture was made smaller (1 of 10 caught at 900 px wide).
  A changed date is still found by the text rule. Check the original screenshot.
- ABA: the date is compared with the day that the ID shows, and that needs recent receipts. Add a point to
  `config.ABA_ID_POINTS` every month. A changed time, or a date moved by a day or two, is not found this way.
- All real receipts used for training and checking came from our own team, so accuracy on other
  people's receipts may be lower.
- Supports the three receipt layouts we collected (ABA, ACLEDA, WING). If a bank changes its font,
  the model needs new training.

## Status

| Part | Status |
|---|---|
| Model | v5 (one model, `rgb.pt`, cut-off 0.36). Final test: 37 of 37 edited receipts caught, 1 of 18 real ones flagged; weak on small WING pictures (see `model/MODEL_CARD.md`) |
| OCR / field reading | Reads names, IDs, accounts, amounts and dates on all layouts in `config.ROW_LABELS`, including ACLEDA in Khmer |
| Layout, groups and text rules | Done. Final test of the whole app: 37 of 37 edited receipts caught, but 8 of 18 real ones flagged (all 5 WING receipts, because of the fee, and 3 ACLEDA) and 2 Please check. The fee was fixed and the second look was added after this test |
| Database | Done (history, used-before warning) |
| Streamlit pages | Done (Verify, History, Model) |
