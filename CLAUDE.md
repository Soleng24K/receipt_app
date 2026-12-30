# CLAUDE.md

Notes for AI coding assistants (Claude Code and similar) working in this repository.
Read this before changing any code.

## What this project is

A Streamlit app that checks whether a payment receipt screenshot (ABA, ACLEDA, WING) was edited.
OCR finds the fields, a trained EfficientNet-B0 scores each field, the layout, group and text checks look if
the labels and values fit together, and SQLite stores every check and flags duplicates. University class
project (M1), deadline around 20 December 2026.

## Commands

```bash
python -m pip install -r requirements.txt   # install
python -m streamlit run app.py              # run the app
python -m pytest tests                      # run the checks
python check_folder.py "C:/path/to/pictures"  # check a whole folder and count the results
```

## Architecture

- `app.py` is the Verify page (home). `pages/` holds the other pages. Streamlit orders pages by
  file name, so keep the number prefixes (`1_History.py`, `2_Model.py`).
- **All logic lives in `core/`.** Pages only build the UI and call `core/`.
  `core/` must not import `streamlit`, so it can be tested without the app.
- `core/pipeline.py` runs one check from start to end: `ocr.py` finds the values, `groups.py` checks the
  labels and the rows, `preprocess.py` cuts the values, `detector.py` scores them, `text_rules.py` compares
  the text, `db.py` saves the check.
- Load the model once with `@st.cache_resource`; keep results across reruns in `st.session_state`.
- Paths and constants live in `core/config.py` only. Do not hard-code them elsewhere.

## CRITICAL: preprocessing must match training exactly

Model **v5** was trained with these settings (training code: `cut()` and `fit()` in `make_data.py`,
in `receipt_training_v5.zip`).
If the app prepares images differently, the model gives wrong answers **without any error**.

| Setting | Value |
|---|---|
| ELA | re-save as JPEG at **quality 90**, absolute difference, multiply by **20**, clip to 0–255 |
| ELA is computed on | the **full** image, **before** cropping |
| Field box | OCR box **tightened to the ink** (`ink_box`: look 4 px around it; ink = differs > 40 from the median of the border pixels) |
| Start of the box | after the ":" that ACLEDA prints before a value, and with the whole "-" before a WING amount (`value_box`), like the training boxes |
| Padding | 10 px × (image width / 1200), not rounded; then the corners are cut with **`int()`** (not `round()`) and clamped to the image; same box cut from RGB and ELA |
| Crop size | `fit()`: **128 high × 512 wide**, scale = min(128/h, 512/w), sizes cut with `int()`, Pillow bilinear, pasted at the **left edge, centred vertically**; fill: RGB = crop pixel (1, 1), ELA = black |
| Input | RGB (3) then ELA (3), each normalised with ImageNet mean/std. The v5 model reads the **RGB channels only** |
| Model | one torchvision EfficientNet-B0, 3 channels, Dropout + Linear(1) head: `model/rgb.pt` (`runs_v5/rgb_aug/best.pt`) |
| Field score | sigmoid(model(RGB crop)) |
| Receipt result | EDITED if a field score ≥ `config.RECEIPT_CUTOFF` (**0.36**) on the normal cut **and** on the four cuts of the second look; see "Three results" |

`crop_box()` and `fit()` in `core/preprocess.py` do the same as the v5 training code. `ink_box()` is
from v4: it turns loose OCR boxes into the tight boxes v5 was trained on. `tests/test_preprocess.py`
checks the app's crops against the training code pixel by pixel. Any change to these settings needs
a retrained model.

The receipt cut-off is `RECEIPT_CUTOFF = 0.36` in `core/config.py`. It belongs to `rgb.pt`: v5
training chose it on 9 real and 12 hand-edited receipts (`cutoff` in `runs_v5/rgb_aug/metrics.json`).
**Always change the model file and the cut-off together.** Do not tune it on set 2, the final test.
Every value the app reads is scored (`config.SCORED_FIELDS`): the value of every row, the big amount and the
name at the top. The model learned all of them. It did **not** learn labels: it calls every label edited, so
never give it a label. One value is not scored: the fee when it only says "Free" (`config.NOT_SCORED_TEXT`).

**The second look** (`_moving()` in `core/pipeline.py`): a marked value is cut again with the four margins of
`config.SECOND_LOOK`, which are inside the range of the training (0.5 to 1.7 times the padding). If one of these
scores is below the cut-off, the value is "not sure" and the result is Please check. Never make it Genuine: some
real edits fail the second look too. The score on the page is always the one of the normal cut.

## Three results

| Result | When |
|---|---|
| **Edited** (red) | the model flags at least one value on every cut, or a label was changed |
| **Please check** (orange) | no value is flagged, but a row, the layout or a text rule has a problem, a value of `config.MUST_FIND` was not found, a value is flagged on some cuts only, a Khmer date or name is flagged, or the layout is not known. Also every picture less than `config.MIN_WIDTH` (700 px) wide |
| **Genuine** (green) | nothing is flagged, every value of `config.MUST_FIND` was found, and no text rule has a problem |

Never show the green result when a value was not found: nobody looked at it, so an edit can hide there.
On pictures less than 700 px wide the model is wrong too often (at 60% of the size it flags 22 of 30 real
receipts), so they are never Edited or Genuine. The app asks for the original screenshot.

### Layout and groups (`core/groups.py`)

One row is one group: a label and its value. `config.ROW_LABELS` has the labels of all layouts we know, from
top to bottom. A bank always prints the same labels in the same order and in the same letters.

- A label the bank does not print, in letters of another size than the other labels: **Edited**.
- Only one of these two signs, a value without a label, a label without a value, a missing or moved row, or a
  changed title (ACLEDA, WING): **Please check**. It can also be a real layout that we do not know yet.
- A long ACLEDA "Purpose" goes on on a second line without a label. That line is fine and is scored too.
- Labels in Khmer cannot be read, so they are not checked (OCR is less than 50% sure about them).

When a real receipt of a new layout comes in, add its labels to `config.ROW_LABELS`. Every label also needs a
field in `config.FIELD_LABELS` (or `config.ROW_ONLY_LABELS`), so the model scores its value.

### Text rules (`core/text_rules.py`)

The text rules look at the words and numbers, not at the pixels. A problem is only
"Please check", because OCR can read a letter wrong. When a value cannot be read well, the rule is
"not checked".

1. Every value fits its label: "14.50 $" is not a transaction ID (`fits_label`).
2. ABA: the two letters in the circle are the first letters of the name at the top. Small letters in a shop logo
   do not count (`config.CIRCLE_SIZE`).
3. The big amount at the top is the same as the amount in the rows.
4. The name at the top is also in the rows (ACLEDA, and ABA receipts with "Received from"). Names that OCR could
   not read (`ocr.unreadable_name`), like a name in Khmer, are not compared.
5. ACLEDA and WING write the day of the payment inside the ID, and it is the same as the date:

| ID | Where the day is |
|---|---|
| WING Transaction ID (16 characters) | characters 8 to 12: year (2 digits) and day of the year (3 digits) |
| ACLEDA Reference No., KHQR (17 or 18 digits) | the first 12 digits: year, month, day, hour and minute (up to 2 minutes of difference is normal) |
| ACLEDA Reference No., QR (11 digits) | the first 4 digits: last digit of the year and day of the year (3 digits) |

6. ABA has no day in the ID, but its 11-digit "Trx. ID" always goes up with time. `config.ABA_ID_POINTS` has the first
   5 digits for the 1st and 16th of each month, and `text_rules.day_of_aba_id()` works out the day in between. The date
   may be 2 days away from it. After the last point the app must guess, so it allows one day more for every 8 days.
   **Add a point from a new real ABA receipt every month**, or the rule finds less and less. A changed time, or a date
   moved by a day or two, is not found. An ID from before the first point is only checked for a much newer date.

### Currency signs (`text_rules.clean_money`)

EasyOCR does not know the riel sign (៛) and reads it as "$", and it often reads "$" as "S". So never trust the sign
that OCR read. `clean_money()` works it out for the page and the History: the word USD or KHR first, then the row
with the same number (two decimals = dollars, none = riel, ACLEDA only). ACLEDA prints a big amount of whole dollars
as "30 $", so the big amount alone is not enough. When nothing shows the currency, there is no sign and the page says
so. The text rules use the text as OCR read it.

## Database (SQLite, `data/receipts.db`)

Table `checks`: `id`, `checked_at`, `image_sha256`, `trx_id`, `amount`, `date_text`,
`bank_layout`, `result` (GENUINE/EDITED), `max_score`, `field_scores` (JSON), `warnings` (JSON).
"Please check" is stored as GENUINE with warnings (`Check.state` gives the result to show). A warning is
the name of a rule or a field, never text from the receipt. An older file gets the new column by itself.
Duplicate warning: same `image_sha256` or same `trx_id` seen before.
Create the table automatically on first run. Use parameterised queries only.

## Privacy rules (do not break these)

- **Never store receipt images** in the database or on disk. Store only extracted fields and the
  SHA-256 fingerprint.
- **Never commit real receipts**, `data/receipts.db` or anything under a `real/` folder.
- `data/demo/` holds synthetic receipts only.
- Do not log full account numbers or names. `check_folder.py` writes file names and scores only.

## Git branches

- `main` is stable and only updated from `develop` by pull request. Never commit to `main` directly.
- `develop` joins finished features. Work happens on `feature/...` branches (see the table in
  `README.md`); new work gets a new `feature/<name>` or `fix/<name>` branch from `develop`.

## Conventions

- Python 3.10+, type hints on public functions, short docstrings.
- Keep functions small and testable; no global state outside `@st.cache_resource`.
- User-facing text in plain, simple English.
- When adding a package, add it to `requirements.txt`.

## Current status

- Model: v5 (one RGB model), on `main` and `develop`; `model/rgb.pt` is in place (copied from Google
  Drive `runs_v5/rgb_aug/`). Final test on set 2: 37 of 37 edited receipts caught, 1 of 18 real ones
  flagged, but only 1 of 10 WING edits in pictures 900 px wide (see `model/MODEL_CARD.md`). Set 2 is
  used now: a new model needs new test receipts.
- The app checks every value and has layout, group and text checks since 28 Dec 2026. On the first set (30 real, 30 edited
  by hand) it marks 28 edited receipts Edited and 1 Please check, and 29 real ones Genuine and 1 Please
  check. The version before it caught 25. Set 2 was run **one time** with this version: 37 of 37 edited
  receipts caught, but 8 of 18 real ones flagged (all 5 WING because of the fee, and 3 ACLEDA) and 2 Please
  check (see `model/MODEL_CARD.md`). The WING fee was fixed after it. Do not run it again to tune, and do not change the rules or the cut-off
  because of that result.
- The app (OCR, preprocessing, detector, database, three pages) is on `main`
  (shared look in `ui.py`, end-to-end check in `core/pipeline.py`).
- Field finding reads the 14 layouts we collected first, more from new real receipts (all in `config.ROW_LABELS` and
  `config.KHMER_ACLEDA_ROWS`), and the six v4 templates (`tests/ocr_samples/` holds
  EasyOCR output for each of the six).
  Layouts are recognised by label words, because the bank names on synthetic receipts are random.
  ACLEDA receipts in Khmer are read by row order (`KHMER_ACLEDA_ROWS`): EasyOCR cannot read Khmer.
- `data/demo/` is empty. The old synthetic receipts have random fonts and names, so the app now says
  Edited or Please check for them.
- Decisions so far are recorded in `docs/decisions.md`. Add new ones there. Open problems are in
  `docs/known_issues.md`.
