# CLAUDE.md

Notes for AI coding assistants (Claude Code and similar) working in this repository.
Read this before changing any code.

## What this project is

A Streamlit app that checks whether a payment receipt screenshot (ABA, ACLEDA, WING) was edited.
OCR finds the fields, a trained EfficientNet-B0 scores each field, and SQLite stores every check
and flags duplicates. University class project (M1), deadline around 20 December 2026.

## Commands

```bash
python -m pip install -r requirements.txt   # install
python -m streamlit run app.py              # run the app
python -m pytest tests                      # run the checks
```

## Architecture

- `app.py` is the Verify page (home). `pages/` holds the other pages. Streamlit orders pages by
  file name, so keep the number prefixes (`1_History.py`, `2_Model.py`).
- **All logic lives in `core/`.** Pages only build the UI and call `core/`.
  `core/` must not import `streamlit`, so it can be tested without the app.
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
| Padding | 10 px × (image width / 1200), not rounded; then the corners are cut with **`int()`** (not `round()`) and clamped to the image; same box cut from RGB and ELA |
| Crop size | `fit()`: **128 high × 512 wide**, scale = min(128/h, 512/w), sizes cut with `int()`, Pillow bilinear, pasted at the **left edge, centred vertically**; fill: RGB = crop pixel (1, 1), ELA = black |
| Input | RGB (3) then ELA (3), each normalised with ImageNet mean/std. The v5 model reads the **RGB channels only** |
| Model | one torchvision EfficientNet-B0, 3 channels, Dropout + Linear(1) head: `model/rgb.pt` (`runs_v5/rgb_aug/best.pt`) |
| Field score | sigmoid(model(RGB crop)) |
| Receipt result | EDITED if the highest field score ≥ `config.RECEIPT_CUTOFF` (**0.36**) |

`crop_box()` and `fit()` in `core/preprocess.py` do the same as the v5 training code. `ink_box()` is
from v4: it turns loose OCR boxes into the tight boxes v5 was trained on. `tests/test_preprocess.py`
checks the app's crops against the training code pixel by pixel. Any change to these settings needs
a retrained model.

The receipt cut-off is `RECEIPT_CUTOFF = 0.36` in `core/config.py`. It belongs to `rgb.pt`: v5
training chose it on 9 real and 12 hand-edited receipts (`cutoff` in `runs_v5/rgb_aug/metrics.json`).
**Always change the model file and the cut-off together.** Do not tune it on set 2, the final test.
Only `config.SCORED_FIELDS` are scored (amount, amount2, date, from_account, to_account). The
transaction ID is read for the used-before check but not scored.

## Database (SQLite, `data/receipts.db`)

Planned table `checks`: `id`, `checked_at`, `image_sha256`, `trx_id`, `amount`, `date_text`,
`bank_layout`, `result` (GENUINE/EDITED), `max_score`, `field_scores` (JSON).
Duplicate warning: same `image_sha256` or same `trx_id` seen before.
Create the table automatically on first run. Use parameterised queries only.

## Privacy rules (do not break these)

- **Never store receipt images** in the database or on disk. Store only extracted fields and the
  SHA-256 fingerprint.
- **Never commit real receipts**, `data/receipts.db` or anything under a `real/` folder.
- `data/demo/` holds synthetic receipts only.
- Do not log full account numbers or names.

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
  flagged (in the app, with OCR boxes: 34 and 2), but only 1 of 10 WING edits in pictures 900 px wide
  (see `model/MODEL_CARD.md`). Set 2 is used now: a new model needs new test receipts.
- The app (OCR, preprocessing, detector, database, three pages) is on `main`
  (shared look in `ui.py`, end-to-end check in `core/pipeline.py`).
- Field finding reads all six v4 templates (`tests/ocr_samples/` holds EasyOCR output for each).
  Layouts are recognised by label words, because the bank names on synthetic receipts are random.
  ACLEDA receipts in Khmer are read by row order (`KHMER_ACLEDA_ROWS`): EasyOCR cannot read Khmer.
- Synthetic demo receipts are in `data/demo/`.
- Decisions so far are recorded in `docs/decisions.md`. Add new ones there.
