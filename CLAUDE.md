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
- Load the models once with `@st.cache_resource`; keep results across reruns in `st.session_state`.
- Paths and constants live in `core/config.py` only. Do not hard-code them elsewhere.

## CRITICAL: preprocessing must match training exactly

Model **v4** was trained with these settings (training code: `make_dataset.py`).
If the app prepares images differently, the models give wrong answers **without any error**.

| Setting | Value |
|---|---|
| ELA | re-save as JPEG at **quality 90**, absolute difference, multiply by **20**, clip to 0–255 |
| ELA is computed on | the **full** image, **before** cropping |
| Field box | OCR box **tightened to the ink** (`ink_box`: look 4 px around it; ink = differs > 40 from the median of the border pixels) |
| Padding | 10 px × (image width / 1200), **not rounded**, clamped to the image; same box cut from RGB and ELA |
| Crop size | `fit()`: **128 high × 512 wide**, scale = min(128/h, 512/w), sizes cut with `int()`, Pillow bilinear, pasted at the **left edge, centred vertically**; fill: RGB = crop pixel (1, 1), ELA = black |
| Input | RGB (3) then ELA (3), each normalised with ImageNet mean/std |
| Models | two torchvision EfficientNet-B0, Dropout + Linear(1) head: `model/both.pt` (6 channels, new first conv) and `model/rgb.pt` (3 channels, original first conv; gets the RGB channels only) |
| Field score | (sigmoid(both) + sigmoid(rgb)) / 2 |
| Receipt result | EDITED if the highest field score ≥ `config.RECEIPT_CUTOFF` (**0.70**) |

`ink_box()` and `fit()` in `core/preprocess.py` are copies of the training code, and
`tests/test_preprocess.py` checks the app's crops against that code pixel by pixel. Any change to
these settings needs a retrained model.

The receipt cut-off is `RECEIPT_CUTOFF = 0.70` in `core/config.py`, chosen on 28 real receipts.
**Do not** use the cut-offs in `model/metrics.json` for the decision: they were chosen on synthetic
data. Only `config.SCORED_FIELDS` are scored (amount, amount2, date, from_account, to_account, the
fields used on those 28 receipts); scoring more fields would raise false alarms. The transaction ID
is read for the used-before check but not scored.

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

- Model: v4 (two models, averaged). The app code is updated for v4 on `feature/add-model`;
  `model/both.pt` and `model/rgb.pt` are in place (copied from Google Drive `runs_v4/`).
- The app (OCR, preprocessing, detector, database, three pages) is on `main`
  (shared look in `ui.py`, end-to-end check in `core/pipeline.py`).
- Field finding reads all six v4 templates (`tests/ocr_samples/` holds EasyOCR output for each).
  Layouts are recognised by label words, because the bank names on synthetic receipts are random.
  ACLEDA receipts in Khmer are read by row order (`KHMER_ACLEDA_ROWS`): EasyOCR cannot read Khmer.
- Synthetic demo receipts are in `data/demo/`.
- Decisions so far are recorded in `docs/decisions.md`. Add new ones there.
