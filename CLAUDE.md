# CLAUDE.md

Notes for AI coding assistants (Claude Code and similar) working in this repository.
Read this before changing any code.

## What this project is

A Streamlit app that checks whether a payment receipt screenshot (ABA, ACLEDA, WING) was edited.
OCR finds the fields, a trained EfficientNet-B0 scores each field, and SQLite stores every check
and flags duplicates. University class project (M1), deadline around 20 December 2026.

## Commands

```bash
pip install -r requirements.txt     # install
streamlit run app.py                # run the app
python -m pytest tests              # run the checks
```

## Architecture

- `app.py` is the Verify page (home). `pages/` holds the other pages. Streamlit orders pages by
  file name, so keep the number prefixes (`1_History.py`, `2_Model.py`).
- **All logic lives in `core/`.** Pages only build the UI and call `core/`.
  `core/` must not import `streamlit`, so it can be tested without the app.
- Load the model once with `@st.cache_resource`; keep results across reruns in `st.session_state`.
- Paths and constants live in `core/config.py` only. Do not hard-code them elsewhere.

## CRITICAL: preprocessing must match training exactly

The model was trained with these settings (see the training code, `make_dataset.py` and `common.py`).
If the app prepares images differently, the model gives wrong answers **without any error**.

| Setting | Value |
|---|---|
| ELA | re-save as JPEG at **quality 90**, absolute difference, multiply by **20**, clip to 0–255 |
| ELA is computed on | the **full** image, **before** cropping |
| Field crop | field box + 10 px padding (scaled to image width / 1200) |
| Crop size | **128 high × 512 wide**, keep aspect ratio, pad the rest (RGB: the crop's corner colour, ELA: black) |
| Input | 6 channels: RGB (3) then ELA (3), each normalised with ImageNet mean/std |
| Model | torchvision EfficientNet-B0, first conv changed to 6 channels, one output (sigmoid = P(edited)) |
| Receipt result | EDITED if the highest field probability ≥ the receipt cut-off |

The cut-offs come from `model/metrics.json` (`field_level.threshold`, `receipt_level.threshold`).
Never hard-code them; read them from that file. Any change to these settings needs a retrained model.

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

- Model: training the final version (v3) in Colab; files will be copied into `model/`
  (expected formats in `model/README.md`).
- First full version of OCR, preprocessing, detector, database and all three pages is on
  `feature/streamlit-app` (shared look in `ui.py`, end-to-end check in `core/pipeline.py`).
- Still to do:
  - confirm `CROP_RESAMPLE` and `CROP_ALIGN` in `core/config.py` against `common.py`;
  - tune `FIELD_LABELS` and `LAYOUT_KEYWORDS` on the synthetic demo receipts and add the
    templates' fictional bank names;
  - put synthetic demo receipts in `data/demo/`.
- Decisions so far are recorded in `docs/decisions.md`. Add new ones there.
