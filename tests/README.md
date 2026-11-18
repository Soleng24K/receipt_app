# Tests

Run them with `python -m pytest tests`.

| File | What it checks |
|---|---|
| `test_preprocess.py` | ELA and crops use the training settings (quality 90, scale 20, 10 px padding at 1200 px, 128 x 512, RGB then ELA, ImageNet normalisation); ELA is made on the full image before cropping |
| `test_ocr.py` | Fields are found to the right of or below their labels; the amount is the big money text; the layout is detected |
| `test_detector.py` | EDITED / GENUINE uses the highest field score; the model loads and gives one probability per field (skipped if torch is not installed) |
| `test_metrics.py` | Cut-offs come from `metrics.json`; `cutoff_table.csv` is read with clear errors |
| `test_db.py` | A saved check reads back; duplicates are found by transaction ID or image; filters work; search text cannot change the query; no image columns |
| `test_pipeline.py` | The full check with a stand-in OCR reader and scorer, including the used-before warning |
| `test_pages.py` | Every page runs without errors (Streamlit's app tester), with and without the model files |

The tests use a temporary folder for the database and model files, so they never touch
`data/receipts.db` or `model/`.
