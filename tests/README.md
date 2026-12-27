# Tests

Run them with `python -m pytest tests`.

| File | What it checks |
|---|---|
| `test_preprocess.py` | Crops are pixel-for-pixel the same as the v5 training code (`ink_box`, padding, `fit`), copied into the test; ELA settings (quality 90, scale 20) and ELA on the full image before cropping; RGB then ELA, ImageNet normalisation |
| `test_ocr.py` | Each of the six v4 templates is read correctly, using real EasyOCR output saved in `ocr_samples/` (synthetic receipts); fields are found to the right of or below their labels; split label words are joined; the amount is the big number and a second amount becomes amount2; names are not read; the layout is detected |
| `test_detector.py` | EDITED / GENUINE uses the highest field score and the 0.36 cut-off; the model loads, and a field score is its probability from the RGB channels (skipped if torch is not installed); a missing or wrong model file gives a clear error |
| `test_metrics.py` | `metrics.json` and `cutoff_table.csv` (Model page only) are read with clear errors |
| `test_db.py` | A saved check reads back; duplicates are found by transaction ID or image; filters work; search text cannot change the query; no image columns |
| `test_pipeline.py` | The full check with a stand-in OCR reader and scorer, including the used-before warning |
| `test_pages.py` | Every page runs without errors (Streamlit's app tester), with and without the model files |

The tests use a temporary folder for the database and model files, so they never touch
`data/receipts.db` or `model/`.
