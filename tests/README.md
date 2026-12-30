# Tests

Run them with `python -m pytest tests`.

| File | What it checks |
|---|---|
| `test_preprocess.py` | Crops are pixel-for-pixel the same as the training code (v5 and v6) (`ink_box`, padding, `fit`), copied into the test; ELA settings (quality 90, scale 20) and ELA on the full image before cropping; RGB then ELA, ImageNet normalisation |
| `test_ocr.py` | Each of the six v4 templates is read correctly, using real EasyOCR output saved in `ocr_samples/` (synthetic receipts); fields are found to the right of or below their labels; split label words are joined; the amount is the big number (also below 10 USD) and a second amount becomes amount2; names and both IDs are read; "Received from NAME" is cut into label and name; ACLEDA receipts in Khmer are read by row order; the layout is detected |
| `test_groups.py` | Every row of a real receipt is right; a changed, erased or bigger label, a missing or moved row and a changed title are found; labels in Khmer are not checked; the value of a changed row still gets a score |
| `test_text_rules.py` | A real receipt has no problem; a value of another kind (an amount in the place of an ID) and a changed name, amount, date or time are found; text that cannot be read well is "not checked"; the day inside ACLEDA and WING IDs |
| `test_detector.py` | EDITED / GENUINE uses the highest field score and the 0.58 cut-off; the model loads, and a field score is its probability from the RGB channels (skipped if torch is not installed); a missing or wrong model file gives a clear error |
| `test_metrics.py` | `metrics.json` and `cutoff_table.csv` (Model page only) are read with clear errors |
| `test_db.py` | A saved check reads back; duplicates are found by transaction ID or image; filters work, also Please check; an older file gets the `warnings` column; search text cannot change the query; no image columns |
| `test_pipeline.py` | The full check with a stand-in OCR reader and scorer, including the used-before warning; every value is scored; a missing value, text that does not fit, a small picture or an unknown layout means Please check |
| `test_check_folder.py` | The folder check counts the results for each bank and keeps no text from the receipts |
| `test_pages.py` | Every page runs without errors (Streamlit's app tester), with and without the model files |

The tests use a temporary folder for the database and model files, so they never touch
`data/receipts.db` or `model/`.
