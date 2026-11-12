# Tests

Checks to add as the code is written:

- `test_preprocess.py`: ELA and crops have the same settings as training (quality 90, scale 20, 128 x 512).
- `test_detector.py`: the model loads and returns one probability per field.
- `test_db.py`: a saved check can be read back, and a duplicate transaction ID is found.

Run them with `python -m pytest tests`.
