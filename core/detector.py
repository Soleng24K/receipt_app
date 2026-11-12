"""Load the trained model and score receipt fields.

- load_model() -> EfficientNet-B0 with 6 input channels, weights from model/best.pt
- score_fields(crops) -> probability "edited" for each field
- decide(scores) -> GENUINE / EDITED using the receipt cut-off from model/metrics.json
Owner: Thy Sovanrina.
"""
