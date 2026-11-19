"""Paths and constants. Every other file imports them from here.

Must match the training code exactly (see CLAUDE.md):
ELA quality 90, ELA scale 20, box tightened to the ink, crop 128 x 512 with fit(), ImageNet
normalisation. Model v4 = two models (RGB + ELA, and RGB only) whose scores are averaged.
"""

from __future__ import annotations

from pathlib import Path

# --- Paths -------------------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "model"
BOTH_WEIGHTS_PATH = MODEL_DIR / "both.pt"  # 6 input channels: RGB + ELA  (runs_v4/both/best.pt)
RGB_WEIGHTS_PATH = MODEL_DIR / "rgb.pt"    # 3 input channels: RGB only   (runs_v4/rgb/best.pt)
METRICS_PATH = MODEL_DIR / "metrics.json"          # optional: test results for the Model page
CUTOFF_TABLE_PATH = MODEL_DIR / "cutoff_table.csv"  # optional: trade-off chart on the Model page
DATA_DIR = ROOT / "data"
DB_PATH = DATA_DIR / "receipts.db"
DEMO_DIR = DATA_DIR / "demo"

# --- Decision ----------------------------------------------------------------------------------
# A receipt is EDITED when its highest field score is at or above this.
# Field score = average of the two models. Chosen on 28 real receipts (v4). Do NOT use the
# cut-offs in metrics.json: they were chosen on synthetic data.
RECEIPT_CUTOFF = 0.70

# --- Preprocessing (must match make_dataset.py / the v4 training code) -------------------------
ELA_QUALITY = 90          # re-save as JPEG at this quality
ELA_SCALE = 20            # multiply the absolute difference by this, then clip to 0-255
INK_PAD_PX = 4            # ink_box(): look this far around the OCR box for the text
INK_THRESHOLD = 40        # ink_box(): a pixel is ink if it differs from the edge median by more
FIELD_PAD_PX = 10         # padding around the tightened box, in pixels at the reference width
PAD_REF_WIDTH = 1200      # padding = FIELD_PAD_PX * image_width / PAD_REF_WIDTH (not rounded)
CROP_H = 128
CROP_W = 512
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# --- Receipts ----------------------------------------------------------------------------------
BANK_LAYOUTS = ("ABA", "ACLEDA", "WING")
IMAGE_TYPES = ("png", "jpg", "jpeg")
MAX_UPLOAD_MB = 10        # keep in step with .streamlit/config.toml [server] maxUploadSize
HISTORY_MAX_ROWS = 200    # newest checks shown on the History page

# Fields the app reads, in display order: key -> label shown to the user.
FIELDS: dict[str, str] = {
    "amount": "Amount",
    "amount2": "Second amount",
    "trx_id": "Transaction ID",
    "date": "Date and time",
    "from_account": "From account",
    "to_account": "To account",
}

# Fields the model scores. The same fields as the 28 real test receipts that set RECEIPT_CUTOFF:
# scoring more fields would raise the false alarm rate above what was measured.
# The transaction ID is read (for the used-before check) but not scored.
SCORED_FIELDS: tuple[str, ...] = ("amount", "amount2", "date", "from_account", "to_account")

# Words printed next to each field on the receipt (lower case). Longer phrases win over shorter ones,
# so "to account" is not mistaken for "account". Tuned on the demo receipts in data/demo/.
# - "amount2" has no labels of its own: the second amount found becomes amount2 (see core/ocr.py).
# - "account" is an account label that does not say from or to ("Account No." on ACLEDA): the
#   first one on the receipt is the receiver's (to_account), the next the payer's (from_account).
# - A reference number counts as the transaction ID when it comes first; the transaction ID is
#   only used for the used-before check.
FIELD_LABELS: dict[str, tuple[str, ...]] = {
    "amount": ("amount", "total amount", "original amount", "you paid", "transfer amount",
               "payment amount"),
    "trx_id": ("trx. id", "trx id", "transaction id", "transaction no.", "transaction no",
               "transaction number", "txn id", "trx. no", "external txn ref", "reference no.",
               "reference no", "reference #", "reference number"),
    "date": ("transaction date", "date and time", "date & time", "date", "date/time"),
    "from_account": ("from account", "from acc", "sender account", "source account",
                     "debit account"),
    "to_account": ("to account", "to acc", "beneficiary account", "receiver account"),
    "account": ("account", "account no.", "account number"),
}

# ACLEDA receipts in Khmer: EasyOCR cannot read Khmer, so their labels are never found. The value
# rows below the big amount are always in this order (None = a name, which the app does not read).
KHMER_ACLEDA_ROWS: tuple[str | None, ...] = (
    None, "to_account", "amount2", None, "from_account", "trx_id", "date")

# Words that point to each layout (lower case). The bank names on the synthetic receipts are random
# fictional names (Sample Bank, Demo Bank, ...), so layouts are recognised by their label words.
LAYOUT_KEYWORDS: dict[str, tuple[str, ...]] = {
    "ABA": ("aba", "aba bank", "trx. id", "trx id", "original amount", "reference #",
            "bakong hash", "received from", "transaction date"),
    "ACLEDA": ("acleda", "acleda bank", "beneficiary", "transaction qr from", "qr", "paid from",
               "account no", "external txn ref", "reference no", "from bank"),
    "WING": ("wing", "wing bank", "transaction details", "transaction hash", "merchant id",
             "merchant name", "merchant bank", "payment amount"),
}

OCR_LANGUAGES = ("en",)

# Field box colours on the receipt preview (RGB)
BOX_OK_RGB = (30, 142, 90)
BOX_FLAG_RGB = (209, 47, 47)
