"""Paths and constants. Every other file imports them from here.

Must match the training code exactly (see CLAUDE.md):
ELA quality 90, ELA scale 20, box tightened to the ink, crop 128 x 512 with fit(), ImageNet
normalisation. Model v5 = one model that reads the normal (RGB) crop of each field.
"""

from __future__ import annotations

from pathlib import Path

# --- Paths -------------------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "model"
RGB_WEIGHTS_PATH = MODEL_DIR / "rgb.pt"  # 3 input channels: RGB only (runs_v5/rgb_aug/best.pt)
METRICS_PATH = MODEL_DIR / "metrics.json"          # optional: test results for the Model page
CUTOFF_TABLE_PATH = MODEL_DIR / "cutoff_table.csv"  # optional: trade-off chart on the Model page
DATA_DIR = ROOT / "data"
DB_PATH = DATA_DIR / "receipts.db"
DEMO_DIR = DATA_DIR / "demo"

# --- Decision ----------------------------------------------------------------------------------
# A receipt is EDITED when its highest field score is at or above this. It belongs to the model file:
# train.py (v5) chose it on receipts the model never trained on (9 real, 12 edited by hand), and it
# is the "cutoff" in runs_v5/rgb_aug/metrics.json. Change the model and the cut-off together.
RECEIPT_CUTOFF = 0.36

# --- Preprocessing (must match cut() and fit() in make_data.py, the v5 training code) ----------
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
# A picture less wide than this is always "Please check". Our receipts are 790 px wide or more. When we made
# them smaller, the model flagged more and more real ones: 3 of 30 at 90% of the size, 9 of 30 at 70% and
# 22 of 30 at 60%.
MIN_WIDTH = 700

# Fields the app reads, in display order: key -> label shown to the user.
FIELDS: dict[str, str] = {
    "amount": "Amount",
    "amount2": "Second amount",
    "debit": "Debit amount",
    "name_top": "Name at the top",
    "trx_id": "Transaction ID",
    "id2": "Second ID",
    "date": "Date and time",
    "sender": "Sender name",
    "from_account": "From account",
    "receiver": "Receiver name",
    "to_account": "To account",
    "bank": "Bank",
    "merchant_id": "Merchant ID",
    "hash": "Transaction hash",
}

# Fields the model scores: every value the app reads. v5 learned all of them, and on 30 real receipts
# the highest score of a name, an ID, a bank or a hash was 0.07 (exact boxes).
SCORED_FIELDS: tuple[str, ...] = tuple(FIELDS)

# Values that every receipt of the bank has. When one is missing, the app says "Please check" and does
# not show the green result, because an edit could hide in a value that nobody looked at.
MUST_FIND: dict[str, tuple[str, ...]] = {
    "ABA": ("amount", "amount2", "name_top", "trx_id", "id2", "date"),
    "ACLEDA": ("amount", "amount2", "name_top", "trx_id", "date", "sender", "receiver"),
    "WING": ("amount", "amount2", "trx_id", "date"),
}

# Words printed next to each field on the receipt (lower case). Longer phrases win over shorter ones,
# so "to account" is not mistaken for "account". Tuned on the demo receipts in data/demo/.
# - "amount2" has no labels of its own: the second amount found becomes amount2 (see core/ocr.py).
# - "account" is an account label that does not say from or to ("Account No." on ACLEDA): the
#   first one on the receipt is the receiver's (to_account), the next the payer's (from_account).
# - "trx_id" is the first ID on the receipt and is used for the used-before check. A reference number
#   counts when it comes first. The next ID on the receipt becomes "id2".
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
    "debit": ("debit amount",),
    "hash": ("transaction hash", "bakong hash"),
    "merchant_id": ("merchant id", "consumer id"),
    "sender": ("sender", "paid from", "payer"),
    "receiver": ("receiver", "recipient name", "merchant name", "seller"),
    "bank": ("bank", "from bank", "merchant bank"),
    "name_top": ("transfer to", "received from", "paid by"),
}

# Values that are words, so they are also taken when they have no digit in them.
WORD_FIELDS: tuple[str, ...] = ("sender", "receiver", "bank", "name_top")

# ACLEDA receipts in Khmer: EasyOCR cannot read Khmer, so their labels are never found. The value
# rows below the big amount are always in one of these orders.
KHMER_ACLEDA_ROWS: tuple[tuple[str, ...], ...] = (
    ("receiver", "to_account", "amount2", "sender", "from_account", "trx_id", "date"),    # received (QR)
    ("sender", "from_account", "debit", "receiver", "amount2", "trx_id", "date"),         # paid (QR)
    ("trx_id", "date", "sender", "from_account", "debit", "receiver", "bank", "id2"),     # paid (KHQR)
)
# The lines at the bottom of an ACLEDA receipt (call center). The rows end above them.
ACLEDA_FOOTER = ("24/7", "023 994 444", "015 999 233")

# Words that point to each layout (lower case). The bank names on the synthetic receipts are random
# fictional names (Sample Bank, Demo Bank, ...), so layouts are recognised by their label words.
LAYOUT_KEYWORDS: dict[str, tuple[str, ...]] = {
    "ABA": ("aba", "aba bank", "trx. id", "trx id", "original amount", "reference #",
            "bakong hash", "received from", "transaction date"),
    "ACLEDA": ("acleda", "acleda bank", "beneficiary", "transaction qr from", "qr", "paid from",
               "account no", "external txn ref", "reference no", "from bank", *ACLEDA_FOOTER),
    "WING": ("wing", "wing bank", "transaction details", "transaction hash", "merchant id",
             "merchant name", "merchant bank", "payment amount"),
}

OCR_LANGUAGES = ("en",)

# Field box colours on the receipt preview (RGB)
BOX_OK_RGB = (30, 142, 90)
BOX_FLAG_RGB = (209, 47, 47)
BOX_UNSURE_RGB = (176, 120, 0)
