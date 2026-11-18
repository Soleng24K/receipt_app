"""Paths and constants. Every other file imports them from here.

Must match the training code exactly (see CLAUDE.md):
ELA quality 90, ELA scale 20, crop 128 x 512, 6-channel input (RGB + ELA), ImageNet normalisation.
Cut-offs are read from model/metrics.json, never hard-coded.
"""

from __future__ import annotations

from pathlib import Path

# --- Paths -------------------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "model"
WEIGHTS_PATH = MODEL_DIR / "best.pt"
METRICS_PATH = MODEL_DIR / "metrics.json"
CUTOFF_TABLE_PATH = MODEL_DIR / "cutoff_table.csv"
DATA_DIR = ROOT / "data"
DB_PATH = DATA_DIR / "receipts.db"
DEMO_DIR = DATA_DIR / "demo"

# --- Preprocessing (must match make_dataset.py / common.py) ------------------------------------
ELA_QUALITY = 90          # re-save as JPEG at this quality
ELA_SCALE = 20            # multiply the absolute difference by this, then clip to 0-255
FIELD_PAD_PX = 10         # padding around a field box, in pixels at the reference width
PAD_REF_WIDTH = 1200      # padding is scaled by image_width / PAD_REF_WIDTH
CROP_H = 128
CROP_W = 512
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Not written down in CLAUDE.md. CHECK against common.py before trusting the scores:
CROP_RESAMPLE = "bilinear"  # filter used to resize a crop: "bilinear", "bicubic", "lanczos", "nearest"
CROP_ALIGN = "center"       # where the resized crop sits in the 128 x 512 canvas: "center" or "top-left"

# --- Receipts ----------------------------------------------------------------------------------
BANK_LAYOUTS = ("ABA", "ACLEDA", "WING")
IMAGE_TYPES = ("png", "jpg", "jpeg")
MAX_UPLOAD_MB = 10        # keep in step with .streamlit/config.toml [server] maxUploadSize
HISTORY_MAX_ROWS = 200    # newest checks shown on the History page

# Fields the app looks for, in display order: key -> label shown to the user.
FIELDS: dict[str, str] = {
    "amount": "Amount",
    "trx_id": "Transaction ID",
    "date": "Date and time",
    "receiver": "Receiver",
    "account": "Account",
    "reference": "Reference no.",
}

# Words printed next to each field on the receipt (lower case). Longer phrases win over shorter ones,
# so "to account" is not mistaken for "to". Tune these with the demo receipts in data/demo/.
FIELD_LABELS: dict[str, tuple[str, ...]] = {
    "amount": ("amount", "total amount", "original amount", "you paid", "transfer amount"),
    "trx_id": ("trx. id", "trx id", "transaction id", "transaction no.", "transaction no",
               "transaction number", "txn id", "trx. no"),
    "date": ("transaction date", "date and time", "date & time", "date", "date/time"),
    "receiver": ("to", "beneficiary", "beneficiary name", "receiver", "receiver name", "paid to"),
    "account": ("to account", "account", "beneficiary account", "receiver account",
                "account number", "account no."),
    "reference": ("reference #", "reference", "reference no.", "reference no", "ref no.", "ref. no",
                  "remark"),
}

# Words that point to each layout (lower case). TODO: add the fictional bank names used in the
# synthetic templates (make_dataset.py), so the demo receipts are recognised too.
LAYOUT_KEYWORDS: dict[str, tuple[str, ...]] = {
    "ABA": ("aba", "aba bank", "trx. id"),
    "ACLEDA": ("acleda", "acleda bank", "beneficiary"),
    "WING": ("wing", "wing bank"),
}

OCR_LANGUAGES = ("en",)

# Field box colours on the receipt preview (RGB)
BOX_OK_RGB = (30, 142, 90)
BOX_FLAG_RGB = (209, 47, 47)
