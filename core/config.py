"""Paths and constants. Every other file imports them from here.

Must match the training code exactly (see CLAUDE.md):
ELA quality 90, ELA scale 20, box tightened to the ink, crop 128 x 512 with fit(), ImageNet
normalisation. Model v6 = one model that reads the normal (RGB) crop of each field.
"""

from __future__ import annotations

from pathlib import Path

# --- Paths -------------------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "model"
RGB_WEIGHTS_PATH = MODEL_DIR / "rgb.pt"  # 3 input channels: RGB only (runs_v6/from_v5/best.pt)
METRICS_PATH = MODEL_DIR / "metrics.json"          # optional: test results for the Model page
CUTOFF_TABLE_PATH = MODEL_DIR / "cutoff_table.csv"  # optional: trade-off chart on the Model page
DATA_DIR = ROOT / "data"
DB_PATH = DATA_DIR / "receipts.db"
DEMO_DIR = DATA_DIR / "demo"

# --- Decision ----------------------------------------------------------------------------------
# A receipt is EDITED when its highest field score is at or above this. It belongs to the model file:
# train.py (v6) chose it on receipts the model never trained on (41 real, 26 edited by hand), and it
# is the "cutoff" in runs_v6/from_v5/metrics.json. Change the model and the cut-off together.
RECEIPT_CUTOFF = 0.58
# The second look: a value at or above the cut-off is cut again with these margins (left, top, right, bottom, as
# parts of the normal padding). The model must mark it on most of these cuts too (MARKED_CUTS).
# The training code used margins of 0.5 to 1.7, so the model knows all of these cuts.
SECOND_LOOK = ((0.6, 0.6, 0.6, 0.6), (1.6, 1.6, 1.6, 1.6), (0.6, 1.6, 1.6, 0.6), (1.6, 0.6, 0.6, 1.6))
# A value is "edited" when the model marks it on at least this many of the five cuts (the normal one and the four above).
MARKED_CUTS = 3
# Text rules that are enough for "edited": the bank itself prints these numbers two times, and they never differ on
# our real receipts. The other rules compare names, which OCR often reads wrong, so they only mean "please check".
EDIT_RULES: tuple[str, ...] = ("date and ID", "same amount")
READ_WELL = 0.5  # OCR must be at least this sure about both values, else it is only "please check"

# --- Preprocessing (must match cut() and fit() in make_data.py, the v6 training code) ----------
ELA_QUALITY = 90          # re-save as JPEG at this quality
ELA_SCALE = 20            # multiply the absolute difference by this, then clip to 0-255
INK_PAD_PX = 4            # ink_box(): look this far around the OCR box for the text
INK_THRESHOLD = 40        # ink_box(): a pixel is ink if it differs from the edge median by more
FIELD_PAD_PX = 10         # padding around the tightened box, in pixels at the reference width
PAD_REF_WIDTH = 1200      # padding = FIELD_PAD_PX * image_width / PAD_REF_WIDTH (not rounded)
SIGNED_FIELDS = ("amount2", "debit")  # rows with a "-" or "+" in front. value_box() looks for it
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
    "external_id": "External ID",
    "hash": "Transaction hash",
    "fee": "Fee",
    "total": "Total",
    "exchange_rate": "Exchange rate",
    "outlet": "Outlet",
    "remark": "Remark",
    "apv": "Approval code",
    "purchase": "Purchase number",
    "trx_no": "Transaction number",
    "other": "Other value",  # the value of a row whose label the app does not know
}

# Fields the model scores: every value the app reads. The model learned all of them.
SCORED_FIELDS: tuple[str, ...] = tuple(FIELDS)

# Values that are not scored: the fee when it is only the word "Free". It is the same picture on every WING
# receipt. Model v5 learned it from pictures 904 px wide only, and on real screenshots 1,652 px wide it gave
# 0.625 each time. A fee with a number is scored.
NOT_SCORED_TEXT: dict[str, str] = {"fee": "Free"}

# Values that every receipt of the bank has. When one is missing, the app says "Please check" and does
# not show the green result, because an edit could hide in a value that nobody looked at.
MUST_FIND: dict[str, tuple[str, ...]] = {
    "ABA": ("amount", "amount2", "name_top", "trx_id", "id2", "date"),
    "ACLEDA": ("amount", "amount2", "name_top", "trx_id", "date", "sender", "receiver"),
    "WING": ("amount", "amount2", "trx_id", "date"),
}

# ABA has no date in the ID, but the number always goes up: about 70 million a day at the end of 2026. So the ID shows
# about which day it is from (core/text_rules.py). Day -> the first 5 digits of the 11-digit "Trx. ID" at the start of
# that day. Worked out from 64 real receipts, so these are not IDs of real receipts.
# Keep it up to date: add a line from a new real receipt every month (the day, and the first 5 digits of its ID).
ABA_ID_POINTS: dict[tuple[int, int, int], int] = {
    (2025, 10, 1): 42280, (2025, 10, 16): 42967, (2025, 11, 1): 43741, (2025, 11, 16): 44490, (2025, 12, 1): 45239,
    (2025, 12, 16): 45988, (2026, 1, 1): 46796, (2026, 1, 16): 47587, (2026, 2, 1): 48430, (2026, 2, 16): 49253,
    (2026, 3, 1): 49972, (2026, 3, 16): 50775, (2026, 4, 1): 51666, (2026, 4, 16): 52472, (2026, 5, 1): 53242,
    (2026, 5, 16): 54080, (2026, 6, 1): 54985, (2026, 6, 16): 55832, (2026, 7, 1): 56657, (2026, 7, 16): 57572,
    (2026, 8, 1): 58501, (2026, 8, 16): 59447, (2026, 9, 1): 60415, (2026, 9, 16): 61332, (2026, 10, 1): 62241,
    (2026, 10, 16): 63222, (2026, 11, 1): 64255, (2026, 11, 16): 65223, (2026, 12, 1): 66192, (2026, 12, 16): 67166,
}
ABA_ID_DAYS_OFF = 2.0     # the date can be this many days away from the day of the ID (1.3 at most on 118 real receipts)
ABA_ID_DRIFT = 1 / 8      # after the last point the app must guess: one day more for every 8 days (6 days after 60 days)

# Words printed next to each field on the receipt (lower case). Longer phrases win over shorter ones,
# so "to account" is not mistaken for "account". Tuned on the demo receipts in data/demo/.
# - "amount2" has no labels of its own: the second amount found becomes amount2 (see core/ocr.py).
# - "account" is an account label that does not say from or to ("Account No." on ACLEDA): it belongs
#   to the person in the row above it, the receiver (to_account) or the payer (from_account).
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
    "to_account": ("to account", "to acc", "beneficiary account", "receiver account", "recipient account"),
    "account": ("account", "account no.", "account number"),
    "debit": ("debit amount",),
    "hash": ("transaction hash", "bakong hash"),
    "merchant_id": ("merchant id", "consumer id"),
    "sender": ("sender", "paid from", "payer"),
    "receiver": ("receiver", "recipient name", "merchant name", "seller"),
    "bank": ("bank", "from bank", "merchant bank", "recipient bank", "beneficiary bank"),
    "name_top": ("transfer to", "received from", "paid by"),
    "external_id": ("external #",),
    "fee": ("fee",),
    "total": ("total",),
    "exchange_rate": ("exchange rate",),
    "outlet": ("outlet",),
    "remark": ("remark", "purpose"),
    "apv": ("apv",),
    "purchase": ("purchase #",),
}

# Values that are words, so they are also taken when they have no digit in them.
WORD_FIELDS: tuple[str, ...] = ("sender", "receiver", "bank", "name_top", "fee", "outlet", "remark")

# The rows of ABA receipts after the first one.
_ABA_ROWS: tuple[tuple[str, ...], ...] = (
    ("From account", "Original amount", "Reference #", "To account", "Transaction date"),
    ("From account", "Original amount", "Reference #", "Sender", "To account", "Transaction date"),
    ("Consumer ID", "External #", "From account", "Original amount", "Reference #", "Transaction date"),  # bill
    ("Bakong hash #", "Bank", "From account", "Original amount", "Reference #", "Seller", "Transaction date"),
    ("APV", "From account", "Original amount", "Purchase #", "Reference #", "Seller", "Transaction date"),  # paid in a shop
    # Received by a shop
    ("Bank", "Original amount", "Outlet", "Payer", "Reference #", "To account", "Transaction #", "Transaction date",
     "Transaction hash #"),
    ("Bank", "Original amount", "Outlet", "Payer", "Reference #", "To account", "Transaction date", "Transaction hash #"),
    ("Bank", "Original amount", "Outlet", "Payer", "Reference #", "Remark", "To account", "Transaction date",
     "Transaction hash #"),
)
# The groups: one row is one group, a label and its value. These are the labels of every layout we know, from
# top to bottom ("" = a label in Khmer, which the app cannot read). A bank always prints the same labels in
# the same letters, so another label is a sign of editing (core/groups.py). Add a new layout here.
ROW_LABELS: dict[str, tuple[tuple[str, ...], ...]] = {
    # The first label is "Trx. ID", or the same in Khmer.
    "ABA": tuple((first, *rows) for rows in _ABA_ROWS for first in ("Trx. ID", "")),
    "ACLEDA": (
        ("External Txn Ref", "Date", "Receiver", "Account No.", "Amount", "Paid From", "Account No.", "From Bank",
         "Reference No."),
        ("External Txn Ref", "Date", "Receiver", "Account No.", "Amount", "Paid From", "Account No.", "From Bank",
         "Purpose", "Reference No."),
        ("Receiver", "Account No.", "Amount", "Paid From", "Account No.", "Exchange Rate", "Reference No.", "Date"),
        ("Receiver", "Account No.", "Amount", "Paid From", "Account No.", "Reference No.", "Date"),
        ("Paid From", "Account No.", "Debit Amount", "Receiver", "Amount", "Reference No.", "Date"),
        ("External Txn Ref", "Date", "From Account", "Account No.", "Debit Amount", "To Account", "Beneficiary Bank",
         "Reference No."),  # paid with KHQR
    ),
    "WING": (
        ("Date and Time", "From Account", "Merchant Name", "Merchant ID", "Merchant Bank", "Payment Amount", "Fee",
         "Transaction ID", "Transaction Hash"),
        ("Date and Time", "From Account", "Recipient Name", "Recipient Account", "Amount", "Fee", "Transaction ID"),
        ("Date and Time", "From Account", "Recipient Name", "Recipient Account", "Recipient Bank", "Payment Amount", "Fee",
         "Transaction ID", "Transaction Hash"),
        ("Date and Time", "Amount", "Fee", "Total", "Transaction ID"),
    ),
}
# Labels that only core/groups.py looks for. "Transaction #" is too short for FIELD_LABELS: the titles of ACLEDA and
# WING start with the same word.
ROW_ONLY_LABELS: dict[str, str] = {"Transaction #": "trx_no"}
# The title at the top. It is always there (ABA has one only for transfers, so it is not in this list).
TITLES: dict[str, tuple[str, ...]] = {
    "ACLEDA": ("Transaction KHQR from", "Transaction QR from", "Transaction KHQR to"),
    "WING": ("Transaction Details",),
}
TWO_LINE_LABELS = ("Purpose",)  # a long value of these goes on on a second line, close under the first one
TWO_LINE_GAP = 0.85       # the second line is less than this many rows below the first one (0.7 on our receipts)
LABEL_ALIKE = 0.75        # how much of a label must be the same letters. OCR can read a letter or two wrong
LABEL_READABLE = 0.5      # OCR is less sure than this about labels in Khmer (0.49 at most on our receipts)
LABEL_READABLE_IN_KHMER = 0.8  # the same for receipts where all labels are in Khmer. Higher, to be on the safe side
NAME_READABLE = 0.2       # OCR is less sure than this about names in Khmer (0.12 at most). Latin names have 0.26 or more
KHMER_NAME_DIGITS = 7      # a name at the top that is read as at most this many digits is a name in Khmer, like "648 38"
DIGIT_NAME_READABLE = 0.5  # the same for a name that is read as digits, which OCR does with some Khmer names (0.4 at most)
CIRCLE_SIZE = 0.35        # the letters in the ABA circle are at least this high, compared with the big amount (0.42 on
                          # our receipts). The text in a shop logo is smaller (0.28)
LABEL_SIZE_DIFFERENCE = 0.1  # letters of a label differ by 1 pixel at most on our real receipts
FOOTER_WORDS = ("call center", "disclaimer")  # lines below the rows
ROWS_ABOVE = 1.25         # a line this many rows above the first known label can be a row. WING logos are at 1.4

# ACLEDA receipts in Khmer: EasyOCR cannot read Khmer, so their labels are never found. The value
# rows below the big amount are always in one of these orders. Some have the same number of rows; then the
# values show which one it is (core/ocr.py, _rows_by_order).
KHMER_ACLEDA_ROWS: tuple[tuple[str, ...], ...] = (
    ("receiver", "to_account", "amount2", "sender", "from_account", "trx_id", "date"),    # received (QR)
    ("sender", "from_account", "debit", "receiver", "amount2", "trx_id", "date"),         # paid (QR)
    ("trx_id", "date", "sender", "from_account", "debit", "receiver", "bank", "id2"),     # paid (KHQR)
    ("sender", "from_account", "debit", "receiver", "amount2", "exchange_rate", "trx_id", "date"),  # paid in another currency
    ("sender", "from_account", "debit", "receiver", "to_account", "amount2", "trx_id", "date"),     # transfer to an account
    ("trx_id", "date", "receiver", "to_account", "amount2", "sender", "from_account", "bank", "id2"),  # received (KHQR)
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
# These names are also on receipts and screens of other banks. So they only show the layout when OCR read a label
# too. "ACLEDA" is not here: OCR cannot read its labels in Khmer, so the name can be all there is.
BANK_NAMES = ("aba", "aba bank", "wing", "wing bank")

OCR_LANGUAGES = ("en",)

# Field box colours on the receipt preview (RGB)
BOX_OK_RGB = (30, 142, 90)
BOX_FLAG_RGB = (209, 47, 47)
BOX_UNSURE_RGB = (176, 120, 0)
BOX_GROUP_RGB = (42, 120, 214)
