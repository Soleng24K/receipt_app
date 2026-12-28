# Known issues

Problems we know about and will work on later. When one is fixed, move the reason to `decisions.md` and
delete it here. Do not use set 2 (the final test) to tune a fix: use other receipts.

Never write names, account numbers or IDs from a real receipt in this file. File names are enough.

## Real receipts that are not Genuine

| # | Bank | What happens | Seen on | Idea |
|---|---|---|---|---|
| 1 | WING | A transfer to another bank has a layout the app does not know: Date and Time, From Account, Recipient Name, Recipient Account, Recipient Bank, Payment Amount, Fee, Transaction ID, Transaction Hash. Result: **Please check** | `IMG_6698` | Add the layout to `config.ROW_LABELS` |
| 2 | WING | On the same layout, the bank name at the top was taken for a changed label. Result: **Edited** | `IMG_6691` | The rows must start at "Date and Time" (`core/groups.py`) |
| 3 | WING | A merchant ID with "@" in it does not pass the text rule | `IMG_6675` | Allow "@" in `text_rules.fits_label` |
| 4 | WING | A transaction hash that is read without any digit does not pass the text rule. Result: **Please check** | `IMG_6701`, `IMG_6702` | Allow 8 letters for the hash |
| 5 | WING | The model marks the transaction ID (0.565) and the second amount (0.388) of a real receipt. Result: **Edited** | `IMG_6675` | Train with WING pictures 1,652 px wide. The model learned 904 px only |
| 6 | ACLEDA | The app does not know all labels or rows. Result: **Edited** or **Please check** | `acleda_101`, `acleda_102`, `acleda_104` | Add the layouts to `config.ROW_LABELS` |
| 7 | ACLEDA | The model marks the name at the top (0.632) or the second amount (0.395) of a real receipt. Result: **Edited** | `acleda_107`, `acleda_105` | More real ACLEDA receipts in the next training |
| 8 | ACLEDA | A date in Khmer cannot be read, and the model is not sure about it. Result: **Please check** | `acleda_002` | OCR that can read Khmer |

`IMG_...` are real WING screenshots (1,652 px wide) that are not in set 1 or set 2. `acleda_1xx` are in set 2.

## Edits that are missed

| # | Bank | What happens | Seen on |
|---|---|---|---|
| 9 | WING | An edited account number scores only 0.25. Result: **Genuine** | `wing_004_edit_account` |
| 10 | WING | Most edits are missed when the picture was made smaller (1 of 10 caught at 900 px wide) | final test, see `model/MODEL_CARD.md` |

## Add a new one

Write the bank, the layout, the file name, the result of the app, the right result, and the reason the app gives.
