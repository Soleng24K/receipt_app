# Known issues

Problems we know about and will work on later. When one is fixed, move the reason to `decisions.md` and
delete it here. Do not use set 2 (the final test) to tune a fix: use other receipts.

Never write names, account numbers or IDs from a real receipt in this file. File names are enough.

## Real receipts that are not Genuine

| # | Bank | What happens | Seen on | Idea |
|---|---|---|---|---|
| 5 | WING | The model marks the transaction ID of a real receipt (0.565). Result: **Edited** | `IMG_6675` | See "The score moves" below. Train with WING pictures 1,652 px wide: the model learned 904 px only |
| 7 | ACLEDA | The model marks a value of a real receipt, most often the name at the top or an amount. Result: **Edited** on 15 of 60 receipts | `IMG_6651`, `IMG_6653` to `IMG_6656`, `photo_7`, `8`, `13`, `32`, `33`, `45`, `54`, `63`, `64`, `69`; in set 2 `acleda_105`, `acleda_107` | See "The score moves" below. More real ACLEDA receipts in the next training |
| 8 | ACLEDA | A date in Khmer cannot be read, and the model is not sure about it. Result: **Please check** | `acleda_002` | OCR that can read Khmer |
| 11 | ACLEDA | The layouts of three receipts in set 2 were not known on the final test. Layouts were added since then, but set 2 is used and was not run again, so we do not know if these three are right now | `acleda_101`, `acleda_102`, `acleda_104` | Try new receipts of the same kind |
| 14 | ABA | ABA itself printed `@BAKONG_TRN_HASH` in the place of the Bakong hash. Result: **Please check** | `IMG_6553`, `photo_69` | Nothing to fix in the app: the receipt has no hash, so a person must look at it |
| 15 | ABA | The model is not sure about a name in Khmer. Result: **Please check** on 4 of 106 receipts | `IMG_6637`, `IMG_6538`, `IMG_6485`, `IMG_6549` | More Khmer names in the next training, and OCR that can read Khmer |
| 16 | ABA | On a narrow screen ABA prints a long account in two lines, and the first line is taken for a value without a label. Result: **Please check** | `IMG_0963` | Join the two lines, as for "Purpose" (ACLEDA) |
| 17 | ABA | The model did not learn the "APV", "Purchase #" and "Transaction #" of shop payments. The app scores them, but we do not know if it finds an edit there | all shop payments | Edit some by hand and check them. Add them to the next training |

`IMG_...` and `photo_...` are real screenshots that are not in set 1 or set 2 (WING: 1,652 px wide).
The ABA ones come from random samples of the 411 receipts that we have. `acleda_1xx` are in set 2.

### The score moves (5 and 7)

The app cuts these values in the right place, but the score changes a lot when the crop is a few pixels larger or
smaller. The transaction ID of `IMG_6675` has 0.565, 0.001, 0.001, 0.105 and 0.002 on five crops. On the edited
receipts of set 1 that are flagged now, at least one value stays high on all of them. We measured what happens when a value is flagged only if all five crops are at 0.36 or
more (margins of 0.5 to 1.7 times the padding, the same range as in training):

| | One crop (the app now) | All five crops |
|---|---|---|
| 60 real ACLEDA receipts flagged | 15 | 4 |
| 29 real WING receipts flagged | 1 | 0 |
| 30 edited receipts of set 1 flagged | 29 | 29 |

This is **not** in the app. It changes what the score means, and the cut-off belongs to one crop. 18 of the 30
edited receipts are in the training data too, so it needs a check on new edited receipts first.

## Edits that are missed

| # | Bank | What happens | Seen on |
|---|---|---|---|
| 9 | WING | An edited account number scores only 0.25. Result: **Genuine** | `wing_004_edit_account` |
| 10 | WING | Most edits are missed when the picture was made smaller (1 of 10 caught at 900 px wide) | final test, see `model/MODEL_CARD.md` |

## Add a new one

Write the bank, the layout, the file name, the result of the app, the right result, and the reason the app gives.
