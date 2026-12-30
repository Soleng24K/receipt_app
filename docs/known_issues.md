# Known issues

Problems we know about and will work on later. When one is fixed, move the reason to `decisions.md` and
delete it here. Do not use set 2 (the final test) to tune a fix: use other receipts.

Never write names, account numbers or IDs from a real receipt in this file. File names are enough.

## Real receipts that are not Genuine

| # | Bank | What happens | Seen on | Idea |
|---|---|---|---|---|
| 5 | WING | The model marks the transaction ID of a real receipt (0.565), but not on every cut. Result: **Please check** | `IMG_6675` | Train with WING pictures 1,652 px wide: the model learned 904 px only |
| 7 | ACLEDA | The model marks a value of a real receipt on every cut. Result: **Edited** on 3 of 60 receipts (two are the same picture) | `IMG_6651` (name at the top), `photo_54` = `photo_64` (amount); in set 2 `acleda_105`, `acleda_107` (not run again) | More real ACLEDA receipts in the next training |
| 18 | ACLEDA | The model marks a value of a real receipt, but not on every cut. Result: **Please check** on 12 of 60 receipts | `IMG_6653` to `IMG_6656`, `photo_7`, `8`, `13`, `32`, `33`, `45`, `63`, `69` | See "The score moves" below. More real ACLEDA receipts in the next training |
| 8 | ACLEDA | A date in Khmer cannot be read, and the model is not sure about it. Result: **Please check** | `acleda_002` | OCR that can read Khmer |
| 11 | ACLEDA | The layouts of three receipts in set 2 were not known on the final test. Layouts were added since then, but set 2 is used and was not run again, so we do not know if these three are right now | `acleda_101`, `acleda_102`, `acleda_104` | Try new receipts of the same kind |
| 14 | ABA | ABA itself printed `@BAKONG_TRN_HASH` in the place of the Bakong hash. Result: **Please check** | `IMG_6553`, `photo_69` | Nothing to fix in the app: the receipt has no hash, so a person must look at it |
| 15 | ABA | The model is not sure about a name in Khmer. Result: **Please check** on 4 of 106 receipts | `IMG_6637`, `IMG_6538`, `IMG_6485`, `IMG_6549` | More Khmer names in the next training, and OCR that can read Khmer |
| 16 | ABA | On a narrow screen ABA prints a long account in two lines, and the first line is taken for a value without a label. Result: **Please check** | `IMG_0963` | Join the two lines, as for "Purpose" (ACLEDA) |
| 17 | ABA | The model did not learn the "APV", "Purchase #" and "Transaction #" of shop payments. The app scores them, but we do not know if it finds an edit there | all shop payments | Edit some by hand and check them. Add them to the next training |
| 19 | ACLEDA | The model marks the "Reference No." of a real payment with KHQR (0.597), but not on every cut. Result: **Please check** | `AC_Real_Reciept` | See "The score moves" below. More real receipts of this layout in the next training |
| 20 | ACLEDA | A screen about a reward of the bank is not a payment, and the app does not know it. Result: **Please check**, and that is right | a picture from Facebook | Nothing to fix: it does not show that a customer paid |

`IMG_...` and `photo_...` are real screenshots that are not in set 1 or set 2 (WING: 1,652 px wide).
The ABA ones come from random samples of the 411 receipts that we have. `acleda_1xx` are in set 2.

### The score moves (5 and 18)

The app cuts these values in the right place, but the score changes a lot when the cut is a few pixels larger or
smaller. The transaction ID of `IMG_6675` has 0.565, 0.001, 0.001, 0.105 and 0.002 on five cuts. Since 29 Dec 2026
the app looks a second time at a marked value (`config.SECOND_LOOK`), and says Please check when the model does not
mark it on every cut. So these receipts are not Edited any more, but they are not Genuine either.

They cannot be Genuine with this model. 9 of the 15 ACLEDA receipts are marked on only one of the four other cuts, but
so are 9 of 168 values that we edited. If the app said Genuine there, it would miss those edits. A new training with
more real ACLEDA receipts must fix it.

## Edits that are missed

| # | Bank | What happens | Seen on |
|---|---|---|---|
| 9 | WING | An edited account number scores only 0.25. Result: **Genuine** | `wing_004_edit_account` |
| 10 | WING | Most edits are missed when the picture was made smaller (1 of 10 caught at 900 px wide) | final test, see `model/MODEL_CARD.md` |
| 21 | ACLEDA, WING | The model does not see an edited date on two new pictures. The text rule finds it, because the ID has the day in it. Result: **Please check**. For ABA see 23 | `AC_Fake_Reciept_date` (0.16), `wing_edit_date and time` (0.34) |
| 23 | ABA | The model misses edited dates: 3 of 6 new ones were Genuine, with 0.0 to 0.5 for the date. Now the date is compared with the day that the ID shows, and all 6 are Edited or **Please check**. Still missed: a changed time, and a date moved by a day or two (more days when the last point of `config.ABA_ID_POINTS` is old) | ABA pictures with an edited date, 29 Dec 2026 |

## Other

| # | Bank | What happens |
|---|---|---|
| 22 | WING | We have no WING receipt in riel, so we do not know how WING prints it. The app then shows the amount without a sign |

## Add a new one

Write the bank, the layout, the file name, the result of the app, the right result, and the reason the app gives.
