# Known issues

Problems we know about and will work on later. When one is fixed, move the reason to `decisions.md` and
delete it here. Do not use set 2 (the final test) to tune a fix: use other receipts.

Never write names, account numbers or IDs from a real receipt in this file. File names are enough.

## Real receipts that are not Genuine

| # | Bank | What happens | Seen on | Idea |
|---|---|---|---|---|
| 24 | ACLEDA | Receipts in Khmer: the model marks many real ones (9 of 28 would be Edited). So the app never says Edited or Genuine for them. Result: **Please check** on all, real and edited | folder `ACLEDA` (90 real ones), final test of v6: `AC_real01` to `AC_real04`, `acleda_001_edit_amount`, `acleda_002_edit_date` | v6 learned only 8. Train with the 90 real ones that we have now, then remove `khmer_rows` in `core/pipeline.py` |
| 25 | ACLEDA | Khmer: many layouts are not in `config.KHMER_ACLEDA_ROWS`, so most values are not found (another bank, another currency, received with KHQR, phone top-up) | folder `ACLEDA`, 16 of the 28 that we tried | Add these layouts together with the new training |
| 26 | ABA | The model marks a name in Khmer at the top. Result: **Please check** on 2 of 88 real receipts (the same name) | `photo_54`, `photo_58` (folder `ABA`) | More Khmer names in the next training |
| 5 | WING | The model marks a value of a real receipt (v6: the merchant ID, 0.78), but not on every cut. Result: **Please check** | `IMG_6675` | See "The score moves" below |
| 8 | ACLEDA | A date in Khmer cannot be read, so the text rules cannot compare it, and a marked one is only **Please check**. With v6 the real one is Genuine and the edited one Please check | `acleda_002`, `acleda_002_edit_date` | OCR that can read Khmer |
| 11 | ACLEDA | The layouts of three receipts in set 2 were not known on the final test. Layouts were added since then, but set 2 is used and was not run again, so we do not know if these three are right now | `acleda_101`, `acleda_102`, `acleda_104` | Try new receipts of the same kind |
| 14 | ABA | ABA itself printed `@BAKONG_TRN_HASH` in the place of the Bakong hash. Result: **Please check** | `IMG_6553`, `photo_69` | Nothing to fix in the app: the receipt has no hash, so a person must look at it |
| 15 | ABA | The model is not sure about a name in Khmer. Result: **Please check** on 4 of 106 receipts | `IMG_6637`, `IMG_6538`, `IMG_6485`, `IMG_6549` | More Khmer names in the next training, and OCR that can read Khmer |
| 16 | ABA | On a narrow screen ABA prints a long account in two lines, and the first line is taken for a value without a label. Result: **Please check** | `IMG_0963` | Join the two lines, as for "Purpose" (ACLEDA) |
| 17 | ABA | The model did not learn the "APV", "Purchase #" and "Transaction #" of shop payments. The app scores them, but we do not know if it finds an edit there | all shop payments | Edit some by hand and check them. Add them to the next training |
| 20 | ACLEDA | A screen about a reward of the bank is not a payment, and the app does not know it. Result: **Please check**, and that is right | a picture from Facebook | Nothing to fix: it does not show that a customer paid |

`IMG_...` and `photo_...` are real screenshots that are not in set 1 or set 2 (WING: 1,652 px wide).
The ABA ones come from random samples of the 411 receipts that we have. `acleda_1xx` are in set 2.

### The score moves (5)

The app cuts this value in the right place, but the score changes a lot when the cut is a few pixels larger or
smaller. So the app looks a second time at a marked value (`config.SECOND_LOOK`), and says Please check when the model
does not mark it on every cut. It cannot be Genuine: some real edits are marked on some cuts only too.

## Edits that are missed

| # | Bank | What happens | Seen on |
|---|---|---|---|
| 10 | WING | Most edits are missed when the picture was made smaller (1 of 10 caught at 900 px wide with v5, not measured for v6) | final test of v5, see `model/MODEL_CARD.md` |
| 21 | ACLEDA, WING | The model does not see every edited date: v6 sees 6 of 10 on WING (v5: 1 of 10). The text rule finds them, because the ID has the day in it. Result: **Please check**. For ABA see 23 | final test of v6: `Wing_fake_date02`, `07`, `08`, `10`; `AC_fake_date05` (0.39) |
| 23 | ABA | The model misses edited dates: 3 of 6 new ones were Genuine, with 0.0 to 0.5 for the date. Now the date is compared with the day that the ID shows, and all 6 are Edited or **Please check**. Still missed: a changed time, and a date moved by a day or two (more days when the last point of `config.ABA_ID_POINTS` is old) | ABA pictures with an edited date, 29 Dec 2026 |

## Other

| # | Bank | What happens |
|---|---|---|
| 22 | WING | We have no WING receipt in riel, so we do not know how WING prints it. The app then shows the amount without a sign |

## Add a new one

Write the bank, the layout, the file name, the result of the app, the right result, and the reason the app gives.
