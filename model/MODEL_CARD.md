# Model card: receipt field edit detector

## What it does

Given one cropped field of a payment receipt (an amount, date, name, account, ID, bank or hash), it
outputs the probability that the field was **edited**. A receipt is EDITED if a field score is at
least **0.58** on at least 3 of 5 cuts: the normal one and four that are a little larger or smaller (the second look). On 1 or 2
cuts the result is Please check.

## Model (version 6)

One model: `rgb.pt` (Google Drive: `runs_v6/from_v5/best.pt`).

| | |
|---|---|
| Architecture | EfficientNet-B0 (torchvision), about 4.0 million parameters |
| Input | 3 channels: the normal (RGB) crop, 128 × 512 pixels. No ELA |
| Head | Dropout (0.2) + Linear → 1 value, sigmoid = P(edited) |
| Training | Continued from the v5 model: 8 epochs of 16,000 crops, half genuine and half edited, with small random shifts and light changes. Dates count double |

Field crop: OCR box tightened to the ink, plus 10 px padding at 1200 px wide, corners cut with
`int()`, fitted into 128 × 512 (left edge, centred vertically), the same as for v5. Training code: `make_data.py` and
`train.py` (in `receipt_training_v6.zip`), Google Colab.

**Cut-off: 0.58** on the highest field score, chosen by `train.py` on the check set below.

## Training data

31,762 crops. Each one shows **one value**, never a full receipt.

| Values | Label | Crops |
|---|---|---|
| From 144 real receipts | genuine | 9,924 |
| Random, typed in the bank's own font | genuine | 5,500 |
| Real, edited by code | edited | 9,128 |
| Typed, edited by code | edited | 5,500 |
| Edited by hand by our team (47 pictures) | edited | 1,320 |
| From receipts edited by our code | edited | 390 |

- Layouts: ABA, ACLEDA (73 receipts in English, but only 8 in Khmer), WING.
- Set 1 and set 2 are in the training or in the check set now, so they are no test for v6.
- Kinds of edit: a part typed over (another font, too light, too soft, another size or not in line),
  and pasted digits.
- Most real receipts come from our own team and show real names and account numbers. The training
  files stay private.

## Results

**Check set:** 41 real receipts and 26 receipts edited by hand. None of them are in the training data.
Exact boxes, every value, the model alone:

| | Cut-off | Edited receipts caught | Real receipts flagged | Same, sent again as JPEG |
|---|---|---|---|---|
| **v6 (`from_v5`)** | 0.58 | **25 of 26** | **0 of 41** | 26 of 26 and 0 of 41 |
| v6 (`from_new`, trained from the start) | 0.55 | 25 of 26 | 0 of 41 | 26 of 26 and 0 of 41 |
| v5 | 0.36 | 24 of 26 | 10 of 41 | 26 of 26 and 8 of 41 |

- `from_v5` was chosen because it had 1 wrong value of 1,364, and `from_new` had 5.
- These numbers are **too good**: the best epoch and the cut-off were chosen on the same pictures.
- The one miss is an ABA date (0.10). The app finds it with the date rule.

**Final test of v6 (30 Dec 2026):** 41 pictures that the model did not see in training, 15 edited and 26 real. The whole app,
OCR boxes, run **one time** after the model and the cut-off were chosen. In every edited picture only the **date** was changed.

| | | Edited | Please check | Genuine |
|---|---|---|---|---|
| 15 edited | ACLEDA (5) | 2 | 3 | 0 |
| | WING (10) | 2 | 8 | 0 |
| | **all** | **4** | **11** | **0** |
| 26 real | ABA (11) | 0 | 9 | 2 |
| | ACLEDA (5) | 3 | 1 | 1 |
| | WING (10) | 0 | 0 | 10 |
| | **all** | **3** | **10** | **13** |

- **No edit was missed, but half of the real receipts are not Genuine.**
- **WING** is right on all 20 pictures. The model sees 6 of the 10 edited dates (v5: 1 of 10). The date in the ID finds all 10.
- **ACLEDA in Khmer** does not work. Four of the five pairs have this layout (KHQR), and the app cannot tell the real ones
  from the edited ones: the model marks the account on 3 of the 4 real ones (0.79 to 0.99), and in the last pair most
  values are not found. The pair in English is right.
- **ABA**: all 9 Please check results come from the name at the top, not from the model alone. On the ones we looked at, it is
  in Khmer or it goes on on a second line. The text is read wrong or not found. One of the nine is also marked by the model (0.84).
- **v5 on the same pictures** (cut-off 0.36): 3 / 12 / 0 for the edited ones and 1 / 13 / 12 for the real ones.
- The model alone: 9 of 15 edited and 4 of 26 real receipts have a score of 0.58 or more, ROC-AUC 0.767 per receipt and
  0.851 per value (8 of 15 edited dates, one of them was not found; 9 of 358 other values are marked).
- **What this test does not show:** edited ABA receipts, and changed amounts, names or accounts. We counted the 11 ABA pictures as
  real because the team said so; their names do not say it. One WING receipt (`Wing_real02` and its edit) was
  checked in the app before. Without this pair: 14 of 14 edited stopped, 12 of 25 real Genuine.
- These pictures are used now. Do not choose a model, a cut-off or a rule on them; the next version needs new ones.

**The whole app on the first set** (30 real, 30 edited by hand, OCR boxes). Most of these receipts are in the training data, so this
shows that the app works, not how good it is.

| | Edited | Please check | Genuine |
|---|---|---|---|
| 30 edited receipts, v5 | 28 | 1 | 1 |
| **30 edited receipts, v6** | **29** | **1** | **0** |
| 30 real receipts, v5 | 0 | 1 | 29 |
| **30 real receipts, v6** | **0** | **0** | **30** |

15 other real ACLEDA receipts that v5 marked (Edited or Please check) are all Genuine with v6. Some of them are in the training data.

**Fewer Please check (30 Dec 2026, after the final test).** The rules of the app were changed, not the model or the cut-off: a
date that does not fit the ID and two different amounts are Edited, 3 of 5 cuts are enough, and ABA names in Khmer or on two
lines are read. The final test was not run again. On other receipts, before and after:

| | | Edited | Please check | Genuine |
|---|---|---|---|---|
| 79 edited by hand (25 ABA, 32 ACLEDA, 22 WING) | before | 74 | 5 | 0 |
| | **now** | **76** | **3** | **0** |
| 95 real ABA (88 not seen by the model) | before | 3 | 22 | 70 |
| | **now** | **0** | **2** | **93** |
| 28 real ACLEDA in Khmer (not seen by the model) | before | 6 | 22 | 0 |
| | **now** | **0** | **28** | **0** |
| 16 real WING | before and now | 0 | 0 | 16 |

Most of the edited receipts were used to train or choose the model. We looked at 64 of the 88 new ABA receipts when we made the
changes. The other 24 were only used for the last check: all 24 are Genuine.

**Labels.** The model learned only values and calls every label edited, so the app does not give it labels.
`core/groups.py` checks them. We changed one label on 39 real receipts (only in memory, with v5):

| Change | Edited | Please check | Missed |
|---|---|---|---|
| Another word in another font and size | 39 | 0 | 0 |
| Another word in the font and size of the bank | 0 | 39 | 0 |
| Label erased | 0 | 39 | 0 |
| Whole row erased | 0 | 37 | 2 |
| Title changed (ACLEDA, WING) | 0 | 24 | 0 |

There was no false alarm on the real receipts. The 2 missed rows are "Sender" (ABA) and "Exchange Rate"
(ACLEDA): some real receipts do not have them.

## Earlier results: version 5

"Now" and "the app" in this part mean the app with v5 (28 and 29 Dec 2026).

**Final test of v5:** set 2, 55 pictures of 20 receipts (37 edited, 18 real). Run once in Colab, with exact
boxes and every value. Two missing labels were added first (a changed name that is shown twice).

| Pictures | Model | Edited receipts caught | Real receipts flagged |
|---|---|---|---|
| As they are | **v5** | **37 of 37** | **1 of 18** |
| As they are, in the app before 28 Dec (OCR boxes, 5 fields) | v5 | 34 of 37 | 2 of 18 |
| As they are, **in the app of 28 Dec, before the fee fix** (OCR boxes, every value, text rules) | v5 | **37 of 37** | **8 of 18** (and 2 Please check) |
| | v4 | 30 of 37 | 7 of 18 |
| All saved as the same JPEG | v5 | 35 of 37 | 0 of 18 |
| All made 900 px wide, same JPEG | v5 | 28 of 37 | 1 of 18 |
| | v4 | 29 of 37 | 9 of 18 |

ROC-AUC of v5 on the pictures as they are: 0.978 per value, 0.998 per receipt (v4: 0.83 and 0.85).

- **Small WING pictures are the weak point.** At 900 px wide, v5 still catches all 27 ABA and ACLEDA
  edits, but only 1 of 10 WING edits. At full size (1,652 px) it catches all 10, and 8 of 10 after the
  same-JPEG step, so it is the shrinking that hides them.
- **The app before 28 Dec** missed 3 edits: two names, which it did not read, and one ABA amount, because
  it did not find the big amount below 10 USD. Both are fixed now. We knew these 3 misses when we changed
  the app, so the new number on set 2 is a little optimistic. The two real receipts it flagged (both
  ACLEDA) score 0.43 and 0.44, close to the cut-off.
- **The app of 28 Dec** (before the fee fix) was run one time (`check_folder.py`). It catches every edit, but it wrongly
  flags 8 of the 18 real receipts and says Please check for 2 more. Only 8 real receipts are Genuine.
  - All 5 real **WING** receipts are Edited because of the **fee** (0.625 on each one). The app before did not
    score the fee. On these pictures (1,652 px wide) every WING receipt, real or edited, is Edited, so
    10 of 10 WING edits caught does not say much.
  - 3 of the 8 real **ACLEDA** receipts are Edited: `acleda_102` (0.974, a value in a row the app does not
    know), `acleda_107` (0.632, name at the top) and `acleda_105` (0.395, second amount). `acleda_101` and
    `acleda_104` are Please check, because the app does not know all their labels.
  - **ABA** is right on every picture: 7 of 7 edited and 0 of 5 real ones flagged.
  - The rules, the labels and the cut-off were not changed because of this result, except the WING fee below.
- **The WING fee was fixed after the final test**: a fee that only says "Free" is not scored. We checked it on 44
  other real WING receipts (1,652 px wide, not in set 1 or set 2): before the fix all 44 were Edited, now 39 are
  Genuine, 3 Please check and 2 Edited, for other reasons (see `docs/known_issues.md`). The 20 WING pictures of
  the first set give the same results as before. Set 2 was not run again, so its numbers are without the fix.
- **More fixes for WING and ACLEDA, on the same day**: new layouts, and values are cut like the training boxes (after the
  ":" and with the whole "-"). Real receipts that are not in set 1 or set 2, in the app before and after these fixes:

  | Real receipts | | Edited | Please check | Genuine |
  |---|---|---|---|---|
  | 44 WING | before (with the fee fix) | 2 | 3 | 39 |
  | | **now** | **1** | **0** | **43** |
  | 60 ACLEDA | before | 15 | 4 | 41 |
  | | **now** | **15** | **0** | **45** |

  We looked at these receipts when we made the fixes, so the numbers are optimistic. All that is left comes from the
  model. The first set gives the same result as before for all 60 pictures. Set 2 was not run again.
- **ABA was checked on more real receipts on 29 Dec 2026**: 106 random ones from the 411 that we have, not in set 1 or
  set 2. The app did not know some layouts and had problems with Khmer names. After the fixes:

  | 106 real ABA receipts | Edited | Please check | Genuine |
  |---|---|---|---|
  | before | 5 | 45 | 56 |
  | **now** | **0** | **7** | **99** |

  This is optimistic, because we fixed the problems we saw on them. On the 68 receipts that were new when we first
  tried the fixes, 56 were Genuine and 12 Please check. The first set and the 60 ACLEDA receipts give the same result as
  before. We have few edited ABA receipts of the new layouts, so we do not know how well the app finds edits there.
- **The second look was added on 29 Dec 2026.** A marked value is cut again with four other margins, and it is Edited only
  when the model marks it every time. Else it is Please check, never Genuine:

  | | | Edited | Please check | Genuine |
  |---|---|---|---|---|
  | 60 real ACLEDA receipts | before | 15 | 0 | 45 |
  | | **now** | **3** | **12** | **45** |
  | 180 edited values on these receipts | before | 168 | 0 | 12 |
  | | **now** | **154** | **14** | **12** |
  | 90 edited values on the real receipts of the first set (all banks) | before | 84 | 0 | 6 |
  | | **now** | **74** | **10** | **6** |

  The edited values were made by the code of the training (`make_data.py`), so the model knows this kind of edit and the
  numbers are optimistic. They show what the second look changes, not how good the model is. The 60 pictures of the
  first set, with the edits made by hand, give the same result as before. Set 2 was not run again.
- **10 new pictures of 29 Dec 2026** (4 real, 6 edited by hand by the team, not seen before), in the app with the second look:

  | | Edited | Please check | Genuine |
  |---|---|---|---|
  | 6 edited (2 of each bank) | 3 | 3 | 0 |
  | 4 real (2 ABA, 1 ACLEDA, 1 WING) | 0 | 1 | 3 |

  No edit is missed, but the model did not see the two edited dates: a text rule found them. The real ACLEDA receipt had
  a layout that the app did not know. After it was added the result is the same, because the model also marks its
  "Reference No." on some cuts. 10 pictures are few, so this does not show how good the app is.
- **3 of the 20 receipts were also in the training data** (`acleda_101`, `acleda_102`, `wing_105`).
  Without them v5 gets 31 of 31 and 0 of 15 as they are, 28 of 31 and 2 of 15 in the app before,
  31 of 31 and 6 of 15 (and 1 Please check) in the app of 28 Dec, 29 of 31 and 0 of 15 as JPEG, and 24 of 31 and 1 of 15 at 900 px.
- The edited ACLEDA pictures are larger than the real ones (about 1,280 px wide, against 790 to
  940 px), which may make them easier to tell apart. v5 does not simply mark large pictures: it
  flagged only 9 of the 170 unedited values.
- Set 2 is used now. Do not choose a model or a cut-off on it; a new model needs new test receipts.

Earlier runs on synthetic receipts, for reference:

| Run | Settings | Test AUC (field / receipt) | Receipt level at 85% target recall |
|---|---|---|---|
| v1 both | original | 0.952 / 0.935 | recall 87.1%, false alarms 8.4% |
| v1 rgb | RGB only | 0.957 / 0.943 | |
| v1 ela | ELA only | 0.805 / 0.666 | |
| v2 both | strong regularisation | 0.931 / 0.900 | recall 83.8%, false alarms 18.2% |

## Limitations

- **The app flags too many real receipts.** On the final test of v6 only 13 of 26 real receipts were Genuine. 10 were Please
  check (9 ABA, because of the name at the top) and 3 Edited (ACLEDA in Khmer). The ABA names were fixed after it. ACLEDA
  receipts in Khmer are always Please check now, until a model has learned them. Check both results in the bank app. The open
  problems are in `docs/known_issues.md`.
- Most real receipts come from our own team, and the check set is small. Test it on receipts from
  other people.
- A perfect edit (same font, colour and sharpness as the original) cannot be seen in the picture. An example
  is a digit copied from the same line. Of 8 receipts with a copied digit in an ID (made by our code), the
  app marks 1 Edited and 1 Please check. When another font or a blurry piece was used, it marks 9 of 11
  Edited and 2 Please check.
- **Small pictures (measured with v5).** We made the 30 real receipts of the first set smaller. The model then flagged 3 of 30
  at 90% of the size, 7 at 80%, 9 at 70% and 22 at 60%. It did not learn blurry small pictures. So the app
  never says Edited or Genuine for a picture less than 700 px wide, only Please check. The next training
  needs pictures made smaller.
- The app does not check text outside the groups: the logo, the footer and the kind of transfer (WING).
- The app cannot read Khmer text. The model looks at the pixels of a Khmer name or date, but the text
  rules cannot compare it.
- v5 missed most WING edits when the picture was made smaller (see its final test). We did not measure this for v6. Check the original
  screenshot.
- Cannot detect receipts made from scratch or real receipts sent twice (no edit traces).
- Only the three banks it was trained on. If a bank changes the font in its app, the model needs new
  examples and new training.
- The old synthetic receipts (v4) were drawn with random fonts and random names. v5 learned each bank's
  own font, so it marks them as edited, and the text rules find names that do not fit.

## Intended use

A helper for shop staff, not a final judge: a flagged receipt should be checked again, for example
against the shop's payment notifications.
