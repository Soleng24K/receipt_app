# Model card: receipt field edit detector

## What it does

Given one cropped field of a payment receipt (amount, second amount, date, from account,
to account), it outputs the probability that the field was **edited**. A receipt is EDITED if its
highest field score is at least **0.36**.

## Model (version 5)

One model: `rgb.pt` (Google Drive: `runs_v5/rgb_aug/best.pt`).

| | |
|---|---|
| Architecture | EfficientNet-B0 (torchvision), about 4.0 million parameters |
| Input | 3 channels: the normal (RGB) crop, 128 × 512 pixels. No ELA |
| Head | Dropout (0.2) + Linear → 1 value, sigmoid = P(edited) |
| Training | Continued from the v4 RGB model: 8 epochs of 12,000 crops, half genuine and half edited, with small random shifts and light changes |

Field crop: OCR box tightened to the ink, plus 10 px padding at 1200 px wide, corners cut with
`int()`, fitted into 128 × 512 (left edge, centred vertically). Training code: `make_data.py` and
`train.py` (in `receipt_training_v5.zip`), Google Colab.

**Cut-off: 0.36** on the highest field score, chosen by `train.py` on the check set below.

## Training data

16,760 crops. Each one shows **one value**, never a full receipt.

| Values | Label | Crops |
|---|---|---|
| From 29 real receipts | genuine | 2,584 |
| Random, typed in the bank's own font | genuine | 5,500 |
| Real, edited by code | edited | 2,246 |
| Typed, edited by code | edited | 5,500 |
| Edited by hand by our team | edited | 540 |
| From receipts edited by our code | edited | 390 |

- Layouts: ABA, ACLEDA (English and Khmer), WING.
- Kinds of edit: a part typed over (another font, too light, too soft, another size or not in line),
  and pasted digits.
- The real receipts come from our own team and show real names and account numbers. The training
  files stay private.

## Results

**Check set:** 9 real receipts and 12 receipts edited by hand. None of them are in the training data.

| | Edited receipts caught | Real receipts flagged |
|---|---|---|
| **v5 in the app** (OCR boxes, 5 fields) | **10 of 12** | **0 of 9** |
| v5 in training (exact boxes, every value) | 11 of 12 | 0 of 9 |
| v5 in training, all pictures sent again as JPEG | 12 of 12 | 0 of 9 |
| v4 (average of two models, cut-off 0.70; exact boxes, 5 fields) | 5 of 12 | 2 of 9 |

ROC-AUC of v5 in training: 0.999 per value, 0.981 per receipt.

- The app misses one edited **name** (it does not read names) and one edited WING account number
  (score 0.25).
- These numbers are **optimistic**: the best epoch and the cut-off were chosen on the same pictures.
- The cut-off is tight: two of the real check receipts have a value that scores 0.35.

**Final test (set 2: 37 edited and 18 real receipts): not done yet for v5.** v4 caught 30 of 37 and
flagged 7 of 18.

Earlier runs on synthetic receipts, for reference:

| Run | Settings | Test AUC (field / receipt) | Receipt level at 85% target recall |
|---|---|---|---|
| v1 both | original | 0.952 / 0.935 | recall 87.1%, false alarms 8.4% |
| v1 rgb | RGB only | 0.957 / 0.943 | |
| v1 ela | ELA only | 0.805 / 0.666 | |
| v2 both | strong regularisation | 0.931 / 0.900 | recall 83.8%, false alarms 18.2% |

## Limitations

- All real receipts come from our own team, and the check set is small. Test it on receipts from
  other people.
- A perfect edit (same font, colour and sharpness as the original) cannot be seen in the picture.
- Names are not checked, because the app does not read them.
- Cannot detect receipts made from scratch or real receipts sent twice (no edit traces).
- Only the three banks it was trained on. If a bank changes the font in its app, the model needs new
  examples and new training.
- The synthetic receipts in `data/demo/` were drawn for v4 with random fonts. v5 learned each bank's
  own font, so its results on them do not show how good it is.

## Intended use

A helper for shop staff, not a final judge: a flagged receipt should be checked again, for example
against the shop's payment notifications.
