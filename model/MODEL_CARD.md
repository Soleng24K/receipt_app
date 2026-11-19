# Model card: receipt field edit detector

## What it does

Given one cropped field of a payment receipt (amount, second amount, date, from account,
to account), it outputs the probability that the field was **edited**. A receipt is EDITED if its
highest field score is at least **0.70**.

## Model (version 4)

Two models score each field; the field score is the average of their two probabilities.

| | `both.pt` | `rgb.pt` |
|---|---|---|
| Architecture | EfficientNet-B0 (torchvision), pretrained on ImageNet | same |
| Input | 6 channels: RGB + ELA, 128 × 512 pixels | 3 channels: RGB, 128 × 512 pixels |
| First conv | replaced with a 6-channel conv | original |
| Head | Dropout (0.2) + Linear → 1 value, sigmoid = P(edited) | same |
| Size | about 5.3 million parameters each | |

Field crop: OCR box tightened to the ink, plus 10 px padding at 1200 px wide, fitted into
128 × 512 (left edge, centred vertically). Training code: `make_dataset.py`, Google Colab.

**Cut-off: 0.70** on the highest field score, chosen on 28 real receipts. The cut-offs in
`metrics.json` were chosen on synthetic data and are not used.

## Training data

- **Synthetic receipts only**: six templates copying the layouts of real receipts
  (`wing`, `aba_received`, `aba_transfer`, `acleda_khqr`, `acleda_qr`, `acleda_khmer`), with
  fictional bank names (Sample Bank, Demo Bank, River Bank, Lotus Bank, Star Bank, Mekong Pay)
  and fake values. No real customer data.
- Fields: amount, amount2, date, from_account, to_account, trx_id, reference_no, names
  (sender / receiver / payer_top / paid_from), merchant_name, merchant_id, trx_hash.
- Number of receipts and crops for v4: fill in. (v3: 1,500 receipts → 50,854 field crops.)
- Edit methods: retype, font shift, splice, copy-move.

## Results

Real receipts (28, fields amount, amount2, date, from_account, to_account): fill in.
Synthetic test set: fill in from the v4 runs.

| Level | Test ROC-AUC | Recall | Precision | False alarm rate | Cut-off |
|---|---|---|---|---|---|
| Field | | | | | |
| Receipt | | | | | |

Earlier runs, for reference:

| Run | Settings | Test AUC (field / receipt) | Receipt level at 85% target recall |
|---|---|---|---|
| v1 both | original | 0.952 / 0.935 | recall 87.1%, false alarms 8.4% |
| v1 rgb | RGB only | 0.957 / 0.943 | |
| v1 ela | ELA only | 0.805 / 0.666 | |
| v2 both | strong regularisation | 0.931 / 0.900 | recall 83.8%, false alarms 18.2% |

## Limitations

- Trained on synthetic receipts; the cut-off was chosen on only 28 real receipts.
- Copy-move edits are the hardest (the pasted digit has the same compression history).
- Cannot detect receipts made from scratch or real receipts sent twice (no edit traces).
- Only the three layouts it was trained on.
- Heavy re-compression (e.g. forwarded many times) weakens ELA traces.

## Intended use

A helper for shop staff, not a final judge: a flagged receipt should be checked again, for example
against the shop's payment notifications.
