# Model card: receipt field edit detector

## What it does

Given one cropped field of a payment receipt (amount, date, transaction ID, …), it outputs the
probability that the field was **edited**. A receipt is EDITED if any field is above the cut-off.

## Model

| | |
|---|---|
| Architecture | EfficientNet-B0 (torchvision), pretrained on ImageNet |
| Input | 6 channels: RGB + ELA, 128 × 512 pixels |
| Output | 1 value, sigmoid = P(edited) |
| Size | about 5.3 million parameters |
| Training code | `make_dataset.py`, `train.py` (version 3), Google Colab T4 GPU |

## Training data

- **Synthetic receipts only**: three templates copying the layouts of real ABA, ACLEDA and WING
  receipts, with fictional bank names and fake values. No real customer data.
- 1,500 receipts → 50,854 field crops (4,740 edited, 46,114 genuine).
- Edit methods: retype, font shift, splice, copy-move.
- Split 70 / 15 / 15 by receipt, balanced per template.

## Results

Fill in from `metrics.json` after the final (v3) run.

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

- Trained on synthetic receipts: real-receipt accuracy must be measured separately.
- Copy-move edits are the hardest (the pasted digit has the same compression history).
- Cannot detect receipts made from scratch or real receipts sent twice (no edit traces).
- Only the three layouts it was trained on.
- Heavy re-compression (e.g. forwarded many times) weakens ELA traces.

## Intended use

A helper for shop staff, not a final judge: a flagged receipt should be checked again, for example
against the shop's payment notifications.
