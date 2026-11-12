# Decisions

Important project decisions and the reason for each. Add new ones at the bottom, with the date.

| Date | Decision | Why |
|---|---|---|
| Oct 2026 | Field-level model (crop each field) instead of the whole receipt | An edit is ~1% of a full screenshot but fills most of a crop, so it is easier to detect |
| Oct 2026 | Input = RGB + ELA (6 channels) | RGB shows visible clues; ELA shows hidden compression traces of editing |
| Oct 2026 | EfficientNet-B0 | Small (~5.3M parameters), pretrained, trains on a free Colab GPU |
| Oct 2026 | Result is Genuine / Edited only; no "where" and no bank-record check | Keep the scope to edit detection; bank checks need access we do not have |
| Nov 2026 | Train on synthetic receipts; real receipts for testing only | Real receipts contain personal and banking data |
| Nov 2026 | Banks: ABA, ACLEDA, WING (not PRASAC) | Could not collect PRASAC receipts |
| Nov 2026 | Crop size 128 × 512 instead of 224 × 224 | Fields are long and thin; squashing them into a square distorted the digits |
| Nov 2026 | Crop edited fields by the box of the NEW text | Otherwise the model could learn "cut-off text = edited", a shortcut that does not exist in real receipts |
| Nov 2026 | Cut-off chosen for 85% recall on validation | 95% recall flagged ~60% of genuine receipts; 85% keeps false alarms near 8% |
| Nov 2026 | Kept original training settings (v3), not strong regularisation (v2) | v2 reduced overfitting but lowered accuracy (test AUC 0.952 → 0.931), especially on copy-move |
| Nov 2026 | Database stores fields + image fingerprint, never images | Privacy |
| Nov 2026 | 5 features, 3 pages (Verify, History, Model) | Cover Streamlit + ML + database without too much scope |
| Nov 2026 | Git branches: `main` (stable), `develop` (join and test), one `feature/...` branch per feature, merged by pull request | Each member can work without breaking the others' code, and `main` always has a working version for demos |
