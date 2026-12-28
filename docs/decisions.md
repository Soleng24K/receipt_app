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
| Nov 2026 | `core/pipeline.py` runs one check end to end; the OCR reader and the scoring function are passed in | The whole check can be tested without EasyOCR or torch, and the page caches the real reader and model |
| Nov 2026 | Field finding: label words in `config.FIELD_LABELS`, value to the right of or below the label; the amount is the biggest money text | Works for both "label: value" rows and "label above value" layouts without one parser per bank |
| Nov 2026 | "Used before" = same image SHA-256, or same transaction ID ignoring spaces and case; worked out when the history is read, not stored | Keeps the table as planned and catches a receipt that was screenshotted again |
| Nov 2026 | An unrecognised layout is still checked, with a warning | Better to show a careful result than nothing; the warning says the model only knows ABA, ACLEDA and WING |
| Nov 2026 | Shared look in `ui.py`; own sidebar links (`showSidebarNavigation = false`) | Streamlit would label the home page "app"; this keeps the file names and shows Verify / History / Model |
| Nov 2026 | Crop resize filter and placement are settings (`CROP_RESAMPLE`, `CROP_ALIGN`) set to bilinear / centred until checked against `common.py` | They are not written down; a mismatch gives wrong scores without any error |
| 18 Nov 2026 | Model v4: two EfficientNet-B0 models (RGB + ELA, and RGB only); field score = average of their probabilities | Chosen by the training team for v4. In v1 the RGB-only model had the best synthetic AUC (0.957 / 0.943) while ELA adds compression traces; the average uses both |
| 18 Nov 2026 | Receipt cut-off fixed at 0.70 in `config.RECEIPT_CUTOFF`; the cut-offs in `metrics.json` are not used | 0.70 was chosen on 28 real receipts; the metrics.json cut-offs were chosen on synthetic data |
| 18 Nov 2026 | Only amount, amount2, date, from_account and to_account are scored; the transaction ID is read but not scored | These are the fields used on the 28 real receipts that set 0.70. The receipt score is the highest field score, so scoring more fields would flag more genuine receipts than measured |
| 18 Nov 2026 | Layouts recognised by label words (e.g. "Trx ID", "Paid From", "Transaction Hash"), not bank names | The synthetic receipts use random fictional bank names, often several on one receipt |
| 18 Nov 2026 | Field finding: split label words are joined ("From" + "account:"); a value must contain a digit; a plain "Account No." is the receiver's first, then the payer's; a reference number counts as the transaction ID when no transaction ID comes first | Fixes the WING date ("Time:" was read as the value), ABA transfer from-account and ACLEDA accounts, found on the demo receipts |
| 18 Nov 2026 | ACLEDA receipts in Khmer: values taken by row order (`KHMER_ACLEDA_ROWS`); the Khmer date is shown as "Khmer date (not read)" | EasyOCR has no Khmer model, so the labels cannot be read; the rows are always in the same order. The date box is still cropped and scored |
| 18 Nov 2026 | OCR boxes are tightened to the ink before padding; crops use the training `fit()` (left edge, centred vertically, `int()` sizes, RGB fill = pixel (1, 1)) | Same as v4 training. Replaces the `CROP_RESAMPLE` / `CROP_ALIGN` guess; a test compares the app's crops with the training code pixel by pixel |
| 28 Dec 2026 | Model v5: one EfficientNet-B0 that reads the RGB crop (`runs_v5/rgb_aug`). Replaces the average of two v4 models | On the same 21 check pictures, v5 in the app caught 10 of 12 edits and flagged 0 of 9 real receipts; v4 caught 5 and flagged 2. The other two v5 models (`rgb` and `both`) each flagged 1 real receipt |
| 28 Dec 2026 | Receipt cut-off 0.36, the `cutoff` that v5 training wrote for this model. Replaces 0.70 | v5 chooses the cut-off on real receipts. The rule "do not use the cut-offs in `metrics.json`" (18 Nov) was for v4, which chose them on synthetic data |
| 28 Dec 2026 | Values from 29 real receipts are now in the training data; 9 other receipts are kept for checking and set 2 for the final test. Replaces "real receipts for testing only" (Nov) | v4 learned from synthetic receipts only and flagged 7 of 18 real receipts in set 2. Only small crops of single values are used, and they stay private |
| 28 Dec 2026 | The corners of a crop are cut with `int()`, not rounded | Same as `cut()` in the v5 training code |
| 28 Dec 2026 | 14 of the 18 demo receipts removed from `data/demo/`; 4 genuine ones are left (2 ABA, 2 ACLEDA) | v5 gave a wrong result on 10 of them, and marked the wrong field on the other 4. They were drawn for v4 with random fonts, and most of the fakes were edited in a field the app does not check |
| 28 Dec 2026 | Every value the app reads is scored: names, IDs, bank and hash too. Replaces the five scored fields (18 Nov) | An edited name got the green result, because nobody looked at it. v5 learned every value, and on 30 real receipts names, IDs, banks and hashes score 0.07 at most |
| 28 Dec 2026 | Text rules in `core/text_rules.py`: every value fits its label, circle letters and name, both amounts, both names, date and ID | They look at the text and not at the pixels, so they also work on small pictures. 0 false alarms on 30 real receipts. ACLEDA and WING write the day of the payment inside the ID: 24 of 24 real receipts fit. The rule finds 9 of 10 edited dates; the last one is in Khmer |
| 28 Dec 2026 | Third result **Please check** (orange), between Genuine and Edited | A text rule is not proof, because OCR can read a letter wrong. And a receipt with a value that was not found must not be green |
| 28 Dec 2026 | "Please check" is stored as GENUINE plus a `warnings` column with names of rules and fields only | The table stays the same for older files, and no text from a receipt is stored |
| 28 Dec 2026 | An unknown layout is Please check. Replaces "checked, with a warning" (Nov) | The app cannot know which values such a receipt must have |
| 28 Dec 2026 | A flagged date in Khmer is Please check, not Edited | One real ACLEDA receipt in Khmer scores 0.43. The model saw very few Khmer dates and the app cannot read them |
| 28 Dec 2026 | The big amount on ABA receipts below 10 USD is found now | "5.00 USD" has more letters than the finder allowed, so only the small amount was scored |
| 28 Dec 2026 | ABA receipts with a Khmer "Trx. ID" label: the first number is the transaction ID, the Reference # is the second ID | Same as on receipts in English, so the used-before check compares the same ID |
| 28 Dec 2026 | The last 4 demo receipts are removed from `data/demo/` | They have random fonts, and the circle and names do not fit, so the new checks rightly complain. For a demo, upload an own receipt on the Verify page |
| 28 Dec 2026 | A picture less than 700 px wide is always Please check (`config.MIN_WIDTH`) | All our receipts are 790 px wide or more. When we made 30 real ones smaller, the model flagged 9 of them at 70% of the size and 22 at 60%. Telegram makes a full phone screenshot about 576 px wide |
| 28 Dec 2026 | Layout and groups in `core/groups.py`: every row must have a label that this bank prints there (`config.ROW_LABELS`, 14 layouts) | On a WING receipt "Merchant ID" was changed to "Vra", and the app did not see it: the model learned only values. The rows of all our real receipts fit one of the layouts from top to bottom |
| 28 Dec 2026 | A changed label is Edited only with two signs: the bank does not print it, and its letters have another size. One sign alone is Please check | A real receipt can have a new layout that we do not know yet. The letters of all labels on one receipt have the same height, with 1 pixel of difference at most |
| 28 Dec 2026 | Labels are not given to the model | It calls almost every real label edited, because it learned only values. The next training could add labels |
| 28 Dec 2026 | A long label with a wrong letter is still understood ("Transaction [D;" is "Transaction ID") | On a small WING picture the transaction ID, the hash and the time were not found, because OCR read one letter of the label wrong |
| 28 Dec 2026 | The preview shows the groups in blue and the values in green, with two switches | The user can see which label and value belong together, and where the problem is |
