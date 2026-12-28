# Project scope

| | |
|---|---|
| Class | M1 |
| Project topic | Payment Receipt Verification |
| Problem statement | People pay through bank apps and send a screenshot as proof of payment. Screenshots are easy to edit, so sellers can be cheated, and checking by eye is slow and misses good fakes. |
| Target users | Shops, online sellers, and staff who check payment receipts every day |
| Team leader | Niem Vannara |
| Team members | Niem Vannara, Thy Sovanrina, Doung Rachana, Chhorn Roththida |
| Deadline | around 20 December 2026 |

## Features (5 · Must have: 3)

| # | Feature | Priority | The user can … | Owner | Page |
|---|---|---|---|---|---|
| 1 | Verify a receipt | Must have | upload a receipt and get a Genuine / Please check / Edited result, with a score for each field | Niem Vannara | Verify |
| 2 | Read receipt details | Must have | have the amount, date and transaction ID read automatically | Thy Sovanrina | Verify |
| 3 | Verification history | Must have | view past checks saved in the database | Doung Rachana | History |
| 4 | Duplicate receipt warning | Should have | be warned when the same transaction ID or image was used before | Chhorn Roththida | Verify |
| 5 | Model results | Could have | see the model's accuracy and the cut-off trade-off | Thy Sovanrina | Model |

## Out of scope (will NOT build)

- Connecting to real bank systems or checking bank transaction records
- Detecting receipts made from scratch (templates) or fully AI-generated images
- Showing exactly where a receipt was edited
- Banks other than ABA, ACLEDA and WING
- User accounts and login
- A mobile app or Telegram bot
- Storing receipt images

## Timeline

| Week | Dates | Goal |
|---|---|---|
| 1 | Nov 12–18 | Finish model training; project structure |
| 2 | Nov 19–25 | Verify page: field finding (OCR) + model |
| 3 | Nov 26–Dec 2 | Database: History page + duplicate warning |
| 4 | Dec 3–9 | Model page, demo receipts, test on real receipts |
| 5 | Dec 10–16 | Polish, README, slides, rehearsal |
| — | Dec 17–20 | Buffer |
