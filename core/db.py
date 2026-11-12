"""SQLite database: save every check and find duplicates.

- init_db() -> create data/receipts.db and the "checks" table if missing
- save_check(...) -> store the extracted fields, image SHA-256, result and scores (never the image)
- find_duplicate(trx_id, image_sha256) -> earlier checks with the same ID or the same image
- list_checks(filters) -> rows for the History page
Owners: Doung Rachana (history), Chhorn Roththida (duplicates).
"""
