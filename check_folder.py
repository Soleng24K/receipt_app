"""Check every picture in a folder and count the results. A tool for testing, not a page of the app.

    python check_folder.py "C:/path/to/pictures"
    python check_folder.py "C:/path/to/pictures" --without acleda_101 wing_105

A picture with "edit" in its name counts as edited, every other picture as real. Each picture goes
through the same steps as on the Verify page (core/pipeline.py), but nothing is saved in the History.
The list is written to check_result.csv next to the pictures. It holds file names, results, scores and
field names, never the text from a receipt.
"""

from __future__ import annotations

import argparse
import csv
import sys
import tempfile
from pathlib import Path
from typing import Any

from core import config, db, detector, ocr, pipeline

STATES = (db.EDITED, db.CHECK, db.GENUINE)
WORDS = {db.EDITED: "Edited", db.CHECK: "Please check", db.GENUINE: "Genuine", "ERROR": "Error"}


def check_folder(folder: Path, reader: Any, scorer: pipeline.Scorer) -> list[dict[str, Any]]:
    """One row for each picture in the folder and its subfolders."""
    suffixes = {f".{t}" for t in config.IMAGE_TYPES}
    pictures = sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in suffixes)
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for n, path in enumerate(pictures):
            row: dict[str, Any] = {"picture": path.name, "bank": path.name.split("_")[0].upper(),
                                   "edited": "edit" in path.name.lower(), "result": "ERROR", "highest_score": "",
                                   "highest_field": "", "fields_checked": 0, "warnings": ""}
            try:  # a new database for each picture, so no picture counts as "used before"
                r = pipeline.verify_receipt(path.read_bytes(), reader=reader, scorer=scorer,
                                            receipt_cutoff=config.RECEIPT_CUTOFF, db_path=Path(tmp) / f"{n}.db")
            except pipeline.ReceiptError as err:
                row["warnings"] = str(err)
            else:
                top = max(r.scored, key=lambda f: f.score)
                row.update(result=r.state, highest_score=round(r.max_score, 3), highest_field=top.name,
                           fields_checked=len(r.scored), warnings="; ".join(r.warnings))
            rows.append(row)
            print(f"{n + 1:3d}/{len(pictures)}  {path.name:42s} {WORDS[row['result']]:13s} {row['highest_score']}", flush=True)
    return rows


def count_table(rows: list[dict[str, Any]]) -> str:
    """How many edited and real pictures of each bank got each result."""
    head = "".join(f"{WORDS[s]:>14s}" for s in STATES)
    lines = [f"{'':8s}{'edited pictures':>42s}   {'real pictures':>42s}", f"{'':8s}{head}   {head}"]
    for bank in [*sorted({r["bank"] for r in rows}), "all"]:
        cells = []
        for edited in (True, False):
            group = [r["result"] for r in rows if r["edited"] == edited and bank in ("all", r["bank"])]
            cells.append("".join(f"{group.count(s):>14d}" for s in STATES))
        lines.append(f"{bank:8s}{cells[0]}   {cells[1]}")
    errors = sum(r["result"] == "ERROR" for r in rows)
    return "\n".join(lines + ([f"{errors} pictures could not be checked."] if errors else []))


def main() -> None:
    parser = argparse.ArgumentParser(description="Check every picture in a folder and count the results.")
    parser.add_argument("folder", type=Path)
    parser.add_argument("--without", nargs="*", default=[], metavar="RECEIPT",
                        help="count again without these receipts, for example acleda_101")
    args = parser.parse_args()
    sys.stdout.reconfigure(errors="replace")  # a Windows terminal cannot print every letter of a file name
    problems = [p for p in (detector.model_problem(), ocr.ocr_problem()) if p]
    if problems or not args.folder.is_dir():
        parser.error(" ".join(problems) or f"{args.folder} is not a folder.")

    model = detector.load_model()
    rows = check_folder(args.folder, ocr.load_reader(), lambda inputs: detector.score_fields(model, inputs))
    if not rows:
        parser.error("There are no pictures in this folder.")
    with open(args.folder / "check_result.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print("\n" + count_table(rows))
    if args.without:
        left = [r for r in rows if not r["picture"].startswith(tuple(f"{name}_" for name in args.without))]
        print(f"\nWithout {', '.join(args.without)}:\n" + count_table(left))
    print("\nLook at these again:")
    for r in rows:
        if r["result"] != (db.EDITED if r["edited"] else db.GENUINE):
            print(f"  {r['picture']:42s} {WORDS[r['result']]:13s} {r['highest_field']} {r['highest_score']}  {r['warnings']}")
    print(f"\nThe list is in {args.folder / 'check_result.csv'}")


if __name__ == "__main__":
    main()
