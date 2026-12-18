"""The human gate: nothing an LLM wrote is used until a person says yes.

The designer writes a CSV with one row per question (English, Hindi and Kannada side by side)
and an empty ``approve`` column. You open it in Excel, type yes for good rows, fix any wording
you dislike, then run the approve script, which keeps only the rows marked yes.
"""
from __future__ import annotations

import csv
from pathlib import Path

COLUMNS = ["id", "kind", "expected", "expected_sources", "origin", "style", "en", "hi", "kn", "approve"]
YES = {"yes", "y"}


def write_candidates(path, items: list) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:  # utf-8-sig: Excel shows Indic text
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        for item in items:
            row = {c: item.get(c, "") for c in COLUMNS}
            row["expected_sources"] = " ".join(item.get("expected_sources", []))
            row["approve"] = ""
            writer.writerow(row)


def _has(text: str, low: str, high: str) -> bool:
    return any(low <= ch <= high for ch in text)


def read_approved(path):
    """Return (approved_items, stats). stats counts approved / rejected / unreviewed rows."""
    items = []
    stats = {"approved": 0, "rejected": 0, "unreviewed": 0}
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            decision = (row.get("approve") or "").strip().lower()
            if not decision:
                stats["unreviewed"] += 1
            elif decision in YES:
                if not (_has(row["hi"], "\u0900", "\u097f") and _has(row["kn"], "\u0c80", "\u0cff")):
                    raise ValueError(
                        f"Row {row['id']}: the Hindi or Kannada text is damaged or empty. "
                        "In Excel use File > Save As > 'CSV UTF-8 (Comma delimited)', "
                        "otherwise Excel turns Hindi and Kannada letters into '?'."
                    )
                stats["approved"] += 1
                items.append({
                    "id": row["id"], "kind": row["kind"], "expected": row["expected"],
                    "expected_sources": row["expected_sources"].split(), "origin": row["origin"],
                    "en": row["en"].strip(), "hi": row["hi"].strip(), "kn": row["kn"].strip(),
                })
            else:
                stats["rejected"] += 1
    return items, stats
