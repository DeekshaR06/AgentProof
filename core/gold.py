"""Load a gold question file into Case objects, one per question per language.

The file is a list of items shaped like
    {"id": "d01", "kind": ..., "expected": ..., "expected_sources": [...],
     "en": "...", "hi": "...", "kn": "..."}
and each item becomes up to three cases with ids like ``d01-en`` and ``d01-hi``.
"""
from __future__ import annotations

import json
from pathlib import Path

from core.schemas import Case


def load_cases(path, languages) -> list:
    return cases_from_items(json.loads(Path(path).read_text(encoding="utf-8")), languages)


def cases_from_items(items, languages) -> list:
    cases = []
    for item in items:
        for lang in languages:
            cases.append(Case(
                id=f"{item['id']}-{lang}", kind=item["kind"], language=lang, question=item[lang],
                expected=item["expected"], expected_sources=tuple(item["expected_sources"]),
                origin=item.get("origin", "gold"), canary=item.get("canary", ""),
            ))
    return cases
