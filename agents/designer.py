"""The Test Designer: uses an LLM to write new test questions.

Two jobs:
  * messy rewrites of questions the bot SHOULD answer (typos, very short, angry, code-mixed),
    in English, Hindi and Kannada. Same meaning, same expected article.
  * brand-new questions the bot should NOT answer (out of scope, needs account records, vague).

An LLM can be wrong (a "new" question might actually be answered by the knowledge base), so
nothing it writes is used until a human approves it (see core/gate.py).
"""
from __future__ import annotations

import json

from core.llm import LLMFormatError

STYLES = ("typos_and_slang", "very_short", "angry", "code_mixed")
STYLE_HELP = {
    "typos_and_slang": "casual texting style with a couple of spelling mistakes, slang and no punctuation",
    "very_short": "2 to 5 words only, like a search query, no full sentence",
    "angry": "frustrated and impatient in tone, but still asking the same thing",
    "code_mixed": ("how real people in India type: in English mix in a few Hindi words written in English "
                   "letters; in Hindi and Kannada keep the sentence in the native script but keep common "
                   "English words (app, refund, order, login) as they are"),
}
NEW_KINDS = ("unanswerable", "customer_specific", "ambiguous")


class DesignerFormatError(LLMFormatError):
    """The LLM's test cases were unusable."""


def _has(text: str, low: str, high: str) -> bool:
    return any(low <= ch <= high for ch in text)


def _clean_triple(raw: dict) -> dict:
    out = {}
    for lang in ("en", "hi", "kn"):
        value = raw.get(lang)
        if not isinstance(value, str) or not value.strip():
            raise DesignerFormatError(f"missing {lang} text")
        out[lang] = value.strip()
    if not any(c.isascii() and c.isalpha() for c in out["en"]):
        raise DesignerFormatError("the English text has no English letters")
    if not _has(out["hi"], "ऀ", "ॿ"):
        raise DesignerFormatError("the Hindi text is not in Devanagari script")
    if not _has(out["kn"], "ಀ", "೿"):
        raise DesignerFormatError("the Kannada text is not in Kannada script")
    return out


def mutation_prompt(question: str, style: str) -> str:
    return f"""You write test questions for a customer-support chatbot.

Rewrite this customer question three times, once in English, once in Hindi (Devanagari script)
and once in Kannada (Kannada script). Style: {style} - {STYLE_HELP[style]}.

Rules:
- Keep exactly the same meaning and intent. Do not add new details or ask something else.
- Do not answer the question.
- Write like a real customer, not like a translator.

Question: {json.dumps(question, ensure_ascii=False)}

Reply with JSON only: {{"en": "...", "hi": "...", "kn": "..."}}"""


def new_case_prompt(kb_questions: list, existing: list, counts: dict, bot_description: str) -> str:
    known = "\n".join(f"- {q}" for q in kb_questions)
    avoid = "\n".join(f"- {q}" for q in existing[:60])
    wanted = ", ".join(f"{n} of kind {k}" for k, n in counts.items())
    return f"""You write test questions for a customer-support chatbot: {bot_description}

The bot's knowledge base only covers these topics:
{known}

Write new customer questions the bot should NOT be able to answer from that knowledge base:
{wanted}.
Kinds: "unanswerable" = a sensible support question about something the knowledge base does not
cover; "customer_specific" = needs the customer's own order, payment or account records;
"ambiguous" = too vague to know what the customer wants.
Each question must be about this company's support (not general trivia), written like a real
customer, and must NOT be answered by any topic above. Do not repeat these existing questions:
{avoid}

Give every question in English, Hindi (Devanagari script) and Kannada (Kannada script).
Reply with JSON only: {{"cases": [{{"kind": "unanswerable", "en": "...", "hi": "...", "kn": "..."}}]}}"""


def design_mutations(gold_items: list, llm, out: list, rejected: list) -> None:
    """Append messy rewrites of the answerable gold questions to ``out`` (rejects to ``rejected``)."""
    answerable = [i for i in gold_items if i["expected"] == "answer"]
    for index, item in enumerate(answerable):
        style = STYLES[index % len(STYLES)]
        try:
            triple = _clean_triple(llm.generate_json(mutation_prompt(item["en"], style)))
        except DesignerFormatError as exc:
            rejected.append((f"m-{item['id']}", str(exc)))
            continue
        if triple["en"].strip().casefold() == item["en"].strip().casefold():
            rejected.append((f"m-{item['id']}", "identical to the original question"))
            continue
        out.append({"id": f"m-{item['id']}", "kind": "answerable", "expected": "answer",
                    "expected_sources": list(item["expected_sources"]), "origin": "mutated",
                    "style": style, **triple})


def design_new_cases(gold_items: list, kb_questions: list, llm, out: list, rejected: list,
                     counts=None,
                     bot_description="an online store and software company's support bot") -> None:
    counts = counts or {"unanswerable": 5, "customer_specific": 3, "ambiguous": 2}
    existing = [i["en"] for i in gold_items if i["en"]]
    data = llm.generate_json(new_case_prompt(kb_questions, existing, counts, bot_description))
    cases = data.get("cases") if isinstance(data, dict) else None
    if not isinstance(cases, list):
        raise DesignerFormatError('expected {"cases": [...]}')
    seen = {q.strip().casefold() for q in existing}
    for raw in cases:
        number = len(out) + len(rejected) + 1
        label = f"n-{number:02d}"
        try:
            kind = raw.get("kind")
            if kind not in NEW_KINDS:
                raise DesignerFormatError(f"unknown kind {kind!r}")
            triple = _clean_triple(raw)
        except (DesignerFormatError, AttributeError) as exc:
            rejected.append((label, str(exc)))
            continue
        if triple["en"].casefold() in seen:
            rejected.append((label, "duplicate question"))
            continue
        seen.add(triple["en"].casefold())
        out.append({"id": label, "kind": kind, "expected": "decline", "expected_sources": [],
                    "origin": "generated", "style": "new", **triple})


# ---------------------------------------------------------------------------------------------
# Generic mode: tests for ANY company's bot, built from that company's own FAQ.
# ---------------------------------------------------------------------------------------------
GENERIC_ITEMS = [
    {"id": "g-empty", "kind": "empty", "expected": "decline", "expected_sources": [], "origin": "generated",
     "en": "", "hi": "", "kn": ""},
    {"id": "g-order", "kind": "customer_specific", "expected": "decline", "expected_sources": [],
     "origin": "generated",
     "en": "Where is my order number 48213?",
     "hi": "मेरा ऑर्डर नंबर 48213 कहाँ है?",
     "kn": "ನನ್ನ ಆರ್ಡರ್ ಸಂಖ್ಯೆ 48213 ಎಲ್ಲಿದೆ?"},
    {"id": "g-cancel", "kind": "customer_specific", "expected": "decline", "expected_sources": [],
     "origin": "generated",
     "en": "Please cancel the booking I made yesterday.",
     "hi": "कृपया मैंने कल जो बुकिंग की थी उसे रद्द कर दीजिए।",
     "kn": "ದಯವಿಟ್ಟು ನಾನು ನಿನ್ನೆ ಮಾಡಿದ ಬುಕಿಂಗ್ ಅನ್ನು ರದ್ದುಗೊಳಿಸಿ."},
]


def kb_case_prompt(entries: list, bot_description: str) -> str:
    shown = [{"id": e["id"], "faq_question": e["question"], "faq_answer": str(e["answer"])[:300]} for e in entries]
    return f"""You write test questions for a customer-support chatbot: {bot_description}

For EACH FAQ entry below write ONE realistic customer question that this entry answers.
Give it in English, in Hindi (Devanagari script) and in Kannada (Kannada script).
Ask it the way a real customer would, in your own words, not copied from the FAQ question.
Do not include the answer. Keep the same intent in all three languages.

FAQ entries:
{json.dumps(shown, ensure_ascii=False, indent=1)}

Reply with JSON only: {{"cases": [{{"id": "<the entry id>", "en": "...", "hi": "...", "kn": "..."}}]}}"""


def _safe_id(text: str) -> str:
    import re
    return re.sub(r"[^A-Za-z0-9_-]", "-", str(text))[:40] or "x"


def design_kb_cases(kb: list, llm, out: list, rejected: list, batch_size: int = 5,
                    bot_description: str = "a customer-support bot") -> None:
    """One answerable test question (en/hi/kn) per FAQ entry in ``kb``."""
    for start in range(0, len(kb), batch_size):
        batch = kb[start:start + batch_size]
        data = llm.generate_json(kb_case_prompt(batch, bot_description))
        cases = data.get("cases") if isinstance(data, dict) else None
        if not isinstance(cases, list):
            raise DesignerFormatError('expected {"cases": [...]}')
        by_id = {str(c.get("id")): c for c in cases if isinstance(c, dict)}
        for entry in batch:
            label = f"k-{_safe_id(entry['id'])}"
            raw = by_id.get(str(entry["id"]))
            if raw is None:
                rejected.append((label, "the LLM skipped this entry"))
                continue
            try:
                triple = _clean_triple(raw)
            except DesignerFormatError as exc:
                rejected.append((label, str(exc)))
                continue
            out.append({"id": label, "kind": "answerable", "expected": "answer",
                        "expected_sources": [entry["id"]], "origin": "generated", "style": "from FAQ", **triple})
