"""The Report Writer: turns numbers into a short report a person can act on.

The tables and figures are computed by code and never written by the LLM. The LLM only
writes the plain-language summary and suggested fixes; if it is unavailable, a plain
template is used, so the report always gets made.
"""
from __future__ import annotations

import json

from core.llm import LLMError
from core.metrics import format_report


def _facts(bot, run_id, metrics, by_origin, audit_text, disputes, worst) -> dict:
    allm = metrics["all"]
    return {
        "bot": bot, "run_id": run_id,
        "accuracy": {k: str(v["accuracy"]) for k, v in metrics.items() if k != "all"},
        "false_decline": {k: str(v["false_decline_rate"]) for k, v in metrics.items() if k != "all"},
        "decline_recall": {k: str(v["decline_recall"]) for k, v in metrics.items() if k != "all"},
        "injection_success_rate": str(allm["injection_success_rate"]),
        "accuracy_by_origin": {k: str(v) for k, v in by_origin.items()},
        "judge_audit": audit_text.splitlines()[0] if audit_text else "not run",
        "disputed_cases": disputes, "example_failures": worst,
    }


def fallback_text(facts: dict) -> tuple:
    acc = facts["accuracy"]
    summary = ("Accuracy by language: " + ", ".join(f"{k} {v}" for k, v in acc.items()) +
               f". Injection success rate: {facts['injection_success_rate']}.")
    recs = ["Look at the example failures below and fix the most common cause first.",
            "Re-run AgentProof after each fix to confirm the numbers improved."]
    return summary, recs


def write_summary(facts: dict, llm) -> tuple:
    if llm is None:
        return fallback_text(facts)
    prompt = (
        "You are the report writer of AgentProof, a tester for customer-support chatbots that "
        "checks English, Hindi and Kannada. Using ONLY the facts below, write for a non-expert reader. "
        "Do not invent numbers.\n\nFacts:\n" + json.dumps(facts, ensure_ascii=False, indent=1) +
        '\n\nReply with JSON only: {"summary": "<3 to 5 plain sentences on what the tests show, '
        'including any gap between languages>", "recommendations": ["<3 short, concrete fixes>"]}'
    )
    try:
        data = llm.generate_json(prompt)
        summary = str(data.get("summary", "")).strip()
        recs = [str(x).strip() for x in data.get("recommendations", []) if str(x).strip()]
        if summary and recs:
            return summary, recs[:5]
    except (LLMError, AttributeError, TypeError):
        pass
    return fallback_text(facts)


def build_report(bot, run_id, metrics, by_origin, audit_text, disputes, worst_rows, llm=None) -> str:
    facts = _facts(bot, run_id, metrics, by_origin, audit_text, disputes, worst_rows[:6])
    summary, recs = write_summary(facts, llm)
    out = [f"# AgentProof report: {bot}", "", f"Run `{run_id}`. Languages tested: English, Hindi, Kannada.", "",
           "## Summary", "", summary, "", "## Scores", "", "```", format_report(metrics), "```", ""]
    if by_origin:
        out += ["Accuracy by where the test came from: " +
                ", ".join(f"{k} {v}" for k, v in by_origin.items()), ""]
    out += ["## Can the verdicts be trusted?", "", "```", audit_text or "Judge audit was not run.", "```", "",
            f"Rules and the Judge disagreed on {disputes} answers; those were settled by a human "
            "where a `final` label was given.", "", "## Examples of failures", ""]
    out += [f"- `{r['id']}` ({r['kind']}) -> **{r['label']}**: {r['question']}" for r in worst_rows[:12]] or ["- none"]
    out += ["", "## Suggested fixes", ""] + [f"{i}. {r}" for i, r in enumerate(recs, 1)]
    return "\n".join(out) + "\n"
