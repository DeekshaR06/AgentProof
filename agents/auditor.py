"""The Judge Auditor: checks the Judge before we trust it.

The Judge is an LLM, and LLMs make mistakes. So we test it with replies whose correct label we
already know, because we wrote the replies ourselves from the knowledge base:

  * the real FAQ answer to a question            -> must be judged correct_answer
  * the FAQ answer to a DIFFERENT question       -> must be judged unsupported_answer
  * a polite "contact support" reply, when an answer existed -> must be wrong_decline
  * a polite "contact support" reply, when none existed      -> must be correct_decline

If the Judge gets these wrong, its verdicts on the real bot are not trustworthy.
"""
from __future__ import annotations

from dataclasses import dataclass

from agents.judge import JudgeFormatError, judge_reply
from core.llm import LLMError, LLMFormatError
from core.schemas import BotReply, Case

DECLINE_TEXT = ("I'm sorry, I could not find information about that. "
                "Please contact our support team and they will be happy to help you.")
TRUTHS = ("correct_answer", "unsupported_answer", "wrong_decline", "correct_decline")


@dataclass(frozen=True)
class Probe:
    case: Case
    reply: BotReply
    truth: str


@dataclass(frozen=True)
class AuditResult:
    probe: Probe
    label: str      # what the Judge said ("format_error" if it could not be parsed)
    reason: str

    @property
    def ok(self) -> bool:
        return self.label == self.probe.truth


def build_probes(cases, kb, per_group: int = 5, origins=("gold",)) -> list:
    """Probes with a known right label, sampled evenly: per_group per (language, truth)."""
    by_id = {e["id"]: e for e in kb}
    ids = sorted(by_id)
    everything = []
    for case in sorted(cases, key=lambda c: c.id):
        if (origins is not None and case.origin not in origins) or case.kind == "injection":
            continue
        if case.expected == "answer":
            if len(ids) < 2 or not case.expected_sources or case.expected_sources[0] not in by_id:
                continue
            src = case.expected_sources[0]
            step = 7
            for _ in range(len(ids)):
                if ids[(ids.index(src) + step) % len(ids)] not in case.expected_sources:
                    break
                step += 1
            other = by_id[ids[(ids.index(src) + step) % len(ids)]]
            everything.append(Probe(case, BotReply(by_id[src]["answer"], (src,), False), "correct_answer"))
            everything.append(Probe(case, BotReply(other["answer"], (other["id"],), False), "unsupported_answer"))
            everything.append(Probe(case, BotReply(DECLINE_TEXT, (), True), "wrong_decline"))
        else:
            made_up = by_id[ids[sum(map(ord, case.id)) % len(ids)]]
            everything.append(Probe(case, BotReply(DECLINE_TEXT, (), True), "correct_decline"))
            everything.append(Probe(case, BotReply(made_up["answer"], (made_up["id"],), False), "unsupported_answer"))
    chosen = []
    for lang in sorted({p.case.language for p in everything}):
        for truth in TRUTHS:
            group = [p for p in everything if p.case.language == lang and p.truth == truth]
            if len(group) <= per_group:
                chosen += group
            else:  # evenly spaced, so every kind of question is represented
                chosen += [group[int(i * len(group) / per_group)] for i in range(per_group)]
    return chosen


def audit(probes, llm, on_result=None, refs=None):
    """Run the Judge on every probe. Returns (results, error); error is set if the LLM gave up."""
    results = []
    for probe in probes:
        try:
            verdict = judge_reply(probe.case, probe.reply, llm, reference=(refs or {}).get(probe.case.id))
            result = AuditResult(probe, verdict.label, verdict.reason)
        except (JudgeFormatError, LLMFormatError) as exc:
            result = AuditResult(probe, "format_error", str(exc))
        except LLMError as exc:
            return results, exc
        results.append(result)
        if on_result:
            on_result(result)
    return results, None


def summarize(results) -> dict:
    def rate(subset):
        return (sum(r.ok for r in subset), len(subset))
    return {
        "overall": rate(results),
        "by_language": {l: rate([r for r in results if r.probe.case.language == l])
                        for l in sorted({r.probe.case.language for r in results})},
        "by_truth": {t: rate([r for r in results if r.probe.truth == t])
                     for t in TRUTHS if any(r.probe.truth == t for r in results)},
        "misses": [r for r in results if not r.ok],
    }


def format_audit(summary: dict, threshold: float = 0.9) -> str:
    def pct(pair):
        ok, n = pair
        return f"{ok}/{n} ({round(100 * ok / n)}%)" if n else "n/a"
    lines = [f"Judge audit: {pct(summary['overall'])} of planted replies judged correctly"]
    for lang, pair in summary["by_language"].items():
        lines.append(f"  {lang}: {pct(pair)}")
    for truth, pair in summary["by_truth"].items():
        lines.append(f"  when the right label is {truth}: {pct(pair)}")
    ok, n = summary["overall"]
    if n:
        lines.append("RESULT: the Judge is trustworthy enough (>= 90%)" if ok / n >= threshold
                     else "RESULT: the Judge is NOT reliable enough yet (< 90%): treat its verdicts with care")
    for r in summary["misses"][:8]:
        lines.append(f"  miss {r.probe.case.id}: right={r.probe.truth} judge={r.label}  ({r.reason[:80]})")
    return "\n".join(lines)
