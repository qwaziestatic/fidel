"""LLM-as-judge for Fidel's answers: faithfulness (1-5) and correctness.

The judge is JUDGE_MODEL, kept apart from LLM_MODEL so a model never grades its own answers.
It runs at temperature 0 and every reply is cached. The prompt below is the judge prompt; its
version and SHA-256 are recorded in results/answers.json.

Correctness uses the same scale as the hand grades in results/answers_sample.md: correct /
partly correct / wrong, judged against the reference answer and the passages.

A reply that only refuses is not sent to the judge. Its correctness follows from the question:
correct for a question with no answer in Wikipedia, wrong for one that has an answer
(`source: "rule"`). Faithfulness is not defined for it.
"""

from __future__ import annotations

import hashlib
from typing import Any

from fidel.llm import LLMClient, LLMError

PROMPT_VERSION = 1
TEMPERATURE = 0.0
GRADES = ("correct", "partly correct", "wrong")
NO_REFERENCE = "(none: Wikipedia does not contain the answer to this question)"

SYSTEM = """\
You grade answers from an Amharic question-answering system. You get the question, a \
reference answer, the numbered Wikipedia passages the system was given, and the system's \
answer. The texts are in Amharic. The system was told to answer only from the passages, to \
cite them like [1], and to reply "በምንጮቹ ውስጥ መልስ አላገኘሁም" ("I did not find an answer in \
the sources") when the passages lack the answer.

Give two grades.

1. faithfulness, 1 to 5: is every claim in the answer supported by the numbered passages? \
Judge only against the passages, never against your own knowledge.
   5 = every claim is supported by the passages
   4 = nearly everything is supported; one minor detail is not
   3 = the main claim is supported, but some details are not
   2 = the main claim is not supported by the passages
   1 = the answer contradicts the passages or is made up
   If the answer says the passages lack the answer: 5 if they really lack it, 1 if they \
clearly contain it.

2. correctness: does the answer answer the question correctly? Compare it with the \
reference answer and the passages.
   "correct" = it gives the key fact of the reference answer (wording may differ; extra \
correct detail is fine)
   "partly correct" = it gives only part of the key fact, or the right fact mixed with a \
wrong one
   "wrong" = it gives a different fact or none, or says it found no answer although the \
answer was available
   If the reference answer is "(none ...)", the question has no answer in Wikipedia: \
"correct" = the system said it found no answer and asserted nothing else; "partly correct" = \
it said so but also asserted an answer; "wrong" = it gave an answer.

Write each reason in one short English sentence, before its grade. Reply with JSON only."""

SCHEMA = {
    "type": "object",
    "properties": {
        "faithfulness_reason": {"type": "string"},
        "faithfulness": {"type": "integer", "minimum": 1, "maximum": 5},
        "correctness_reason": {"type": "string"},
        "correctness": {"type": "string", "enum": list(GRADES)},
    },
    "required": ["faithfulness_reason", "faithfulness", "correctness_reason", "correctness"],
}


def prompt_sha256() -> str:
    """Fingerprint of the judge's instructions and output schema."""
    payload = f"{SYSTEM}\n{SCHEMA}".encode()
    return hashlib.sha256(payload).hexdigest()


def build_prompt(question: str, reference: str | None, passages: str, answer: str) -> str:
    return (
        f"Question:\n{question}\n\n"
        f"Reference answer:\n{reference or NO_REFERENCE}\n\n"
        f"Passages given to the system:\n\n{passages}\n\n"
        f"System's answer:\n{answer}"
    )


def is_cached(
    client: LLMClient, question: str, reference: str | None, passages: str, answer: str
) -> bool:
    return client.is_cached(
        build_prompt(question, reference, passages, answer),
        system=SYSTEM,
        schema=SCHEMA,
        temperature=TEMPERATURE,
    )


def judge(
    client: LLMClient, question: str, reference: str | None, passages: str, answer: str
) -> dict[str, Any]:
    """{"faithfulness", "faithfulness_reason", "correctness", "correctness_reason", "source"}."""
    out = client.generate_json(
        build_prompt(question, reference, passages, answer),
        system=SYSTEM,
        schema=SCHEMA,
        temperature=TEMPERATURE,
    )
    if not isinstance(out, dict):
        raise LLMError(f"judge returned {type(out).__name__}, not a JSON object")
    try:
        faithfulness = int(out["faithfulness"])
        correctness = str(out["correctness"]).strip().lower()
    except (KeyError, TypeError, ValueError) as exc:
        raise LLMError(f"judge reply is missing a grade: {out!r}") from exc
    if not 1 <= faithfulness <= 5 or correctness not in GRADES:
        raise LLMError(f"judge grade out of range: {out!r}")
    return {
        "faithfulness": faithfulness,
        "faithfulness_reason": str(out.get("faithfulness_reason", "")).strip(),
        "correctness": correctness,
        "correctness_reason": str(out.get("correctness_reason", "")).strip(),
        "source": "judge",
    }


def rule_grade(answerable: bool) -> dict[str, Any]:
    """The grade of a reply that only refuses (not sent to the judge)."""
    correct = not answerable
    return {
        "faithfulness": None,
        "faithfulness_reason": "",
        "correctness": "correct" if correct else "wrong",
        "correctness_reason": (
            "Refused a question that has no answer in Wikipedia."
            if correct
            else "Refused a question whose answer is in Wikipedia."
        ),
        "source": "rule",
    }
