"""Ask the LLM for one natural Amharic question (and a short answer) per passage."""

from __future__ import annotations

from fidel.llm import LLMClient, LLMError

PROMPT_VERSION = 1
TEMPERATURE = 0.4

SYSTEM = """\
You help build a test set for an Amharic search engine. You get one passage from Amharic \
Wikipedia. Write ONE question in Amharic that an ordinary Amharic speaker might type into a \
search box or ask a friend, and whose answer is stated in the passage.

Rules:
- Ask the way people really ask: a full question such as "... ማን ነው?", "... የት ይገኛል?", \
"... መቼ ተመሠረተ?", "... ስንት ነው?", "ለምን ...?". Never a headline or a topic title.
- The question must make sense on its own, without the passage: name the person, place or \
thing it is about. Never write "በጽሑፉ መሠረት", "በዚህ ምንባብ" or similar.
- Use your own words. Do not copy a sentence of the passage and turn it into a question; \
keep names as they are written.
- Prefer a fact a curious reader would want to know, not a trivial detail.
- The answer must be in the passage. Give it in Amharic, short: a few words or one sentence.
- End the question with "?".

Reply with JSON only: {"question": "...", "answer": "..."}."""

SCHEMA = {
    "type": "object",
    "properties": {
        "question": {"type": "string", "description": "One natural Amharic question."},
        "answer": {"type": "string", "description": "A short Amharic answer from the passage."},
    },
    "required": ["question", "answer"],
}


def prompt(title: str, text: str) -> str:
    return f"ርዕስ (title): {title}\n\nምንባብ (passage):\n{text}"


def is_cached(client: LLMClient, title: str, text: str) -> bool:
    """True if this passage's request is in the LLM cache (no API call needed)."""
    config = {"system": SYSTEM, "schema": SCHEMA, "temperature": TEMPERATURE}
    return client.cached(prompt(title, text), config) is not None


def draft(client: LLMClient, title: str, text: str) -> dict:
    """{"question", "answer"} for one passage. Raises LLMError on a malformed reply."""
    out = client.generate_json(
        prompt(title, text), system=SYSTEM, schema=SCHEMA, temperature=TEMPERATURE
    )
    if not isinstance(out, dict):
        raise LLMError(f"expected a JSON object, got {type(out).__name__}")
    question = str(out.get("question", "")).strip()
    answer = str(out.get("answer", "")).strip()
    if not question or not answer:
        raise LLMError("reply is missing the question or the answer")
    return {"question": question, "answer": answer}
