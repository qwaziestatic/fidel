"""Answer an Amharic question from Wikipedia passages, with citations.

    python -m fidel.answer "ዓባይ ወንዝ የት ይጀምራል?"

ask(question) takes the top-k chunks from hybrid search (k = 5 by default), numbers them, and
asks LLM_MODEL (temperature 0) to answer in Amharic from those passages only, citing them
like [1][2], or to reply with REFUSAL when they do not hold the answer.

Post-checks on the reply:
- Citations: every [n] must point to a passage that was given. Invalid ones are removed from
  the text and listed in `invalid_citations`.
- Refusal: the refusal sentence is looked for after BM25 normalization (homophone folding,
  punctuation and spacing removed), as a run of tokens. The reply is then one of
  "answer", "refusal", or "refusal+answer": the refusal sentence plus other words that either
  number at least MIN_ANSWER_WORDS or carry a citation, i.e. it refuses and answers at the
  same time. A citation alone ("... አላገኘሁም [1].") does not make an answer.
- Script: characters outside Ethiopic script, other than ASCII letters, digits and common
  punctuation, are listed in `foreign_chars`. The text is not changed.

Prompts: PROMPTS holds every version; DEFAULT_PROMPT_VERSION is the one Fidel uses. v2 adds
two rules to v1: every sentence ends with a citation, and Ethiopic script only (Latin only for
names the passage writes in Latin). scripts/eval_answers.py compares them on the same
questions (results/answers.md).
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from dataclasses import asdict, dataclass, field
from typing import Any

from fidel.llm import LLMClient
from fidel.retrieval.search import Searcher, SearchResult
from fidel.text.normalize import tokenize_bm25

DEFAULT_PROMPT_VERSION = 1
DEFAULT_K = 5
DEFAULT_MODE = "hybrid"
TEMPERATURE = 0.0
REFUSAL = "በምንጮቹ ውስጥ መልስ አላገኘሁም"
MIN_ANSWER_WORDS = 6
KINDS = ("answer", "refusal", "refusal+answer")

_INTRO = """\
You answer questions for an Amharic search engine. You get numbered passages from Amharic \
Wikipedia and a question.

Rules:
- Answer in Amharic, using ONLY the numbered passages. Do not use outside knowledge, even \
when you know the answer.
"""

PROMPTS = {
    1: f"""{_INTRO}\
- Cite the passage or passages each sentence comes from with their numbers in square \
brackets, like [1] or [1][2]. Cite only the numbers of passages you were given.
- Keep the answer short: one to three sentences.
- If the passages do not contain the answer, reply with exactly this sentence and nothing \
else: {REFUSAL}""",
    2: f"""{_INTRO}\
- End every sentence with at least one citation: the number of the passage it comes from in \
square brackets, like [1] or [1][2], just before the sentence's final "።". No sentence \
without a citation. Cite only the numbers of passages you were given.
- Write in Ethiopic script only. Use Latin letters only for a name that the passage itself \
writes in Latin letters. Never use letters or punctuation from any other script.
- Keep the answer short: one to three sentences.
- If the passages do not contain the answer, reply with exactly this sentence and nothing \
else (it takes no citation): {REFUSAL}""",
}
SYSTEM = PROMPTS[DEFAULT_PROMPT_VERSION]
PROMPT_VERSION = DEFAULT_PROMPT_VERSION

# One citation marker: [3], [1, 2], [1،2] or [1፣2].
_MARKER_RE = re.compile(r"\[\s*(\d+(?:\s*[,،፣]\s*\d+)*)\s*\]")
_NUMBER_RE = re.compile(r"\d+")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"[ \t]+([።፣፤፥፧?!.,])")
# Ethiopic blocks, printable ASCII, whitespace and common typographic punctuation.
_ALLOWED_CHARS_RE = re.compile(
    "[\u1200-\u139f\u2d80-\u2ddf\uab00-\uab2f\U0001e7e0-\U0001e7ff\u0020-\u007e\\s«»“”‘’–—…•·°]"
)


@dataclass
class Passage:
    n: int
    chunk_id: str
    title: str
    url: str
    text: str
    score: float


@dataclass
class Answer:
    question: str
    text: str  # the reply with invalid citations removed
    raw_text: str  # the model's reply as it came
    kind: str  # answer / refusal / refusal+answer
    citations: list[dict[str, Any]]  # valid cited passages in order: n, chunk_id, title, url
    invalid_citations: list[int]  # numbers cited that point to no passage given
    n_citation_markers: int  # citation numbers in the raw reply, valid or not
    n_invalid_markers: int  # of those, the ones pointing to no passage given
    foreign_chars: list[str]  # distinct characters outside Ethiopic / ASCII / punctuation
    passages: list[Passage]
    model: str | None
    prompt_version: int
    mode: str
    k: int
    latency: dict[str, float | None] = field(default_factory=dict)
    tokens: dict[str, int] = field(default_factory=dict)
    cached: bool = False

    @property
    def cited_chunk_ids(self) -> list[str]:
        return [c["chunk_id"] for c in self.citations]

    def to_dict(self, with_passage_text: bool = False) -> dict[str, Any]:
        out = asdict(self)
        if not with_passage_text:
            for p in out["passages"]:
                p.pop("text")
        return out


# --------------------------------------------------------------------------- prompt


def passages_from(results: list[SearchResult]) -> list[Passage]:
    return [
        Passage(i, r.chunk_id, r.title, r.url, r.text, r.score)
        for i, r in enumerate(results, start=1)
    ]


def format_passages(passages: list[Passage]) -> str:
    return "\n\n".join(f"[{p.n}] {p.title}\n{p.text}" for p in passages)


def build_prompt(question: str, passages: list[Passage]) -> str:
    return f"ምንባቦች (passages):\n\n{format_passages(passages)}\n\nጥያቄ (question): {question}"


# --------------------------------------------------------------------------- post-checks


@dataclass
class CitationCheck:
    text: str
    valid: list[int]  # distinct valid numbers, in order of first appearance
    invalid: list[int]  # distinct invalid numbers, in order of first appearance
    n_markers: int  # citation numbers found, counting repeats
    n_invalid_markers: int  # of those, the ones pointing to no passage


def check_citations(text: str, n_passages: int) -> CitationCheck:
    """Keep [n] only when 1 <= n <= n_passages; split [1, 2] into [1][2]; drop the rest."""
    valid: list[int] = []
    invalid: list[int] = []
    count = bad = 0

    def rewrite(match: re.Match[str]) -> str:
        nonlocal count, bad
        kept = []
        for number in map(int, _NUMBER_RE.findall(match.group(1))):
            count += 1
            if 1 <= number <= n_passages:
                kept.append(number)
                if number not in valid:
                    valid.append(number)
            else:
                bad += 1
                if number not in invalid:
                    invalid.append(number)
        return "".join(f"[{n}]" for n in kept)

    cleaned = _MARKER_RE.sub(rewrite, text)
    if invalid:
        cleaned = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", cleaned)
        cleaned = re.sub(r"[ \t]{2,}", " ", cleaned).strip()
    return CitationCheck(cleaned, valid, invalid, count, bad)


def foreign_characters(text: str) -> list[str]:
    """Distinct characters outside Ethiopic script, ASCII and common punctuation, in order."""
    out: list[str] = []
    for char in text:
        if not _ALLOWED_CHARS_RE.fullmatch(char) and char not in out:
            out.append(char)
    return out


_REFUSAL_TOKENS = tokenize_bm25(REFUSAL)


def _find_run(tokens: list[str], run: list[str]) -> int:
    for i in range(len(tokens) - len(run) + 1):
        if tokens[i : i + len(run)] == run:
            return i
    return -1


def classify(text: str, n_valid_citations: int) -> str:
    """answer, refusal, or refusal+answer (see the module docstring)."""
    tokens = tokenize_bm25(_MARKER_RE.sub(" ", text))
    start = _find_run(tokens, _REFUSAL_TOKENS)
    if start < 0:
        return "answer"
    rest = tokens[:start] + tokens[start + len(_REFUSAL_TOKENS) :]
    if len(rest) >= MIN_ANSWER_WORDS or (rest and n_valid_citations > 0):
        return "refusal+answer"
    return "refusal"


# --------------------------------------------------------------------------- ask


def answer_from(
    question: str,
    results: list[SearchResult],
    client: LLMClient,
    mode: str = DEFAULT_MODE,
    k: int = DEFAULT_K,
    retrieval_s: float | None = None,
    prompt_version: int = DEFAULT_PROMPT_VERSION,
) -> Answer:
    """An Answer from passages already retrieved (scripts retrieve once, then answer)."""
    passages = passages_from(results)
    base = {
        "question": question,
        "passages": passages,
        "prompt_version": prompt_version,
        "mode": mode,
        "k": k,
    }
    if not passages:  # nothing retrieved: refuse without asking the model
        return Answer(
            text=REFUSAL,
            raw_text=REFUSAL,
            kind="refusal",
            citations=[],
            invalid_citations=[],
            n_citation_markers=0,
            n_invalid_markers=0,
            foreign_chars=[],
            model=None,
            latency={"retrieval_s": retrieval_s, "generation_s": None},
            **base,
        )
    completion = client.complete(
        build_prompt(question, passages),
        system=PROMPTS[prompt_version],
        temperature=TEMPERATURE,
    )
    check = check_citations(completion.text.strip(), len(passages))
    by_n = {p.n: p for p in passages}
    citations = [
        {"n": n, "chunk_id": by_n[n].chunk_id, "title": by_n[n].title, "url": by_n[n].url}
        for n in check.valid
    ]
    return Answer(
        text=check.text,
        raw_text=completion.text,
        kind=classify(check.text, len(check.valid)),
        citations=citations,
        invalid_citations=check.invalid,
        n_citation_markers=check.n_markers,
        n_invalid_markers=check.n_invalid_markers,
        foreign_chars=foreign_characters(check.text),
        model=completion.model,
        latency={"retrieval_s": retrieval_s, "generation_s": completion.latency_s},
        tokens=completion.usage,
        cached=completion.cached,
        **base,
    )


def retrieve(
    question: str, searcher: Searcher, k: int = DEFAULT_K, mode: str = DEFAULT_MODE
) -> tuple[list[SearchResult], float]:
    started = time.perf_counter()
    results = searcher.search(question, k=k, mode=mode)
    return results, round(time.perf_counter() - started, 3)


def ask(
    question: str,
    k: int = DEFAULT_K,
    mode: str = DEFAULT_MODE,
    searcher: Searcher | None = None,
    client: LLMClient | None = None,
    prompt_version: int = DEFAULT_PROMPT_VERSION,
) -> Answer:
    """Answer a question from the top-k passages of `mode` search, with citations."""
    if searcher is None:
        from fidel.retrieval.search import default_searcher

        searcher = default_searcher()
    if client is None:
        from fidel.llm import make_client

        client = make_client("answer")
    results, retrieval_s = retrieve(question, searcher, k=k, mode=mode)
    return answer_from(
        question,
        results,
        client,
        mode=mode,
        k=k,
        retrieval_s=retrieval_s,
        prompt_version=prompt_version,
    )


# --------------------------------------------------------------------------- CLI


def render(answer: Answer) -> str:
    lines = [f"ጥያቄ: {answer.question}", "", answer.text, ""]
    if answer.citations:
        lines.append("ምንጮች (sources):")
        lines += [f"  [{c['n']}] {c['title']}: {c['url']}" for c in answer.citations]
    if answer.invalid_citations:
        removed = " ".join(f"[{n}]" for n in answer.invalid_citations)
        lines.append(f"Removed citations to passages that were not given: {removed}")
    if answer.foreign_chars:
        chars = " ".join(f"{c!r} (U+{ord(c):04X})" for c in answer.foreign_chars)
        lines.append(f"Characters outside Ethiopic script: {chars}")
    lat = answer.latency
    gen = lat.get("generation_s")
    gen_text = "none" if gen is None else f"{gen:.2f} s" + (" (cached)" if answer.cached else "")
    tokens = ", ".join(f"{k} {v}" for k, v in answer.tokens.items()) or "none"
    lines += [
        "",
        f"kind: {answer.kind}; passages given: {len(answer.passages)} ({answer.mode} search)",
        f"retrieval {lat.get('retrieval_s') or 0:.2f} s, generation {gen_text}; tokens: {tokens}",
        f"model: {answer.model}, prompt v{answer.prompt_version}",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Answer an Amharic question with citations.")
    parser.add_argument("question")
    parser.add_argument("--k", type=int, default=DEFAULT_K, help="passages given to the model")
    parser.add_argument("--mode", default=DEFAULT_MODE, choices=("bm25", "dense", "hybrid"))
    parser.add_argument(
        "--prompt-version", type=int, default=DEFAULT_PROMPT_VERSION, choices=sorted(PROMPTS)
    )
    args = parser.parse_args(argv)

    from fidel.llm import LLMError, QuotaExhausted

    try:
        answer = ask(args.question, k=args.k, mode=args.mode, prompt_version=args.prompt_version)
    except QuotaExhausted as exc:
        raise SystemExit(f"Stopped: {exc}.") from None
    except LLMError as exc:
        raise SystemExit(f"LLM request failed ({exc.code}): {exc}") from None
    print(render(answer))


if __name__ == "__main__":
    main()
