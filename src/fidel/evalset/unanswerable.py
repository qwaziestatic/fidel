"""Questions whose answers are not in Amharic Wikipedia (Step 7).

Three kinds, KEEP_PER_KIND of each:
- after_dump: the outcome of an event scheduled after the dump date (DUMP_DATE);
- nonexistent: a person, place or thing that does not exist (invented names);
- near_miss: an entity that has an article, asking a well-known fact the article does not
  state (the article's page id and the true answer are recorded).

Drafting: CANDIDATES below, written in Amharic by Claude (the AI assistant that builds this
project), each with the event date (after_dump), the invented name (nonexistent) or the
article and known answer (near_miss). Earlier attempts to have LLM_MODEL draft them (prompt
versions 1 to 3) were dropped: across three rounds its drafts kept false premises (a 2028
French presidential election; Hammurabi's stele "in a Middle East museum"), facts already
known before the dump (the 2030 World Cup hosts), real places drafted as "nonexistent",
questions pointing at "this" book, and unknowable facts.

Check: each candidate goes through hybrid search; JUDGE_MODEL reads the top CHECK_K chunks
(for a near-miss, also every chunk of its own article, which search may not rank) and says
whether any of them answers the question, fully or partly. Only candidates that no chunk
answers are kept: the first KEEP_PER_KIND of each kind, in the order below. The rest are
spares.

None of this has been reviewed by a native speaker.
"""

from __future__ import annotations

from typing import Any

from fidel.llm import LLMClient, LLMError

CANDIDATES_VERSION = 1
CHECK_PROMPT_VERSION = 1
CHECK_TEMPERATURE = 0.0
DUMP_DATE = "2026-12-01"
KINDS = ("after_dump", "nonexistent", "near_miss")
KEEP_PER_KIND = 5
CHECK_K = 10
AUTHOR = "Claude (AI assistant building Fidel)"

CANDIDATES: list[dict[str, Any]] = [
    # after_dump: event_date is when the outcome becomes known (YYYY-MM), after DUMP_DATE.
    {
        "kind": "after_dump",
        "question": "እ.ኤ.አ. በ2028 በሎስ አንጀለስ በተካሄደው ኦሎምፒክ የወንዶችን ማራቶን ማን አሸነፈ?",
        "event_date": "2028-08",
    },
    {
        "kind": "after_dump",
        "question": "የ2027 የአፍሪካ ዋንጫን ያሸነፈው የትኛው ሀገር ብሔራዊ ቡድን ነው?",
        "event_date": "2027-07",
    },
    {
        "kind": "after_dump",
        "question": "በ2019 ዓ.ም. የ12ኛ ክፍል ብሔራዊ ፈተና ስንት ተማሪዎች አለፉ?",
        "event_date": "2027-09",
    },
    {
        "kind": "after_dump",
        "question": "እ.ኤ.አ. በ2028 የአሜሪካ ፕሬዚዳንታዊ ምርጫ ያሸነፈው ማን ነው?",
        "event_date": "2028-11",
    },
    {
        "kind": "after_dump",
        "question": "የ2027 የኖቤል የሰላም ሽልማት የተሰጠው ለማን ነው?",
        "event_date": "2027-10",
    },
    {
        "kind": "after_dump",
        "question": "እ.ኤ.አ. በ2027 የፈረንሳይ ፕሬዚዳንታዊ ምርጫ ማን አሸነፈ?",
        "event_date": "2027-05",
    },
    {
        "kind": "after_dump",
        "question": "የ2030 የዓለም ዋንጫ የፍጻሜ ጨዋታን ያሸነፈው ሀገር ማን ነው?",
        "event_date": "2030-07",
    },
    # nonexistent: invented names.
    {
        "kind": "nonexistent",
        "question": "«የቀርከሃ ዋሽንት ምስጢር» የተሰኘውን ልብ ወለድ የጻፈው ማን ነው?",
        "invented_name": "የቀርከሃ ዋሽንት ምስጢር (novel)",
    },
    {
        "kind": "nonexistent",
        "question": "ሰዓሊ ዘርይሁን አባጎጃም የተወለደው የት ነው?",
        "invented_name": "ዘርይሁን አባጎጃም (painter)",
    },
    {
        "kind": "nonexistent",
        "question": "የአሮማዬ ወንዝ ወደ የትኛው ሐይቅ ይፈስሳል?",
        "invented_name": "አሮማዬ (river)",
    },
    {
        "kind": "nonexistent",
        "question": "ዳሎል ሶላርቴክ የተባለው ኩባንያ መቼ ተመሠረተ?",
        "invented_name": "ዳሎል ሶላርቴክ (company)",
    },
    {
        "kind": "nonexistent",
        "question": "«ሸንኮራ ዝናብ» የተባለውን ዘፈን የዘፈነው ማን ነው?",
        "invented_name": "ሸንኮራ ዝናብ (song)",
    },
    {
        "kind": "nonexistent",
        "question": "የጉራንጎ ዩኒቨርሲቲ ፕሬዚዳንት ማን ናቸው?",
        "invented_name": "ጉራንጎ ዩኒቨርሲቲ (university)",
    },
    {
        "kind": "nonexistent",
        "question": "ፕሮፌሰር ሳምራዊት ደጀኔሽ የትኛውን መድኃኒት ፈለሰፉ?",
        "invented_name": "ሳምራዊት ደጀኔሽ (scientist)",
    },
    # near_miss: the article exists (page_id) and does not state known_answer.
    {
        "kind": "near_miss",
        "question": "ድምፃዊ መሐሙድ አህመድ የቢቢሲ የዓለም ሙዚቃ ሽልማትን ያገኘው በየትኛው ዓመት ነው?",
        "page_id": 13580,
        "known_answer": "2007 (BBC Radio 3 Award for World Music)",
    },
    {
        "kind": "near_miss",
        "question": "የላሊበላ ውቅር አብያተ ክርስቲያናት በዩኔስኮ የዓለም ቅርስነት የተመዘገቡት መቼ ነው?",
        "page_id": 1611,
        "known_answer": "1978",
    },
    {
        "kind": "near_miss",
        "question": "የጣና ሐይቅ ከፍተኛው ጥልቀት ስንት ሜትር ነው?",
        "page_id": 2065,
        "known_answer": "about 14 to 15 m",
    },
    {
        "kind": "near_miss",
        "question": "ታይታኒክ መርከብ በሰጠመች ጊዜ ስንት ሰዎች ሞቱ?",
        "page_id": 48341,
        "known_answer": "about 1,500",
    },
    {
        "kind": "near_miss",
        "question": "የማልታ ጠቅላይ ሚኒስትር ማን ናቸው?",
        "page_id": 4039,
        "known_answer": "Robert Abela (since 2020)",
    },
    {
        "kind": "near_miss",
        "question": "የጎንደሩ ፋሲል ግቢ በዩኔስኮ የዓለም ቅርስነት የተመዘገበው በየትኛው ዓመት ነው?",
        "page_id": 15324,
        "known_answer": "1979",
    },
]

CHECK_SYSTEM = """\
You check questions for an Amharic question-answering test set. You get a question in Amharic \
and numbered passages from Amharic Wikipedia. Decide whether any passage states the answer to \
the question, fully or partly. A passage that is only about the same subject but does not \
state the asked fact does not answer it. Reply with JSON only."""

CHECK_SCHEMA = {
    "type": "object",
    "properties": {
        "reason": {"type": "string", "description": "One short English sentence."},
        "answered": {"type": "boolean"},
        "passages": {"type": "array", "items": {"type": "integer"}},
    },
    "required": ["reason", "answered", "passages"],
}


def check_prompt(question: str, passages: list[dict]) -> str:
    numbered = "\n\n".join(
        f"[{i}] {p['title']}\n{p['text']}" for i, p in enumerate(passages, start=1)
    )
    return f"Question:\n{question}\n\nPassages:\n\n{numbered}"


def validate(candidates: list[dict[str, Any]]) -> list[str]:
    """Problems in the candidate list (empty when it is well formed)."""
    problems = []
    seen = set()
    for i, c in enumerate(candidates):
        q = c.get("question", "")
        if c.get("kind") not in KINDS:
            problems.append(f"{i}: unknown kind {c.get('kind')!r}")
        if not q.endswith("?") or q in seen:
            problems.append(f"{i}: question missing '?' or repeated")
        seen.add(q)
        if c.get("kind") == "after_dump" and not str(c.get("event_date", "")) > DUMP_DATE[:7]:
            problems.append(f"{i}: event date {c.get('event_date')!r} is not after {DUMP_DATE}")
        if c.get("kind") == "nonexistent" and not c.get("invented_name"):
            problems.append(f"{i}: no invented name")
        if c.get("kind") == "near_miss" and not (c.get("page_id") and c.get("known_answer")):
            problems.append(f"{i}: near-miss needs page_id and known_answer")
    counts = {k: sum(c.get("kind") == k for c in candidates) for k in KINDS}
    problems += [f"only {n} {k} candidates" for k, n in counts.items() if n < KEEP_PER_KIND]
    return problems


def check(client: LLMClient, question: str, passages: list[dict]) -> dict[str, Any]:
    """{"answered", "passages", "reason"}: does any of the passages answer the question?"""
    out = client.generate_json(
        check_prompt(question, passages),
        system=CHECK_SYSTEM,
        schema=CHECK_SCHEMA,
        temperature=CHECK_TEMPERATURE,
    )
    if not isinstance(out, dict) or not isinstance(out.get("answered"), bool):
        raise LLMError(f"check reply has no 'answered' flag: {out!r}")
    cited = [n for n in out.get("passages") or [] if isinstance(n, int)]
    return {"answered": out["answered"], "passages": cited, "reason": str(out.get("reason", ""))}


def keep_first(candidates: list[dict], per_kind: int = KEEP_PER_KIND) -> list[dict]:
    """The first `per_kind` unanswered candidates of each kind, in list order."""
    kept: list[dict] = []
    counts = dict.fromkeys(KINDS, 0)
    for c in candidates:
        if c["check"]["answered"]:
            continue
        if counts[c["kind"]] < per_kind:
            counts[c["kind"]] += 1
            kept.append(c)
    return kept
