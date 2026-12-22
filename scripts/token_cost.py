"""What Amharic costs in tokens: count FLORES+ Amharic and English sentences with several
tokenizers and write results/tokens.json, results/tokens.md and results/tokens.png.

    uv run poe token-cost
    uv run python scripts/token_cost.py --gemini-interval 1.0 --refresh-pricing

Data: openlanguagedata/flores_plus (gated: needs HF_TOKEN in .env), amh_Ethi vs eng_Latn, the
whole dev split, joined on sentence id. Sentences are cached under data/tokens/ only; results
hold counts and aggregates, never a sentence.

Tokenizers: tiktoken o200k_base and cl100k_base; Gemini countTokens for LLM_MODEL (one request
per sentence, every reply cached in data/tokens/api_cache, paced, with the fixed per-request
overhead measured on an empty input and subtracted); Qwen3, XLM-R and our RoBERTa-Amharic
tokenizers pinned to a Hugging Face commit; Claude count_tokens only if ANTHROPIC_API_KEY is set.
Token counting is not added to the LLM usage ledger (data/llm_cache/usage.json): the Gemini docs
checked on 2026-12-22 do not say it uses the generation quota.

Cost of one /ask: medians of the prompt and output tokens in results/answers.json, the English
estimate from the Gemini ratio, and money only with a price read from the official pricing page.
"""

from __future__ import annotations

import argparse
import importlib.metadata as md
import inspect
import json
import re
import sys
import time
from datetime import UTC, datetime

from fidel import settings
from fidel.eval import tokens as tk
from fidel.eval.results import RESULTS_DIR, git_commit

DATA_DIR = settings.ROOT / "data" / "tokens"
API_CACHE = DATA_DIR / "api_cache"
PRICING_CACHE = DATA_DIR / "pricing.html"
PRICING_META = DATA_DIR / "pricing.json"
PRICING_URL = "https://ai.google.dev/gemini-api/docs/pricing"
ANSWERS = RESULTS_DIR / "answers.json"

# Pinned revisions (Hugging Face commits, looked up on 2026-12-22). Change them on purpose,
# then re-run: a new revision can change the sentences or the vocabulary.
DATASET = "openlanguagedata/flores_plus"
DATASET_REVISION = "678db6d442be1fba659c835c24dffb50e079ce38"
CONFIGS = ("amh_Ethi", "eng_Latn")
SPLIT = "dev"

HF_TOKENIZERS = (  # (label, repo, commit)
    ("Qwen3 (Qwen/Qwen3-0.6B)", "Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca"),
    (
        "XLM-R (FacebookAI/xlm-roberta-base)",
        "FacebookAI/xlm-roberta-base",
        "e73636d4f797dec63c3081bb6ed5c7b0bb3f2089",
    ),
    (
        "RoBERTa-Amharic (rasyosef/roberta-amharic-text-embedding-base)",
        "rasyosef/roberta-amharic-text-embedding-base",
        "80a9e25ae00ddf7226e669569935e280f064fc17",
    ),
)
TIKTOKEN_ENCODINGS = ("o200k_base", "cl100k_base")
CLAUDE_MODEL = "claude-opus-5-5"

DOCS_CHECKED = {
    "checked": "2026-12-22",
    "pages": [
        "https://ai.google.dev/gemini-api/docs/tokens",
        "https://ai.google.dev/api/tokens",
        "https://ai.google.dev/gemini-api/docs/rate-limits",
    ],
    "finding": (
        "the pages do not say whether countTokens is billed or whether it shares the "
        "generateContent quota (the rate-limits page does not mention it)"
    ),
}


def log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


# --------------------------------------------------------------------------- data


def load_pairs() -> tuple[list[tk.Pair], dict]:
    from datasets import load_dataset

    revision = DATASET_REVISION
    token = settings.optional_secret("HF_TOKEN")
    if not token:
        raise SystemExit("HF_TOKEN is not set in .env (FLORES+ is gated)")
    try:
        sides = [
            load_dataset(
                DATASET,
                cfg,
                split=SPLIT,
                revision=revision,
                token=token,
                cache_dir=str(DATA_DIR / "hf_datasets"),
            )
            for cfg in CONFIGS
        ]
    except Exception as exc:  # never echo the request: it carries the token
        raise SystemExit(f"cannot load {DATASET}: {type(exc).__name__}") from None
    pairs = tk.align_pairs(sides[0], sides[1])
    n = [len(s) for s in sides]
    info = {
        "repo": DATASET,
        "revision": revision,
        "configs": list(CONFIGS),
        "split": SPLIT,
        "pairs": len(pairs),
        "alignment": (
            f"{n[0]} Amharic and {n[1]} English rows, identical id sets, no duplicates, "
            "no empty text"
        ),
        "license": "CC BY-SA 4.0",
    }
    return pairs, info


# --------------------------------------------------------------------------- tokenizers


def tiktoken_rows(pairs: list[tk.Pair]) -> list[dict]:
    import tiktoken
    from tiktoken_ext import openai_public

    rows = []
    for name in TIKTOKEN_ENCODINGS:
        enc = tiktoken.get_encoding(name)
        source = inspect.getsource(getattr(openai_public, name))
        hashes = re.findall(r'expected_hash="([0-9a-f]{64})"', source)
        amh = [len(enc.encode_ordinary(p.amh)) for p in pairs]
        eng = [len(enc.encode_ordinary(p.eng)) for p in pairs]
        rows.append(
            {
                "name": f"tiktoken {name}",
                "kind": "tiktoken",
                "revision": {
                    "tiktoken": md.version("tiktoken"),
                    "bpe_sha256": hashes[0] if hashes else None,
                },
                "revision_short": f"tiktoken {md.version('tiktoken')}",
                "summary": tk.summarize(pairs, amh, eng),
            }
        )
    return rows


def hf_rows(pairs: list[tk.Pair]) -> list[dict]:
    from transformers import AutoTokenizer

    rows = []
    for label, repo, sha in HF_TOKENIZERS:
        tok = AutoTokenizer.from_pretrained(repo, revision=sha)
        counts, unk = {}, {}
        for lang in ("amh", "eng"):
            ids = tok([getattr(p, lang) for p in pairs], add_special_tokens=False)["input_ids"]
            counts[lang] = [len(x) for x in ids]
            unk_id = tok.unk_token_id
            unk[lang] = sum(x.count(unk_id) for x in ids) if unk_id is not None else None
        rows.append(
            {
                "name": label,
                "kind": "huggingface",
                "revision": {
                    "repo": repo,
                    "commit": sha,
                    "transformers": md.version("transformers"),
                    "tokenizers": md.version("tokenizers"),
                },
                "revision_short": sha[:7],
                "unk": unk if unk["amh"] is not None else None,
                "summary": tk.summarize(pairs, counts["amh"], counts["eng"]),
            }
        )
    return rows


def gemini_retry_delay(exc: Exception, attempt: int) -> float | None:
    from fidel.llm import client as llm

    if attempt >= 6 or llm.is_daily_quota_error(exc):
        return None
    code = getattr(exc, "code", None)
    if code not in llm.RETRY_CODES and not isinstance(exc, llm.NETWORK_ERRORS):
        return None
    delay = llm.server_retry_delay(exc)
    if delay is None:
        delay = min(60.0, 2.0 * 2**attempt)
    return min(delay, 60.0) + 0.5


def counted(counter: tk.CachedRemoteCounter, pairs: list[tk.Pair]) -> dict[str, list[int]]:
    out: dict[str, list[int]] = {"amh": [], "eng": []}
    for i, p in enumerate(pairs, 1):
        out["amh"].append(counter(p.amh))
        out["eng"].append(counter(p.eng))
        if i % 100 == 0:
            log(f"  {counter.name}: {i}/{len(pairs)} pairs ({counter.requests} requests sent)")
    return out


def gemini_counter(interval: float) -> tuple[tk.CachedRemoteCounter, dict]:
    from google import genai

    client = genai.Client(api_key=settings.llm_api_key())
    model = settings.llm_model()
    version = client.models.get(model=model).version

    def count(text: str) -> int:
        return client.models.count_tokens(model=model, contents=text).total_tokens

    counter = tk.CachedRemoteCounter(
        f"gemini:{model}",
        count,
        API_CACHE / "gemini",
        min_interval=interval,
        retry_delay=gemini_retry_delay,
    )
    counter.measure_overhead("")
    return counter, {"model": model, "model_version": version}


def gemini_row(pairs: list[tk.Pair], interval: float) -> tuple[dict, tk.CachedRemoteCounter]:
    counter, rev = gemini_counter(interval)
    counts = counted(counter, pairs)
    row = {
        "name": f"Gemini countTokens ({rev['model']})",
        "kind": "gemini",
        "revision": rev,
        "revision_short": rev["model_version"] or rev["model"],
        "overhead_tokens_subtracted": counter.overhead,
        "overhead_probe": "empty string",
        "requests_sent_this_run": counter.requests,
        "cache_hits_this_run": counter.cache_hits,
        "summary": tk.summarize(pairs, counts["amh"], counts["eng"]),
    }
    return row, counter


def claude_row(pairs: list[tk.Pair], interval: float) -> dict:
    """Optional: Claude's count_tokens endpoint (only when ANTHROPIC_API_KEY is set)."""
    import anthropic

    client = anthropic.Anthropic(api_key=settings.optional_secret("ANTHROPIC_API_KEY"))

    def count(text: str) -> int:
        return client.messages.count_tokens(
            model=CLAUDE_MODEL, messages=[{"role": "user", "content": text}]
        ).input_tokens

    def retry(exc: Exception, attempt: int) -> float | None:
        retryable = (anthropic.RateLimitError, anthropic.APIConnectionError)
        if attempt < 6 and (
            isinstance(exc, retryable)
            or (isinstance(exc, anthropic.APIStatusError) and exc.status_code >= 500)
        ):
            return min(60.0, 2.0 * 2**attempt)
        return None

    counter = tk.CachedRemoteCounter(
        f"claude:{CLAUDE_MODEL}", count, API_CACHE / "claude", interval, retry
    )
    # The API rejects an empty message, so the probe is "a", taken as one token of content.
    counter.measure_overhead("a", probe_tokens=1)
    counts = counted(counter, pairs)
    return {
        "name": f"Claude count_tokens ({CLAUDE_MODEL})",
        "kind": "claude",
        "revision": {"model": CLAUDE_MODEL, "anthropic": md.version("anthropic")},
        "revision_short": CLAUDE_MODEL,
        "overhead_tokens_subtracted": counter.overhead,
        "overhead_probe": "'a' minus 1 token (assumes 'a' is one token)",
        "requests_sent_this_run": counter.requests,
        "cache_hits_this_run": counter.cache_hits,
        "summary": tk.summarize(pairs, counts["amh"], counts["eng"]),
    }


# --------------------------------------------------------------------------- /ask cost


def fetch_price(model: str, refresh: bool) -> tuple[dict | None, str | None]:
    """The model's price from the official pricing page, cached in data/tokens/ with the date
    it was fetched (use --refresh-pricing to fetch again)."""
    import httpx

    if refresh or not PRICING_CACHE.exists():
        try:
            reply = httpx.get(
                PRICING_URL,
                follow_redirects=True,
                timeout=60,
                headers={"User-Agent": "fidel-token-report"},
            )
            reply.raise_for_status()
        except httpx.HTTPError as exc:
            return None, f"could not fetch {PRICING_URL} ({type(exc).__name__})"
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        PRICING_CACHE.write_text(reply.text, encoding="utf-8")
        PRICING_META.write_text(
            json.dumps(
                {
                    "url": PRICING_URL,
                    "final_url": str(reply.url),
                    "fetched": datetime.now(UTC).strftime("%Y-%m-%d"),
                }
            ),
            encoding="utf-8",
        )
    price = tk.parse_pricing(PRICING_CACHE.read_text(encoding="utf-8"), model)
    if price is None:
        return None, f"{PRICING_URL} shows no Standard text price for {model}"
    return {**price, **json.loads(PRICING_META.read_text(encoding="utf-8"))}, None


def ask_cost_section(gemini: dict, counter: tk.CachedRemoteCounter, refresh_pricing: bool) -> dict:
    from fidel.answer import DEFAULT_PROMPT_VERSION, PROMPTS, REFUSAL

    answers = json.loads(ANSWERS.read_text(encoding="utf-8"))
    model = answers["meta"]["answer_model"]
    records = [
        r["answer"]
        for r in answers["records"]
        if r["answer"].get("tokens")
        and r["answer"].get("prompt_version") == DEFAULT_PROMPT_VERSION
        and r["answer"].get("model") == model
    ]
    if model != gemini["revision"]["model"]:
        raise SystemExit(f"answers.json was made with {model}, LLM_MODEL is another model")
    system_prompt = PROMPTS[DEFAULT_PROMPT_VERSION]
    if system_prompt.count(REFUSAL) != 1:
        raise SystemExit("expected the Amharic refusal exactly once in the system prompt")
    system_tokens = counter(system_prompt)
    price, missing = fetch_price(model, refresh_pricing)
    cost = tk.ask_cost(
        [a["tokens"]["prompt_tokens"] for a in records],
        [a["tokens"]["output_tokens"] for a in records],
        gemini["summary"]["ratio_corpus"],
        system_tokens,
        price,
    )
    cost["system_prompt_amharic_tokens"] = counter(REFUSAL)
    cost["source"] = {
        "file": "results/answers.json",
        "model": model,
        "prompt_version": DEFAULT_PROMPT_VERSION,
    }
    if price:
        cost["price"] = price
    else:
        cost["price_missing"] = missing
    return cost


# --------------------------------------------------------------------------- main


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--gemini-interval",
        type=float,
        default=0.5,
        help="seconds between countTokens requests (default 0.5)",
    )
    parser.add_argument(
        "--refresh-pricing", action="store_true", help="fetch the pricing page again"
    )
    args = parser.parse_args()
    started = time.perf_counter()

    log("loading FLORES+ ...")
    pairs, dataset = load_pairs()
    log(f"{len(pairs)} aligned pairs")

    rows = tiktoken_rows(pairs)
    log("tiktoken done; Hugging Face tokenizers ...")
    rows += hf_rows(pairs)
    log("Gemini countTokens ...")
    gemini, counter = gemini_row(pairs, args.gemini_interval)
    rows.append(gemini)

    skipped = []
    if settings.optional_secret("ANTHROPIC_API_KEY"):
        try:
            rows.append(claude_row(pairs, args.gemini_interval))
        except ImportError:
            skipped.append(
                {"name": "Claude count_tokens", "reason": "the anthropic package is not installed"}
            )
    else:
        skipped.append({"name": "Claude count_tokens", "reason": "ANTHROPIC_API_KEY is not set"})

    cost = ask_cost_section(gemini, counter, args.refresh_pricing)
    gemini["requests_sent_this_run"] = counter.requests
    gemini["cache_hits_this_run"] = counter.cache_hits

    result = {
        "meta": {
            "created": datetime.now(UTC).strftime("%Y-%m-%d"),
            "commit": git_commit(),
            "script": "scripts/token_cost.py",
            "dataset": dataset,
            "gemini_count_tokens_docs": DOCS_CHECKED,
            "usage_ledger": "token counting is not added to data/llm_cache/usage.json",
        },
        "languages": {
            "amh": tk.text_stats([p.amh for p in pairs]),
            "eng": tk.text_stats([p.eng for p in pairs]),
        },
        "tokenizers": rows,
        "skipped": skipped,
        "ask_cost": cost,
    }
    result["notes"] = [
        f"Gemini countTokens adds a fixed overhead to every request: an empty input counts as "
        f"{gemini['overhead_tokens_subtracted']}. That overhead is subtracted from every "
        "sentence and from the system prompt count.",
        "Gemini countTokens and the token-counting docs: "
        f"{DOCS_CHECKED['finding']} (checked {DOCS_CHECKED['checked']}), so counting is not "
        "added to the LLM usage ledger. Replies are cached in data/tokens/api_cache, so a "
        f"re-run sends no request (this run: {counter.requests} sent, "
        f"{counter.cache_hits} from cache).",
        "Hugging Face tokenizers count with add_special_tokens=False; tiktoken with "
        "encode_ordinary. Revisions: Hugging Face commits pinned as constants in the script "
        "(FLORES+ and the three tokenizers), tiktoken version (it checks each "
        "encoding file against a fixed SHA-256, kept in tokens.json), Gemini model version.",
    ]
    out_json = RESULTS_DIR / "tokens.json"
    out_json.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    (RESULTS_DIR / "tokens.md").write_text(
        tk.render_markdown(result), encoding="utf-8", newline="\n"
    )
    tk.plot_ratios(result, RESULTS_DIR / "tokens.png")
    log(f"wrote results/tokens.json, tokens.md, tokens.png in {time.perf_counter() - started:.0f}s")


if __name__ == "__main__":
    main()
