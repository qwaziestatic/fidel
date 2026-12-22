"""What Amharic costs in tokens: the pure parts of scripts/token_cost.py.

Aligning FLORES+ sentence pairs, the per-sentence and whole-corpus Amharic/English token ratios,
characters per token, UTF-8 bytes per character, a disk-cached and paced counter for API
tokenizers (with a fixed per-request overhead measured and subtracted), the cost of one /ask,
reading a price off the Gemini pricing page, and rendering results/tokens.md and the chart.

Nothing here touches the network: API calls come in as functions, so tests use fakes.
"""

from __future__ import annotations

import hashlib
import html as html_lib
import json
import math
import re
import statistics
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

# Ethiopic, Ethiopic Supplement, Ethiopic Extended, Ethiopic Extended-A, Ethiopic Extended-B.
ETHIOPIC_RANGES = (
    (0x1200, 0x139F),
    (0x2D80, 0x2DDF),
    (0xAB00, 0xAB2F),
    (0x1E7E0, 0x1E7FF),
)


# --------------------------------------------------------------------------- sentence pairs


@dataclass(frozen=True)
class Pair:
    id: int
    amh: str
    eng: str


def align_pairs(amh_rows: Iterable[Mapping], eng_rows: Iterable[Mapping]) -> list[Pair]:
    """Join the two sides of a parallel corpus on sentence id, sorted by id.

    Raises ValueError if an id repeats on one side, if the id sets differ, or if a text is
    empty: a ratio over misaligned or missing sentences would be meaningless.
    """
    sides = {}
    for lang, rows in (("amh", amh_rows), ("eng", eng_rows)):
        by_id: dict[int, str] = {}
        for row in rows:
            sid = int(row["id"])
            if sid in by_id:
                raise ValueError(f"{lang}: sentence id {sid} appears more than once")
            text = row["text"]
            if not text or not text.strip():
                raise ValueError(f"{lang}: sentence id {sid} has no text")
            by_id[sid] = text
        sides[lang] = by_id
    amh_ids, eng_ids = set(sides["amh"]), set(sides["eng"])
    if amh_ids != eng_ids:
        raise ValueError(
            f"sentence ids differ: {len(amh_ids - eng_ids)} only in Amharic, "
            f"{len(eng_ids - amh_ids)} only in English"
        )
    return [Pair(sid, sides["amh"][sid], sides["eng"][sid]) for sid in sorted(amh_ids)]


# --------------------------------------------------------------------------- statistics


def percentile(values: Sequence[float], q: float) -> float:
    """The q-th percentile (0-100) with linear interpolation between closest ranks (the same
    definition as numpy's default)."""
    if not values:
        raise ValueError("percentile of no values")
    if not 0 <= q <= 100:
        raise ValueError("q must be between 0 and 100")
    ordered = sorted(values)
    pos = (len(ordered) - 1) * q / 100
    low, high = math.floor(pos), math.ceil(pos)
    return ordered[low] + (ordered[high] - ordered[low]) * (pos - low)


def is_ethiopic(char: str) -> bool:
    code = ord(char)
    return any(lo <= code <= hi for lo, hi in ETHIOPIC_RANGES)


def text_stats(texts: Sequence[str]) -> dict:
    """Characters (Unicode code points), UTF-8 bytes, and the share of Ethiopic letters."""
    chars = sum(len(t) for t in texts)
    utf8 = sum(len(t.encode("utf-8")) for t in texts)
    ethiopic = sum(is_ethiopic(c) for t in texts for c in t)
    return {
        "sentences": len(texts),
        "chars": chars,
        "utf8_bytes": utf8,
        "bytes_per_char": utf8 / chars,
        "ethiopic_char_share": ethiopic / chars,
    }


def summarize(pairs: Sequence[Pair], amh_counts: Sequence[int], eng_counts: Sequence[int]) -> dict:
    """Ratios and characters per token for one tokenizer.

    ratio_median / ratio_p90: over per-sentence ratios (Amharic tokens / English tokens of the
    same sentence). ratio_corpus: total Amharic tokens / total English tokens.
    """
    if not (len(pairs) == len(amh_counts) == len(eng_counts)) or not pairs:
        raise ValueError("need one Amharic and one English count per pair")
    if any(c <= 0 for c in eng_counts) or any(c <= 0 for c in amh_counts):
        raise ValueError("every sentence must have at least one token")
    ratios = [a / e for a, e in zip(amh_counts, eng_counts, strict=True)]
    amh_total, eng_total = sum(amh_counts), sum(eng_counts)
    amh_chars = sum(len(p.amh) for p in pairs)
    eng_chars = sum(len(p.eng) for p in pairs)
    return {
        "pairs": len(pairs),
        "amh_tokens": amh_total,
        "eng_tokens": eng_total,
        "ratio_median": statistics.median(ratios),
        "ratio_p90": percentile(ratios, 90),
        "ratio_corpus": amh_total / eng_total,
        "chars_per_token": {"amh": amh_chars / amh_total, "eng": eng_chars / eng_total},
    }


# --------------------------------------------------------------------------- API counters


class CachedRemoteCounter:
    """Counts tokens with a remote API, one request per text, every reply cached on disk.

    The cache key is the counter's name (which holds the model id) and the text, so a re-run
    sends no request. Requests are spaced at least ``min_interval`` seconds apart. If the API
    adds a fixed number of tokens to every request, ``measure_overhead`` counts a minimal
    input and calling the counter subtracts it.

    ``retry_delay(exc, attempt)`` says how long to wait before retrying a failed request, or
    None to give up and re-raise.
    """

    def __init__(
        self,
        name: str,
        count: Callable[[str], int],
        cache_dir: Path,
        min_interval: float = 0.0,
        retry_delay: Callable[[Exception, int], float | None] | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.name = name
        self._count = count
        self.cache_dir = cache_dir
        self.min_interval = min_interval
        self._retry_delay = retry_delay or (lambda exc, attempt: None)
        self._sleep = sleep
        self._clock = clock
        self._last_sent: float | None = None
        self.overhead = 0
        self.overhead_probe: str | None = None
        self.requests = 0  # requests sent, retries included
        self.cache_hits = 0

    def _path(self, text: str) -> Path:
        key = hashlib.sha256(f"{self.name}\0{text}".encode()).hexdigest()
        return self.cache_dir / key[:2] / f"{key}.json"

    def _send(self, text: str) -> int:
        attempt = 0
        while True:
            if self._last_sent is not None:
                wait = self.min_interval - (self._clock() - self._last_sent)
                if wait > 0:
                    self._sleep(wait)
            self._last_sent = self._clock()
            self.requests += 1
            try:
                return int(self._count(text))
            except Exception as exc:
                delay = self._retry_delay(exc, attempt)
                if delay is None:
                    raise
                self._sleep(delay)
                attempt += 1

    def raw(self, text: str) -> int:
        """The API's count for ``text``, overhead included."""
        path = self._path(text)
        if path.exists():
            self.cache_hits += 1
            return json.loads(path.read_text(encoding="utf-8"))["tokens"]
        tokens = self._send(text)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"tokens": tokens}), encoding="utf-8")
        tmp.replace(path)
        return tokens

    def measure_overhead(self, probe: str = "", probe_tokens: int = 0) -> int:
        """overhead = count(probe) - probe_tokens. The empty string (0 tokens of content) is
        the default probe; an API that rejects it can use a probe whose own count is known."""
        self.overhead = self.raw(probe) - probe_tokens
        self.overhead_probe = probe
        if self.overhead < 0:
            raise ValueError(f"{self.name}: negative overhead {self.overhead}")
        return self.overhead

    def __call__(self, text: str) -> int:
        return self.raw(text) - self.overhead


# --------------------------------------------------------------------------- /ask cost


def ask_cost(
    prompt_tokens: Sequence[int],
    output_tokens: Sequence[int],
    ratio: float,
    english_fixed_tokens: int,
    prices: Mapping[str, float] | None = None,
) -> dict:
    """Median tokens of one /ask, what the same request would be in English, and (only with a
    price) what each costs.

    Assumption: the English request keeps the system prompt as it is (``english_fixed_tokens``;
    it is English apart from one Amharic sentence, the refusal) and every other prompt token,
    and every output token, shrinks by ``ratio`` (Amharic tokens / English tokens for the same
    content).
    """
    if not prompt_tokens or len(prompt_tokens) != len(output_tokens):
        raise ValueError("need one output count per prompt count")
    prompt = statistics.median(prompt_tokens)
    output = statistics.median(output_tokens)
    if english_fixed_tokens > prompt:
        raise ValueError("the fixed English part is larger than the median prompt")
    english = {
        "prompt_tokens": english_fixed_tokens + (prompt - english_fixed_tokens) / ratio,
        "output_tokens": output / ratio,
    }
    result = {
        "requests": len(prompt_tokens),
        "amharic": {"prompt_tokens": prompt, "output_tokens": output},
        "english_estimate": english,
        "ratio_used": ratio,
        "english_fixed_tokens": english_fixed_tokens,
    }
    if prices:
        for side in ("amharic", "english_estimate"):
            r = result[side]
            usd = (
                r["prompt_tokens"] * prices["input_usd_per_1m"]
                + r["output_tokens"] * prices["output_usd_per_1m"]
            ) / 1e6
            r["usd_per_ask"] = usd
            r["usd_per_1000_asks"] = usd * 1000
    return result


# --------------------------------------------------------------------------- pricing page


def page_text(page: str) -> str:
    """Visible text of the pricing page. Its tables come HTML-escaped inside the markup, so
    unescape, strip tags, and repeat once."""
    text = page
    for _ in range(2):
        text = html_lib.unescape(text)
        text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", text)


_PRICE = r"\$(\d+(?:\.\d+)?)"


def parse_pricing(page: str, model: str) -> dict | None:
    """The Standard paid-tier text input and output prices (USD per 1M tokens) of ``model``,
    with the free-tier wording and the quoted text, or None if the page doesn't show them."""
    text = page_text(page)
    anchor = text.find("{#" + model + "}")
    if anchor < 0:
        return None
    end = text.find("{#", anchor + 2)
    section = text[anchor : end if end > 0 else None]
    standard = section.find("Standard")
    if standard < 0:
        return None
    section = section[standard:]
    found = {}
    for key, label in (("input", r"Input price"), ("output", r"Output price[^$]{0,60}?")):
        match = re.search(rf"{label}\s+(Free of charge|Not available)\s+{_PRICE}", section)
        if not match:
            return None
        found[key] = match
    return {
        "model": model,
        "input_usd_per_1m": float(found["input"].group(2)),
        "output_usd_per_1m": float(found["output"].group(2)),
        "free_tier_input": found["input"].group(1),
        "free_tier_output": found["output"].group(1),
        "quoted": [found["input"].group(0), found["output"].group(0)],
    }


# --------------------------------------------------------------------------- rendering


def _f(value: float, digits: int = 2) -> str:
    return f"{value:,.{digits}f}"


def _usd(value: float) -> str:
    return f"${value:.4f}" if value < 1 else f"${value:,.2f}"


def what_this_means(result: dict) -> str:
    """The paragraph under the table, built only from numbers in ``result``."""
    rows = sorted(result["tokenizers"], key=lambda r: r["summary"]["ratio_corpus"])
    low, high = rows[0], rows[-1]
    gemini = next((r for r in rows if r["kind"] == "gemini"), None)
    langs = result["languages"]
    parts = [
        f"On these {low['summary']['pairs']:,} FLORES+ sentence pairs, the Amharic side took "
        f"{_f(low['summary']['ratio_corpus'])}x to {_f(high['summary']['ratio_corpus'])}x as "
        f"many tokens as the English side, depending on the tokenizer: most with "
        f"{high['name']}, fewest with {low['name']}."
    ]
    if gemini:
        g = gemini["summary"]
        parts.append(
            f"Gemini's tokenizer, the one /ask uses, took "
            f"{_f(g['ratio_corpus'])}x over the whole set (median {_f(g['ratio_median'])}x per "
            f"sentence, p90 {_f(g['ratio_p90'])}x)."
        )
    for r in rows:
        s = r["summary"]
        if s["ratio_corpus"] >= 1:
            continue
        cpt = s["chars_per_token"]
        others = [o["summary"]["chars_per_token"]["eng"] for o in rows if o is not r]
        if others and cpt["eng"] < min(others):
            parts.append(
                f"{r['name']} is under 1: it cuts English into shorter pieces than any other "
                f"tokenizer here ({_f(cpt['eng'])} characters per token, against "
                f"{_f(min(others))} to {_f(max(others))}), while it packs {_f(cpt['amh'])} "
                f"Amharic characters into a token."
            )
        else:
            parts.append(
                f"{r['name']} is under 1: it packs {_f(cpt['amh'])} Amharic characters into a "
                f"token, against {_f(cpt['eng'])} English characters."
            )
    parts.append(
        f"An Amharic character is {_f(langs['amh']['bytes_per_char'])} UTF-8 bytes on average "
        f"here, against {_f(langs['eng']['bytes_per_char'])} for English."
    )
    cost = result.get("ask_cost")
    if cost:
        am, en = cost["amharic"], cost["english_estimate"]
        sentence = (
            f"For the median /ask ({am['prompt_tokens']:,.0f} prompt + "
            f"{am['output_tokens']:,.0f} output tokens), the same request in English would be "
            f"about {en['prompt_tokens']:,.0f} + {en['output_tokens']:,.0f} tokens under the "
            f"assumption below"
        )
        if "usd_per_1000_asks" in am:
            sentence += (
                f"; at the paid-tier price that is {_usd(am['usd_per_1000_asks'])} against "
                f"{_usd(en['usd_per_1000_asks'])} per 1,000 asks"
            )
        parts.append(sentence + ".")
        parts.append(
            "Fidel runs on the free tier, where both cost nothing: the ratio only turns into "
            "money on the paid tier."
        )
    return " ".join(parts)


def render_markdown(result: dict) -> str:
    meta = result["meta"]
    ds = meta["dataset"]
    lines = [
        "# What Amharic costs in tokens",
        "",
        "Generated by `scripts/token_cost.py` from `results/tokens.json`. Do not edit by hand.",
        "",
        f"Data: {ds['repo']} (revision {ds['revision'][:7]}), {ds['configs'][0]} vs "
        f"{ds['configs'][1]}, {ds['split']} split, {ds['pairs']:,} sentence pairs joined on "
        f"sentence id ({ds['alignment']}). Only counts and aggregates are kept; no sentence "
        "is stored in this repo. Ratio = Amharic tokens / English tokens for the same "
        "sentences: median and p90 over per-sentence ratios; corpus = total / total. Counts "
        "exclude special tokens (BOS/EOS/CLS/SEP) and any fixed per-request overhead.",
        "",
        "| Tokenizer | Revision | Ratio median | Ratio p90 | Ratio corpus | Am chars/token "
        "| En chars/token | Am tokens | En tokens |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in sorted(result["tokenizers"], key=lambda r: -r["summary"]["ratio_corpus"]):
        s = r["summary"]
        lines.append(
            f"| {r['name']} | {r['revision_short']} | {_f(s['ratio_median'])} | "
            f"{_f(s['ratio_p90'])} | {_f(s['ratio_corpus'])} | "
            f"{_f(s['chars_per_token']['amh'])} | {_f(s['chars_per_token']['eng'])} | "
            f"{s['amh_tokens']:,} | {s['eng_tokens']:,} |"
        )
    lines += [
        "",
        "![Amharic/English token ratio per tokenizer](tokens.png)",
        "",
        "## What this means",
        "",
        what_this_means(result),
        "",
        "## Characters and bytes",
        "",
        "| Language | Sentences | Characters | UTF-8 bytes | Bytes/char | Ethiopic share |",
        "|---|---|---|---|---|---|",
    ]
    for code, label in (("amh", "Amharic"), ("eng", "English")):
        t = result["languages"][code]
        lines.append(
            f"| {label} | {t['sentences']:,} | {t['chars']:,} | {t['utf8_bytes']:,} | "
            f"{_f(t['bytes_per_char'])} | {t['ethiopic_char_share']:.1%} |"
        )
    lines += [
        "",
        "Characters are Unicode code points of the raw FLORES+ text (no normalization). "
        "Every Ethiopic letter is 3 bytes in UTF-8.",
    ]
    unk_rows = [r for r in result["tokenizers"] if r.get("unk")]
    if unk_rows:
        lines += [
            "",
            "Unknown tokens (a tokenizer without byte fallback maps letters it lacks to one "
            "`<unk>`, which makes its count look cheaper than the text is):",
            "",
            "| Tokenizer | Am `<unk>` | En `<unk>` |",
            "|---|---|---|",
        ]
        for r in unk_rows:
            lines.append(f"| {r['name']} | {r['unk']['amh']:,} | {r['unk']['eng']:,} |")

    cost = result.get("ask_cost")
    if cost:
        am, en = cost["amharic"], cost["english_estimate"]
        has_money = "usd_per_ask" in am
        head = "| Request | Prompt tokens | Output tokens |"
        sep = "|---|---|---|"
        if has_money:
            head += " USD per ask | USD per 1,000 asks |"
            sep += "---|---|"
        lines += ["", "## Cost of one /ask", "", head, sep]
        for label, r in (("Amharic (measured median)", am), ("English (estimate)", en)):
            row = f"| {label} | {r['prompt_tokens']:,.0f} | {r['output_tokens']:,.0f} |"
            if has_money:
                row += f" {_usd(r['usd_per_ask'])} | {_usd(r['usd_per_1000_asks'])} |"
            lines.append(row)
        src = cost["source"]
        amharic_part = cost.get("system_prompt_amharic_tokens")
        refusal = f" ({amharic_part:,} tokens)" if amharic_part is not None else ""
        assumption = (
            f"Assumption for the English estimate: the system prompt stays as it is, all "
            f"{cost['english_fixed_tokens']:,} of its tokens (Gemini countTokens). It is English "
            f"apart from one Amharic sentence, the refusal{refusal}, which is kept unscaled too. "
            "Every other prompt token (passages, question) and every output token is divided by "
            f"the Gemini corpus ratio {_f(cost['ratio_used'])}. Real English passages from a "
            "different Wikipedia would differ in length and content."
        )
        lines += [
            "",
            f"Measured: medians of `answer.tokens` over the {cost['requests']} /ask requests "
            f"in `{src['file']}` (model {src['model']}, prompt v{src['prompt_version']}), as "
            "reported by the Gemini API.",
            "",
            assumption,
        ]
        price = cost.get("price")
        if price:
            lines += [
                "",
                f"Price: Standard paid tier, ${price['input_usd_per_1m']:.2f} per 1M input "
                f"and ${price['output_usd_per_1m']:.2f} per 1M output tokens for "
                f"{price['model']}, read by this script from {price['url']} (served from "
                f"{price['final_url']}) on {price['fetched']} (UTC). The page shows no "
                f'"last updated" date. Free tier: input "{price["free_tier_input"]}", '
                f'output "{price["free_tier_output"]}".',
            ]
        else:
            lines += ["", f"No price: {cost.get('price_missing', 'not fetched')}. Tokens only."]
        lines += [
            "",
            "Fidel uses the free tier, which costs nothing; the money columns are what the same "
            "traffic would cost on the paid tier.",
        ]

    lines += ["", "## Notes", ""]
    lines += [f"- {note}" for note in result["notes"]]
    lines += [f"- Skipped {s['name']}: {s['reason']}." for s in result.get("skipped", [])]
    lines += ["", f"Created {meta['created']} at commit {meta['commit']}."]
    return "\n".join(lines) + "\n"


def plot_ratios(result: dict, path: Path) -> None:
    """One horizontal bar per tokenizer: the corpus ratio, with a dashed parity line at 1.0."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = sorted(result["tokenizers"], key=lambda r: r["summary"]["ratio_corpus"])
    names = [r["name"].split(" (")[0] for r in rows]  # full names are in the table
    values = [r["summary"]["ratio_corpus"] for r in rows]
    ink, ink2, bar = "#191919", "#666666", "#257de0"

    fig, ax = plt.subplots(figsize=(8, 0.55 * len(rows) + 1.6), dpi=150)
    ax.barh(names, values, height=0.5, color=bar, zorder=2)
    ax.axvline(1.0, color=ink2, linestyle=(0, (6, 4)), linewidth=1.5, zorder=3)
    top = max(values)
    ax.set_ylim(-1.1, len(rows) - 0.5)
    ax.text(1.0, -0.85, " 1.0 = same number of tokens", color=ink2, fontsize=9, va="center")
    for y, v in enumerate(values):
        ax.text(v + top * 0.01, y, f"{v:.2f}x", va="center", fontsize=9, color=ink)
    ax.set_xlim(0, top * 1.15)
    ax.set_xlabel("Amharic tokens / English tokens (whole corpus)", color=ink2)
    ax.set_title(
        f"Amharic/English token ratio per tokenizer (FLORES+ "
        f"{result['meta']['dataset']['split']}, {result['meta']['dataset']['pairs']:,} pairs)",
        color=ink,
        fontsize=11,
        loc="left",
    )
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#cccccc")
    ax.tick_params(colors=ink2, length=0)
    ax.grid(axis="x", color="#eeeeee", zorder=0)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
