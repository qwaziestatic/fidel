"""Download a dated Amharic Wikipedia dump and extract clean article text.

Resolves the newest dated dump (amwiki-YYYYMMDD) whose pages-articles job is complete, or
the one given with --date; never "latest". Verifies the download against the SHA-1 the dumps
site publishes, records date and checksums in results/wiki_corpus.json, and writes one
article per line to data/wiki/articles.jsonl: page_id, title, url, revision_id, timestamp,
text. Redirects, the Main Page, disambiguation pages and articles with no text left after
cleaning are dropped (and counted).

    uv run python scripts/fetch_wiki.py                  # newest complete dump
    uv run python scripts/fetch_wiki.py --date 20261201  # rebuild exactly this corpus
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import date

from fidel.eval.bench import ROOT
from fidel.ingest.dump import download, file_hash, iter_pages, resolve_dump
from fidel.ingest.stats import update_stats
from fidel.ingest.wiki import MAIN_PAGE, article_url, clean_wikitext, is_disambiguation

WIKI_DIR = ROOT / "data" / "wiki"
ARTICLES = WIKI_DIR / "articles.jsonl"
DUMP_JSON = WIKI_DIR / "dump.json"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--date", help="dump date YYYYMMDD (default: newest complete dump)")
    args = parser.parse_args()

    info = resolve_dump("amwiki", args.date)
    print(f"dump {info.wiki}-{info.date}: {info.url} ({info.size:,} bytes, SHA-1 {info.sha1})")
    path = download(info, WIKI_DIR)

    start = time.perf_counter()
    counts = {
        "main_namespace_pages": 0,
        "redirects": 0,
        "main_page": 0,
        "disambiguation": 0,
        "empty": 0,
    }
    articles = words = 0
    tmp = ARTICLES.with_suffix(".jsonl.part")
    with tmp.open("w", encoding="utf-8", newline="\n") as out:
        for page in iter_pages(path):
            if page.namespace != 0:
                continue
            counts["main_namespace_pages"] += 1
            if page.redirect:
                counts["redirects"] += 1
                continue
            if page.title == MAIN_PAGE:
                counts["main_page"] = 1
                continue
            if is_disambiguation(page.text):
                counts["disambiguation"] += 1
                continue
            text = clean_wikitext(page.text)
            if not text:
                counts["empty"] += 1
                continue
            record = {
                "page_id": page.page_id,
                "title": page.title,
                "url": article_url(page.title),
                "revision_id": page.revision_id,
                "timestamp": page.timestamp,
                "text": text,
            }
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            articles += 1
            words += len(text.split())
            if articles % 2000 == 0:
                print(f"  {articles:,} articles", flush=True)
    tmp.replace(ARTICLES)
    seconds = time.perf_counter() - start

    dump = info.to_dict() | {
        "sha256": file_hash(path, "sha256"),
        "sha1_verified": True,
        "fetched": date.today().isoformat(),
    }
    articles_sha256 = file_hash(ARTICLES, "sha256")
    DUMP_JSON.write_text(
        json.dumps(dump | {"articles_sha256": articles_sha256}, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    update_stats("dump", dump)
    update_stats(
        "articles",
        counts
        | {
            "articles_kept": articles,
            "words": words,
            "articles_jsonl_sha256": articles_sha256,
            "extract_seconds": round(seconds, 1),
        },
    )
    print(
        f"{articles:,} articles kept ({words:,} words); dropped {counts['redirects']:,} "
        f"redirects, {counts['disambiguation']:,} disambiguation, {counts['empty']:,} empty"
    )
    print(f"wrote {ARTICLES} and results/wiki_corpus.json")


if __name__ == "__main__":
    main()
