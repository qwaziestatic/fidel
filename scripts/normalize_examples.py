"""Show what normalization does to real Amharic text.

Prints sentences that normalization changes, before and after, with the changed words.

    uv run python scripts/normalize_examples.py --wiki-title ኢትዮጵያ
    uv run python scripts/normalize_examples.py --file some_text.txt --fourth-order
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path

from fidel.text.normalize import NormalizeConfig, normalize, split_sentences

API = "https://am.wikipedia.org/w/api.php"
USER_AGENT = "fidel-normalize-examples/0.1 (open-source Amharic search project)"


def fetch_wiki_text(title: str) -> str:
    """Plain-text extract of one Amharic Wikipedia article (CC BY-SA 4.0)."""
    query = urllib.parse.urlencode(
        {
            "action": "query",
            "prop": "extracts",
            "explaintext": 1,
            "redirects": 1,
            "titles": title,
            "format": "json",
            "formatversion": 2,
        }
    )
    request = urllib.request.Request(f"{API}?{query}", headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=30) as response:
        page = json.load(response)["query"]["pages"][0]
    if "extract" not in page:
        raise SystemExit(f"No article text for {title!r}")
    return page["extract"]


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--wiki-title", help="Amharic Wikipedia article title")
    source.add_argument("--file", type=Path, help="UTF-8 text file")
    parser.add_argument("-n", type=int, default=10, help="examples to print")
    parser.add_argument("--fourth-order", action="store_true", help="also fold ሃ->ሀ, ኣ->አ")
    args = parser.parse_args()

    if args.wiki_title:
        text = fetch_wiki_text(args.wiki_title)
        print(f"Source: https://am.wikipedia.org/wiki/{urllib.parse.quote(args.wiki_title)}")
        print("License: CC BY-SA 4.0\n")
    else:
        text = args.file.read_text(encoding="utf-8")

    config = NormalizeConfig(fold_fourth_order=args.fourth_order)
    shown = 0
    for sentence in split_sentences(" ".join(text.split())):
        after = normalize(sentence, config)
        if after == sentence:
            continue
        changed = [
            f"{b}→{a}" for b, a in zip(sentence.split(), after.split(), strict=False) if b != a
        ]
        shown += 1
        print(f"{shown}. before: {sentence}")
        print(f"   after:  {after}")
        print(f"   changed: {', '.join(changed)}\n")
        if shown == args.n:
            break
    if shown == 0:
        print("Normalization changed nothing in this text.")


if __name__ == "__main__":
    main()
