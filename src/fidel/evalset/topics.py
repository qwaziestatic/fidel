"""Topic of an article, from its Wikipedia categories, for spreading the evaluation sample.

Each category name is matched against keyword lists (substrings of Amharic category names,
picked from the most frequent categories of the 2026-12-01 dump). Amharic plurals often fuse
the stem's last letter (ፈርዖን -> ፈርዖኖች, ፊልም -> ፊልሞች), so some keywords are cut stems.
A category takes the first topic in TOPICS order whose keyword it contains; the article
takes the topic most of its categories voted for, ties going to the earlier topic. Articles
with no matching category are "other". This is a coarse split for sampling only, not a
classifier.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

from fidel import settings

CATEGORIES = settings.ROOT / "data" / "wiki" / "categories.json"

TOPICS = ("sport", "religion", "people", "science", "geography", "culture", "history", "other")

KEYWORDS: dict[str, tuple[str, ...]] = {
    "sport": ("እግር ኳስ", "ስፖርት", "እስፖርት", "ኦሊምፒክ", "ፊፋ", "ስታዲየም", "አትሌት", "ሩጫ"),
    "religion": (
        "ክርስትና",
        "ክርስቲያን",
        "እስልምና",
        "መጽሐፍ ቅዱስ",
        "ሃይማኖት",
        "ተዋህዶ",
        "ብሉይ ኪዳን",
        "አዲስ ኪዳን",
        "አይሁድ",
        "ቅዱሳን",
        "ገዳም",
        "ቤተ ክርስቲያን",
        "መስጊድ",
        "አብያተ ክርስቲያናት",
        "የኖህ ልጆች",
    ),
    "people": (
        "ሰዎች",
        "ጸሓፊዎች",
        "ጸሐፊዎች",
        "ዘፋኞች",
        "ሙዚቀኞች",
        "መሪዎች",
        "ፈላስፋዎች",
        "ተጫዋቾች",
        "ተዋናዮች",
        "ተዋንያን",
        "ፕሬዚዳንቶች",
        "ሳይንቲስቶች",
        "ልደቶች",
        "አባላት",
    ),
    "science": (
        "ሥነ ሕይወት",
        "ሕክምና",
        "በሽታ",
        "ንጥረ ነገሮች",
        "እጽዋት",
        "እንስሳት",
        "አራዊት",
        "አዕዋፍ",
        "ዓሣ",
        "ሥነ አካል",
        "ሥነ ፈለክ",
        "ኮምፒዩተር",
        "ምህንድስና",
        "ፈጠራዎች",
        "ኬሚስትሪ",
        "ፊዚክስ",
        "ሒሳብ",
        "ሂሳብ",
        "አትክልት",
        "ፍራፍሬ",
        "ሳይንስ",
        "ቴክኖሎጂ",
        "ካልኩለስ",
        "አልጀብራ",
        "ጂዎሜትሪ",
        "ሥነ ቁጥር",
        "ሥነ-ተፈጥሮ",
        "ኤሌክትሪ",
        "ኢንጂኔሪንግ",
        "ጀነቲክስ",
        "ኢንተርኔት",
        "አምክንዮ",
        "ሥነ ስብስብ",
        "ጨረር",
        "ብርሃን",
        "ማሽን",
    ),
    "geography": (
        "ከተሞች",
        "ከተማ",
        "ወረዳ",
        "ክልል",
        "ዞን",
        "ወንዞች",
        "ወንዝ",
        "ተራሮች",
        "ሐይቅ",
        "ሀይቅ",
        "ደሴት",
        "አገሮች",
        "ሀገሮች",
        "ክፍላገራት",
        "የውሃ አካል",
        "መልክዐ ምድር",
        "ጂዖግራፊ",
        "አገራት",
        "ክፍላገሮ",
        "አፍሪቃ",
        "አፍሪካ",
    ),
    "culture": (
        "ተረት",
        "ምሳሌ",
        "ፈሊጣዊ",
        "ቀልዶች",
        "አበሳሰል",
        "ምግብ",
        "ሙዚቃ",
        "ፊልም",
        "ሥነ ጽሁፍ",
        "ሥነ-ጽሁፍ",
        "ሥነ ጽሑፍ",
        "ቋንቋ",
        "ብሔሮች",
        "ቴሌቪዥን",
        "አልበሞች",
        "ባሕል",
        "ባህል",
        "አፈ ታሪክ",
        "አፈታሪክ",
        "በዓላት",
        "ጥበብ",
        "ፊልሞ",
        "ፍልስፍና",
        "አልፋቤት",
        "ፊደል",
        "ጽሕፈት",
        "ሰዋስው",
        "አማርኛ",
        "መዝሙር",
    ),
    "history": (
        "ታሪክ",
        "ነገሥታት",
        "ንጉሥ",
        "ፈርዖን",
        "ፈርዖኖ",
        "ጦርነት",
        "ሥርወ መንግሥት",
        "ሥነ ቅርስ",
        "ጥንታዊ",
        "ዘመን",
        "ፖለቲካ",
    ),
}
assert set(KEYWORDS) | {"other"} == set(TOPICS)


def category_topic(category: str) -> str | None:
    for topic in TOPICS:
        if any(word in category for word in KEYWORDS.get(topic, ())):
            return topic
    return None


def topic_of(categories: Iterable[str]) -> str:
    votes = Counter(t for t in map(category_topic, categories) if t is not None)
    if not votes:
        return "other"
    best = max(votes.values())
    return next(t for t in TOPICS if votes.get(t) == best)


def page_categories(dump_path: Path, page_ids: set[int]) -> dict[int, list[str]]:
    """Categories linked in each page's source, read from the dump (about a minute)."""
    from fidel.ingest.dump import iter_pages
    from fidel.ingest.wiki import categories

    return {
        page.page_id: categories(page.text)
        for page in iter_pages(dump_path)
        if page.page_id in page_ids and page.namespace == 0
    }


def load_or_build_categories(cache: Path, dump_path: Path, page_ids: set[int]) -> dict[int, list]:
    """page_id -> categories, cached in ``cache`` (rebuilt if pages are missing from it)."""
    if cache.exists():
        data = {int(k): v for k, v in json.loads(cache.read_text(encoding="utf-8")).items()}
        if page_ids <= data.keys():
            return data
    data: dict[int, list] = {pid: [] for pid in page_ids}
    data.update(page_categories(dump_path, page_ids))
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(
        json.dumps({str(k): v for k, v in sorted(data.items())}, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return data


def topic_map(cache: Path = CATEGORIES) -> dict[int, str]:
    """page_id -> topic from the categories cache written by scripts/draft_questions.py
    (empty if it has not been built: every article is then "other")."""
    if not cache.exists():
        return {}
    data = json.loads(cache.read_text(encoding="utf-8"))
    return {int(k): topic_of(v) for k, v in data.items()}
