"""Pick the chunks to draft questions from, and look chunks up in the database.

Sampling: chunks with at least MIN_WORDS words (many chunks are stubs: a title and a line or
two), at most one chunk per article, spread evenly across topics. Topics take turns in a fixed
order, each giving its next article from a seeded shuffle, so a topic with too few articles
leaves its share to the others. Within an article, the chunk is a seeded random choice.
"""

from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Sequence

from fidel.evalset.topics import TOPICS

MIN_WORDS = 60
SAMPLE_SIZE = 150
SAMPLE_SEED = 20261214


def stratified_sample(
    chunks: Sequence[tuple[str, int]],
    topic_of_page: dict[int, str],
    n: int = SAMPLE_SIZE,
    seed: int = SAMPLE_SEED,
) -> list[dict]:
    """``chunks``: (chunk_id, page_id) of every eligible chunk. Returns n picks (fewer if
    there are fewer articles), each {"chunk_id", "page_id", "topic"}, in pick order."""
    rng = random.Random(seed)
    pages: dict[str, dict[int, list[str]]] = defaultdict(lambda: defaultdict(list))
    for chunk_id, page_id in chunks:
        pages[topic_of_page.get(page_id, "other")][page_id].append(chunk_id)

    queues: dict[str, list[int]] = {}
    for topic in TOPICS:
        order = sorted(pages[topic])
        rng.shuffle(order)
        queues[topic] = order

    picks: list[dict] = []
    while len(picks) < n and any(queues.values()):
        for topic in TOPICS:
            if len(picks) >= n:
                break
            if not queues[topic]:
                continue
            page_id = queues[topic].pop(0)
            chunk_id = rng.choice(sorted(pages[topic][page_id], key=_chunk_order))
            picks.append({"chunk_id": chunk_id, "page_id": page_id, "topic": topic})
    return picks


def _chunk_order(chunk_id: str) -> tuple[int, int]:
    page, index = chunk_id.rsplit("-", 1)
    return int(page), int(index)


# --------------------------------------------------------------------------- database lookups


def eligible_chunks(conn, min_words: int = MIN_WORDS) -> list[tuple[str, int]]:
    return conn.execute(
        "SELECT chunk_id, page_id FROM chunks WHERE n_words >= %s ORDER BY page_id, chunk_index",
        (min_words,),
    ).fetchall()


class ChunkLookup:
    """Chunk text and article details from Postgres, with each article's topic."""

    def __init__(self, conn, topic_of_page: dict[int, str] | None = None) -> None:
        self.conn = conn
        self.topic_of_page = topic_of_page or {}
        self._rows: dict[str, dict] = {}

    def rows(self, chunk_ids: Sequence[str]) -> dict[str, dict]:
        missing = [c for c in chunk_ids if c not in self._rows]
        if missing:
            for cid, page_id, title, url, text, n_words in self.conn.execute(
                """
                SELECT c.chunk_id, c.page_id, d.title, d.url, c.text, c.n_words FROM chunks c
                JOIN documents d USING (page_id) WHERE c.chunk_id = ANY(%s)
                """,
                (list(missing),),
            ).fetchall():
                self._rows[cid] = {
                    "chunk_id": cid,
                    "page_id": page_id,
                    "title": title,
                    "url": url,
                    "text": text,
                    "n_words": n_words,
                    "topic": self.topic_of_page.get(page_id, "other"),
                }
        return {c: self._rows[c] for c in chunk_ids if c in self._rows}

    def row(self, chunk_id: str) -> dict:
        row = self.rows([chunk_id]).get(chunk_id)
        if row is None:
            raise KeyError(f"chunk {chunk_id} is not in the database")
        return row

    def text(self, chunk_id: str) -> str:
        return self.row(chunk_id)["text"]

    def info(self, chunk_id: str) -> dict:
        row = self.row(chunk_id)
        return {k: row[k] for k in ("title", "url", "topic")}
