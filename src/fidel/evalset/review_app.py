"""Local review tool for the Wikipedia evaluation set: one page served by FastAPI.

Start it with `uv run poe review`, then open http://127.0.0.1:8765. It needs the database
(`uv run poe db-up`); the search box loads the BM25 index and the dense model on first use.

`uv run poe review --audit 30` re-checks 30 accepted LLM drafts picked at random with a fixed
seed (fidel.evalset.store.audit_sample): the same controls, one draft at a time, and each save
marks the record "audited" with its outcome. Records outside the audit are not touched.

For each LLM draft: read the passage, then accept it as it is, edit and accept, or reject it;
flag "too easy"; search for other chunks that also answer the question and mark them. You can
also write your own question and pick its gold chunk by searching. Every save rewrites
data/evalset/reviewed.jsonl with a timestamp; accepted questions get their dev/test split.
"""

from __future__ import annotations

import argparse
import threading
from collections.abc import Callable, Sequence
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from fidel.evalset.store import (
    AUDIT_SEED,
    EvalStore,
    audit_fields,
    audit_sample,
    build_record,
    ensure_step4_items,
)

Rows = Callable[[Sequence[str]], dict[str, dict]]  # chunk_ids -> {id: {title, url, text, ...}}
Search = Callable[[str, int], list[dict]]  # (query, k) -> [{chunk_id, title, url, text, score}]


class Review(BaseModel):
    id: str
    status: str = Field(pattern="^(accepted|rejected)$")
    question: str
    answer: str = ""
    too_easy: bool = False
    relevant_chunk_ids: list[str] = []
    chunk_id: str | None = None  # gold; only your own questions may change it


class Own(BaseModel):
    question: str = Field(min_length=1)
    answer: str = ""
    chunk_id: str
    too_easy: bool = False
    relevant_chunk_ids: list[str] = []


def create_app(
    store: EvalStore,
    rows: Rows,
    search: Search,
    audit_ids: Sequence[str] | None = None,
    audit_seed: int = AUDIT_SEED,
) -> FastAPI:
    """With ``audit_ids`` the tool runs in audit mode: the queue is those records instead of
    the unreviewed drafts, and saving one of them adds the audit fields."""
    app = FastAPI(title="Fidel review", docs_url=None, redoc_url=None)
    lock = threading.Lock()  # one save at a time: each save rewrites reviewed.jsonl
    audit = list(audit_ids) if audit_ids else []
    audit_set = set(audit)

    def queue() -> tuple[list[str], set[str]]:
        """(ids in queue order, ids already done)."""
        reviewed = store.reviewed_by_id()
        if audit:
            return audit, {i for i in audit if reviewed.get(i, {}).get("audited")}
        order = [d["id"] for d in store.drafts()]
        return order, {i for i in order if i in reviewed}

    def chunk(chunk_id: str) -> dict:
        row = rows([chunk_id]).get(chunk_id)
        if row is None:
            raise HTTPException(404, f"chunk {chunk_id} not found")
        return row

    def public(row: dict) -> dict:
        keys = ("chunk_id", "title", "url", "text", "topic", "n_words")
        return {k: row.get(k) for k in keys}

    def save(item_id, origin, body, chunk_id, draft=None, previous=None, extra=None) -> dict:
        row = chunk(chunk_id)
        known = rows(body.relevant_chunk_ids)
        missing = [c for c in body.relevant_chunk_ids if c not in known]
        if missing:
            raise HTTPException(404, f"unknown chunk(s): {', '.join(missing)}")
        try:
            record = build_record(
                item_id=item_id,
                origin=origin,
                status=getattr(body, "status", "accepted"),
                question=body.question,
                answer=body.answer,
                chunk_id=chunk_id,
                chunk_text=row["text"],
                info=row,
                relevant_chunk_ids=body.relevant_chunk_ids,
                too_easy=body.too_easy,
                draft=draft,
                previous=previous,
                extra=extra,
            )
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None
        if previous is not None and item_id in audit_set:
            record |= audit_fields(previous, record, audit_seed)
        elif previous is not None and previous.get("audited"):  # edited outside the audit
            record |= {"audited": True, "audit": previous["audit"]}
        return store.save(record)

    @app.get("/", response_class=HTMLResponse)
    def page() -> str:
        return PAGE

    @app.get("/api/summary")
    def summary() -> dict:
        out = store.summary()
        if audit:
            out["audit"] = {"n": len(audit), "done": len(queue()[1]), "seed": audit_seed}
        return out

    @app.get("/api/next")
    def next_item(after: str | None = None) -> dict:
        """The next item still to do (unreviewed draft, or unaudited record in audit mode),
        starting after ``after`` when given (Skip), wrapping round to the start."""
        order, done = queue()
        start = order.index(after) + 1 if after in order else 0
        for item_id in order[start:] + order[:start]:
            if item_id not in done and item_id != after:
                return {"id": item_id}
        return {"id": None}

    @app.get("/api/items")
    def items() -> list[dict]:
        reviewed = store.reviewed_by_id()
        out = []
        for d in store.drafts():
            r = reviewed.pop(d["id"], None)
            out.append(_listing(d["id"], "llm_draft", r or d, r))
        for r in reviewed.values():
            out.append(_listing(r["id"], r["origin"], r, r))
        return out

    @app.get("/api/item/{item_id}")
    def item(item_id: str) -> dict:
        record = store.reviewed_by_id().get(item_id)
        draft = store.draft(item_id)
        if record is None and draft is None:
            raise HTTPException(404, f"no item {item_id}")
        source = record or draft
        gold = source["chunk_id"]
        relevant = (record or {}).get("relevant_chunk_ids", [gold])
        found = rows(relevant)
        return {
            "id": item_id,
            "audit": item_id in audit_set,
            "origin": record["origin"] if record else "llm_draft",
            "draft": {"question": draft["question"], "answer": draft["answer"]} if draft else None,
            "record": record,
            "topic": source.get("topic"),
            "chunk": public(chunk(gold)),
            "relevant": [public(found[c]) for c in relevant if c != gold and c in found],
        }

    @app.post("/api/review")
    def review(body: Review) -> dict:
        with lock:
            previous = store.reviewed_by_id().get(body.id)
            draft = store.draft(body.id)
            if draft is not None:
                return save(body.id, "llm_draft", body, draft["chunk_id"], draft, previous)
            if previous is None:
                raise HTTPException(404, f"no item {body.id}")
            gold = previous["chunk_id"]
            if previous["origin"] == "user" and body.chunk_id:
                gold = body.chunk_id
            extra = {"note": previous["note"]} if "note" in previous else None
            return save(body.id, previous["origin"], body, gold, None, previous, extra)

    @app.post("/api/own")
    def own(body: Own) -> dict:
        with lock:
            return save(store.next_own_id(), "user", body, body.chunk_id)

    @app.get("/api/search")
    def do_search(q: str, k: int = 10) -> list[dict]:
        if not q.strip():
            return []
        return search(q, max(1, min(k, 50)))

    @app.get("/api/chunk/{chunk_id}")
    def get_chunk(chunk_id: str) -> dict:
        return public(chunk(chunk_id))

    return app


def _listing(item_id: str, origin: str, source: dict, record: dict | None) -> dict:
    return {
        "id": item_id,
        "origin": origin,
        "status": record["status"] if record else "draft",
        "edited": bool(record and record.get("edited")),
        "too_easy": bool(record and record.get("too_easy")),
        "split": record.get("split") if record else None,
        "topic": source.get("topic"),
        "question": source["question"],
    }


# --------------------------------------------------------------------------- real wiring


def default_app(audit: int | None = None, audit_seed: int = AUDIT_SEED) -> FastAPI:
    from fidel.db import connect
    from fidel.evalset.sample import ChunkLookup
    from fidel.evalset.topics import topic_map

    conn = connect(register_vector=False, autocommit=True)
    lookup = ChunkLookup(conn, topic_map())
    store = EvalStore()
    ensure_step4_items(store, lookup.text, lookup.info)
    audit_ids = audit_sample(store, audit, audit_seed) if audit else None
    search_lock = threading.Lock()

    def warm_up() -> None:  # load the BM25 index and the model before the first search
        from fidel.retrieval.search import default_searcher

        with search_lock:
            default_searcher()

    threading.Thread(target=warm_up, daemon=True).start()

    def search(query: str, k: int) -> list[dict]:
        from fidel.retrieval.search import default_searcher

        with search_lock:  # the searcher shares one connection; load it once
            results = default_searcher().search(query, k=k, mode="hybrid")
        topics = lookup.topic_of_page
        return [
            {
                "chunk_id": r.chunk_id,
                "title": r.title,
                "url": r.url,
                "text": r.text,
                "score": round(r.score, 4),
                "topic": topics.get(int(r.chunk_id.rsplit("-", 1)[0]), "other"),
            }
            for r in results
        ]

    return create_app(store, lookup.rows, search, audit_ids, audit_seed)


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser(description="Fidel evaluation-set review tool")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--audit", type=int, metavar="N", help="re-check N accepted drafts picked at random"
    )
    parser.add_argument("--audit-seed", type=int, default=AUDIT_SEED)
    args = parser.parse_args()
    app = default_app(args.audit, args.audit_seed)
    mode = f"audit of {args.audit} drafts (seed {args.audit_seed})" if args.audit else "review"
    print(f"Review tool, {mode}: http://{args.host}:{args.port}  (Ctrl+C to stop)")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


# --------------------------------------------------------------------------- the page

PAGE = Path(__file__).with_name("review_page.html").read_text(encoding="utf-8")


if __name__ == "__main__":
    main()
