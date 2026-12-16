# Fidel Wikipedia evaluation set: data card

Amharic questions with the Amharic Wikipedia chunk that answers each one. It measures Fidel's
search over its own corpus. The benchmark dataset measures search over a different collection.

All 151 questions (150 LLM drafts and `step4-1`, kept from the Step 4 search check) were
accepted by Dagim Tsegaye Israel (project maintainer, native Amharic speaker) using the review
tool. The set has not been independently audited, so some wrong answers, questions close to
the passage's wording, or unmarked relevant chunks may remain. No questions were written from
scratch.

## Files

| file | what |
| --- | --- |
| `sample.json` | the sampled chunks, with the seed and parameters that picked them |
| `drafts.jsonl` | one LLM-drafted question and short answer per sampled chunk (`status: draft`) |
| `reviewed.jsonl` | every reviewed question: the evaluation set itself |
| `unanswerable.jsonl` | 15 questions whose answer is not in Amharic Wikipedia (Step 7) |
| `unanswerable_candidates.jsonl` | all 20 written candidates for those, with each check |

Field meanings are in the docstring of `src/fidel/evalset/store.py`.

## How it was made

1. **Corpus.** Amharic Wikipedia dump `amwiki-20261201`, cleaned and chunked by
   `scripts/fetch_wiki.py` and `scripts/index_wiki.py`. `sample.json` records the chunk
   export's SHA-256.
2. **Sample** (`scripts/draft_questions.py`). Only chunks of at least 60 words are used,
   because many chunks are stubs. Each article gets a topic from its Wikipedia categories
   (`src/fidel/evalset/topics.py`). The sample takes one chunk per article, with topics
   taking turns, and uses a fixed seed. Both the seed and the topic counts are in `sample.json`.
3. **Drafts.** For each sampled chunk, `gemini-3.5-flash-lite` (Google Gemini API, free tier)
   wrote one question in Amharic and a short answer. It used prompt version 1
   (`src/fidel/evalset/drafting.py`), and the drafts were written on 2026-12-14. The prompt
   asks for the kind of question a person would type, not a headline. Every draft records its
   `model`, `prompt_version` and `drafted_at`. Every reply is cached, so a re-run gives the same
   drafts without calling the API.
4. **Review.** All 151 questions were accepted by Dagim Tsegaye Israel using the review tool
   (`uv run poe review`). The set has not been independently audited, so some wrong
   answers, questions close to the passage's wording, or unmarked relevant chunks may
   remain. The tool lets the reviewer:
   - accept a draft as it is, edit it, or reject it;
   - flag it as "too easy";
   - mark other chunks that also answer it.

   Accepted drafts are `origin: llm_draft`, and `edited` marks the ones the reviewer changed.
   The tool can also save questions written from scratch, which would be marked
   `origin: user` with ids `own-1`, `own-2` and so on. None were written for this set. The
   tool also has an audit mode (`uv run poe review --audit N`), which re-checks a random
   sample of accepted drafts.
5. **Other sources.** `step4-1` ("የኢትዮጵያ ዋና ከተማ", gold chunk 1547-0, Addis Ababa) comes
   from the Step 4 search check (`scripts/check_wiki_search.py`). It was not drafted by the LLM
   or written by the reviewer: its `origin` is `step4_check`.

## Questions with no answer in Wikipedia

`unanswerable.jsonl` holds 15 questions used to measure refusals in the answer evaluation
(`scripts/eval_answers.py`). Their `origin` is `unanswerable`, `answer` is null and they have
no relevant chunks. All are in the test split.

- **Kinds**, 5 each:
  - `after_dump`: the outcome of an event scheduled after the dump date (2026-12-01),
    such as the 2027 Africa Cup of Nations;
  - `nonexistent`: a person, place or thing with an invented name;
  - `near_miss`: an entity with an article, asking a well-known fact the article does not
    state, such as the year Lalibela's churches became a UNESCO World Heritage site.
- **Drafting.** The candidates are written in `src/fidel/evalset/unanswerable.py` by Claude, the
  AI assistant that builds this project. Each one records:
  - the event date (`after_dump`);
  - the invented name (`nonexistent`);
  - or the article's page id and the true answer (`near_miss`).

  First, `gemini-3.5-flash-lite` drafted them over three prompt versions. Those drafts were
  dropped, because they kept:
  - false premises, such as a 2028 French presidential election;
  - facts already known before the dump, such as the 2030 World Cup hosts;
  - real places drafted as invented ones;
  - unknowable facts.

  They are still in the LLM cache, but not in this set.
- **Check** (`scripts/draft_unanswerable.py`). Each candidate went through hybrid search, and
  `gemini-3.1-flash-lite` (prompt in the same module) read the top 10 chunks and said whether
  any of them answers it, fully or partly. For a near-miss it also read every chunk of the
  article, because search may not rank that article. Only candidates that no chunk answers
  were kept: the first 5 of each kind in list order. All 20 candidates passed. The near-miss
  answers were also searched for by keyword across all chunks (for example the year next to
  the article name), and none were found. Each record stores the chunk ids that were read
  and the checker's reason.
- **Review.** These 15 questions have not been reviewed by a native speaker
  (`human_reviewed: false`). The wording may read less naturally than the reviewed questions.

## Splits

When a question is accepted, it is assigned to **dev** (about 30%) or **test** (about 70%).
The assignment hashes the question id with the fixed seed stored in each record
(`split_seed`), so adding questions never moves existing ones. `scripts/eval_wiki.py` scores
the test split by default. Dev is the only split used for tuning, for example BM25 length
normalization or hybrid weights.

## Metrics

`scripts/eval_wiki.py` reports MRR@10 and **Hit@10** at chunk and article level. Hit@10 is
the share of questions with at least one relevant chunk (or a chunk of a relevant article)
in the top 10. It is not Recall@10, because a question here can have several relevant chunks.
The benchmark in `results/bench.md` reports Recall@10. There each question has exactly one
relevant passage, so the two are the same.

## Word overlap

Each question stores `overlap`: the share of its distinct words, after BM25 normalization,
that appear in its gold chunk. Results are reported by overlap band next to the reviewer's
"too easy" flag, so lexical shortcuts can be seen.

## Known limits

- The set has not been independently audited. Some wrong answers, questions close to the
  passage's wording, or unmarked relevant chunks may remain.
- Drafts start from one sampled chunk. Questions therefore lean towards facts stated in a
  single passage.
- Drafts are written from the passage, so the questions mostly use the article's own
  spelling. The bm25 against bm25:no-fold result (homophone folding on and off) therefore says
  little about real user queries, which spell the same word in different ways. Folding stays
  on, its current setting.
- Topics come from a keyword match on category names, which is coarse. Many articles have
  no category that matches and fall under "other".
- Relevance labels are only as complete as the reviewer's searching. A chunk that answers a
  question but was never marked counts as a miss.
- The 15 unanswerable questions were written and checked without a native speaker's review.
- Counts and scores are not written here. They come from `scripts/eval_wiki.py`
  (`results/wiki_eval.md`).

## License

Passages are from Amharic Wikipedia, CC BY-SA 4.0. Every record links its source article.
The questions and answers are derived from those passages and are shared under the same
license, CC BY-SA 4.0.
