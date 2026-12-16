# Answer generation: evaluation

Written by `scripts/eval_answers.py` on 2026-12-16 (commit a2f5d07-dirty).
Do not edit by hand.

## Setup

| | |
| --- | --- |
| questions | 113 answerable (test split of the reviewed set) + 15 with no answer in Wikipedia |
| context | top 5 chunks from hybrid search (weighted 0.5/0.5) |
| answer model | `gemini-3.5-flash-lite`, prompt v1, temperature 0.0 |
| judge model | `gemini-3.1-flash-lite`, prompt v1, temperature 0.0 |
| prompts | `src/fidel/answer.py` (sha256 4c75e8047da4), `src/fidel/eval/judge.py` (sha256 5413a6d6be80) |

## Retrieval and citations (answerable questions)

| metric | value |
| --- | --- |
| gold chunk in context (Hit@5) | 84.1% (95/113; 95% CI 76.2% to 89.7%) |
| gold chunk cited | 69.0% (78/113; 95% CI 60.0% to 76.8%) |
| gold chunk cited, when it was in context | 82.1% (78/95; 95% CI 73.2% to 88.5%) |

The model can only cite what it was given, so "gold chunk cited" is bounded by
"gold chunk in context". Another chunk can answer too: a miss here is not always a
wrong answer (see the judge's correctness below).

## Citation validity (all questions)

| metric | value |
| --- | --- |
| citation numbers pointing to a passage given | 100.0% (96/96; 95% CI 96.2% to 100.0%) |
| answers whose citations are all valid | 100.0% (81/81; 95% CI 95.5% to 100.0%) |
| answers (not refusals) with no citation | 17.5% (17/97; 95% CI 11.2% to 26.3%) |

Invalid citations are removed from the answer shown to the user.

## Script (all questions)

| metric | value |
| --- | --- |
| answers with foreign-script characters | 3.9% (5/128; 95% CI 1.7% to 8.8%) |
| characters found (count of answers) | Þ U+00DE (1), ल U+0932 (1), व U+0935 (1), ा U+093E (1), 。 U+3002 (2), 芬 U+82AC (1) |

Foreign means outside Ethiopic script, other than ASCII letters, digits and common
punctuation. Such characters are flagged, not removed.

## Refusals

A reply is a *refusal* when it contains the refusal sentence (after normalization) and
nothing else of substance; *refusal + answer* when it also has at least 6 other words,
or other words with a citation. A citation alone on the refusal is still a refusal.

| questions | metric | value |
| --- | --- | --- |
| no answer in Wikipedia | correct refusals | 100.0% (15/15; 95% CI 79.6% to 100.0%) |
| no answer in Wikipedia | refusal + answer | 0.0% (0/15; 95% CI 0.0% to 20.4%) |
| no answer in Wikipedia | answered anyway | 0.0% (0/15; 95% CI 0.0% to 20.4%) |
| no answer: after_dump | correct refusals | 100.0% (5/5; 95% CI 56.6% to 100.0%) |
| no answer: near_miss | correct refusals | 100.0% (5/5; 95% CI 56.6% to 100.0%) |
| no answer: nonexistent | correct refusals | 100.0% (5/5; 95% CI 56.6% to 100.0%) |
| answerable | false refusals | 14.2% (16/113; 95% CI 8.9% to 21.8%) |
| answerable, gold in context | false refusals | 0.0% (0/95; 95% CI 0.0% to 3.9%) |
| answerable, gold not in context | false refusals | 88.9% (16/18; 95% CI 67.2% to 96.9%) |
| answerable | refusal + answer | 0.0% (0/113; 95% CI 0.0% to 3.3%) |

## LLM judge

`gemini-3.1-flash-lite` graded 97 replies. 31 replies that
only refuse were graded by rule instead: correct on a question with no answer in
Wikipedia, wrong on an answerable one.

| metric | value |
| --- | --- |
| mean faithfulness (1 to 5) | 4.979 |
| faithfulness 5 (every claim supported) | 99.0% (96/97; 95% CI 94.4% to 99.8%) |
| faithfulness counts 1/2/3/4/5 | 0 / 0 / 1 / 0 / 96 |
| correct, answerable questions | 85.0% (96/113; 95% CI 77.2% to 90.4%) |
| correct / partly correct / wrong, answerable | 96 / 0 / 17 |

**No hand grades were made.** Every correctness and faithfulness figure in this
report is the judge model's (or the refusal rule's) and has not been checked
against a person. The 30-answer sample (`results/answers_sample.md`, blank grade
column) and `scripts/grade_agreement.py` are kept for a later check.

## Prompt v1 vs v2 (same 128 questions)

Prompt v2 adds two rules to v1: every sentence ends with a citation, and
Ethiopic script only (Latin only for names the passage writes in Latin). Each metric is
a 0/1 outcome per question; the difference is v2 minus v1, with a paired t-test and a 95% bootstrap interval
(`fidel.eval.significance`, as in the search evaluations).

| metric | questions | v1 | v2 | difference | 95% CI | p | better / worse |
| --- | --- | --- | --- | --- | --- | --- | --- |
| uncited answers (reply is an answer with no citation) | all (128) | 17 (13.3%) | 4 (3.1%) | -0.102 | -0.156 to -0.055 | 0.000 | 13 / 0 |
| answers with foreign-script characters | all (128) | 5 (3.9%) | 7 (5.5%) | +0.016 | -0.031 to +0.062 | 0.529 | 4 / 6 |
| false refusals | answerable (113) | 16 (14.2%) | 15 (13.3%) | -0.009 | -0.027 to +0.000 | 0.319 | 1 / 0 |
| judge: correct | answerable (113) | 96 (85.0%) | 95 (84.1%) | -0.009 | -0.027 to +0.000 | 0.319 | 0 / 1 |

"better / worse" counts questions where v2 did better or worse than v1.

Rule for making v2 the default: no more false refusals and no fewer judge-correct answers than v1. v2 stays off: it has fewer judge-correct answers than v1. **Default prompt: v1** (`DEFAULT_PROMPT_VERSION` in `src/fidel/answer.py`); every other section of this
report and the hand-grading sample file use the default prompt's answers.

## Latency and tokens

| | median | p95 |
| --- | --- | --- |
| retrieval, s (measured in this run) | 0.17 | 0.944 |
| generation, s (measured when the request was sent) | 1.373 | 10.258 |

Generation latency is the API call alone (pacing waits excluded), recorded with the
cached reply. CPU retrieval latency includes the dense query encoding.

| tokens per answer | mean | total |
| --- | --- | --- |
| output tokens | 34.7 | 4445 |
| prompt tokens | 2092.1 | 267787 |
| total tokens | 2126.8 | 272232 |

## Limits

- Correctness and faithfulness are the LLM judge's grades (and the refusal
  rule's), not a person's: no hand grades were made.
- The answerable questions are LLM drafts accepted by one reviewer and not
  independently audited (`data/evalset/README.md`).
- The unanswerable questions were written by Claude (the AI assistant building Fidel),
  checked by the judge model against the top 10 search results, and have not been
  reviewed by a native speaker.
- Gold chunks come from the reviewer's labels; another chunk may also answer.
