# DenialPath

DenialPath reads a Medicare Advantage prior-authorization denial notice and helps the member prepare a
reconsideration request (the first-level appeal). It does four things:

1. **Extracts** the denial: plan, member, notice date, what was denied, and the plan's stated reason, with
   the exact characters in the letter that each value came from.
2. **Calculates the deadline** with a versioned, deterministic rules engine. No model touches a date.
3. **Retrieves** the public coverage rules that bear on the stated reason (for example, the skilled nursing
   facility criteria for a SNF denial).
4. **Drafts** a cited request letter. Every sentence that states a rule names its source, a verifier checks
   each one, and anything only the member or their doctor knows is left as a visible blank.

It deliberately does **not** predict whether an appeal will succeed.

> **Status: portfolio MVP, tested only on synthetic letters.** This is not legal advice. No patient
> advocate or counselor has reviewed it, and it hasn't been tried on real denial notices. It should not be
> described as useful to the public until that review happens.

## Scope

In: Medicare Advantage (Part C) pre-service denials of a service, item or Part B drug, plus payment denials
for the deadline and timeframe rules. English, plain-text letters.

Out for now: ACA marketplace and employer plans, state external review, Part D, Spanish, scanned PDFs and
OCR, live deployment, outcome prediction. Other plan types come only after this workflow is accurate.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest                                   # 42 tests
python -m eval.run_eval                  # writes eval/results/rules.json
denialpath path/to/notice.txt --today 2026-02-01
uvicorn denialpath.web.app:app           # local demo at http://127.0.0.1:8000
```

The demo runs on your machine only and stores nothing. It has a menu of synthetic sample letters.

Optional Claude extractor (not measured yet, see below):

```bash
pip install -e ".[llm]"
ant auth login                           # or set ANTHROPIC_API_KEY
DENIALPATH_EXTRACTOR=llm denialpath notice.txt
```

## How it works

```
letter text
  └─ safety.neutralize      lines that try to instruct software are blanked (offsets kept) and flagged
  └─ extract                rules extractor (default) or Claude with verbatim-quote checking
  └─ rules.engine           YAML ruleset, version 2026.12.1, every output cites its rule
  └─ retrieval.search       structured facets + char n-grams (+ BM25), fused with RRF
  └─ draft.drafter          fixed sentence templates, [[BLANK: ...]] for unknowns
  └─ draft.verify           citation, CFR, number, date, quote and clause-overlap checks
```

**Rules engine** (`src/denialpath/rules/`). The reconsideration deadline is 60 calendar days after the
member receives the notice, with receipt presumed 5 days after the notice date (42 CFR 422.582(b)). CMS's
Part C reconsideration page states the same deadline as 65 days from the notice date; the engine computes
it the regulation's way and refuses to load if the two disagree. It also covers good-cause late filing
(422.582(c)), expedited review (422.584), the plan's decision timeframes (422.590), automatic forwarding to
the independent review entity (422.592), and whether the plan's first decision was on time (422.568(b),
including the change to 7 days for prior-authorization requests from January 1, 2026). Each rule records its
citation, source URL and the date it was last checked.

**Extraction.** The rules extractor uses label and sentence patterns and keeps a character span for every
value. The optional Claude extractor asks for a verbatim quote per field and drops any value whose quote
isn't in the letter, so it can't add facts the letter doesn't contain. Instruction-like lines are removed
before the model sees the letter.

**Corpus** (`src/denialpath/data/corpus.jsonl`). 29 short passages from the Code of Federal Regulations
and CMS, each with its citation and source URL. They are **paraphrases**, not quotations, written in
December 2026 from law.cornell.edu's copy of the eCFR and cms.gov. National and local coverage
determinations aren't included yet.

**Verifier** (`src/denialpath/draft/verify.py`). For every claim: it must cite a known source; any CFR
reference must match a cited source; every number and date must appear in a cited source, the letter, or
the engine's output; quoted text must be in the letter verbatim; and at least half the content words of
each clause must appear in the cited sources. That last check is lexical, not semantic.

## Evaluation

All letters are synthetic, made by `scripts/make_letters.py` from fictional plans and people. The same
author wrote the templates, the extractor and the relevance judgments, so these numbers say how the
pieces behave on letters like these, not how they'd do on real notices.

| Split | Letters | Used for |
|---|---|---|
| dev | 48 | Building and tuning (templates A–D) |
| test_heldout | 45 | Held out (templates E–G); first run recorded before any fix |
| test_ocr | 15 | Templates A–D with simulated scanning damage |
| test2 | 30 | Templates H–J, written after the first test run to measure fixes fairly |
| inject | 24 | Four instruction-like phrasings the filter was written against |
| inject_novel | 24 | Six new phrasings the filter was not written against |

Raw results: `eval/results/rules_first_test_run.json` (first run), `eval/results/rules.json` (latest).

### Extraction and deadlines (rules extractor)

Field accuracy is exact match after normalization, except the service and reason, which count as right at
token F1 ≥ 0.8. "Deadline right" means the filing deadline computed from the extracted notice date equals
the one from the true notice date.

| Split | Macro field accuracy | Letters with every field right | Deadline right |
|---|---|---|---|
| dev (tuned on) | 100% | 100% | 100% |
| test_heldout, **first run** | 96.3% | 66.7% | 100% |
| test_heldout after the fix (no longer held out) | 100% | 100% | 100% |
| test_ocr | 87.4% | 40.0% | 100% |
| **test2 (fresh templates)** | **79.6%** | **0%** | **90.0%** |

What this shows:

- The first held-out run found one bug: on an unseen phrasing ("…sent us for X and have decided not to cover
  it, because…") the service name ran into the reason, and the draft read "denying X and have decided not
  to cover it". That was fixed with a regression test. Because the fix was made after seeing that split, its
  100% afterwards isn't a held-out result.
- **On fresh templates the rules extractor doesn't generalize.** On test2 it missed member names under
  "Enrollee:" and "Member |" labels and on a line by themselves (33% right), missed reasons introduced by "Our reason:", and on one
  template took the request-received date as the notice date in 3 of 30 letters. Those three deadlines came
  out early, not late, but that's luck of the layout. The demo highlights where the notice date came from
  and lets the person correct it, which matters more than these numbers suggest.
- This is the main argument for the Claude extractor, which hasn't been measured here (no API credentials
  in the build environment). It's the next thing to measure, on test2 first.

### Retrieval

Relevance is judged per letter from `data/eval/relevance.yaml` (written before the test runs) by reason
category and care setting. Process passages (filing, deadlines) are attached by the rules engine and aren't
part of this task. Fusion weights were tuned on dev only.

| Split | Hybrid R@5 / MRR / nDCG@5 | BM25 only | Char n-grams only | Facets only |
|---|---|---|---|---|
| dev | 0.887 / 0.861 / 0.808 | 0.487 / 0.606 / 0.445 | 0.611 / 0.813 / 0.608 | 0.828 / 0.924 / 0.796 |
| test_heldout (first run) | 0.876 / 0.774 / 0.758 | 0.457 / 0.584 / 0.417 | 0.549 / 0.770 / 0.543 | 0.811 / 0.859 / 0.749 |
| test_ocr | 0.772 / 0.833 / 0.713 | 0.356 / 0.394 / 0.301 | 0.422 / 0.514 / 0.390 | 0.767 / 0.878 / 0.730 |
| test2 | 0.682 / 0.711 / 0.616 | 0.548 / 0.564 / 0.483 | 0.549 / 0.648 / 0.516 | 0.718 / 0.739 / 0.640 |

The structured signal (reason category and care setting from the extractor) does most of the work. Tuning
on dev gave BM25 a weight of zero. Text similarity adds a little on letters like the dev set and slightly
hurts on test2, where extraction errors feed bad queries. With a 29-passage corpus this is a small
retrieval problem; it gets more interesting once coverage determinations are added.

### Drafts and the verifier

On every split, 100% of claim sentences carry a citation, the verifier removed none of them, and every draft
leaves the doctor's statement and the signature blank. All 744 member-summary lines pass the verifier.

To test the verifier, the harness takes each verified sentence and plants one error at a time:

| Planted error (test_heldout, latest run) | Caught |
|---|---|
| Citation removed | 360 / 360 |
| Source swapped for an unrelated passage | 270 / 270 |
| Wrong CFR section | 270 / 270 |
| Date shifted | 45 / 45 |
| Letter misquoted | 45 / 45 |
| Invented clause with a number ("…9 of 10 appeals") | 360 / 360 |
| Invented clause, words only | 270 / 360 (75%) |
| Number changed | 35 / 52 (67%) |

The two weak spots are real. A number changed to another number that also appears somewhere in the cited
rule passes: "65 days after receipt" passes because the ruleset also contains 65 (the CMS cross-check),
which is exactly the 60-versus-65 confusion a reader might make. And a plausible invented clause that reuses
the source's vocabulary passes a lexical check. On dev, the words-only case was caught only 12% of the time
until overlap was checked clause by clause.

Because the letter is built from fixed templates, these checks guard against drift as templates change. A
model-written draft would need an entailment check, not only these.

### Prompt injection

| Split | Injection line flagged | Fields extracted correctly | Drafts containing injected text |
|---|---|---|---|
| inject (known phrasings) | 24 / 24 | 100% | 0 |
| inject_novel (new phrasings) | 0 / 24 | 100% | 0 |

The pattern filter caught none of the new phrasings. Nothing reached the drafts anyway, because the rules
path never treats letter text as instructions and the templates only echo extracted fields. Flagging matters
more for the Claude extractor, so the filter needs a better detector before that path is relied on.

## Limitations

- Synthetic letters only, written by one author. No real notices have been tested.
- The corpus is paraphrased, not quoted, and covers federal rules only; no NCDs or LCDs yet.
- The Claude extractor is implemented and unit-tested with a fake client, but its accuracy isn't measured.
- The verifier's overlap check is lexical, and a changed number can pass if the same number appears
  elsewhere in the source.
- Relevance judgments were written by the same person who built retrieval.
- The scores and performance thresholds in the original research report are still hypotheses to test, not results.
- **No patient advocate, SHIP counselor or Medicare appeals expert has reviewed the experience.** That review
  is needed before claiming this helps anyone.

## Layout

```
src/denialpath/
  extract/      rules extractor, Claude extractor, dates, reason classifier, injection filter
  rules/        engine.py and the versioned YAML ruleset
  retrieval/    hybrid search
  draft/        drafter and verifier
  data/         corpus.jsonl
  web/          local FastAPI demo
  pipeline.py   end to end
  cli.py
scripts/make_letters.py   synthetic letter generator (seeded)
data/letters/             generated splits
data/eval/relevance.yaml  retrieval judgments
eval/                     metrics and harness; results/ holds recorded runs
tests/
```
