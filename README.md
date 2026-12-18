# DenialPath

DenialPath reads a Medicare Advantage prior-authorization denial notice and helps the member prepare a
reconsideration request (the first-level appeal). It does four things:

1. **Extracts** the denial: plan, member, notice date, what was denied, and the plan's stated reason, with
   the exact characters in the letter that each value came from.
2. **Calculates the deadline** with a versioned, deterministic rules engine. No model touches a date.
3. **Retrieves** the public coverage rules that bear on the stated reason (for example, the skilled nursing
   facility criteria for a SNF denial). The passages and their embeddings can live in Postgres with
   pgvector, behind a small JSON retrieval API, or in memory for the demo.
4. **Drafts** a cited request letter. Every sentence that states a rule names its source, a verifier checks
   each one, and anything only the member or their doctor knows is left as a visible blank.

It deliberately does **not** predict whether an appeal will succeed.

**Live demo:** https://denialpath-demo.onrender.com/ (synthetic sample letters only). It runs on Render's
free plan, so after 15 minutes without visitors the first page can take about a minute to load.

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
pytest                                   # 97 tests; 4 more run when a pgvector database is available
python -m eval.run_eval                  # writes eval/results/rules.json
denialpath path/to/notice.txt --today 2026-02-01
uvicorn denialpath.web.app:app           # local demo at http://127.0.0.1:8000
```

The demo runs on your machine only and stores nothing. It has a menu of synthetic sample letters.

### Demo container (sample letters only)

```bash
docker build -t denialpath .
docker run --rm -p 8000:8000 denialpath   # http://127.0.0.1:8000
```

The image is meant for a public demo, so it accepts only the bundled synthetic letters
(`DENIALPATH_SAMPLES_ONLY=1`): there's no box to paste a letter into, and the server ignores pasted text.
It runs as a non-root user, needs no API key or other secret, and reports health at `/healthz`.
`render.yaml` describes the free Render web service that hosts the live demo above. Auto-deploy is off,
so a push to `main` goes live only after a manual deploy in the Render dashboard.

### Web app safeguards

| Setting | Default | What it does |
|---|---|---|
| `DENIALPATH_MAX_CHARS` | 50000 | Longer letters get a 413 and a plain message; much larger bodies are refused unread |
| `DENIALPATH_RATE_LIMIT` | 30 | Letters per client per minute (429 after that); 0 turns it off |
| `DENIALPATH_SAMPLES_ONLY` | off | Accept only the bundled synthetic letters |
| `DENIALPATH_TRUST_PROXY` | off | Read the client address from `X-Forwarded-For` behind a host's proxy |
| `DENIALPATH_LOG_LEVEL` | INFO | Logging level |

Logs record a request id, path, status, timing and size, never letter text (a test checks this). Bad dates
and empty letters come back as a form error, not a stack trace. Pages are served with a strict Content
Security Policy and no inline code. The page has labeled fields, a skip link, a live region for results
and visible focus, and a test computes the WCAG contrast ratio of every text colour pair in the stylesheet
(all at least 4.5:1, or 3:1 for the large deadline date and the focus ring). That's checked by tests, not by
an accessibility audit or a screen-reader user, and the page hasn't been looked at in a browser from this
build environment.

### Retrieval service with Postgres and pgvector

```bash
docker compose up --build                # Postgres + pgvector, a one-off indexing job, and the app
curl -s localhost:8000/readyz            # {"status": "ready", "store": "pgvector", "passages": 29, ...}
curl -s localhost:8000/api/v1/retrieve -H 'content-type: application/json' \
     -d '{"query": "the plan says I no longer need daily skilled nursing care", "k": 5}'
```

`docker-compose.yml` starts three services: Postgres 17 with the pgvector extension (its port isn't
published, so it runs on a private network without a password), `denialpath-index`, which embeds the
corpus and loads it into Postgres and then exits, and the app, which reads its corpus and vectors from
Postgres. Like the public demo, the compose app accepts only the bundled sample letters.

Without Docker, against any Postgres that has the vector extension:

```bash
pip install -e ".[pgvector]"
export DENIALPATH_DATABASE_URL=postgresql://USER@HOST:5432/DBNAME
denialpath-index                         # creates the table, embeds and upserts; safe to re-run
DENIALPATH_VECTOR_STORE=pgvector uvicorn denialpath.web.app:app
```

| Setting | Default | What it does |
|---|---|---|
| `DENIALPATH_VECTOR_STORE` | memory | `pgvector` reads passages and vectors from Postgres |
| `DENIALPATH_DATABASE_URL` | none | Postgres connection string, needed for pgvector |
| `DENIALPATH_EMBEDDER` | hashing | `fastembed` uses the bge-small-en-v1.5 model (`pip install -e ".[rag]"`) |

| Endpoint | What it does |
|---|---|
| `POST /api/analyze` | A letter in; extraction, deadlines, passages and the cited draft out |
| `POST /api/v1/retrieve` | A letter, a sample id or a one-line question in; ranked passages with citations and source links out (`k` up to 20, `mode` hybrid, dense, facet, char or bm25) |
| `GET /readyz` | 200 when the store is reachable and indexed, with its passage count, embedder and corpus hash; 503 otherwise |
| `GET /healthz` | 200 when the process is up |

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
  └─ extract                rules extractor (default) or Claude with verbatim-quote checking;
                            the rules extractor reads "label: value" lines of any layout first,
                            then sentence patterns, with scan-tolerant retries
  └─ rules.engine           YAML ruleset, version 2026.12.1, every output cites its rule
  └─ retrieval.search       structured facets + char n-grams (+ BM25, + dense vectors), fused with RRF
                            vectors served from memory or Postgres/pgvector (HNSW, cosine)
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

**Vector store** (`src/denialpath/retrieval/store.py`, `service.py`). Each passage is stored with its
citation, tags, a content hash, the embedder's name and its embedding in a `vector(384)` column, with an
HNSW index (cosine distance) and a GIN index on the tags. Process-only passages are filtered out in SQL.
Re-indexing only rewrites passages whose text or embedder changed and deletes ones no longer in the
corpus. The service refuses to start on an empty store, or on one built with a different embedder,
instead of silently returning nothing. The default embedder is a dependency-free hashing embedder
(words, word pairs and character 4-grams hashed into 384 dimensions); it is lexical, not semantic. The
optional `fastembed` embedder runs BAAI/bge-small-en-v1.5 on the CPU.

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
| dev2 | 50 | Tuning the extractor for new layouts (templates O–S; O follows the layout of CMS's model denial notice, CMS-10003-NDMC, in our own wording) |
| dev_ocr | 98 | The dev and dev2 letters with simulated scanning damage, for work on scanned text |
| test_heldout | 45 | Held out (templates E–G); first run recorded before any fix |
| test_ocr | 15 | Templates A–D with simulated scanning damage |
| test2 | 30 | Templates H–J, written after the first test run. Its errors were read, so it is no longer held out |
| test3 | 40 | Templates K–N, committed before the extractor was generalized and run once afterwards |
| inject | 24 | Four instruction-like phrasings the filter was written against |
| inject_novel | 24 | Six new phrasings the filter was not written against |

Raw results: `eval/results/rules_first_test_run.json` (first held-out run), `eval/results/rules_test3_first_run.json`
(first test3 run), `eval/results/rules.json` (latest).

### Extraction and deadlines (rules extractor)

Field accuracy is exact match after normalization, except the service and reason, which count as right at
token F1 ≥ 0.8. "Deadline right" means the filing deadline computed from the extracted notice date equals
the one from the true notice date.

| Split | Macro field accuracy | Letters with every field right | Deadline right |
|---|---|---|---|
| dev (tuned on) | 100% | 100% | 100% |
| dev2 (tuned on) | 100% (67.6% before the layout work) | 100% (0% before) | 100% |
| dev_ocr (tuned on) | 92.7% (89.6% before) | 51.0% (37.8% before) | 95.9% |
| test_heldout, **first run** | 96.3% | 66.7% | 100% |
| test_heldout now (seen) | 100% | 100% | 100% |
| test_ocr | 94.1% (87.4% before) | 66.7% (40.0% before) | 100% |
| test2 (seen) | 96.3% (79.6% before) | 66.7% (0% before) | 100% (90.0% before) |
| **test3, first and only run** | **88.1%** (55.0% for the old extractor) | **50.0%** (0%) | **100%** (100%) |

What this shows:

- The first held-out run found one bug: on an unseen phrasing ("…sent us for X and have decided not to cover
  it, because…") the service name ran into the reason, and the draft read "denying X and have decided not
  to cover it". That was fixed with a regression test. Because the fix was made after seeing that split, its
  100% afterwards isn't a held-out result.
- The first extractor did not generalize to new layouts (79.6% on test2, 55.0% on test3). It was rewritten
  to read any "label: value" line, whatever the separator (colon, pipe, spaced columns, value on the next
  line), and to decide what a label means from its words ("Beneficiary's name", "Enrollee", "Procedure /
  item"), with sentence patterns as the fallback. It no longer takes a "received" date as the notice date.
  That work used dev2 and dev_ocr only.
- **test3 is the fairest number here: 88.1%.** Every letter's filing deadline was right, but half the
  letters still had at least one wrong field; member names, services and reasons were each right in 75% of
  letters. test3 was written by the same person as the extractor, so real notices will likely do worse.
- Scanned text stays the weakest case. Most remaining misses on dev_ocr are names and plan names that the
  noise itself corrupted, which no extractor can repair without seeing the original.
- The demo highlights where the notice date came from and lets the person correct it, which matters more
  than these numbers suggest.
- The Claude extractor hasn't been measured (no API credentials in the build environment). With a key,
  `python -m eval.run_eval --extractor llm --splits test3,test2,test_ocr` measures it on the same letters;
  test3 can't serve as a held-out set for tuning it.

### Retrieval

Relevance is judged per letter from `data/eval/relevance.yaml` (written before the test runs) by reason
category and care setting. Process passages (filing, deadlines) are attached by the rules engine and aren't
part of this task. Fusion weights were tuned on dev only.

| Split | Hybrid R@5 / MRR / nDCG@5 | BM25 only | Char n-grams only | Facets only |
|---|---|---|---|---|
| dev | 0.887 / 0.861 / 0.808 | 0.487 / 0.606 / 0.445 | 0.611 / 0.813 / 0.608 | 0.828 / 0.924 / 0.796 |
| test_heldout | 0.881 / 0.774 / 0.763 | 0.471 / 0.613 / 0.434 | 0.553 / 0.774 / 0.555 | 0.811 / 0.859 / 0.749 |
| test_ocr | 0.817 / 0.800 / 0.726 | 0.361 / 0.430 / 0.314 | 0.483 / 0.561 / 0.436 | 0.811 / 0.844 / 0.740 |
| test2 | 0.874 / 0.822 / 0.779 | 0.489 / 0.631 / 0.467 | 0.591 / 0.842 / 0.615 | 0.821 / 0.872 / 0.765 |
| test3 | 0.806 / 0.855 / 0.752 | 0.394 / 0.576 / 0.394 | 0.520 / 0.687 / 0.509 | 0.791 / 0.917 / 0.776 |

Dense retrieval with the default hashing embedder, alone and inside the fusion:

| Split | Dense only (hashing) R@5 / MRR / nDCG@5 | Weight the dev tuning gave it |
|---|---|---|
| dev | 0.466 / 0.701 / 0.477 | 0 |
| test_heldout | 0.433 / 0.615 / 0.419 | |
| test3 | 0.394 / 0.548 / 0.381 | |

On its own the hashing embedder does about as well as BM25, and a grid over its fusion weight on dev
(`python -m eval.run_eval --tune-dense`) gave it weight 0, so the default hybrid ranking is unchanged.

CI runs the same tuning with the semantic model, bge-small-en-v1.5 (the "Retrieval with a semantic
embedder" job; these numbers are from
[run 50196472645](https://github.com/vijaykrishna11/Denialpath/actions/runs/50196472645)). The dev grid
gave it weight 0.5:

| Split | Dense only (bge-small) R@5 / MRR / nDCG@5 | Hybrid, 3 signals, nDCG@5 | Hybrid + bge-small, nDCG@5 |
|---|---|---|---|
| dev (tuned on) | 0.517 / 0.721 / 0.521 | 0.808 | 0.809 |
| dev2 | 0.553 / 0.751 / 0.563 | 0.832 | 0.845 |
| test_heldout | 0.512 / 0.664 / 0.494 | 0.763 | 0.752 |
| test_ocr | 0.444 / 0.443 / 0.347 | 0.726 | 0.716 |
| test2 | 0.459 / 0.666 / 0.464 | 0.779 | 0.777 |
| test3 | 0.453 / 0.634 / 0.455 | 0.752 | 0.766 |

Alone, the semantic model ranks better than the hashing embedder on dev, test_heldout, test_ocr and test3,
but not on test2. Added to the fusion it helps on test3 and hurts slightly on test_heldout and test_ocr, so
it isn't the default. With 29 passages the facets settle most of the ranking; the dense signal should matter
more once coverage determinations are added to the corpus. `DENIALPATH_EMBEDDER=fastembed` turns it on with
the dev-chosen weight. Served from pgvector, the rankings matched exact in-memory search on every split
run (dev, test_heldout and test3, in `eval/results/retrieval_hashing_pgvector.json`), and CI's tests check
the same thing against a real Postgres service container.

The structured signal (reason category and care setting from the extractor) does most of the work. Tuning
on dev gave BM25 a weight of zero. Text similarity adds a few points of recall on every split, but facets alone
rank the first relevant passage higher (better MRR). Retrieval tracks extraction: on test2 hybrid recall rose
from 0.682 to 0.874 once the extractor read the reasons correctly, with no change to retrieval itself. With a 29-passage corpus this is a small
retrieval problem; it gets more interesting once coverage determinations are added.

### Drafts and the verifier

On every split, 100% of claim sentences carry a citation, the verifier removed none of them, and every draft
leaves the doctor's statement and the signature blank. All 1,484 member-summary lines across the splits pass the verifier.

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

- Synthetic letters only, written by one author. No real notices have been tested. On the one split
  committed before the latest extractor changes (test3), half the letters still had a wrong field.
- Scanned letters lose accuracy (92.7% on dev_ocr); the demo expects pasted text, not images.
- The rate limit lives in one process's memory, which suits a single small demo instance only.
- No accessibility audit or testing with assistive technology has been done.
- The corpus is paraphrased, not quoted, and covers federal rules only; no NCDs or LCDs yet.
- The Claude extractor is implemented and unit-tested with a fake client, but its accuracy isn't measured.
- The default embedder is lexical. HNSW search is approximate in general; at 29 passages it returns the
  same ranking as exact search, which a test checks.
- The drafting step is retrieval-augmented but template-based: retrieved passages fill fixed, cited
  sentences, and no language model writes the letter.
- The verifier's overlap check is lexical, and a changed number can pass if the same number appears
  elsewhere in the source.
- Relevance judgments were written by the same person who built retrieval.
- The scores and performance thresholds in the original research report are still hypotheses to test, not results.
- **No patient advocate, SHIP counselor or Medicare appeals expert has reviewed the experience.** That review
  is needed before claiming this helps anyone.

## Layout

```
src/denialpath/
  extract/      rules extractor, label-value reader, Claude extractor, dates, reason classifier,
                scan tolerance, injection filter
  rules/        engine.py and the versioned YAML ruleset
  retrieval/    hybrid search (search.py), embedders (embed.py), vector stores incl. pgvector
                (store.py), the retrieval service and denialpath-index (service.py)
  draft/        drafter and verifier
  data/         corpus.jsonl
  web/          FastAPI demo (templates, static CSS/JS, safeguards)
  pipeline.py   end to end
  cli.py
Dockerfile, render.yaml   samples-only demo image and the Render config for the live demo
docker-compose.yml        Postgres + pgvector, the indexing job and the app
.github/workflows/ci.yml  tests against a pgvector service container, plus the semantic-embedder eval
scripts/make_letters.py   synthetic letter generator (seeded)
data/letters/             generated splits
data/eval/relevance.yaml  retrieval judgments
eval/                     metrics and harness; results/ holds recorded runs
tests/
```
