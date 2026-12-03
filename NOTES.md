# Knowledge System — How It Works

## Running the evaluation

```sh
python -m pip install -r solution/requirements.txt
python harness/run_eval.py --submission solution --eval eval/public_eval.jsonl
```

No API keys required. All inference runs locally on CPU.

The first run downloads `sentence-transformers/all-MiniLM-L6-v2` from Hugging Face
(~90 MB). Subsequent runs use the cached weights. To pre-fetch the model before
grading in an offline environment:

```sh
python solution/prepare_search.py
```

Set `HF_HUB_OFFLINE=1` to disable all Hugging Face network traffic during evaluation.
If the model is unreachable, the system falls back to BM25 keyword retrieval with
reduced recall on paraphrased questions.

---

## Architecture

### Ingestion (`ingest`)

Each snapshot is processed independently and stored in a `VersionedStore`:

**Fact extraction** — tables in every page are parsed into structured `Fact` objects.
Each row gets a product label (`auto_loan`, `certificate`, `money_market`, etc.),
a metric (`APR`, `APY`, `dividend_rate`, `fee`), a numeric value, and qualifiers:
term in months, balance tier, model year range, and rate phase (introductory vs.
ongoing). Products are classified from URL paths and table section headers without
regex chains. Rates, fees, routing numbers, and phone numbers each have their own
extractor.

**Passage extraction** — prose sections are chunked by markdown heading and stored
as `Passage` objects with their page URL, section title, and publication date.
These feed the semantic retrieval layer.

**Authority scoring** — every URL gets an integer score from `url_authority`.
Official rate pages (`/personal/loans`, `/personal/savings`, `#rates`) score +10.
Blog, newsroom, PDF, and calculator pages score −10. `info.dupaco.com` subdomains
score −100. This score is used at retrieval and conflict resolution time, not as a
filter.

**Per-snapshot index** — each snapshot gets its own `HybridIndex`: a dense vector
index (sentence-transformer embeddings, cached to SQLite) fused with a BM25 index
using Reciprocal Rank Fusion (k=60). Facts get a parallel `Catalog` for
product-name lookups.

---

### Answering questions (`answer`)

**Step 1 — Snapshot selection.** Without `as_of`, use the latest snapshot.
With `as_of`, use the newest snapshot whose `taken_on` date is ≤ the requested date,
and exclude facts whose `effective_on` date exceeds the cutoff.

**Step 2 — Intent routing.** A keyword scan classifies the question into a product
family (certificate, auto loan, mortgage, credit card, checking, savings, fee, URL
lookup, branch/hours, or narrative). Each family has its own formatter that knows
the right metric (APR vs APY), how to read tiers, and when to abstain.

**Step 3 — Qualifier extraction.** The question is parsed for explicit constraints:
term length ("60-month", "5-year"), model year ("2025 vehicle"), balance amount
("$10,000"), metric preference ("APY"), certificate tier ("jumbo"), and rate phase
("introductory" vs "ongoing"). Contradictory or ambiguous qualifiers produce an
honest "I don't know" rather than a guess.

**Step 4 — Fact selection.** Candidate facts from the chosen snapshot are scored by
keyword overlap with the question, boosted for facts whose URL appeared in the top
semantic search hits. The final ranking is `fact_rank`: snapshot recency, then
whether the URL is non-suspect (not a calculator, blog, or PDF), then explicit
effective date, then authority score, then crawl timestamp.

**Step 5 — Constraint enforcement.** Only facts that satisfy every explicit qualifier
from the question survive. A specific term or balance tier that is absent from the
rate sheet produces an abstention ("we don't appear to offer a 48-month certificate")
rather than the nearest match.

**Step 6 — Conflict note.** If the winning fact disagrees with any other fact in the
full history (same product, metric, term, tier, rate phase), the answer includes a
`conflict_note` naming the loser, the winner, and why the winner was chosen.

---

### Finding contradictions (`conflicts`)

All facts from all snapshots are grouped by identity key:
`(product, metric, unit, business_scope, term_months, tier_min, tier_max, rate_phase)`.

Auto-loan facts are further split by model-year interval so a row covering
2024–2026 vehicles does not conflict with one covering 2019–2023 vehicles.

Within each group, facts with distinct numeric values are compared. Any group with
two or more distinct values produces a `Conflict`. The winner is chosen by the same
`fact_rank` policy used for answers — official rate pages beat calculators and blogs;
newer effective dates beat older ones; more recent snapshots break ties.

---

## What "current" means

- **Without `as_of`:** the September 2026 snapshot (the newest one).
- **With `as_of`:** the newest snapshot taken on or before that date, with any fact
  whose `effective_on` date exceeds the cutoff excluded.
- **Source priority:** a dedicated rate page (`/personal/loans/auto-loans/`) is
  authoritative over a calculator, blog post, or PDF that shows the same product.
  This is the single most important rule: a newer crawl of a stale calculator page
  does not override the current rate page.

## API keys

None. No calls to external APIs or the live credit-union website.
