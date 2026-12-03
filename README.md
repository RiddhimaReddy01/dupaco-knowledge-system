# Dupaco Knowledge System

A Python knowledge system that answers credit-union member questions accurately across five time-versioned website snapshots. Built for the interface.ai Applied AI Engineer build assignment.

---

## The Problem

A credit union's website is crawled repeatedly over time. Each crawl is a snapshot. Websites are messy:

- A rate changes, but an old calculator page still shows the old number
- A promotion ends but its page is never taken down
- One page lists the APR, another the APY — they look like a conflict but aren't
- A table has tiers (by balance, term, model year) — read carelessly, every tier looks like a conflict
- Old blog posts and press releases describe offers from years ago

This system reads five snapshots (May–Sep 2026, ~640–705 pages each), resolves contradictions, and answers questions with the current correct value, the right tier, a cited source, and an honest "I don't know" when the site doesn't say.

---

## Quickstart

**Requirements:** Python 3.11, the organizer-provided snapshots in `snapshots/` or their archives in `snapshots_zip/`.

```sh
python -m pip install -r solution/requirements.txt
python harness/run_eval.py --submission solution --eval eval/public_eval.jsonl
```

The first run downloads the embedding model (~90 MB from Hugging Face) and unpacks the snapshot archives. Subsequent runs use cached weights. No API keys required — all inference runs locally on CPU.

**Pre-fetch the model for offline grading:**

```sh
python solution/prepare_search.py
HF_HUB_OFFLINE=1 python harness/run_eval.py --submission solution --eval eval/public_eval.jsonl
```

If the embedding model is unavailable, the system falls back to BM25 keyword retrieval with reduced recall on paraphrased questions.

---

## How It Works

### Ingestion

Each snapshot is processed independently into a `VersionedStore`:

**Fact extraction** parses markdown tables into structured `Fact` objects — one row per rate or fee. Each fact carries:
- Product label: `auto_loan`, `certificate`, `money_market`, `mortgage_30yr`, `platinum_visa`, etc.
- Metric: `APR`, `APY`, `dividend_rate`, `fee`
- Numeric value and qualifiers: term in months, balance tier, model year range, rate phase (introductory vs. ongoing)

**Passage extraction** chunks prose by markdown heading into `Passage` objects for semantic retrieval.

**Authority scoring** gives every URL an integer score:
- Official rate pages (`/personal/loans`, `/personal/savings`, `#rates`) → +10
- Calculator, blog, newsroom, PDF pages → −10
- `info.dupaco.com` subdomains → −100

**Per-snapshot index** — a `HybridIndex` that fuses dense vector search (sentence-transformer embeddings, cached to SQLite) with BM25 keyword search using Reciprocal Rank Fusion (k=60). Facts get a parallel `Catalog` for product-name lookups.

---

### Answering Questions

```
answer(question, as_of=None) → Answer(text, sources, confident, conflict_note)
```

**1. Snapshot selection** — without `as_of`, use the latest snapshot. With `as_of`, use the newest snapshot taken on or before that date and exclude facts whose `effective_on` date exceeds the cutoff.

**2. Intent routing** — a keyword scan classifies the question into a product family (certificate, auto loan, mortgage, credit card, checking, savings, fee, URL, branch/hours, or narrative). Each family has a dedicated formatter.

**3. Qualifier extraction** — the question is parsed for explicit constraints: term ("60-month", "5-year"), model year ("2025 vehicle"), balance ("$10,000"), metric preference ("APY"), certificate tier ("jumbo"), and rate phase ("introductory" vs "ongoing"). Contradictory or ambiguous qualifiers produce an honest abstention.

**4. Fact ranking** — `fact_rank` orders candidates by: snapshot recency → non-suspect source (not a calculator, blog, or PDF) → explicit effective date → authority score → crawl timestamp.

**5. Constraint enforcement** — only facts matching every explicit qualifier survive. A term or tier absent from the rate sheet produces a specific abstention rather than the nearest guess.

**6. Conflict note** — if the winning fact disagrees with any other fact in the full history (same product, metric, term, tier, rate phase), the answer includes a `conflict_note` naming the loser and why the winner was chosen.

---

### Finding Contradictions

```
conflicts() → list[Conflict(topic, values, sources, resolution, reason)]
```

All facts from all snapshots are grouped by identity key: `(product, metric, unit, business_scope, term_months, tier_min, tier_max, rate_phase)`.

Auto-loan facts are split by model-year interval so a row covering 2024–2026 vehicles does not conflict with one covering 2019–2023 vehicles.

Any group with two or more distinct numeric values produces a `Conflict`. The winner is chosen by the same `fact_rank` policy used for answers — official rate pages beat calculators and blogs; newer effective dates beat older ones; more recent snapshots break ties.

---

## What "Current" Means

| Query | Snapshot used |
|---|---|
| `answer(q)` | Newest snapshot (Sep 2026) |
| `answer(q, as_of="2026-05-15")` | Newest snapshot on or before May 15 |

A dedicated rate page always beats a calculator, blog post, or PDF showing the same product — even if the calculator was crawled more recently.

---

## Scoring

| Pillar | Weight | Description |
|---|---|---|
| Accuracy | 55% | Current, correctly-tiered value in the answer. Listing every number scores zero. |
| Conflicts | 15% | Real contradictions found, right winner chosen. |
| Consistency | 15% | Same question asked differently gets the same answer. |
| Speed | 15% | Full marks ≤ 2s per answer, zero at 20s. |

Speed and consistency are multiplied by accuracy — a fast wrong answer earns nothing.

---

## Project Structure

```
solution/
  solution.py          # build() entry point
  requirements.txt
  prepare_search.py    # pre-fetches embedding model for offline use
  knowledge/
    system.py          # KnowledgeSystem: ingest / answer / conflicts
    store.py           # VersionedStore — per-snapshot indexes and fact lists
    parse.py           # Table → Fact, prose → Passage
    answer.py          # Intent routing, qualifier extraction, formatters
    conflicts.py       # Cross-snapshot contradiction detection
    policy.py          # fact_rank — single shared selection rule
    authority.py       # URL → authority score
    search.py          # HybridIndex (BM25 + sentence-transformer RRF)
    catalog.py         # Product-name catalog for fee and savings lookups
    models.py          # Fact, Passage, Link, SnapshotRecord dataclasses
    dates.py           # Date parsing helpers
harness/               # Scorer (provided, not modified)
eval/                  # Practice questions (provided)
starter/               # Naive baseline (provided)
snapshots/README.md    # What each snapshot contains
```

---

## Dependencies

| Package | Purpose |
|---|---|
| `sentence-transformers` | Dense embeddings for semantic retrieval |
| `torch` | Embedding inference backend (CPU) |
| `numpy` | Vector math |
| `markdown-it-py` | Markdown parsing for page content |

No paid APIs. No live website calls. All answers come from the provided snapshots only.
