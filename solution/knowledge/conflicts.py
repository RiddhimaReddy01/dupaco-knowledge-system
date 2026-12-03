from __future__ import annotations
from collections import defaultdict
from typing import Optional
from urllib.parse import urlsplit
from contract import Conflict, Source

from .models import Fact, FactSource
from .store import VersionedStore
from .policy import fact_rank


_CONFLICT_METRICS = {'APR', 'APY', 'dividend_rate', 'rate', 'fee'}


def _scope(fact: Fact) -> bool:
    return urlsplit(fact.url).path.lower().startswith('/business') or fact.product.startswith('business_')


def _identity(fact: Fact) -> tuple:
    return (fact.product, fact.metric, fact.unit, _scope(fact), fact.term_months,
            fact.tier_min, fact.tier_max, fact.rate_phase)


def _model_year_groups(facts: list[Fact]):
    """Compare auto-loan rows only over year intervals they actually cover."""
    bounded = [f for f in facts if f.model_year_min is not None and f.model_year_max is not None]
    unbounded = [f for f in facts if f.model_year_min is None and f.model_year_max is None]
    if unbounded:
        yield None, None, unbounded
    edges = sorted({year for f in bounded for year in (f.model_year_min, f.model_year_max + 1)})
    for start, stop in zip(edges, edges[1:]):
        yield start, stop - 1, [f for f in bounded if f.model_year_min <= start <= f.model_year_max]


def _topic(key: tuple, year_min, year_max) -> str:
    product, metric, _, business, term, lo, hi, phase = key
    parts = [product.replace('_', ' ')]
    if business and not product.startswith('business_'):
        parts.insert(0, 'business')
    if term:
        parts.append(f"{term}-month")
    if lo is not None and hi is not None:
        parts.append(f"${lo:,}–${hi:,}")
    elif lo is not None:
        parts.append(f"${lo:,}+")
    elif hi is not None:
        parts.append(f"up to ${hi:,}")
    if year_min is not None:
        parts.append(f"{year_min}–{year_max} model year")
    if phase:
        parts.append(phase)
    parts.append(metric)
    return ' '.join(parts)


def _value(fact: Fact) -> tuple:
    return fact.numeric, fact.numeric_max if fact.numeric_max is not None else fact.numeric


def _eligible(fact: Fact, cutoff: str) -> bool:
    return bool(fact.product and fact.product != 'unknown' and fact.metric in _CONFLICT_METRICS
                and fact.numeric is not None and fact.taken_on <= cutoff
                and (not fact.effective_on or fact.effective_on <= cutoff))


def _make_reason(winner: Fact, loser: Optional[Fact]) -> str:
    if loser is None:
        return f"single authoritative source: {winner.url}"
    if winner.effective_on and loser.effective_on and winner.effective_on > loser.effective_on:
        return f"newer effective date ({winner.effective_on}) supersedes {loser.effective_on}; official-source priority applied"
    if winner.authority > loser.authority:
        winner_desc = "rate page" if winner.authority > 0 else "authoritative page"
        loser_desc = "calculator page" if "calculator" in loser.url else \
                     "blog/newsroom page" if any(k in loser.url for k in ['/blog', '/newsroom', '/news']) else \
                     "stale page"
        return (f"{winner_desc} is authoritative (score {winner.authority}); "
                f"{loser_desc} is stale (score {loser.authority})")
    if winner.taken_on > loser.taken_on:
        return f"newer snapshot ({winner.taken_on}) supersedes older ({loser.taken_on})"
    return f"selected by authority ({winner.authority}) and recency"


def resolve_conflicts(store: VersionedStore) -> list[Conflict]:
    groups = defaultdict(list)
    for fact in store.all_facts_all_snapshots():
        if _eligible(fact, fact.taken_on):
            groups[_identity(fact)].append(fact)

    snap_order = {s.snapshot_id: i for i, s in enumerate(store.snapshots)}

    def rank(fact):
        raw_rank = fact_rank(fact, snap_order)
        return raw_rank[1], raw_rank[0], *raw_rank[2:]

    conflicts = []
    for key, facts in groups.items():
        for start, end, rows in _model_year_groups(facts):
            by_value = {}
            for fact in sorted(rows, key=rank, reverse=True):
                by_value.setdefault(_value(fact), fact)
            evidence = list(by_value.values())
            if len(evidence) < 2:
                continue
            winner, loser = evidence[:2]
            conflicts.append(Conflict(
                topic=_topic(key, start, end),
                values=[f.raw_value for f in evidence],
                sources=[Source(f.url, f.snapshot_id, f.excerpt[:240]) for f in evidence],
                resolution=winner.raw_value,
                reason=_make_reason(winner, loser),
            ))
    return conflicts


def note_for_answer(store: VersionedStore, answer, as_of: Optional[str]) -> Optional[str]:
    if not answer.confident or not answer.sources:
        return None
    snapshot = store.snapshot_as_of(as_of)
    cutoff = as_of or snapshot.taken_on
    selected = [source.fact for source in answer.sources
                if isinstance(source, FactSource) and _eligible(source.fact, cutoff)]
    if not selected:
        return None
    history = store.all_facts_all_snapshots()
    order = {s.snapshot_id: i for i, s in enumerate(store.snapshots)}
    for winner in selected:
        key = _identity(winner)
        years = (winner.model_year_min, winner.model_year_max)
        disagrees = [f for f in history if f.product == winner.product
                     and _eligible(f, cutoff) and _identity(f) == key
                     and (f.model_year_min, f.model_year_max) == years
                     and _value(f) != _value(winner)
                     and fact_rank(winner, order) > fact_rank(f, order)]
        if disagrees:
            loser = max(disagrees, key=lambda f: fact_rank(f, order))
            return f"{_topic(key, *years)} uses {winner.raw_value} because {_make_reason(winner, loser)}."
    return None
