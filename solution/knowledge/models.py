from __future__ import annotations
from dataclasses import dataclass

from contract import Source


@dataclass
class Fact:
    metric: str
    raw_value: str
    numeric: float | None
    unit: str
    product: str
    term_months: int | None
    tier_min: float | None
    tier_max: float | None
    model_year_min: int | None
    model_year_max: int | None
    qualifier_text: str
    section: str
    url: str
    page_title: str
    excerpt: str
    snapshot_id: str
    taken_on: str
    fetched_at: str
    authority: int
    effective_on: str | None = None
    numeric_max: float | None = None
    rate_phase: str | None = None


class FactSource(Source):
    """A public citation retaining the exact fact selected by the formatter."""

    def __init__(self, fact: Fact):
        super().__init__(fact.url, fact.snapshot_id, fact.excerpt[:240])
        self.fact = fact


@dataclass
class Passage:
    text: str
    url: str
    page_title: str
    section: str
    snapshot_id: str
    taken_on: str
    authority: int
    published_on: str | None = None


@dataclass
class Link:
    label: str
    target: str
    url: str
    snapshot_id: str
    authority: int


@dataclass
class SnapshotRecord:
    snapshot_id: str
    taken_on: str
    page_count: int
