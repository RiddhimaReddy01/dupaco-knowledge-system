from __future__ import annotations

import os
from .catalog import Catalog, fee_facts
from .models import SnapshotRecord, Fact, Passage
from .parse import parse_page, parse_links
from .search import Encoder, HybridIndex


class VersionedStore:
    def __init__(self, encoder=None):
        self.snapshots: list[SnapshotRecord] = []
        self._facts: dict[str, list[Fact]] = {}
        self._passages: dict[str, list[Passage]] = {}
        self._links = {}
        self._indexes = {}
        self._catalogs = {}
        self._encoder = encoder

    def ingest(self, snapshot) -> None:
        rec = SnapshotRecord(snapshot.snapshot_id, snapshot.taken_on, len(snapshot.pages))
        self.snapshots.append(rec)
        facts, passages, links, fees = [], [], [], []
        for page in snapshot.pages:
            pf, pp = parse_page(page, snapshot.snapshot_id, snapshot.taken_on)
            facts.extend(pf)
            passages.extend(pp)
            links.extend(parse_links(page, snapshot.snapshot_id))
            fees.extend(fee_facts(page, snapshot.snapshot_id, snapshot.taken_on))
        self._facts[snapshot.snapshot_id] = facts
        self._passages[snapshot.snapshot_id] = passages
        self._links[snapshot.snapshot_id] = links
        if self._encoder is None:
            self._encoder = Encoder()
        self._indexes[snapshot.snapshot_id] = HybridIndex(passages, self._encoder)
        self._catalogs[snapshot.snapshot_id] = Catalog(
            facts + fees, self._encoder, HybridIndex,
            rerank=os.environ.get('KNOWLEDGE_CATALOG_RERANK') == '1')

    def catalog_match(self, question, kind, as_of=None):
        snap = self.snapshot_as_of(as_of)
        return self._catalogs[snap.snapshot_id].match(question, kind) if snap else None

    def snapshot_as_of(self, as_of: str | None) -> SnapshotRecord | None:
        if not self.snapshots:
            return None
        if as_of is None:
            return self.snapshots[-1]
        eligible = [s for s in self.snapshots if s.taken_on <= as_of]
        return eligible[-1] if eligible else None

    def facts_for(self, as_of: str | None) -> list[Fact]:
        snap = self.snapshot_as_of(as_of)
        cutoff = as_of or (snap.taken_on if snap else '')
        return [f for f in self._facts.get(snap.snapshot_id, [])
                if not f.effective_on or f.effective_on <= cutoff] if snap else []

    def passages_for(self, as_of: str | None) -> list[Passage]:
        snap = self.snapshot_as_of(as_of)
        return self._passages.get(snap.snapshot_id, []) if snap else []

    def all_facts_all_snapshots(self) -> list[Fact]:
        result = []
        for facts in self._facts.values():
            result.extend(facts)
        return result

    def links_for(self, as_of=None):
        snap = self.snapshot_as_of(as_of)
        return self._links.get(snap.snapshot_id, []) if snap else []

    def search(self, question, as_of=None, limit=8, candidates=None):
        snap = self.snapshot_as_of(as_of)
        if snap is None:
            return []
        return self._indexes[snap.snapshot_id].search(question, limit, candidates)
