from __future__ import annotations
from typing import Optional
from .store import VersionedStore
from .conflicts import note_for_answer, resolve_conflicts
from .answer import answer_question


class KnowledgeSystem:
    def __init__(self):
        self.store = VersionedStore()
        self._conflicts_cache = None

    def ingest(self, snapshot) -> None:
        self._conflicts_cache = None
        self.store.ingest(snapshot)

    def answer(self, question: str, as_of: Optional[str] = None):
        answer = answer_question(self.store, question, as_of)
        answer.conflict_note = note_for_answer(self.store, answer, as_of)
        return answer

    def conflicts(self):
        if self._conflicts_cache is None:
            self._conflicts_cache = resolve_conflicts(self.store)
        return list(self._conflicts_cache)
