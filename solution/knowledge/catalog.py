"""Snapshot-derived catalog for named savings products, recreational loans and fees."""

from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from html import unescape
from inspect import signature
import os
import re
from unicodedata import normalize
from urllib.parse import urlsplit

from .models import Fact, Passage

RERANK_MODEL = 'cross-encoder/ms-marco-MiniLM-L-6-v2'
_RATE_PRODUCTS = {
    'share_savings', 'bright_savings', 'high_yield_savings', 'money_market',
    'you_name_it_savings', 'launchpad_savings', 'holiday_club', 'hsa', 'boat_rv_loan',
}
_FEE_AMOUNT = re.compile(r'^\$\s*\d[\d,]*(?:\.\d{2})?(?!\d)')


def _tokens(text):
    text = normalize('NFKC', unescape(text)).casefold()
    return ' '.join(re.findall(r'[a-z0-9]+', text))


@dataclass
class Entry:
    name: str
    aliases: tuple[str, ...]
    facts: list[Fact]
    passage: Passage
    business: bool


def _rate_name(fact):
    if fact.product == 'boat_rv_loan':
        return 'Boat & RV Loans'
    # Named bank products are the first cells in their published rate rows.
    cell = fact.qualifier_text.split('|', 1)[0].strip()
    if not cell or not cell[0].isalpha():
        return fact.product.replace('_', ' ')
    return cell


def _aliases(name):
    phrase = _tokens(name)
    aliases = {phrase}
    if phrase.endswith(' loans'):
        aliases.add(phrase[:-1])
    if '&' in name and phrase.endswith(' loans'):
        aliases.update(_tokens(part) for part in name.split('&'))
        aliases.update(alias.removesuffix(' loans').removesuffix(' loan') for alias in tuple(aliases))
    if phrase.endswith(' account'):
        aliases.update((phrase.removesuffix(' account'), ''.join(w[0] for w in phrase.split())))
    return tuple(sorted(aliases - {''}))


def fee_facts(page, snapshot_id, taken_on):
    """Read explicitly priced rows from a published fee schedule."""
    path = urlsplit(page.url).path.lower()
    if 'fee' not in path or 'schedule' not in path:
        return []
    results = []
    for line in page.markdown.splitlines():
        if not line.lstrip().startswith('|'):
            continue
        cells = [cell.strip() for cell in line.strip().strip('|').split('|')]
        if len(cells) < 2 or not _FEE_AMOUNT.match(cells[1]):
            continue
        name, cost = unescape(cells[0]), unescape(cells[1])
        amount = _FEE_AMOUNT.match(cost)[0]
        results.append(Fact(
            metric='fee', raw_value=cost, numeric=float(amount[1:].replace(',', '')), unit='$',
            product=_tokens(name).replace(' ', '_'), term_months=None, tier_min=None,
            tier_max=None, model_year_min=None, model_year_max=None, qualifier_text=name,
            section='Published fees', url=page.url, page_title=page.title,
            excerpt=f'{name} | {cost}', snapshot_id=snapshot_id, taken_on=taken_on,
            fetched_at=page.fetched_at, authority=15,
        ))
    return results


@lru_cache(maxsize=2)
def _reranker(model):
    from sentence_transformers import CrossEncoder

    try:
        encoder = CrossEncoder(model, device='cpu', local_files_only=True, max_length=128)
        from torch.nn import Sigmoid

        parameters = signature(encoder.predict).parameters
        activation = 'activation_fn' if 'activation_fn' in parameters else 'activation_fct'
        return encoder, {activation: Sigmoid()}
    except OSError:
        return None


class Catalog:
    def __init__(self, facts, encoder, index_factory, *, rerank=True):
        self._rerank = rerank
        grouped = defaultdict(list)
        for fact in facts:
            if fact.metric == 'fee':
                grouped['fee', _tokens(fact.qualifier_text), False].append(fact)
            elif fact.product in _RATE_PRODUCTS and fact.unit == '%':
                name = _rate_name(fact)
                business = ('business' in _tokens(name).split()
                            or urlsplit(fact.url).path.startswith('/business'))
                grouped['rate', _tokens(name), business].append(fact)

        self._groups = defaultdict(list)
        self._entries = {}
        self._indexes = {}
        for (kind, _, business), rows in grouped.items():
            sample = max(rows, key=lambda f: (f.authority, f.fetched_at))
            name = sample.qualifier_text if kind == 'fee' else _rate_name(sample)
            passage = Passage(text=f'{name}. {sample.section}', url=sample.url,
                              page_title=name, section='', snapshot_id=sample.snapshot_id,
                              taken_on=sample.taken_on, authority=0)
            entry = Entry(name, _aliases(name), rows, passage, business)
            self._entries[id(passage)] = entry
            self._groups[kind].append(entry)
        for kind, entries in self._groups.items():
            self._indexes[kind] = index_factory([entry.passage for entry in entries], encoder)

    def match(self, question, kind):
        """Return a resolved entry, or None for weak or ambiguous evidence."""
        text = f' {_tokens(question)} '
        entries = [entry for entry in self._groups[kind]
                   if kind == 'fee' or entry.business == (' business ' in text)]
        exact = []
        for entry in entries:
            matched = [len(alias.split()) for alias in entry.aliases if f' {alias} ' in text]
            if matched:
                exact.append((max(matched), entry))
        exact.sort(key=lambda pair: pair[0], reverse=True)
        if exact and (len(exact) == 1 or exact[0][0] > exact[1][0]):
            return exact[0][1]

        index = self._indexes.get(kind)
        if index is None:
            return None
        hits = index.search(text, limit=8, candidates=[entry.passage for entry in entries])
        if not hits:
            return None
        model = _reranker(os.environ.get('KNOWLEDGE_RERANK_MODEL', RERANK_MODEL)) if self._rerank else None
        if model is None:
            if len(hits) > 1 and hits[0][1] <= hits[1][1] * 1.02:
                return None
            return self._entries[id(hits[0][0])]

        encoder, options = model
        candidates = [passage for passage, _ in hits]
        scores = encoder.predict([(question, p.text) for p in candidates],
                                 show_progress_bar=False, **options)
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        best = order[0]
        margin = scores[best] - scores[order[1]] if len(order) > 1 else scores[best]
        if scores[best] < 0.5 or margin < 0.05:
            return None
        return self._entries[id(candidates[best])]
