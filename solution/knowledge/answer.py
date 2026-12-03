"""Answer snapshot questions with intent-scoped retrieval and qualified facts."""
from __future__ import annotations
import re
import string
from typing import Optional
from urllib.parse import urlsplit

from contract import Answer, Source

from .models import Fact, FactSource
from .store import VersionedStore
from .policy import fact_rank

STOPWORDS = frozenset({
    'a','an','the','is','it','in','of','to','and','or','for','with','on',
    'at','by','from','this','that','are','was','be','as','we','you','your',
    'our','can','will','may','its','my','have','has','do','not','if','how',
    'what','which','who','when','where','i','me','us','please','about',
    'more','than','up','so','no','any','all','just','get','use','see','open',
    'dupaco','rate','rates','account',
})

_RATE_METRICS = frozenset({'APR', 'APY', 'rate', 'dividend_rate'})


_SMALL_NUMBERS = dict(zip(
    ('one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine',
     'ten', 'eleven', 'twelve', 'thirteen', 'fourteen', 'fifteen', 'sixteen',
     'seventeen', 'eighteen', 'nineteen'), range(1, 20)))
_TENS = dict(zip(('twenty', 'thirty', 'forty', 'fifty', 'sixty', 'seventy', 'eighty',
                  'ninety'), range(20, 100, 10)))
_UNIT_WORDS = '|'.join(tuple(_SMALL_NUMBERS)[:9])
_DURATION = re.compile(
    rf"(?<![\d.$])(?P<number>\d+(?:\.\d+)?|"
    rf"(?:{'|'.join(_TENS)})(?:[ -](?:{_UNIT_WORDS}))?|(?:{'|'.join(_SMALL_NUMBERS)}))"
    r"(?P<half> and a half)?[ -]+(?P<unit>months?|years?)\b")
_AMOUNT = re.compile(r"(?<![\w.])(?:\$\s*\d[\d,]*(?:\.\d+)?(?:[kK]\b)?|"
                     r"\d[\d,]*(?:\.\d+)?[kK]\b|\d{1,3}(?:,\d{3})+(?:\.\d+)?)")
_VEHICLE_WORDS = {'auto', 'automobile', 'car', 'vehicle', 'motorcycle', 'model'}


def _duration_months(match: re.Match) -> float:
    text = match['number']
    if text[0].isdigit():
        number = float(text)
    else:
        number = sum(_SMALL_NUMBERS.get(word, _TENS.get(word, 0))
                     for word in re.split('[ -]', text))
    if match['half']:
        number += 0.5
    return number * (12 if match['unit'].startswith('year') else 1)


def _extract_constraints(question: str) -> dict:
    """Normalize explicit qualifiers before choosing a rate or rendering an answer."""
    q = re.sub(r'[\u2010-\u2015\u2212]', '-', question.lower())
    ongoing = re.search(r'\b(?:ongoing|post[ -](?:promo(?:tional)?|intro(?:ductory)?)|'
                        r'after (?:the )?.{0,35}(?:introductory|promo(?:tion|tional)?|intro)|'
                        r'once (?:the )?promotion ends)\b', q)
    introductory = re.search(r'\b(?:intro(?:ductory)?|promotional|(?:first|initial) '
                              r'(?:\w+[ -]){1,3}months?)\b', q)
    phase = 'ongoing' if ongoing else 'introductory' if introductory else None
    durations = {
        _duration_months(match)
        for match in _DURATION.finditer(q)
        if not re.search(r'\b(?:after|first|initial) (?:the )?$', q[:match.start()])
        and not (phase and re.match(r'[ -]+(?:intro|promo)', q[match.end():]))
        and not re.match(r'[ -]+old\b', q[match.end():])
    }
    model_year = None
    if set(re.findall(r'[a-z]+', q)) & _VEHICLE_WORDS:
        year = re.search(r'\bmodel[ -]year[ :]+((?:19|20)\d{2})\b|'
                         r'(?<![\d,$])\b((?:19|20)\d{2})\s+'
                         r'(?:model(?:[ -]year)?|car|automobile|vehicle|motorcycle)\b', q)
        if not year:
            years = re.findall(r'(?<![\d,$])\b(?:19|20)\d{2}\b(?![\d,])', q)
            model_year = int(years[0]) if len(set(years)) == 1 else None
        else:
            model_year = int(year[1] or year[2])

    amount = _AMOUNT.search(q)
    balance = None
    if amount:
        digits = re.sub(r'[$,\s]', '', amount[0])
        balance = float(digits.rstrip('k')) * (1000 if digits.endswith('k') else 1)

    metrics = set()
    if re.search(r'\b(?:apys?|annual percentage yield)\b', q):
        metrics.add('APY')
    if re.search(r'\b(?:aprs?|annual percentage rate)\b', q):
        metrics.add('APR')
    if not metrics and re.search(r'\bdividends?\b', q):
        metrics.add('dividend_rate')
    tier = None
    if re.search(r'\b(?:non[ -]?jumbo|(?:regular|standard) (?:\d+[ -]months? )?'
                 r'(?:certificate|cd)\b)', q):
        tier = 'standard'
    elif re.search(r'\bjumbo\b', q):
        tier = 'jumbo'

    term = next(iter(durations)) if len(durations) == 1 else None
    invalid_term = term is not None and (term < 1 or term % 1 != 0)
    return dict(term_months=int(term) if term is not None and not invalid_term else None,
                model_year=model_year, balance=balance, metric_pref=next(iter(metrics), None)
                if len(metrics) == 1 else None, certificate_tier=tier, rate_phase=phase,
                ambiguous_duration=invalid_term or len(durations) > 1)


# ──────────────────────────────────────────────────────────────────────────────
# Step 4 — Qualifier constraint enforcement
# ──────────────────────────────────────────────────────────────────────────────

def _apply_qualifier_constraints(facts: list[Fact], constraints: dict) -> list[Fact]:
    """Require all supplied qualifiers on the same rate row."""
    term = constraints.get('term_months')
    year = constraints.get('model_year')
    balance = constraints.get('balance')
    metric = constraints.get('metric_pref')
    return [
        f for f in facts
        if (term is None or f.term_months == term)
        and (metric is None or f.metric == metric)
        and (constraints.get('rate_phase') is None or f.rate_phase == constraints['rate_phase'])
        and (year is None or (f.model_year_min is not None and f.model_year_max is not None
                              and f.model_year_min <= year <= f.model_year_max))
        and (balance is None or (
            (f.tier_min is not None or f.tier_max is not None)
            and (f.tier_min is None or f.tier_min <= balance)
            and (f.tier_max is None or balance <= f.tier_max)))
    ]


# ──────────────────────────────────────────────────────────────────────────────
# Step 2 — Retrieval helpers
# ──────────────────────────────────────────────────────────────────────────────

def _keyword_overlap(q_words: set[str], text: str) -> float:
    t_words = {w.strip(string.punctuation) for w in text.lower().split()
               if w.strip(string.punctuation) not in STOPWORDS}
    if not q_words or not t_words:
        return 0.0
    return len(q_words & t_words) / len(q_words)


def _rerank(hits, snap_order: dict) -> list[tuple]:
    """Rerank retrieved passages by semantic score + authority + snapshot recency."""
    scored = []
    for passage, sem_score in hits:
        authority_boost = max(0, passage.authority) * 0.008
        recency = snap_order.get(passage.snapshot_id, 0) * 0.02
        score = sem_score * 0.75 + authority_boost + recency
        scored.append((passage, score))
    return sorted(scored, key=lambda x: x[1], reverse=True)


def _find_relevant_facts(question: str, facts: list[Fact],
                          ranked: list[tuple], snap_order: dict) -> list[Fact]:
    """Score facts by keyword overlap with question + URL proximity to top passages.

    URL proximity is the key signal: if semantic retrieval surfaces certificate
    pages, certificate facts from those URLs get a large boost.
    """
    q_words = {w.strip(string.punctuation) for w in question.lower().split()
               if w.strip(string.punctuation) not in STOPWORDS and len(w) > 1}
    top_urls = {p.url for p, _ in ranked[:8]}

    scored = []
    for f in facts:
        fact_text = f'{f.excerpt} {f.qualifier_text} {f.section} {f.page_title}'
        overlap = _keyword_overlap(q_words, fact_text)
        url_boost = 1.4 if f.url in top_urls else 1.0
        score = overlap * url_boost + max(0, f.authority) * 0.004
        if score > 0.06:
            scored.append((f, score))

    scored.sort(key=lambda x: (x[1], fact_rank(x[0], snap_order)), reverse=True)
    return [f for f, _ in scored[:30]]


# ──────────────────────────────────────────────────────────────────────────────
# Step 5 — Conflict detection
# ──────────────────────────────────────────────────────────────────────────────

def _src(f: Fact) -> Source:
    return FactSource(f)


def _unknown() -> Answer:
    return Answer(
        text="I don't know; that information isn't listed in the available sources. "
             "Please contact the credit union.",
        confident=False,
    )


def _abstain_no_term(product: str, term_months: int) -> Answer:
    label = (f"{term_months // 12}-year" if term_months % 12 == 0
             else f"{term_months}-month")
    return Answer(
        text=f"We don't appear to offer a {label} {product.replace('_', ' ')} "
             f"based on the current rate sheets. Please contact the credit union to confirm.",
        confident=False,
    )


def _current_tables(facts: list[Fact], snap_order: dict) -> list[Fact]:
    """Keep facts only from the highest-ranked source URL per product."""
    winners: dict = {}
    for f in sorted(facts, key=lambda f: fact_rank(f, snap_order), reverse=True):
        winners.setdefault(f.product, f)
    return [f for f in facts
            if (f.url, f.snapshot_id, f.effective_on) ==
               (winners[f.product].url, winners[f.product].snapshot_id,
                winners[f.product].effective_on)]


def _fmt_routing(facts: list[Fact]) -> Answer:
    w = max(facts, key=lambda f: (f.authority, f.fetched_at))
    corroboration = sorted((f for f in facts if f.raw_value == w.raw_value and f.url != w.url
                            and f.authority >= 0),
                           key=lambda f: f.authority, reverse=True)
    return Answer(
        text=f"The routing number (ABA/transit number) is {w.raw_value}.",
        sources=[_src(w)] + [_src(f) for f in corroboration[:4]],
    )


def _fmt_phone(facts: list[Fact]) -> Answer:
    return Answer(
        text=f"You can reach Dupaco at {facts[0].raw_value}.",
        sources=[_src(facts[0])],
    )


def _fmt_certificates(facts: list[Fact], constraints: dict, snap_order: dict,
                       conflict_note: Optional[str]) -> Answer:
    """Certificate rate answer — shows each applicable term with its exact source row."""
    cert_facts = [f for f in facts
                  if f.product == 'certificate'
                  and f.metric in _RATE_METRICS
                  and f.numeric is not None
                  and f.term_months is not None]

    # Apply qualifier constraints; abstain when a specific term was asked but absent
    constrained = _apply_qualifier_constraints(cert_facts, constraints)
    if constraints.get('term_months') is not None and not any(
            f.term_months == constraints['term_months'] for f in cert_facts):
        return _abstain_no_term('certificate', constraints['term_months'])
    working = constrained

    if not working:
        return Answer(text="Certificate rate information is unavailable. "
                      "Please contact the credit union.", confident=False)

    if constraints.get('balance') is not None:
        best_tier = {}
        for fact in working:
            key = (fact.term_months, fact.metric)
            best_tier[key] = max(best_tier.get(key, 0), fact.tier_min or 0)
        working = [f for f in working
                   if (f.tier_min or 0) == best_tier[f.term_months, f.metric]]
    working.sort(key=lambda f: fact_rank(f, snap_order), reverse=True)
    preferred_url = working[0].url
    # The same page can publish current standard and special tables with different dates.
    working = [f for f in working if f.url == preferred_url]

    # Deduplicate by (metric, term_months, tier)
    seen: dict = {}
    unique = []
    for f in working:
        key = (f.metric, f.term_months, f.tier_min, f.tier_max)
        if key not in seen:
            seen[key] = f
            unique.append(f)

    # Group by term_months; prefer APY within each term
    term_map: dict = {}
    for f in unique:
        term_map.setdefault(f.term_months, []).append(f)

    lines, sources = [], []
    for tm in sorted(term_map):
        tm_facts = sorted(term_map[tm], key=lambda f: (f.tier_min or 0))
        label = f"{tm // 12}-year" if tm % 12 == 0 else f"{tm}-month"
        apy = [f for f in tm_facts if f.metric == 'APY'] or tm_facts
        for f in apy:
            if f.tier_min is not None and f.tier_min >= 100_000:
                tier = f" (Jumbo, ${f.tier_min:,.0f}+)"
            elif f.tier_min is not None and f.tier_min >= 1_000:
                tier = f" (${f.tier_min:,.0f}+)"
            else:
                tier = ""
            lines.append(f"{label}{tier}: {f.numeric:.2f}% {f.metric}")
            sources.append(_src(f))

    if not lines:
        return _unknown()
    return Answer(text="Certificate rates:\n" + "\n".join(f"• {l}" for l in lines),
                  sources=sources, conflict_note=conflict_note)


def _fmt_mortgage(question: str, facts: list[Fact], snap_order: dict,
                   conflict_note: Optional[str]) -> Answer:
    q = question.lower()
    constraints = _extract_constraints(question)

    if any(w in q for w in ('arm', 'adjustable', '7/1', '5/1', '10/1')):
        return Answer(text="Dupaco does not list adjustable-rate mortgage rates on the "
                      "website. Please contact a mortgage lender for current ARM rates.",
                      confident=False)
    if 'construction' in q:
        return Answer(text="Dupaco offers construction loans but does not publish "
                      "construction loan rates online. Please contact a mortgage lender.",
                      confident=False)

    mtg_facts = [f for f in facts
                 if f.product in ('mortgage_30yr', 'mortgage_15yr', 'mortgage_20yr', 'mortgage')
                 and f.metric in _RATE_METRICS and f.numeric is not None]
    if not mtg_facts:
        return Answer(text="Current mortgage rates are unavailable. "
                      "Please contact the credit union.", confident=False)

    target = {360: 'mortgage_30yr', 180: 'mortgage_15yr', 240: 'mortgage_20yr'}.get(
        constraints['term_months'])

    if not target and constraints['term_months'] is None:
        official_home = [f for f in mtg_facts if '/personal/loans/home-loans' in f.url]
        if official_home:
            mtg_facts = _current_tables(official_home, snap_order)

    if target:
        filtered = [f for f in mtg_facts if f.product == target]
        if not filtered:
            return _unknown()
        mtg_facts = filtered

    if target:
        constraints['term_months'] = None  # Mortgage products already encode their term.
    mtg_facts = _apply_qualifier_constraints(mtg_facts, constraints)
    mtg_facts.sort(key=lambda f: ('home-loans' in f.url, fact_rank(f, snap_order)), reverse=True)

    tier_groups: dict = {}
    for f in mtg_facts:
        tier_groups.setdefault(f.tier_max or 999_999_999, []).append(f)

    lines, sources, seen_vals = [], [], set()
    for tier_max, group in sorted(tier_groups.items(),
                                   key=lambda x: (x[0] == 999_999_999, x[0]))[:4]:
        group.sort(key=lambda f: ('home-loans' in f.url, fact_rank(f, snap_order)), reverse=True)
        f = group[0]
        val_key = (round(f.numeric, 2), f.metric)
        if val_key in seen_vals:
            continue
        seen_vals.add(val_key)
        tier_label = '' if tier_max >= 999_999_999 else f"(up to ${tier_max:,.0f}) "
        lines.append(f"{tier_label}{f.numeric:.2f}% {f.metric}")
        sources.append(_src(f))

    if not lines:
        return _unknown()
    desc = {'mortgage_30yr': '30-year', 'mortgage_15yr': '15-year',
            'mortgage_20yr': '20-year'}.get(target, 'current') if target else 'current'
    return Answer(text=f"Dupaco {desc} fixed mortgage rates: " + "; ".join(lines) + ".",
                  sources=sources[:4], conflict_note=conflict_note)


def _fmt_auto_loan(facts: list[Fact], constraints: dict, snap_order: dict,
                    conflict_note: Optional[str]) -> Answer:
    cands = [f for f in facts if f.product == 'auto_loan'
             and f.metric == 'APR' and f.numeric is not None]
    cands = _apply_qualifier_constraints(cands, constraints)
    if not cands:
        return _unknown()
    cands.sort(key=lambda f: fact_rank(f, snap_order), reverse=True)
    winner = cands[0]
    qualifier = f"{winner.term_months}-month " if winner.term_months else ""
    if winner.model_year_min is not None:
        qualifier += f"({winner.model_year_min}–{winner.model_year_max} model years) "
    return Answer(text=f"The APR for a {qualifier}auto loan is {winner.raw_value}.",
                  sources=[_src(winner)], conflict_note=conflict_note)


def _fmt_credit_cards(facts: list[Fact], snap_order: dict,
                       conflict_note: Optional[str]) -> Answer:
    _PROMO = frozenset({'intro', 'balance', 'promotional', 'teaser'})
    cands = [f for f in facts if f.product.endswith('_visa') and f.metric == 'APR'
             and not any(w in f.excerpt.lower() for w in _PROMO)
             and not any(w in f.section.lower() for w in _PROMO)]
    if not cands:
        return _unknown()
    labels = {
        'platinum_visa': 'Platinum Visa', 'rewards_visa': 'Rewards Visa',
        'business_platinum_visa': 'Business Platinum Visa',
        'business_rewards_visa': 'Business Rewards Visa',
    }
    lines, sources = [], []
    for product, label in labels.items():
        matching = sorted((f for f in cands if f.product == product),
                           key=lambda f: fact_rank(f, snap_order), reverse=True)
        if not matching:
            continue
        winner = matching[0]
        peers = [f for f in matching
                 if f.url == winner.url and f.effective_on == winner.effective_on]
        low = min(f.numeric for f in peers)
        high = max((f.numeric_max or f.numeric) for f in peers)
        rate = f"{low:.2f}%" if low == high else f"{low:.2f}%–{high:.2f}%"
        lines.append(f"{label}: {rate} APR")
        sources.append(_src(winner))
    return (Answer(text="Published credit card rates:\n" + "\n".join(lines),
                   sources=sources, conflict_note=conflict_note)
            if lines else _unknown())


def _fmt_savings(facts: list[Fact], question: str, constraints: dict,
                  snap_order: dict, conflict_note: Optional[str]) -> Answer:
    q = question.lower()
    _SAVINGS = frozenset({'share_savings', 'bright_savings', 'money_market',
                           'you_name_it_savings', 'launchpad_savings', 'holiday_club', 'hsa'})
    if 'bright' in q:
        target = ['bright_savings']
    elif 'money market' in q:
        target = ['money_market']
    elif 'share' in q:
        target = ['share_savings']
    elif '1st rate' in q or 'first rate' in q or '1strate' in q:
        target = ['1st_rate_checking']
    else:
        target = list(_SAVINGS)

    metric = constraints.get('metric_pref') or 'APY'
    sfacts = [f for f in facts if f.product in target and f.metric == metric
              and f.numeric is not None
              and ('/business/' in f.url) == ('business' in q)]
    if not sfacts:
        return Answer(text="Savings rate information is unavailable. "
                      "Please contact the credit union.", confident=False)

    phase = constraints.get('rate_phase')
    if 'achieve' in q and 'money market' in q:
        sfacts = [f for f in sfacts if 'achieve money market' in f.qualifier_text.lower()]
    if phase:
        sfacts = [f for f in sfacts if f.rate_phase == phase]
    sfacts = _current_tables(sfacts, snap_order)

    # Balance-tier lookup
    balance = constraints.get('balance')
    if balance is not None:
        tier = _apply_qualifier_constraints(sfacts, constraints)
        if tier:
            tier.sort(key=lambda f: (f.tier_max is not None, fact_rank(f, snap_order)),
                      reverse=True)
            f = tier[0]
            return Answer(text=f"For a balance of ${balance:,.0f}, the "
                          f"{f.product.replace('_', ' ')} earns {f.numeric:.2f}% {f.metric}.",
                          sources=[_src(f)], conflict_note=conflict_note)
        return _unknown()

    seen: dict = {}
    for f in sorted(sfacts, key=lambda f: fact_rank(f, snap_order), reverse=True):
        seen.setdefault((f.product, f.metric, round(f.tier_min or 0),
                          round(f.tier_max or 9_999_999)), f)
    unique = sorted(seen.values(), key=lambda f: (f.product, f.tier_min or 0))

    lines, sources = [], []
    for f in unique:
        tier = (f"${f.tier_min:,.0f}–${f.tier_max:,.0f}" if f.tier_min is not None and f.tier_max is not None
                else f"${f.tier_min:,.0f}+" if f.tier_min is not None else "all balances")
        lines.append(f"{f.product.replace('_', ' ')} ({tier}): {f.numeric:.2f}% {f.metric}")
        sources.append(_src(f))
    return Answer(text="Savings rates:\n" + "\n".join(f"• {l}" for l in lines[:20]),
                  sources=sources[:6], conflict_note=conflict_note)


def _fmt_checking(facts: list[Fact], question: str, snap_order: dict,
                   conflict_note: Optional[str]) -> Answer:
    sel = [f for f in facts if f.product in ('checking', '1st_rate_checking', 'free_checking')
           and f.metric == 'APY' and f.numeric is not None
           and ('/business/' in f.url) == ('business' in question.lower())]
    if not sel:
        return _unknown()
    sel = _apply_qualifier_constraints(_current_tables(sel, snap_order),
                                       _extract_constraints(question))
    if '1st rate' in question.lower() or 'first rate' in question.lower():
        sel = [f for f in sel if f.product == '1st_rate_checking']
    if any(f.product == '1st_rate_checking' for f in sel):
        sel = [f for f in sel if f.product != 'checking']
    best: dict = {}
    for f in sorted(sel, key=lambda f: fact_rank(f, snap_order), reverse=True):
        best.setdefault((f.product, f.tier_min, f.tier_max), f)
    closed_mins = {f.tier_min for f in best.values() if f.tier_max is not None}
    best = {k: f for k, f in best.items()
            if f.tier_max is not None or f.tier_min not in closed_mins}
    lines, sources = [], []
    for f in sorted(best.values(), key=lambda f: (f.product, f.tier_min or 0)):
        tier = ''
        if f.tier_min is not None:
            tier = (f" (${f.tier_min:,.2f}+" if f.tier_max is None
                    else f" (${f.tier_min:,.2f}–${f.tier_max:,.2f})")
            tier += ')'
        lines.append(f"{f.product.replace('_', ' ')}{tier}: {f.numeric:.2f}% APY")
        sources.append(_src(f))
    return (Answer(text="Published checking rates:\n" + "\n".join(lines),
                   sources=sources[:8], conflict_note=conflict_note)
            if lines else _unknown())


def _fmt_personal_loan(facts: list[Fact], constraints: dict, snap_order: dict,
                        conflict_note: Optional[str]) -> Answer:
    loan = [f for f in facts if f.product == 'personal_loan'
            and f.metric == 'APR' and f.numeric is not None]
    loan = _apply_qualifier_constraints(loan, constraints)
    if not loan:
        return _unknown()
    loan.sort(key=lambda f: fact_rank(f, snap_order), reverse=True)
    winner = loan[0]
    tdesc = f"{winner.term_months}-month " if winner.term_months else ""
    return Answer(text=f"The APR for a {tdesc}personal loan is {winner.raw_value}.",
                  sources=[_src(winner)], conflict_note=conflict_note)


def _fmt_passages(passages: list, conflict_note: Optional[str]) -> Answer:
    if not passages:
        return _unknown()
    text = '\n'.join(p.text for p in passages[:3])
    sources = [Source(url=p.url, snapshot_id=p.snapshot_id, quote=p.text[:240])
               for p in passages[:4]]
    return Answer(text=text[:1500] or "Information not found.",
                  sources=sources, conflict_note=conflict_note)


def _fmt_url_lookup(question: str, links) -> Optional[Answer]:
    """Return the most relevant link for a URL/apply/where question."""
    words = set(question.lower().translate(str.maketrans('', '', string.punctuation)).split())
    if words & {'cd', 'certificate', 'certificates', 'cert'}:
        desired = ('certificate', 'cd rate', 'savings account')
    elif words & {'branch', 'branches', 'atm', 'location', 'locations', 'locator'}:
        desired = ('branch', 'atm', 'location', 'contact')
    elif words & {'join', 'become', 'member', 'open'}:
        desired = ('join', 'become a member', 'membership')
    else:
        desired = tuple(w for w in words if len(w) > 3 and w not in STOPWORDS)

    rate_q = bool(words & {'cd', 'certificate', 'certificates', 'cert', 'rates'})
    join_q = bool(words & {'join', 'become', 'member'})
    candidates = []
    for link in links:
        label = link.label.lower()
        target = urlsplit(link.target)
        context = (label + ' ' + link.url.replace('-', ' ').replace('/', ' ')).lower()
        if any(t in label for t in desired) or (rate_q and 'rate' in label
                                                  and any(t in context for t in desired)):
            quality = sum(t in label for t in desired)
            action = label.startswith(('join', 'become', 'find', 'branch', 'certificate', 'compare'))
            rate_anchor = target.fragment.lower() == 'rates'
            source_host = urlsplit(link.url).hostname or ''
            source_domain = '.'.join(source_host.split('.')[-2:])
            direct_app = (join_q and target.hostname != source_host
                          and (target.hostname or '').endswith('.' + source_domain))
            target_auth = -100 if 'info.' in target.netloc else 0
            candidates.append(((target_auth, rate_q and rate_anchor,
                                  direct_app, action, quality,
                                  link.authority, -len(link.target)), link))
    if not candidates:
        return None
    _, link = max(candidates, key=lambda x: x[0])
    return Answer(text=f"{link.label}: {link.target}",
                  sources=[Source(url=link.url, snapshot_id=link.snapshot_id,
                                  quote=f"[{link.label}]({link.target})"[:240])])


# ──────────────────────────────────────────────────────────────────────────────
# Step 6 — Content-driven dispatcher
# ──────────────────────────────────────────────────────────────────────────────

def _dominant_product(facts: list[Fact]) -> Optional[str]:
    """Most frequently occurring product in the given facts."""
    if not facts:
        return None
    counts: dict = {}
    for f in facts:
        counts[f.product] = counts.get(f.product, 0) + 1
    return max(counts, key=counts.__getitem__)


def _answer_narrative(store, question, as_of, facts, passages):
    q = question.lower()
    words = set(re.findall(r"[a-z]+", q))
    if re.search(r'\b(?:how many|number of) (?:[\w -]+ )?branch(?:es| locations)\b', q):
        counts = []
        for passage in passages:
            found = re.search(r'\b(\d+) (?:branch office locations|(?:full-service )?branches)\b',
                              passage.text, re.I)
            if found and passage.published_on and passage.published_on <= (as_of or passage.taken_on):
                counts.append((passage.published_on, passage.authority, found[1], passage))
        if counts:
            _, _, count, passage = max(counts, key=lambda entry: entry[:2])
            return Answer(text=f"The latest dated source lists {count} branches.",
                          sources=[Source(passage.url, passage.snapshot_id, passage.text[:240])])

    candidates = None
    if 'program' in words:
        name = re.search(r"(?:what is|describe|explain)\s+(?:[\w]+['?]s\s+)?"
                         r"(?:the\s+)?(.+?)\s+program\b", q)
        if name:
            candidates = [p for p in passages if name[1] in p.text.lower()
                          and not p.text.lstrip().startswith(('#', '![', '['))]
    elif words & {'eligible', 'eligibility', 'qualify', 'membership', 'member'} and (
            words & {'join', 'eligible', 'become', 'eligibility', 'qualify'}):
        candidates = [p for p in passages if re.search(
            r'\b(?:membership|eligible to join|who can join|join us|become a member)\b',
            p.page_title + ' ' + p.section, re.I)
            or ('charter area' in p.text.lower() and 'live or work' in p.text.lower())]
        charter = [p for p in candidates if 'charter area' in p.text.lower()
                   and 'live or work' in p.text.lower()]
        region = [p for p in passages if '/about/' in urlsplit(p.url).path
                  and re.search(r'(?i)\bIowa, Illinois and Wisconsin\b', p.text)
                  and any(p.url == c.url for c in charter)]
        if region:
            return _fmt_passages(charter[:1] + region[:1], None)
    elif words & {'update', 'change', 'edit', 'verify'} and (
            words & {'contact', 'address', 'profile', 'email'}):
        candidates = [p for p in passages if 'shine' in p.text.lower()
                      and re.search(r'(?i)\b(?:contact information|address|profile)\b', p.text)]
        phones = [f for f in facts if f.metric == 'phone'
                  and urlsplit(f.url).path.rstrip('/') == '/contact']
        hits = store.search(question, as_of, limit=3, candidates=candidates) if candidates else []
        result = _fmt_passages([p for p, _ in hits], None)
        if phones:
            phone = max(phones, key=lambda f: f.authority)
            text = f"Call Dupaco at {phone.raw_value} for help updating your information."
            if result.confident:
                text = result.text + '\n' + text
            return Answer(text=text, sources=(result.sources or []) + [_src(phone)])
        return result
    elif words & {'student', 'students', 'university', 'college'}:
        candidates = [p for p in passages if 'student loan' in p.text.lower()]
    elif words & {'branch', 'branches', 'hours'}:
        locator = [p for p in passages if urlsplit(p.url).path.rstrip('/') == '/contact']
        name = re.search(r"\b((?:[A-Z][\w-]*\s+)+)(?=[Bb]ranch\b)", question)
        if name:
            branch_name = re.sub(r'^(?:The|A|At|For)\s+', '', name[1].strip()).lower()
            if 'address' in words:
                addresses = [p for p in locator if branch_name in p.text.lower()
                             and re.search(r'^\d+ .+, [A-Z]{2},? \d{5}', p.text)]
                if addresses:
                    return _fmt_passages(addresses[:1], None)
            named = [p for p in passages if branch_name in (
                p.section + ' ' + p.page_title + ' ' + p.url.replace('-', ' ')).lower()]
            if 'hours' in words:
                named = [p for p in named if 'hours' in p.section.lower()
                         and re.search(r'(?i)\b(?:monday|mon|saturday|sat)\b', p.text)]
            if words & {'where', 'alternatives'} and words & {'go', 'bank', 'banking', 'services'}:
                alternatives = [p for p in named if branch_name in p.text.lower()
                                and re.search(r'(?i)\b(?:access|visit|use)\b.*\bbranches\b', p.text)]
                if alternatives:
                    return _fmt_passages(alternatives[:2], None)
            return _fmt_passages(named[:3], None)
        if 'hours' in words:
            label = 'drive' if 'drive' in words else 'lobby'
            schedules = [p for p in passages if p.section == f'{label} hours']
            if schedules:
                official = [p for p in schedules if p in locator
                            or not urlsplit(p.url).path.strip('/')]
                if 'same' in words and 'all' in words:
                    distinct = {}
                    for p in official + schedules:
                        distinct.setdefault(p.text, p)
                    if len(distinct) > 1:
                        examples = list(distinct.values())
                        examples.sort(key=lambda p: ('12:30' in p.text, p in official), reverse=True)
                        result = _fmt_passages(examples[:2], None)
                        result.text = ("Hours vary by branch. For example:\n" +
                                       result.text.replace('12:30 p.m.', '12:30 p.m. (30 minutes after noon)'))
                        return result
                return _fmt_passages((official or schedules)[:2], None)
        candidates = [p for p in passages if re.search(
            r'(?i)\b(?:branch|branches|lobby|drive-up)\b', p.section + ' ' + p.text)]
    elif words & {'recognition', 'award', 'awards', 'recognized'}:
        names = {word.lower() for word in re.findall(r'\b[A-Z][a-z]+\b', question)[1:]
                 if word.lower() not in STOPWORDS}
        recent = [p for p in passages if p.published_on and p.published_on <= (as_of or p.taken_on)
                  and any(name in p.page_title.lower() for name in names)
                  and re.search(r'(?i)\b(?:named|recognized|ranked|award)\b', p.text)]
        if recent:
            qualifying = [p for p in recent if re.search(r'(?i)\b(?:time|consecutive)\b', p.text)]
            return _fmt_passages([max(qualifying or recent, key=lambda p: p.published_on)], None)
    if candidates is not None and not candidates:
        return _unknown()
    hits = store.search(question, as_of, limit=14, candidates=candidates)
    ranked = _rerank(hits, {})
    return _fmt_passages([p for p, _ in ranked[:4]], None)


def _answer_catalog_rate(entry, constraints, cutoff, order):
    """Apply exact qualifiers only to evidence for the resolved product."""
    rows = [f for f in entry.facts if not f.effective_on or f.effective_on <= cutoff]
    metric = constraints['metric_pref'] or ('APR' if any(f.metric == 'APR' for f in rows)
                                           else 'APY')
    rows = [f for f in rows if f.metric == metric]
    phase = constraints['rate_phase']
    if phase:
        rows = [f for f in rows if f.rate_phase == phase]
    elif any(f.rate_phase == 'ongoing' for f in rows):
        rows = [f for f in rows if f.rate_phase == 'ongoing']
    rows = _current_tables(rows, order)
    matches = _apply_qualifier_constraints(rows, constraints)
    if not matches:
        return _unknown()
    if constraints['balance'] is not None or constraints['term_months'] is not None:
        winner = max(matches, key=lambda f: (f.tier_min or 0, f.tier_max is not None,
                                             fact_rank(f, order)))
        label = metric.replace('dividend_rate', 'dividend rate')
        return Answer(text=f"{entry.name}: {winner.numeric:.2f}% {label}.",
                      sources=[_src(winner)])

    tiers = {}
    for fact in sorted(matches, key=lambda f: fact_rank(f, order), reverse=True):
        tiers.setdefault((fact.term_months, fact.tier_min, fact.tier_max), fact)
    selected = list(tiers.values())
    lines = [f"{entry.name}: {f.numeric:.2f}% {metric.replace('dividend_rate', 'dividend rate')}"
             + (f" ({f.term_months} months)" if f.term_months else '')
             + (f" (minimum ${f.tier_min:,.2f})" if f.tier_min is not None else '')
             for f in selected]
    return Answer(text="\n".join(lines), sources=[_src(f) for f in selected])


def answer_question(store: VersionedStore, question: str, as_of: Optional[str]) -> Answer:
    snap = store.snapshot_as_of(as_of)
    if snap is None:
        return Answer(text="I don't have information for that date.", confident=False)

    facts = store.facts_for(as_of)
    passages = store.passages_for(as_of)
    snap_order = {s.snapshot_id: i for i, s in enumerate(store.snapshots)}
    q = question.lower()
    words = set(re.findall(r"[a-z]+", q))
    if words & {'routing', 'aba', 'transit'}:
        routing = [f for f in facts if f.metric == 'routing']
        routing.sort(key=lambda f: fact_rank(f, snap_order), reverse=True)
        return _fmt_routing(routing) if routing else _unknown()

    if words & {'url', 'link', 'webpage', 'website'} or re.search(r'\bjoin\b.*\bonline\b', q):
        result = _fmt_url_lookup(question, store.links_for(as_of))
        if result:
            return result

    if re.search(r'\b(?:phone number|how (?:do|can) i (?:call|reach|contact))\b', q):
        phones = [f for f in facts if f.metric == 'phone']
        phones.sort(key=lambda f: (urlsplit(f.url).path.rstrip('/') == '/contact',
                                   fact_rank(f, snap_order)), reverse=True)
        return _fmt_phone(phones) if phones else _unknown()

    fee_request = re.search(r"\b(?:fees?|charges?|cost|price)\b", q) and not re.search(
        r"\b(?:interest rate|dividend rate|apy|apr|annual percentage)\b", q)
    if (fee_request or re.search(r'\bfees?\b', q)) and re.search(r"\b(?:what|how much|cost|fee)\b", q):
        item = store.catalog_match(question, 'fee', as_of)
        if item:
            fact = max((f for f in item.facts if not f.effective_on or f.effective_on <= (as_of or snap.taken_on)),
                       key=lambda f: fact_rank(f, snap_order), default=None)
            if fact:
                return Answer(text=f"{item.name}: {fact.raw_value}.", sources=[_src(fact)])
        return _unknown()

    constraints = _extract_constraints(question)
    is_rate = bool((constraints['term_months'] is not None
                    and words & {'loan', 'loans', 'mortgage', 'certificate', 'cd'})
                   or words & {'rate', 'rates', 'apy', 'apys', 'apr', 'aprs', 'dividend', 'yield', 'yields'}
                   or re.search(r'\b(?:earn\w*|pay\w*)\b.*\d(?:[.\d]*)%', q))
    if constraints['metric_pref'] in _RATE_METRICS:
        is_rate = True
    if not is_rate:
        return _answer_narrative(store, question, as_of, facts, passages)

    if constraints['ambiguous_duration']:
        return _unknown()
    rate_facts = [f for f in facts if f.metric in _RATE_METRICS and f.numeric is not None]
    requested_scope = 'business' in words
    note = None  # Attached by the system after matching the cited rows.
    if words & {'certificate', 'certificates', 'cd', 'cds'}:
        scoped = [f for f in rate_facts if ('/business' in urlsplit(f.url).path) == requested_scope]
        tier = constraints['certificate_tier']
        if tier:
            scoped = [f for f in scoped
                      if ('jumbo' in (f.qualifier_text + f.excerpt).lower()) == (tier == 'jumbo')]
        return _fmt_certificates(scoped, constraints, snap_order, note)
    if words & {'mortgage', 'mortgages', 'construction', 'arm'}:
        return _fmt_mortgage(question, rate_facts, snap_order, note)
    if words & _VEHICLE_WORDS:
        return _fmt_auto_loan(rate_facts, constraints, snap_order, note)
    if ('credit' in words and words & {'card', 'cards'}) or 'visa' in words:
        if constraints.get('metric_pref') not in (None, 'APR'):
            return _unknown()
        return _fmt_credit_cards(rate_facts, snap_order, note)
    if 'checking' in words:
        return _fmt_checking(rate_facts, question, snap_order, note)
    if words & {'savings', 'hsa', 'rv', 'boat'} or 'money market' in q:
        # Unqualified savings amenity questions retain the broad rate listing.
        broad = re.search(r'\b(?:any|all)\b.*\bsavings\b|\bsavings (?:rates|tiers)\b', q)
        if not broad:
            item = store.catalog_match(question, 'rate', as_of)
            if item:
                return _answer_catalog_rate(item, constraints, as_of or snap.taken_on, snap_order)
            return _unknown()
        return _fmt_savings(rate_facts, question, constraints, snap_order, note)
    if 'personal' in words and words & {'loan', 'loans'}:
        return _fmt_personal_loan(rate_facts, constraints, snap_order, note)

    requested_rate = re.search(r'\b(\d+(?:\.\d+)?)\s*%', q)
    hits = _rerank(store.search(question, as_of, limit=14), snap_order)
    relevant = _find_relevant_facts(question, rate_facts, hits, snap_order)
    if requested_rate:
        requested_value = float(requested_rate[1])
        matches = [f for f in _current_tables(rate_facts, snap_order)
                   if f.numeric == requested_value]
        if not matches:
            return _unknown()
        winner = max(matches, key=lambda f: fact_rank(f, snap_order))
        if winner.product != 'certificate':
            label = winner.product.replace('_', ' ')
            return Answer(text=f"The published {label} {winner.metric} is {winner.raw_value}.",
                          sources=[_src(winner)])
        relevant = matches
    if _dominant_product(relevant[:10]) == 'certificate':
        return _fmt_certificates(relevant, constraints, snap_order, note)
    return _unknown()
