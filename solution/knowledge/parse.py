"""
Ingestion: metadata extraction + semantic chunking.

Each page is split into:
  - Fact objects  — structured numeric data from tables (rates, fees, routing, phones)
  - Passage objects — prose and schedule chunks used for semantic + keyword retrieval

Product/metric classification uses URL path inspection and section-header string
lookups — no regex dispatch chains.  Numeric data extraction (PCT_RE, DOLLAR_RE,
etc.) still uses regex because those are precise, well-defined patterns.
"""
from __future__ import annotations
import re
from .models import Fact, Passage, Link
from .authority import url_authority
from .dates import table_dates, effective_date, read_date
from markdown_it import MarkdownIt
from urllib.parse import urljoin, urlsplit

# ── Numeric data extractors (kept as regex — precise patterns, not dispatch) ──
PCT_RE      = re.compile(r'(\d+\.?\d*)\s*%')
DOLLAR_RE   = re.compile(r'\$\s*([\d,]+(?:\.\d+)?)')
TERM_MO_RE  = re.compile(r'(\d+)\s*[-–]?\s*month', re.I)
TERM_YR_RE  = re.compile(r'(\d+)\s*[-–]?\s*year', re.I)
MODEL_YR_RE = re.compile(r'\b(20\d\d)\s*[-–]\s*(20\d\d|\d{2})\b')
ROUTING_RE  = re.compile(r'\b(\d{9})\b')
PHONE_RE    = re.compile(r'\b(800-\d{3}-\d{4}|\d{3}-\d{3}-\d{4})\b')

STOPWORDS = frozenset({
    'a','an','the','is','it','in','of','to','and','or','for','with','on',
    'at','by','from','this','that','are','was','be','as','we','you','your',
    'our','can','will','may','its','my','have','has','do','not','if','how',
    'what','which','who','when','where','i','me','us','please','about',
    'more','than','up','so','no','any','all','just','get','use','see','open',
})


# ── Metadata extraction: metric classification (no regex) ────────────────────

def _classify_metric(header: str):
    """Return metric name from a table column header, or None if not a rate column."""
    h = header.strip().lower()
    # strip trailing footnote digit(s)
    while h and h[-1].isdigit():
        h = h[:-1]
    h = h.strip()
    # word-boundary check without regex: pad with spaces
    h_padded = f' {h} '
    if ' apr ' in h_padded or '(apr)' in h or 'annual percentage rate' in h:
        return 'APR'
    if re.search(r'\bapy\b', h) or 'annual percentage yield' in h:
        return 'APY'
    if 'dividend' in h:
        return 'dividend_rate'
    if 'rate' in h and 'apr' not in h and 'apy' not in h and 'dividend' not in h:
        return 'rate'
    return None


# ── Metadata extraction: product classification (URL/section, no regex chains) ─

# Explicit product names that appear literally in table row text.
_ROW_NAME_MAP = [
    ('business platinum visa', 'business_platinum_visa'),
    ('business rewards visa',  'business_rewards_visa'),
    ('platinum visa',          'platinum_visa'),
    ('rewards visa',           'rewards_visa'),
    ('share savings',          'share_savings'),
    ('bright savings',         'bright_savings'),
    ('1st rate checking',      '1st_rate_checking'),
    ('free checking',          'free_checking'),
    ('you name it',            'you_name_it_savings'),
    ('high-yield savings',     'high_yield_savings'),
    ('money market',           'money_market'),
    ('health savings',         'hsa'),
    ('holiday club',           'holiday_club'),
    ('launchpad',              'launchpad_savings'),
    ('personal loan',          'personal_loan'),
    ('signature loan',         'personal_loan'),
    ('home equity',            'home_equity'),
    ('certificate',            'certificate'),
]


def _classify_product(url: str, section: str, context: str, row_text: str, title: str) -> str:
    """Classify a table row's product using row text, URL path, and section header.

    Priority: explicit name in row text > URL path > section > combined fallback.
    """
    row_low = row_text.lower()
    for marker, product in _ROW_NAME_MAP:
        if marker in row_low:
            return product

    if 'boat' in section.lower() and re.search(r'\brv\b', section, re.I):
        return 'boat_rv_loan'

    u = url.lower()
    sec = section.lower()
    local = row_low + ' ' + sec
    is_biz = '/business/' in u or 'business' in local

    # ── URL path inspection ──────────────────────────────────────────────
    if 'certificates' in u or 'certificates-iras' in u:
        return 'certificate'

    if 'auto-motorcycle' in u or ('auto' in u and 'loan' in u):
        return 'auto_loan'

    if 'home-loans' in u or 'home-loan' in u:
        if '30' in local:
            return 'mortgage_30yr'
        if '15' in local:
            return 'mortgage_15yr'
        if '20' in local:
            return 'mortgage_20yr'
        return 'mortgage'

    if 'credit-card' in u or 'credit-cards' in u:
        prefix = 'business_' if is_biz else ''
        if 'platinum' in local:
            return f'{prefix}platinum_visa'
        if 'rewards' in local:
            return f'{prefix}rewards_visa'
        return f'{prefix}platinum_visa'

    if 'checking-account' in u or ('checking' in u and 'savings' not in u):
        if '1st rate' in local or '1st-rate' in local or '1strate' in local:
            return '1st_rate_checking'
        if 'free' in local:
            return 'free_checking'
        return 'checking'

    if 'personal-loan' in u or 'personal-loans' in u:
        return 'personal_loan'

    if 'home-equity' in u:
        return 'home_equity'

    if 'heloc' in u:
        return 'heloc'

    if 'savings' in u:
        if 'money-market' in u or 'money market' in local:
            return 'money_market'
        if 'bright' in local:
            return 'bright_savings'
        if 'switch-and-earn' in u:
            return '1st_rate_checking'
        return 'share_savings'

    if 'cash-management' in u:
        return 'money_market'

    # ── Section header fallback ──────────────────────────────────────────
    all_text = local + ' ' + u + ' ' + context.lower() + ' ' + title.lower()

    if 'certificate' in all_text:
        return 'certificate'
    if 'money market' in all_text:
        return 'money_market'
    if '30-year' in all_text or '30 year' in all_text:
        return 'mortgage_30yr'
    if '15-year' in all_text or '15 year' in all_text:
        return 'mortgage_15yr'
    if '20-year' in all_text or '20 year' in all_text:
        return 'mortgage_20yr'
    if 'mortgage' in all_text or 'home loan' in all_text:
        return 'mortgage'
    if 'auto' in all_text and ('loan' in all_text or 'rate' in all_text):
        return 'auto_loan'
    if 'personal loan' in all_text or 'signature loan' in all_text:
        return 'personal_loan'
    if 'home equity' in all_text or 'heloc' in all_text:
        return 'home_equity'
    if 'visa' in local:
        prefix = 'business_' if is_biz else ''
        if 'platinum' in local:
            return f'{prefix}platinum_visa'
        if 'rewards' in local:
            return f'{prefix}rewards_visa'
    if 'checking' in all_text:
        if '1st rate' in all_text or '1st-rate' in all_text:
            return '1st_rate_checking'
        if 'free' in all_text:
            return 'free_checking'
        return 'checking'
    if 'savings' in all_text and 'bright' in all_text:
        return 'bright_savings'
    if 'share savings' in all_text:
        return 'share_savings'

    return 'general'


# ── Structural helpers ───────────────────────────────────────────────────────

def _extract_term_months(text: str):
    t = text.lower()
    m = TERM_MO_RE.search(t)
    if m:
        return int(m.group(1))
    m = TERM_YR_RE.search(t)
    if m:
        yrs = int(m.group(1))
        if 1 <= yrs <= 50:
            return yrs * 12
    return None


def _extract_model_year(text: str):
    m = MODEL_YR_RE.search(text)
    if m:
        yr_min = int(m.group(1))
        s2 = m.group(2)
        yr_max = int(s2) if len(s2) == 4 else int(str(yr_min)[:2] + s2)
        return yr_min, yr_max
    single = re.search(r'\b((?:19|20)\d\d)\s+model year', text, re.I)
    if single:
        year = int(single.group(1))
        return (1900 if 'older' in text.lower() else year), year
    return None, None


def _extract_tier(row_text: str, headers: list, cells: list):
    for i, h in enumerate(headers):
        if 'balance' in h.lower() and 'tier' in h.lower() and i < len(cells):
            c = cells[i]
            m = re.search(r'\$\s*([\d,]+(?:\.\d+)?)\s*[-–]+\s*\$?\s*([\d,]+(?:\.\d+)?)', c)
            if m:
                return float(m.group(1).replace(',', '')), float(m.group(2).replace(',', ''))
            m = re.search(r'\$\s*([\d,]+(?:\.\d+)?)\s*\+', c)
            if m:
                return float(m.group(1).replace(',', '')), None
            m = re.search(r'\$\s*0(?:\.\d+)?\s*[-–]\s*\$?\s*([\d,]+(?:\.\d+)?)', c)
            if m:
                return 0.0, float(m.group(1).replace(',', ''))

    for i, h in enumerate(headers):
        hl = h.lower()
        if 'min' in hl and ('earn' in hl or 'deposit' in hl) and i < len(cells):
            c = cells[i]
            m = DOLLAR_RE.search(c)
            if m:
                v = float(m.group(1).replace(',', ''))
                return v, None

    # Loan-amount tiers can be part of the first cell without a Balance Tier header.
    if headers and 'loan' in headers[0].lower() and cells:
        match = re.fullmatch(r'\$([\d,]+(?:\.\d+)?)(?:\+|[-\u2013]\$?([\d,]+(?:\.\d+)?))',
                             cells[0].strip())
        if match:
            lo, hi = match.groups()
            upper = float(hi.replace(',', '')) if hi else None
            if upper is not None and '.' not in hi:
                upper += 0.99
            return float(lo.replace(',', '')), upper

    m = re.search(r'\$\s*([\d,]+(?:\.\d+)?)\s*or less', row_text, re.I)
    if m:
        return None, float(m.group(1).replace(',', ''))

    m = re.search(r'\$\s*([\d,]+(?:\.\d+)?)\s*[-–]+\s*\$?\s*([\d,]+(?:\.\d+)?)', row_text)
    if m:
        lo = float(m.group(1).replace(',', ''))
        hi = float(m.group(2).replace(',', ''))
        if hi - lo < 2_000_000:
            return lo, hi

    return None, None


def _extract_numeric(cell: str):
    c = re.sub(r'\s*\d+\s*$', '', cell.strip())
    m = PCT_RE.search(c)
    if m:
        v = float(m.group(1))
        return v, f"{v}%", '%'
    m = DOLLAR_RE.search(c)
    if m:
        v = float(m.group(1).replace(',', ''))
        return v, f"${m.group(1)}", '$'
    return None, '', ''


# ── Page parser ──────────────────────────────────────────────────────────────

def parse_page(page, snapshot_id: str, taken_on: str):
    """Return (facts, passages) for a single page.

    Semantic chunking: table rows → structured Facts; prose paragraphs and
    schedule blocks → Passages ready for embedding.
    """
    authority = url_authority(page.url)
    facts: list = []
    passages: list = []

    lines = page.markdown.split('\n')
    stamps = table_dates(lines)
    published_on = next((read_date(line) for line in lines[:15]
                         if not line.startswith(('[', '!', '#')) and read_date(line)), None)

    current_section = ''
    context_lines: list = []
    table_headers: list = []
    in_table = False

    for line_number, line in enumerate(lines):
        stripped = line.strip()

        # ── Section heading ──────────────────────────────────────────────
        if stripped.startswith('#'):
            current_section = stripped.lstrip('#').strip()
            in_table = False
            table_headers = []
            context_lines = []
            continue

        # ── Table row ────────────────────────────────────────────────────
        if stripped.startswith('|') and stripped.count('|') >= 2:
            cells = [c.strip() for c in stripped.strip('|').split('|')]
            if not cells:
                continue

            # Separator row (---)
            if all(all(ch in '-:|' for ch in c) and c for c in cells):
                in_table = True
                continue

            if not in_table:
                table_headers = cells
                continue

            if in_table and table_headers:
                row_text = ' | '.join(cells)
                context_text = next(
                    (l for l in reversed(context_lines)
                     if len(l) < 120 and not l.startswith(('[', '!'))
                     and not effective_date(l)), '')
                product = ('certificate' if table_headers[0].lower() in {'certificate', 'certificates'}
                           else _classify_product(
                               page.url, current_section, context_text, row_text, page.title))
                term_months = _extract_term_months(row_text)
                model_year_min, model_year_max = _extract_model_year(row_text)
                tier_min, tier_max = _extract_tier(row_text, table_headers, cells)

                for col_idx, header in enumerate(table_headers):
                    if col_idx >= len(cells):
                        break
                    metric = _classify_metric(header)
                    if not metric:
                        continue
                    cell_val = cells[col_idx]
                    if cell_val in ('—', '-', 'N/A', 'n/a', ''):
                        continue
                    numeric, raw_value, unit = _extract_numeric(cell_val)
                    if numeric is None:
                        continue

                    facts.append(Fact(
                        metric=metric,
                        raw_value=raw_value,
                        numeric=numeric,
                        unit=unit,
                        product=product,
                        term_months=term_months,
                        tier_min=tier_min,
                        tier_max=tier_max,
                        model_year_min=model_year_min,
                        model_year_max=model_year_max,
                        qualifier_text=row_text[:120],
                        section=current_section,
                        url=page.url,
                        page_title=page.title,
                        excerpt=row_text[:240],
                        snapshot_id=snapshot_id,
                        taken_on=taken_on,
                        fetched_at=page.fetched_at,
                        authority=authority,
                        effective_on=stamps.get(line_number),
                        rate_phase=('ongoing' if 'after promotional period' in header.lower()
                                    else 'introductory' if re.search(
                                        r'(?i)\b(?:introductory|(?:first|1st) \d+ months)\b', header)
                                    else None),
                        numeric_max=max(
                            (float(m.group(1)) for m in PCT_RE.finditer(cell_val)),
                            default=numeric),
                    ))
        else:
            in_table = False
            if stripped:
                context_lines.append(stripped)
                if len(context_lines) > 6:
                    context_lines.pop(0)

                is_link = stripped.startswith('[') or stripped.startswith('!')
                # Semantic chunk: prose paragraphs (longer than a label)
                if len(stripped) > 20 and not is_link:
                    passages.append(Passage(
                        text=stripped[:1500],
                        url=page.url,
                        page_title=page.title,
                        section=current_section,
                        snapshot_id=snapshot_id,
                        taken_on=taken_on,
                        authority=authority,
                        published_on=published_on,
                    ))

                # Explicit prose rate labels are used on some certificate pages.
                certificate_rate = re.match(
                    r'(\d+[- ](?:month|year)) (?:share )?certificate (APY|dividend rate)'
                    r'\s*:\s*(\d+(?:\.\d+)?)%', stripped, re.I)
                if certificate_rate:
                    term, label, value = certificate_rate.groups()
                    facts.append(Fact(
                        metric='APY' if label.lower() == 'apy' else 'dividend_rate',
                        raw_value=f'{value}%', numeric=float(value), unit='%',
                        product='certificate', term_months=_extract_term_months(term),
                        tier_min=None, tier_max=None, model_year_min=None, model_year_max=None,
                        qualifier_text=term, section=current_section, url=page.url,
                        page_title=page.title, excerpt=stripped[:240], snapshot_id=snapshot_id,
                        taken_on=taken_on, fetched_at=page.fetched_at, authority=authority,
                        effective_on=effective_date(stripped),
                    ))

                # Prose credit-card APR lines (not from promo sections)
                _promo_section = any(w in current_section.lower()
                                     for w in ('intro', 'balance', 'promotional', 'teaser'))
                if (len(stripped) < 350 and 'apr' in stripped.lower()
                        and not _promo_section
                        and not any(w in stripped.lower()
                                    for w in ('intro', 'example', 'margin', 'balance transfer'))):
                    values = [float(m.group(1)) for m in PCT_RE.finditer(stripped)]
                    product = _classify_product(page.url, current_section, '', '', page.title)
                    if values and product.endswith('_visa'):
                        facts.append(Fact(
                            metric='APR',
                            raw_value=f'{min(values):.2f}%',
                            numeric=min(values),
                            unit='%',
                            product=product,
                            term_months=None,
                            tier_min=None,
                            tier_max=None,
                            model_year_min=None,
                            model_year_max=None,
                            qualifier_text=current_section,
                            section=current_section,
                            url=page.url,
                            page_title=page.title,
                            excerpt=stripped[:240],
                            snapshot_id=snapshot_id,
                            taken_on=taken_on,
                            fetched_at=page.fetched_at,
                            authority=authority,
                            effective_on=effective_date(stripped),
                            numeric_max=max(values),
                        ))

    full = page.markdown

    # ── Semantic chunk: branch/location schedule blocks ──────────────────
    _SCHED_DAYS = ('monday', 'tuesday', 'wednesday', 'thursday',
                   'friday', 'saturday', 'sunday')
    _SCHED_LABEL_RE = re.compile(
        r'^[*#\s]*(lobby(?: hours)?|drive[-\s]up(?: hours)?)[*:\s]*(.*)', re.I)
    for i, line in enumerate(lines):
        m = _SCHED_LABEL_RE.match(line.strip())
        if not m:
            continue
        label = m.group(1).lower()
        inline_rest = m.group(2).strip() if m.group(2) else ''
        schedule = []
        if inline_rest and any(day in inline_rest.lower() for day in _SCHED_DAYS):
            schedule.append(inline_rest)
        for following in lines[i + 1:i + 18]:
            value = following.strip()
            if not value:
                continue
            if any(day in value.lower() for day in _SCHED_DAYS):
                schedule.append(value)
            elif schedule:
                break
        if schedule:
            passages.append(Passage(
                text='\n'.join(schedule),
                url=page.url,
                page_title=page.title,
                section=label + ' hours',
                snapshot_id=snapshot_id,
                taken_on=taken_on,
                authority=authority,
                published_on=published_on,
            ))

    # ── Routing numbers ──────────────────────────────────────────────────
    seen_routing: set = set()
    for m in ROUTING_RE.finditer(full):
        r = m.group(1)
        if r in seen_routing:
            continue
        start = max(0, m.start() - 60)
        ctx = full[start: m.end() + 60].replace('\n', ' ')
        if re.search(r'routing|aba', ctx, re.I):
            seen_routing.add(r)
            facts.append(Fact(
                metric='routing', raw_value=r, numeric=float(r), unit='',
                product='routing', term_months=None, tier_min=None, tier_max=None,
                model_year_min=None, model_year_max=None,
                qualifier_text='routing number',
                section='', url=page.url, page_title=page.title,
                excerpt=ctx[:240], snapshot_id=snapshot_id, taken_on=taken_on,
                fetched_at=page.fetched_at, authority=authority,
            ))

    # ── Phone numbers ────────────────────────────────────────────────────
    seen_phones: set = set()
    for m in PHONE_RE.finditer(full):
        ph = m.group(1)
        if ph in seen_phones:
            continue
        seen_phones.add(ph)
        start = max(0, m.start() - 40)
        ctx = full[start: m.end() + 40].replace('\n', ' ')
        facts.append(Fact(
            metric='phone', raw_value=ph, numeric=None, unit='',
            product='contact', term_months=None, tier_min=None, tier_max=None,
            model_year_min=None, model_year_max=None,
            qualifier_text='phone number',
            section='', url=page.url, page_title=page.title,
            excerpt=ctx[:240], snapshot_id=snapshot_id, taken_on=taken_on,
            fetched_at=page.fetched_at, authority=authority,
        ))

    # ── Deduplicate facts ────────────────────────────────────────────────
    seen_keys: set = set()
    deduped = []
    for f in facts:
        key = (f.metric, f.raw_value, f.numeric_max, f.effective_on, f.rate_phase, f.url,
               f.term_months, round(f.tier_min or 0), round(f.tier_max or 0),
               f.model_year_min, f.model_year_max, f.product)
        if key not in seen_keys:
            seen_keys.add(key)
            deduped.append(f)

    return deduped[:2000], passages


def parse_links(page, snapshot_id: str):
    """Extract hyperlinks and the page itself as navigational anchors."""
    links = []
    for block in MarkdownIt().parse(page.markdown):
        children = block.children or []
        for i, token in enumerate(children):
            if token.type != 'link_open':
                continue
            target = urljoin(page.url, token.attrGet('href') or '')
            if urlsplit(target).scheme not in ('http', 'https'):
                continue
            label = []
            for child in children[i + 1:]:
                if child.type == 'link_close':
                    break
                if child.type == 'text':
                    label.append(child.content)
            if label:
                links.append(Link(
                    ' '.join(label), target, page.url, snapshot_id,
                    url_authority(page.url)))
    links.append(Link(page.title, page.url, page.url, snapshot_id,
                      url_authority(page.url)))
    return links
