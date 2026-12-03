"""One selection policy shared by answers and conflict reporting."""


def fact_rank(fact, snapshot_order):
    # Non-authoritative examples cannot beat official data just by being dated.
    # Among official pages, a newer explicit rate date beats URL score alone.
    suspect = any(part in fact.url.lower() for part in
                  ('info.', 'calculator', '/news', '/blog', '/hubfs/', '.pdf', '/learn/', 'switch-and-earn'))
    return (snapshot_order.get(fact.snapshot_id, 0), fact.authority >= 0 and not suspect,
            fact.effective_on or '', fact.authority, fact.fetched_at)
