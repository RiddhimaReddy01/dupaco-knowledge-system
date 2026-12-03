"""Regression checks for evidence grounding, time scope and strict matching."""
from dataclasses import replace
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'harness'), str(ROOT / 'solution')]
from contract import Page, Snapshot
from solution import build
from knowledge.answer import _current_tables
from knowledge.conflicts import resolve_conflicts
from knowledge.models import Passage, SnapshotRecord
from knowledge.parse import parse_page
from knowledge.policy import fact_rank
from knowledge.search import Encoder, VectorIndex
from knowledge.store import VersionedStore


def page(markdown, url='https://example.org/personal/loans/auto-motorcycle-loans'):
    return Page(url, 'Product rates', markdown, '2026-09-28T00:00:00Z')


def facts(markdown, url='https://example.org/personal/loans/auto-motorcycle-loans'):
    return parse_page(page(markdown, url), 'latest', '2026-09-28')[0]


AUTO = '''## Auto loans
| Loan Program | Term | Annual Percentage Rate |
| --- | --- | --- |
| 2024-27 Model Year | 60 Months | 5.39% APR |
| 2016 Model Year (and older) | 48 Months | 8.59% APR |

Rates are effective as of 08/31/2026.
'''


def fixture(*pages):
    system = build()
    with patch('knowledge.store.Encoder'), patch('knowledge.store.HybridIndex'):
        system.ingest(Snapshot('latest', '2026-09-28', list(pages)))
    return system


class KnowledgeRules(unittest.TestCase):
    def test_supported_auto_and_paraphrase(self):
        for question in ('60-month auto loan for a 2025 vehicle', '5-year car loan for 2025'):
            answer = fixture(page(AUTO)).answer(question)
            self.assertTrue(answer.confident)
            self.assertIn('5.39%', answer.text)
            self.assertEqual(len(answer.sources), 1)

    def test_unsupported_term_refuses(self):
        answer = fixture(page(AUTO)).answer('96-month auto loan for a 2025 vehicle')
        self.assertFalse(answer.confident)
        self.assertNotIn('%', answer.text)

    def test_unsupported_model_year_refuses(self):
        self.assertFalse(fixture(page(AUTO)).answer('60-month auto loan for 2030').confident)

    def test_term_and_year_must_match_same_row(self):
        self.assertFalse(fixture(page(AUTO)).answer('60-month auto loan for 2016').confident)

    def test_old_vehicle_open_range(self):
        self.assertIn('8.59%', fixture(page(AUTO)).answer('48-month car loan for 1999').text)

    def test_table_dates_do_not_leak(self):
        markdown = AUTO + '''
## Certificate rates
| Product | Term | APY |
| --- | --- | --- |
| Certificate | 6 Months | 3.75% |

Rates are effective as of September 15, 2026.
'''
        parsed = facts(markdown)
        self.assertEqual(parsed[0].effective_on, '2026-08-31')
        self.assertEqual(parsed[-1].effective_on, '2026-09-15')

    def test_fresh_official_rate_beats_url_score(self):
        old = facts(AUTO)[0]
        newer = facts(AUTO.replace('08/31/2026', '09/20/2026').replace('5.39%', '5.75%'))[0]
        old.authority, newer.authority = 20, 10
        self.assertGreater(fact_rank(newer, {}), fact_rank(old, {}))
        newer.authority = -10
        self.assertGreater(fact_rank(old, {}), fact_rank(newer, {}))

    def test_undated_table_does_not_inherit_previous_footer(self):
        parsed = facts(AUTO + '''
Different product
| Product | Term | APY |
| --- | --- | --- |
| Certificate | 6 Months | 3.75% |
''')
        self.assertIsNone(parsed[-1].effective_on)

    def test_conflicts_use_same_date_policy(self):
        old = facts(AUTO)[0]
        newer = facts(AUTO.replace('08/31/2026', '09/20/2026').replace('5.39%', '5.75%'))[0]
        old.authority, newer.authority = 20, 10
        store = VersionedStore()
        store._facts['latest'] = [old, newer]
        conflict = resolve_conflicts(store)[0]
        self.assertEqual(conflict.resolution, '5.75%')
        self.assertIn('effective date', conflict.reason)

    def test_official_rate_beats_a_newer_crawl_of_the_calculator(self):
        official = facts(AUTO)[0]
        calculator = replace(official, url='https://example.org/calculators/vehicle',
                             numeric=5.34, numeric_max=5.34, raw_value='5.34%',
                             authority=-10, snapshot_id='newer', taken_on='2026-10-01')
        store = VersionedStore()
        store.snapshots = [SnapshotRecord('latest', '2026-09-28', 1),
                           SnapshotRecord('newer', '2026-10-01', 1)]
        store._facts = {'latest': [official], 'newer': [calculator]}
        conflict, = resolve_conflicts(store)
        self.assertEqual(conflict.resolution, '5.39%')
        self.assertIn('calculator page', conflict.reason)

    def test_date_before_history_and_future_effective_fact(self):
        store = VersionedStore()
        store.snapshots = [SnapshotRecord('latest', '2026-09-28', 1)]
        store._facts['latest'] = facts(AUTO.replace('08/31/2026', '10/01/2026'))
        self.assertIsNone(store.snapshot_as_of('2026-01-01'))
        self.assertEqual(store.facts_for(None), [])

    def test_routing_uses_changed_evidence_and_refuses_missing(self):
        self.assertIn('123456789', fixture(page('Our ABA routing number is 123456789.'))
                      .answer('What is your routing number?').text)
        self.assertFalse(fixture().answer('What is your routing number?').confident)

    def test_link_target_is_read_from_markdown(self):
        original = page('[Become a member](https://example.org/new-application)')
        answer = fixture(original).answer('What is the link to join?')
        self.assertIn('https://example.org/new-application', answer.text)
        self.assertEqual(answer.sources[0].snapshot_id, 'latest')
        self.assertFalse(fixture().answer('What is the link to join?').confident)

    def test_credit_card_range_is_extracted_and_not_invented(self):
        original = page('### Platinum Visa\n\nLower ongoing rate: 11.25%\u201318.75% APR.',
                        'https://example.org/personal/credit-cards')
        answer = fixture(original).answer('What is your credit card APR?')
        self.assertIn('11.25%\u201318.75%', answer.text)
        self.assertNotIn('Business', answer.text)
        self.assertFalse(fixture().answer('What is your credit card APR?').confident)

    def test_intro_card_row_cannot_lower_ongoing_range(self):
        original = page('### Platinum Visa\n\nOngoing rate: 11.25%-18.75% APR.\n\n'
                        'Intro APR for balance transfers: 1.90%',
                        'https://example.org/personal/credit-cards')
        answer = fixture(original).answer('What is your credit card APR?')
        self.assertIn('11.25%', answer.text)
        self.assertNotIn('1.90%', answer.text)

    def test_certificate_minimum_and_metric_are_required(self):
        original = page('## Certificates\n\n'
                        '| Product | APY | Minimum Deposit |\n'
                        '| --- | --- | --- |\n'
                        '| 17 Month Certificate | 4.10% | $1,000 |',
                        'https://example.org/personal/savings-account')
        system = fixture(original)
        self.assertIn('4.10%', system.answer('17-month certificate APY for $1,000').text)
        self.assertFalse(system.answer('17-month certificate APY for $500').confident)
        self.assertFalse(system.answer('17-month certificate APR for $1,000').confident)

    def test_catalog_never_substitutes_a_different_savings_product(self):
        original = page('## Savings rates\n\n'
                        '| Account Type | Balance Tier | APY |\n| --- | --- | --- |\n'
                        '| Bright Savings | $0.01-$100,000 | 2.25% |\n'
                        '| High-Yield Savings | $10,000-$20,000 | 1.50% |',
                        'https://example.org/personal/savings-account')
        system = fixture(original)
        answer = system.answer('What APY does $15,000 earn in High Yield Savings?')
        self.assertIn('1.50%', answer.text)
        self.assertIn('High-Yield Savings', answer.sources[0].quote)
        self.assertFalse(system.answer('What APY does $5,000 earn in High-Yield Savings?').confident)

    def test_fee_catalog_returns_the_requested_row_when_prices_match(self):
        schedule = page('# Published fees\n\n'
                        '| Service | Cost |\n| --- | --- |\n'
                        '| Stop payment | $30.00 per item |\n'
                        '| Overdraft | $30.00 per day |',
                        'https://example.org/fee-schedule.pdf')
        answer = fixture(schedule).answer('What is the stop payment fee?')
        self.assertIn('$30.00 per item', answer.text)
        self.assertIn('Stop payment', answer.sources[0].quote)
        self.assertNotIn('Overdraft', answer.sources[0].quote)

    def test_catalog_requires_exact_recreational_loan_amount_and_term(self):
        original = page('## Boat & RV Loan Rates\n\n'
                        '| Loan Type | Term | APR |\n| --- | --- | --- |\n'
                        '| $25,000-39,999 | 96 Months | 8.59% |\n'
                        '| $40,000+ | 96 Months | 8.34% |\n'
                        '| $40,000+ | 120 Months | 9.34% |',
                        'https://example.org/personal/loans/recreational')
        system = fixture(original)
        answer = system.answer('What is the APR on a $39,999.99 RV loan for eight years?')
        self.assertIn('8.59%', answer.text)
        self.assertFalse(system.answer('What is the APR on a $32,000 RV loan for ten years?').confident)

    def test_spelled_out_duration_uses_the_same_exact_rate(self):
        original = page('## Personal Loans\n\n'
                        '| Term | APR |\n| --- | --- |\n'
                        '| 24 Months | 7.10% |\n| 48 Months | 8.11% |',
                        'https://example.org/personal/loans/personal-loans')
        system = fixture(original)
        exact = system.answer('What APR applies to a 48-month personal loan?')
        spelled = system.answer('What annual percentage rate applies over four years on a personal loan?')
        self.assertIn('8.11%', exact.text)
        self.assertEqual(exact.text, spelled.text)
        self.assertFalse(system.answer('What APR applies to a five-year personal loan?').confident)
        self.assertFalse(system.answer('What APR applies to a 24-month or 48-month personal loan?').confident)

    def test_explicit_non_jumbo_selects_the_standard_certificate(self):
        original = page('## Certificates\n\n'
                        '| Product | APY | Minimum Deposit |\n| --- | --- | --- |\n'
                        '| 17 Month Certificate | 4.10% | $1,000 |\n'
                        '| 17 Month Jumbo Certificate | 4.20% | $100,000 |',
                        'https://example.org/personal/savings-account')
        system = fixture(original)
        standard = system.answer('What APY does the non-jumbo seventeen-month certificate earn?')
        self.assertIn('4.10%', standard.text)
        self.assertNotIn('4.20%', standard.text)
        self.assertIn('4.20%', system.answer('What APY does the jumbo 17-month certificate earn?').text)

    def test_phase_duration_is_not_a_repayment_term(self):
        original = page('## Money market\n\n'
                        '| Product | Balance Tier | APY for 1st 6 Months | APY After Promotional Period |\n'
                        '| --- | --- | --- | --- |\n'
                        '| Achieve Money Market | $25,000-$100,000 | 3.60% | 3.20% |',
                        'https://example.org/savings/money-market')
        system = fixture(original)
        intro = system.answer('Annual percentage yield for the first six months on $30k in Achieve Money Market?')
        ongoing = system.answer('What is the APY after the six-month introductory period for $30k in Achieve Money Market?')
        self.assertIn('3.60%', intro.text)
        self.assertIn('3.20%', ongoing.text)
        self.assertEqual(system.conflicts(), [])

    def test_certificate_listing_includes_both_current_tables(self):
        original = page('## Certificate specials\n\n'
                        '| Product | APY | Minimum Deposit |\n| --- | --- | --- |\n'
                        '| 17 Month Certificate Special | 4.10% | $1,000 |\n\n'
                        'Rates are effective as of 09/01/2026.\n\n'
                        '## Savings account rates\n\n'
                        '| Certificate | APY | Minimum Deposit |\n| --- | --- | --- |\n'
                        '| 6 Month | 3.40% | $1,000 |\n\n'
                        'Rates are effective as of 06/02/2026.',
                        'https://example.org/personal/savings-account')
        answer = fixture(original).answer('What are the certificate rates?')
        self.assertIn('4.10%', answer.text)
        self.assertIn('3.40%', answer.text)
        self.assertEqual(len(answer.sources), 2)

    def test_historical_answer_excludes_unrelated_and_future_conflict_notes(self):
        system = build()
        url = 'https://example.org/rates'
        certificate = ('## Certificates\n\n| Product | APY | Minimum Deposit |\n'
                       '| --- | --- | --- |\n| 17 Month Certificate | {} | $1,000 |')
        baseline = page(certificate.format('4.10%'), url)
        latest = page(certificate.format('5.10%') + '\n\n' + AUTO, url)
        with patch('knowledge.store.Encoder'), patch('knowledge.store.HybridIndex'):
            system.ingest(Snapshot('may', '2026-05-19', [baseline]))
            system.ingest(Snapshot('september', '2026-09-28', [latest]))
        answer = system.answer('17-month certificate APY', as_of='2026-06-01')
        self.assertIn('4.10%', answer.text)
        self.assertEqual(answer.sources[0].snapshot_id, 'may')
        self.assertIsNone(answer.conflict_note)
        self.assertIn('5.1%', system.answer('17-month certificate APY').conflict_note)

    def test_conflict_identity_respects_scope_tier_and_year_overlap(self):
        old = facts(AUTO)[0]
        new = replace(old, numeric=5.75, raw_value='5.75%', model_year_min=2025,
                      model_year_max=2028)
        disjoint = replace(new, model_year_min=2030, model_year_max=2031,
                           numeric=9.0, raw_value='9.00%')
        tier = replace(new, tier_min=1000, numeric=8.0, raw_value='8.00%')
        business = replace(new, url='https://example.org/business/loans',
                           numeric=7.0, raw_value='7.00%')
        store = VersionedStore()
        store._facts['latest'] = [old, new, disjoint, tier, business]
        report = resolve_conflicts(store)
        self.assertEqual(len(report), 1)
        self.assertIn('2025\u20132027', report[0].topic)
        self.assertEqual(set(report[0].values), {old.raw_value, new.raw_value})

    def test_changed_tier_boundaries_replace_entire_old_table(self):
        old = facts(AUTO)[0]
        old = replace(old, product='1st_rate_checking', metric='APY',
                      tier_min=5000, tier_max=None, effective_on='2026-08-01')
        new = replace(old, tier_max=24999.99, numeric=2.25,
                      effective_on='2026-09-01', url='https://example.org/current')
        selected = _current_tables([old, new], {})
        self.assertEqual(selected, [new])

    def test_rate_navigation_prefers_observed_rate_link_over_application(self):
        original = page('[Open my certificate](https://example.org/apply)\n\n'
                        '[Compare rates](https://example.org/personal/savings-account#rates)',
                        'https://example.org/personal/savings-account')
        answer = fixture(original).answer('What is the certificate rates URL?')
        self.assertIn('savings-account#rates', answer.text)
        self.assertNotIn('/apply', answer.text)


class VectorSearchIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.encoder = Encoder()

    def test_narrative_intents_do_not_fall_through_to_rates(self):
        program = page('# Home$tart program\n\n'
                       'The Home$tart program provides grants to eligible buyers.',
                       'https://example.org/program')
        join = page('# Who can join?\n\n'
                    'Membership is open to people in Iowa and Illinois.',
                    'https://example.org/join')
        contact = page('# Contact us\n\nCall 800-373-7600 for member support.',
                       'https://example.org/contact')
        system = build()
        system.store._encoder = self.encoder
        system.ingest(Snapshot('latest', '2026-09-28', [program, join, contact, page(AUTO)]))
        for question, expected in (
            ("What is Dupaco's Home$tart program?", 'provides grants'),
            ('Who is eligible to become a member?', 'Iowa and Illinois'),
            ('How can I update my contact information?', '800-373-7600'),
        ):
            with self.subTest(question=question):
                self.assertIn(expected, system.answer(question).text)

    def test_semantic_paraphrase_and_unrelated_question(self):
        passages = [Passage('You can suspend your bank card temporarily in the mobile app.',
                            'https://example.org/card', 'Card controls', '', 'one', '2026-01-01', 10),
                    Passage('Our office is closed on national holidays.',
                            'https://example.org/hours', 'Office hours', '', 'one', '2026-01-01', 10)]
        index = VectorIndex(passages, self.encoder)
        hits = index.search('How do I freeze my debit card?')
        self.assertTrue(hits)
        self.assertEqual(hits[0][0].url, 'https://example.org/card')
        self.assertEqual(index.search('How do I cook spaghetti carbonara?'), [])

    def test_snapshot_vectors_cannot_retrieve_future_passages(self):
        store = VersionedStore(encoder=self.encoder)
        store.ingest(Snapshot('one', '2026-01-01', [page('Card controls let you freeze your debit card in the app.')]))
        store.ingest(Snapshot('two', '2026-03-01', [page('Card controls have moved to the new mobile dashboard.')]))
        hits = store.search('Where can I freeze my debit card?', as_of='2026-02-01')
        self.assertTrue(hits)
        self.assertTrue(all(p.snapshot_id == 'one' for p, _ in hits))
        self.assertEqual(store.search('freeze my card', as_of='2025-01-01'), [])


if __name__ == '__main__':
    unittest.main()
