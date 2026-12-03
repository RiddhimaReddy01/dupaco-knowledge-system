"""Score whether each answer and one citation jointly support the requested fact."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
from unicodedata import normalize

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'harness'))
from scoring import contains, _url_key


def normalized(text):
    folded = normalize('NFKC', text).casefold().translate(
        str.maketrans({'–': '-', '—': '-', '’': "'"}))
    return re.sub(r'[-\s]+', ' ', folded)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('challenge', type=Path)
    parser.add_argument('answers', type=Path)
    args = parser.parse_args()
    digest = hashlib.sha256(args.challenge.read_bytes()).hexdigest()
    hash_file = args.challenge.with_name('questions_sha256.txt')
    if hash_file.is_file() and hash_file.read_text().strip() != digest:
        parser.error('challenge hash differs from the locked answer key')
    cases = [json.loads(line) for line in args.challenge.read_text(encoding='utf8').splitlines()]
    answers = {r['id']: r for r in
               map(json.loads, args.answers.read_text(encoding='utf8').splitlines())}
    checked = []
    for case in cases:
        scored = answers[case['id']]
        answer = scored['answer']
        if case['category'] == 'should_refuse':
            passed = not answer['confident'] and scored['correctness'] == 1.0
        else:
            accepted = {_url_key(url) for url in case['expected_sources']}
            values = case['must_include']
            passed = (
                answer['confident']
                and not scored['trap_hits']
                and all(contains(answer['text'], value) for value in values)
                and any(_url_key(citation['url']) in accepted
                        and all(normalized(term) in normalized(citation.get('quote') or '')
                                for term in case['evidence_terms'])
                        and all(contains(citation.get('quote') or '', value) for value in values)
                        for citation in answer['sources'])
            )
        checked.append({'id': case['id'], 'category': case['category'], 'passed': passed})
    categories = sorted({row['category'] for row in checked})
    report = {
        'passed': sum(row['passed'] for row in checked),
        'total': len(checked),
        'by_category': {c: {'passed': sum(row['passed'] for row in checked if row['category'] == c),
                            'total': sum(row['category'] == c for row in checked)}
                        for c in categories},
        'questions': checked,
    }
    output = args.answers.with_name('strict_report.json')
    output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf8')
    print(json.dumps({k: v for k, v in report.items() if k != 'questions'}, indent=2))


if __name__ == '__main__':
    main()
