"""Read explicit dates without guessing from the crawl timestamp."""
from datetime import datetime
import string


def read_date(text: str) -> str | None:
    words = text.translate(str.maketrans('', '', ',')).split()
    formats = ('%Y-%m-%d', '%m/%d/%Y', '%B %d %Y', '%b %d %Y')
    for start in range(len(words)):
        for length in (1, 3):
            candidate = ' '.join(words[start:start + length]).strip(string.punctuation.replace('-', '').replace('/', ''))
            for fmt in formats:
                try:
                    return datetime.strptime(candidate, fmt).date().isoformat()
                except ValueError:
                    pass
    return None


def effective_date(text: str) -> str | None:
    lowered = text.lower()
    for marker in ('effective as of', 'effective on', 'effective ', 'accurate as of'):
        if marker in lowered:
            return read_date(text[lowered.index(marker) + len(marker):])
    return None


def table_dates(lines: list[str]) -> dict[int, str | None]:
    """Use a table's following date note, or its immediately preceding note.

    Stop at the next table/heading. Never give every table the page's newest date.
    """
    result = {}
    i = 0
    while i < len(lines):
        if not lines[i].strip().startswith('|'):
            i += 1
            continue
        start = i
        while i < len(lines) and lines[i].strip().startswith('|'):
            i += 1
        end = i
        stamp = None
        for line in lines[end:]:
            if line.strip().startswith(('|', '#')):
                break
            stamp = effective_date(line)
            if stamp:
                break
        if stamp is None:
            preceding = []
            for line in reversed(lines[:start]):
                if line.strip().startswith('#'):
                    break
                preceding.append(line)
            # A previous table's footer is not this table's introductory date.
            if not any(line.strip().startswith('|') for line in preceding):
                for line in preceding[:4]:
                    stamp = effective_date(line)
                    if stamp:
                        break
        for row in range(start, end):
            result[row] = stamp
    return result
