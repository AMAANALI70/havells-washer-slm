"""Annotation-only phrase proposals, separate from the frozen pilot normalizer."""
import re
from duration_span_labels import FRACTIONS, NUMBER_WORDS, ONES, TENS, HOURS, UNITS, normalize_duration


def duration_candidates(text):
    first = '(?:'+'|'.join(sorted(set(ONES)|set(TENS), key=len, reverse=True))+')'
    continuation = '(?:'+'|'.join(sorted(NUMBER_WORDS, key=len, reverse=True))+')'
    # An article before a quantity (a twenty-minute soak) is not part of the
    # quantity. Bare articles are allowed only when a unit follows (an hour).
    number = r'(?:\d+(?:\.\d+)?|'+first+r'(?:[ -]+'+continuation+r')*|a|an)'
    simple = number+r'\s*-?\s*(?:'+HOURS+'|'+UNITS+')'
    fractions = '|'.join(re.escape(p) for p in sorted(FRACTIONS, key=len, reverse=True))
    pattern = re.compile(r'(?<![\w.+-])(?:'+fractions+'|'+simple+r'(?:\s*(?:and\s+)?'+number+r'\s*'+UNITS+r')?)(?![a-z])', re.I)
    result = []
    for match in pattern.finditer(text):
        try:
            value = normalize_duration(match[0])
        except ValueError:
            continue
        result.append(dict(start=match.start(), end=match.end(), text=match[0], minutes=value))
    return result
