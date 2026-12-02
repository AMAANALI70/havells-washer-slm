"""Strict duration normalization and explicit character-span supervision.

This module never chooses intent, role, first/last number or a machine default.
Only an already selected duration phrase is normalized.
"""
from decimal import Decimal, InvalidOperation
import re

ROLES = ('wash_duration', 'soak_duration')
ONES = dict(zip(('zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen').split(), range(20)))
TENS = dict(zip('twenty thirty forty fifty sixty seventy eighty ninety'.split(), range(20, 100, 10)))
NUMBER_WORDS = set(ONES)|set(TENS)|{'a','an','and','hundred','thousand'}
UNITS = r'(?:minutes?|mins?|m)(?![a-z])'
HOURS = r'(?:hours?|hrs?|h)(?![a-z])'
FRACTIONS = {'half an hour': 30, 'half hour': 30, 'a quarter of an hour': 15,
             'quarter of an hour': 15, 'three quarters of an hour': 45,
             'an hour and a half': 90, 'one hour and a half': 90}


def _under_hundred(tokens):
    if len(tokens) == 1 and tokens[0] in ONES:
        return ONES[tokens[0]]
    if tokens and tokens[0] in TENS and len(tokens) <= 2:
        if len(tokens) == 1:
            return TENS[tokens[0]]
        if tokens[1] in ONES and 0 < ONES[tokens[1]] < 10:
            return TENS[tokens[0]]+ONES[tokens[1]]
    return None


def _under_thousand(tokens):
    if len(tokens) >= 2 and tokens[0] in ONES and 1 <= ONES[tokens[0]] <= 9 and tokens[1] == 'hundred':
        tail = tokens[2:]
        if tail[:1] == ['and']:
            tail = tail[1:]
            if not tail:
                return None
        if not tail:
            return ONES[tokens[0]]*100
        value = _under_hundred(tail)
        return None if value is None else ONES[tokens[0]]*100+value
    return _under_hundred(tokens)


def number_value(text):
    text = text.strip()
    if re.fullmatch(r'\d+(?:\.\d+)?', text):
        return Decimal(text)
    if text in ('a','an'):
        return Decimal(1)
    tokens = text.split()
    if tokens.count('thousand') == 1:
        index = tokens.index('thousand')
        leading = _under_hundred(tokens[:index])
        tail = tokens[index+1:]
        if tail[:1] == ['and']:
            tail = tail[1:]
            if not tail:
                raise ValueError('Incomplete number phrase')
        trailing = _under_thousand(tail) if tail else 0
        value = None if leading is None or trailing is None or leading == 0 else leading*1000+trailing
    else:
        value = _under_thousand(tokens)
    if value is None:
        raise ValueError('Unsupported number phrase')
    return Decimal(value)


def normalize_duration(phrase):
    """Normalize one complete phrase to integer minutes, rejecting guesswork."""
    if not isinstance(phrase, str):
        raise ValueError('A selected text span is required')
    if phrase.lstrip().startswith(('-', '+')):
        raise ValueError('Signed duration values are unsupported')
    text = ' '.join(phrase.casefold().replace('-', ' ').split())
    if text in FRACTIONS:
        minutes = Decimal(FRACTIONS[text])
    else:
        compound = re.fullmatch(r'(.+?)\s*'+HOURS+r'\s*(?:and\s+)?(.+?)\s*'+UNITS, text)
        single = re.fullmatch(r'(.+?)\s*('+HOURS+'|'+UNITS+')', text)
        if compound:
            minutes = number_value(compound[1])*60+number_value(compound[2])
        elif single:
            minutes = number_value(single[1])*(60 if re.fullmatch(HOURS, single[2]) else 1)
        else:
            raise ValueError('Select a duration phrase with an explicit supported unit')
    if not minutes.is_finite() or minutes != minutes.to_integral_value() or not 1 <= minutes <= 1440:
        raise ValueError('Duration must normalize to integer minutes in 1..1440')
    return int(minutes)


def render_annotated(parts):
    """Render author-selected spans without searching for matching numbers."""
    text = ''
    spans = {}
    for part in parts:
        if isinstance(part, str):
            text += part
            continue
        role, phrase = part
        if role not in ROLES or role in spans:
            raise ValueError('Unknown or duplicate semantic role')
        start = len(text)
        text += phrase
        spans[role] = dict(state='PRESENT', start=start, end=len(text), text=phrase,
                           minutes=normalize_duration(phrase), presence_loss_mask=1, span_loss_mask=1)
    return text, spans


def complete_labels(output, spans):
    rejected = output == {'reject': True}
    result = {}
    for role in ROLES:
        if rejected:
            if spans:
                raise ValueError('Rejected commands cannot have accepted-role spans')
            result[role] = dict(state='MASKED_REJECT', presence_loss_mask=0, span_loss_mask=0)
        elif output[role] is None:
            if role in spans:
                raise ValueError('Absent canonical field has a span')
            result[role] = dict(state='ABSENT', presence_loss_mask=1, span_loss_mask=0)
        else:
            if role not in spans or spans[role]['minutes'] != output[role]:
                raise ValueError('Canonical duration and selected span disagree')
            result[role] = spans[role]
    return result


def duration_candidates(text):
    """Propose values for annotation audit only; never assign command roles."""
    atom = r'(?:\d+(?:\.\d+)?|'+'|'.join(sorted(NUMBER_WORDS, key=len, reverse=True))+')'
    number = atom+r'(?:[ -]+(?:'+atom+r'))*'
    simple = number+r'\s*-?\s*(?:'+HOURS+'|'+UNITS+')'
    pattern = re.compile(r'(?<![\w.+-])(?:'+'|'.join(re.escape(p) for p in sorted(FRACTIONS, key=len, reverse=True))+'|'+simple+r'(?:\s*(?:and\s+)?'+number+r'\s*'+UNITS+r')?)(?![a-z])', re.I)
    candidates = []
    for match in pattern.finditer(text):
        try:
            minutes = normalize_duration(match[0])
        except (ValueError, InvalidOperation):
            continue
        candidates.append(dict(start=match.start(), end=match.end(), text=match[0], minutes=minutes))
    return candidates
