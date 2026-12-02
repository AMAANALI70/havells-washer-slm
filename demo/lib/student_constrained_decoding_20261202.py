"""Schema-constrained greedy decoding for the causal (TinyStories) washer student.

The student writes compact schema-10 JSON after "Request: ...\\nCommand:". At every step this
LogitsProcessor keeps only the highest-scoring token whose text keeps the output a valid prefix of
some well-formed compact command:
  {"reject":true}  or  {"<key>":<value>,...}  with keys from the compact key table in schema order,
  each key at most once, and values from that field's domain (enum strings/ints from the contract,
  USER/INFERRED/UNSPECIFIED for sources, true/false for soak/dry, integer minutes 1..1440 for
  durations, arrays of option codes, and a constraints object of <priority>:"HIGH").
The closing brace and EOS are allowed only when the finished text passes the full contract
validator (cycle_command_codec.parse_prediction). No training, no change to model weights.
"""

import sys
from pathlib import Path

import torch
from transformers import LogitsProcessor

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "data"))

import command_contract_v10 as contract  # noqa: E402
from catalogue_command_codec import KEYS  # noqa: E402
from cycle_command_codec import parse_prediction  # noqa: E402

DURATIONS = ("wash_duration", "soak_duration", "dry_duration", "spin_duration", "delay_duration")
PRIORITY_KEYS = ("cleaning_priority", "fabric_care_priority", "time_priority")
SOURCE_FIELDS = set(contract.SOURCES.values())
FIELD_ORDER = list(contract.DEFAULTS)


def _literal(value):
    return "true" if value is True else "false" if value is False else (f'"{value}"' if isinstance(value, str) else str(value))


def _domain(field):
    if field in SOURCE_FIELDS:
        return ("enum", [f'"{v}"' for v in ("USER", "INFERRED", "UNSPECIFIED")])
    if field in DURATIONS:
        return ("minutes", None)
    if field in ("options", "disabled_options"):
        return ("list", [f'"{o}"' for o in contract.OPTIONS])
    if field == "constraints":
        return ("constraints", None)
    values = [v for v in contract.ALLOWED[field] if v is not None]
    return ("enum", [_literal(v) for v in values])


DOMAINS = {field: _domain(field) for field in FIELD_ORDER}
SHORT = {short: field for field, short in KEYS.items()}
ORDER = {field: i for i, field in enumerate(FIELD_ORDER)}
PARTIAL, FAIL = "partial", None


def _value(s, i, kind, cands):
    """Yield end positions of complete values starting at i, or PARTIAL if s ends inside one."""
    rest = s[i:]
    if kind == "enum":
        for c in cands:
            if rest.startswith(c):
                yield i + len(c)
            elif c.startswith(rest):
                yield PARTIAL
    elif kind == "minutes":
        j = i
        while j < len(s) and s[j].isdigit():
            j += 1
        digits = s[i:j]
        if digits.startswith("0") or len(digits) > 4 or (digits and int(digits) > 1440):
            return
        if j == len(s):
            yield PARTIAL
        elif digits:
            yield j
    elif kind == "list":
        if not rest:
            yield PARTIAL
            return
        if rest[0] != "[":
            return
        yield from _sequence(s, i + 1, lambda k: _value(s, k, "enum", cands), "]")
    elif kind == "constraints":
        if not rest:
            yield PARTIAL
            return
        if rest[0] != "{":
            return
        keys = [f'"{p}":"HIGH"' for p in PRIORITY_KEYS]
        yield from _sequence(s, i + 1, lambda k: _value(s, k, "enum", keys), "}")


def _sequence(s, i, item, close):
    """Items separated by ',' and closed by `close` (an empty sequence is allowed)."""
    if i == len(s):
        yield PARTIAL
        return
    if s[i] == close:
        yield i + 1
        return
    stack = [i]
    seen = set()
    while stack:
        k = stack.pop()
        for end in item(k):
            if end is PARTIAL:
                yield PARTIAL
                continue
            if end in seen:
                continue
            seen.add(end)
            if end == len(s):
                yield PARTIAL
            elif s[end] == ",":
                stack.append(end + 1)
            elif s[end] == close:
                yield end + 1


def valid_prefix(s):
    """True if s can still be extended into a well-formed compact command (structure only)."""
    if not s:
        return True
    if s[0] != "{":
        return False
    reject = '{"reject":true}'
    if reject.startswith(s) or s == reject:
        return True
    return _pairs(s, 1, -1) is not False


def _pairs(s, i, last):
    if i == len(s):
        return True
    if s[i] == "}" and last >= 0:
        return i + 1 == len(s)
    rest = s[i:]
    for short, field in SHORT.items():
        if ORDER[field] <= last:
            continue
        head = f'"{short}":'
        if head.startswith(rest):
            return True
        if not rest.startswith(head):
            continue
        kind, cands = DOMAINS[field]
        for end in _value(s, i + len(head), kind, cands):
            if end is PARTIAL:
                return True
            if end == len(s):
                return True
            if s[end] == ",":
                if _pairs(s, end + 1, ORDER[field]) is not False:
                    return True
            elif s[end] == "}" and end + 1 == len(s):
                return True
    return False


def complete_and_valid(s):
    try:
        parse_prediction(s)
        return True
    except Exception:
        return False


class SchemaConstrainedProcessor(LogitsProcessor):
    """Greedy: keep only the best-scoring token that keeps the text a valid prefix."""

    def __init__(self, tokenizer, prompt_length, top_k=64):
        self.prompt_length = prompt_length
        self.eos = tokenizer.eos_token_id
        self.top_k = top_k
        self.pieces = [tokenizer.decode([i]) for i in range(len(tokenizer))]
        self.tokenizer = tokenizer

    def __call__(self, input_ids, scores):
        out = torch.full_like(scores, float("-inf"))
        for row in range(input_ids.shape[0]):
            text = self.tokenizer.decode(input_ids[row, self.prompt_length:], skip_special_tokens=True)
            chosen = None
            order = torch.argsort(scores[row], descending=True)
            for limit in (self.top_k, scores.shape[1]):
                for token in order[:limit].tolist():
                    if token == self.eos:
                        if text and complete_and_valid(text):
                            chosen = token
                            break
                        continue
                    piece = self.pieces[token]
                    if not piece or not piece.isascii():
                        continue
                    candidate = text + piece
                    if valid_prefix(candidate) and (not candidate.endswith("}") or candidate.count("{") != candidate.count("}")
                                                    or complete_and_valid(candidate)):
                        chosen = token
                        break
                if chosen is not None:
                    break
            out[row, chosen if chosen is not None else self.eos] = 0.0
        return out


def generate_constrained(model, tokenizer, texts, device="cpu", batch_size=16, max_new=160):
    """Left-padded batched greedy decoding with the schema constraint. Returns raw completion strings."""
    prompt = "Request: {request}\nCommand:"
    results = []
    for o in range(0, len(texts), batch_size):
        group = texts[o:o + batch_size]
        prompts = [[tokenizer.bos_token_id] + tokenizer.encode(prompt.format(request=t), add_special_tokens=False) for t in group]
        length = max(map(len, prompts))
        ids = torch.tensor([[tokenizer.pad_token_id] * (length - len(p)) + p for p in prompts], device=device)
        mask = torch.tensor([[0] * (length - len(p)) + [1] * len(p) for p in prompts], device=device)
        proc = SchemaConstrainedProcessor(tokenizer, length)
        with torch.inference_mode():
            out = model.generate(input_ids=ids, attention_mask=mask, do_sample=False, max_new_tokens=max_new,
                                 eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id,
                                 logits_processor=[proc], use_cache=True)
        for seq in out[:, length:].tolist():
            if tokenizer.eos_token_id in seq:
                seq = seq[:seq.index(tokenizer.eos_token_id)]
            results.append(tokenizer.decode(seq, skip_special_tokens=True))
    return results
