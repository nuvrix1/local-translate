"""Remove recognizable personal information before document translation."""

import ipaddress
import re
from urllib.parse import quote


REDACTION_MARKER = "[REDACTED]"

_EMAIL = re.compile(r"[\w.!#$%&'*+/=?^_{}~-]+@[\w-]+(?:\.[\w-]+)*\.[^\W\d_]{2,63}\b")
_IP = re.compile(
    r"(?<![\w:.])(?:[a-f\d]{0,4}:){2,7}[a-f\d:.]{0,15}(?:%[a-z\d_.~-]+)?(?![\w:]|\.\d)"
    r"|(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?!\d|\.\d)",
    re.IGNORECASE,
)
_CARD = re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)")
_PHONE = re.compile(r"(?<![\d+])\+\d{1,3}[ .-]?(?:\(\d{1,5}\)|\d)(?:[ .-]?\d){6,13}(?!\d)")
_ENCODED_SPACE = r"(?:[ \t]+|%20|%2B|[+_-]|&#(?:32|x20);)"


def _valid_card(value):
    digits = [int(character) for character in value if character.isdecimal()]
    if len(set(digits)) <= 1:
        return False
    check_sum = sum(digit if index % 2 == 0 else digit * 2 - 9 * (digit >= 5)
                    for index, digit in enumerate(reversed(digits)))
    return check_sum % 10 == 0


def _private_spans(text):
    for match in _IP.finditer(text):
        value = match[0].rstrip(".")
        if value == "::":
            continue
        try:
            ipaddress.ip_address(value)
        except ValueError:
            continue
        yield match.start(), match.start() + len(value)
    for pattern in (_EMAIL, _PHONE):
        yield from (match.span() for match in pattern.finditer(text))
    for match in _CARD.finditer(text):
        if _valid_card(match[0]):
            yield match.span()


def find_private_terms(text):
    """Return literal values found by automatic detection."""
    return _values(text, _private_spans(text))


def _values(text, spans):
    result = {}
    for start, end in spans:
        value = text[start:end]
        if value and REDACTION_MARKER not in value:
            result.setdefault(value.casefold(), value)
    return tuple(result.values())


def _literal_pattern(terms):
    parts = []
    for term in sorted(set(terms), key=lambda term: (-len(term), term)):
        term = term.strip()
        if not term or REDACTION_MARKER in term:
            continue
        literal = re.escape(term)
        encoded = quote(term, safe="")
        if encoded != term:
            words = re.split(r"[ \t]+", term)
            alternatives = [literal, _ENCODED_SPACE.join(map(re.escape, words)), re.escape(encoded)]
            literal = "(?:" + "|".join(dict.fromkeys(alternatives)) + ")"
        # Require ASCII word boundaries for ASCII tokens.
        if term[0].isascii() and term[0].isalnum():
            literal = r"(?<![a-z0-9])" + literal
        if term[-1].isascii() and term[-1].isalnum():
            literal += r"(?![a-z0-9])"
        parts.append(literal)
    return re.compile("|".join(parts), re.IGNORECASE) if parts else None


def redact_document(text, terms=(), *, automatic=True):
    """Return the redacted text and the automatically detected literal values."""
    spans = list(_private_spans(text)) if automatic else []
    detected = _values(text, spans)
    if isinstance(terms, str):
        terms = (terms,)
    literal = _literal_pattern((*detected, *terms))
    if literal:
        spans.extend(match.span() for match in literal.finditer(text))
    if not spans:
        return text, detected

    merged = []
    for start, end in sorted(spans):
        if merged and start < merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))

    redacted = []
    previous = 0
    for start, end in merged:
        redacted.extend((text[previous:start], REDACTION_MARKER))
        redacted.extend(re.findall(r"\r\n|\r|\n", text[start:end]))
        previous = end
    redacted.append(text[previous:])
    return "".join(redacted), detected


def redact_text(text, terms=(), *, automatic=True):
    """Replace detected or explicitly supplied personal values with a marker."""
    return redact_document(text, terms, automatic=automatic)[0]
