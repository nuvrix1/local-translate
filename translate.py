#!/usr/bin/env python3
"""Translate Markdown, plain text, or PDF input with a local llama.cpp server.

Paired math delimiters, display-math environments, code, and common Markdown
structure are protected. Mermaid flowchart/sequence labels translate separately
from their graph syntax. LaTeX bodies (including \\text) are copied unchanged.
Paragraphs separated by blank lines are translated independently. Oversized
paragraphs fail before generation. Translations of PDFs are saved as text.
"""

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import closing
import http.client
from dataclasses import dataclass, field
import hashlib
import json
import os
import math
from pathlib import Path
import re
import sqlite3
import tempfile
import sys
import threading
import time
import unicodedata
from mermaid_translation import extract_labels, render_label
from privacy_redaction import REDACTION_MARKER, find_private_terms, redact_document, redact_text


PROMPT_VERSION = "general-v1"
STRICT_GLOSSARY_POLICY = {"version": "literal-prose-v1", "max_retries": 1,
                          "retry_prompt_version": "targeted-author-terms-v1"}
FORMAT_REPAIR_POLICY = {"version": "ordered-protected-v1", "max_retries": 1,
                        "retry_prompt_version": "format-marker-fidelity-v1"}
SENTENCE_REFERENCE_PREFIX = "Sentence reference (sentence-matching-v2):"
SAMPLING = {"temperature": 0.0, "top_p": 1.0, "top_k": 0,
            "min_p": 0.0, "repeat_penalty": 1.0, "seed": 0}


class TranslationError(RuntimeError):
    pass


class StrictGlossaryError(TranslationError):
    """Generation did not satisfy the required glossary terms."""


class ProtectedContentError(TranslationError):
    """Generation damaged a protected span; eligible for a bounded repair."""

    def __init__(self, message, protected=None, raw=None):
        super().__init__(message)
        self.protected, self.raw = protected, raw


class GeneratedCodeError(ProtectedContentError):
    """A prose-only recovery leaf copied code from its reference context."""


def document_languages(source, target):
    if not isinstance(source, str) or not isinstance(target, str):
        raise TranslationError("Use text for the source and target languages.")
    source = source.strip() or "auto"
    target = target.strip()
    if not target or target.casefold() == "auto":
        raise TranslationError("Choose a target language.")
    for language in source, target:
        if (len(language) > 80 or not any(char.isalpha() for char in language)
                or not all(char.isalnum() or char in " -_()" or
                           unicodedata.category(char).startswith("M") for char in language)):
            raise TranslationError("Use a short language name or code.")
    return source, target


def redact_translation_inputs(text, terms=(), glossary=None, context="", *, automatic=True):
    """Scrub all inputs that can enter a translation prompt or its cache key."""
    context_terms = find_private_terms(context) if automatic and context else ()
    text, source_terms = redact_document(text, (*terms, *context_terms), automatic=automatic)
    if context:
        context = redact_text(context, (*terms, *source_terms), automatic=automatic)
    if glossary is not None:
        if (not isinstance(glossary, dict) or any(not isinstance(key, str) or not key or
                not isinstance(value, str) or not value for key, value in glossary.items())):
            raise TranslationError("Glossary must be a JSON object of nonempty source/target strings.")
        private = (*terms, *source_terms, *context_terms)
        glossary = {source: target for source, target in glossary.items()
                    if redact_text(source, private, automatic=automatic) == source
                    and redact_text(target, private, automatic=automatic) == target}
    return text, glossary, context


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"))


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_utf8(path):
    # read_text() normalizes CRLF; protected code/math must retain those bytes.
    return Path(path).read_bytes().decode("utf-8")


def checked_sampling(overrides):
    if set(overrides) - SAMPLING.keys():
        raise TranslationError("Sampling overrides may only use the documented sampling fields.")
    sampling = SAMPLING | overrides
    for field, minimum, maximum in (("temperature", 0, 2), ("top_p", 0, 1),
                                     ("min_p", 0, 1), ("repeat_penalty", 0, 2)):
        value = sampling[field]
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or not minimum <= value <= maximum):
            raise TranslationError(f"Invalid {field} sampling value.")
    for field, maximum in (("top_k", 2**31 - 1), ("seed", 2**32 - 2)):
        value = sampling[field]
        if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= maximum:
            raise TranslationError(f"Invalid {field} sampling value. Supply a nonnegative integer.")
    return sampling


def escaped(text, position):
    backslashes = 0
    while position > 0 and text[position - 1] == "\\":
        backslashes += 1
        position -= 1
    return backslashes % 2 == 1


def math_end(text, start, opening, closing):
    """Find an unescaped delimiter outside nested unescaped LaTeX braces."""
    position, depth = start + len(opening), 0
    if opening == "$" and (position >= len(text) or text[position].isspace()):
        return None
    while position < len(text):
        if not escaped(text, position):
            if depth == 0 and text.startswith(closing, position):
                if closing != "$" or not text.startswith("$$", position):
                    if opening == "$" and (text[position - 1].isspace()
                                           or position + 1 < len(text) and text[position + 1].isdigit()):
                        return None  # Do not join separate currency amounts.
                    return position + len(closing)
            character = text[position]
            if character == "{":
                depth += 1
            elif character == "}":
                depth = max(0, depth - 1)
        if opening == "$" and text[position] == "\n":
            return None
        position += 1
    return None


def code_end(text, start):
    character = text[start]
    position = start
    while position < len(text) and text[position] == character:
        position += 1
    count = position - start
    line_start = text.rfind("\n", 0, start) + 1
    prefix = text[line_start:start]
    fenced = count >= 3 and prefix in ("", " ", "  ", "   ")
    if fenced:
        line_end = text.find("\n", position)
        if line_end < 0:
            return len(text)
        cursor = line_end + 1
        while cursor < len(text):
            end = text.find("\n", cursor)
            if end < 0:
                end = len(text)
            line = text[cursor:end]
            stripped = line.lstrip(" ")
            indentation = len(line) - len(stripped)
            run = len(stripped) - len(stripped.lstrip(character))
            if indentation <= 3 and run >= count and not stripped[run:].strip():
                return end  # Keep the closing line's newline outside the block.
            cursor = end + 1
        return len(text)  # Markdown permits an unclosed fence ending at EOF.
    if character == "~":
        return None
    while position < len(text):
        if text[position] != "`":
            position += 1
            continue
        end = position
        while end < len(text) and text[end] == "`":
            end += 1
        if end - position == count:
            return end
        position = end
    return None  # An unmatched inline backtick is ordinary Markdown text.


MATH_ENVIRONMENT = re.compile(r"\\begin\{(equation\*?|align\*?|alignat\*?|gather\*?|"
                              r"multline\*?|flalign\*?|displaymath|math|aligned|alignedat|"
                              r"gathered|cases|matrix|pmatrix|bmatrix|vmatrix|Vmatrix|smallmatrix|split)\}")
BLOCK_PREFIX = re.compile(r"[ \t]*(?:>[ \t]?)*"
                          r"(?:(?:[-+*]|\d{1,9}[.)])[ \t]+(?:\[[ xX]\][ \t]+)?|#{1,6}[ \t]+)?")
TABLE_RULE = re.compile(r"[ \t]*\|?[ \t]*:?-{3,}:?[ \t]*"
                        r"(?:\|[ \t]*:?-{3,}:?[ \t]*)+\|?[ \t]*$")
BLOCK_RULE = re.compile(r"[ \t]*(?:([-*_])(?:[ \t]*\1){2,}|={2,}|-{2,})[ \t]*$")
REFERENCE = re.compile(r"[ \t]{0,3}\[[^\]\r\n]+\]:[ \t]*\S")
HTML_TAG = re.compile(r"</?[A-Za-z][A-Za-z0-9:-]*(?:\s+(?:[^<>\"']|\"[^\"]*\"|'[^']*')*)?\s*/?>")
AUTOLINK = re.compile(r"<(?:[A-Za-z][A-Za-z0-9+.-]{1,31}:[^<>\s]*|[^<>\s@]+@[^<>\s@]+)>")
# A span can start at a delimiter or at a line start (Markdown block syntax).
PROTECTION_START = re.compile(r"^|[~`\\$\[\]<>!|*_\r\n#&]", re.MULTILINE)


def math_environment_end(text, start):
    match = MATH_ENVIRONMENT.match(text, start)
    if match is None:
        return None
    name = match[1]
    token = re.compile(r"\\(begin|end)\{" + re.escape(name) + r"\}")
    depth, braces, cursor = 1, 0, match.end()
    while cursor < len(text):
        if not escaped(text, cursor):
            found = token.match(text, cursor) if braces == 0 else None
            if found:
                depth += 1 if found[1] == "begin" else -1
                if depth == 0:
                    return found.end()
                cursor = found.end()
                continue
            if text[cursor] == "%":
                end = text.find("\n", cursor)
                cursor = len(text) if end < 0 else end
                continue
            if text[cursor] == "{":
                braces += 1
            elif text[cursor] == "}":
                braces = max(0, braces - 1)
        cursor += 1
    raise TranslationError(f"Unclosed math environment {name!r} at character {start}.")


def link_boundaries(text, start):
    """Keep a Markdown label translatable, while protecting its link metadata."""
    opening = start + (text.startswith("![", start))
    if opening >= len(text) or text[opening] != "[":
        return ()
    depth, cursor = 1, opening + 1
    while cursor < len(text) and depth:
        if not escaped(text, cursor):
            depth += (text[cursor] == "[") - (text[cursor] == "]")
        cursor += 1
    if depth or cursor >= len(text) or text[cursor] not in "([":
        return ()
    label_end, left = cursor - 1, text[cursor]
    right = ")" if left == "(" else "]"
    depth, quote = 1, None
    cursor += 1
    while cursor < len(text):
        character = text[cursor]
        if not escaped(text, cursor):
            if quote:
                if character == quote:
                    quote = None
            elif character in "\"'" and text[cursor - 1].isspace():
                quote = character
            elif character == left:
                depth += 1
            elif character == right:
                depth -= 1
                if depth == 0:
                    return ((start, opening + 1), (label_end, cursor + 1))
        cursor += 1
    return ()


def markdown_end(text, start, boundaries):
    """Return the end of syntax which must survive prose translation exactly."""
    if start in boundaries:
        return boundaries[start]
    if text.startswith("\r\n", start):
        return start + 2
    if text[start] == "\n":
        return start + 1
    if start == 0 or text[start - 1] == "\n":
        end = text.find("\n", start)
        if end < 0:
            end = len(text)
        line = text[start:end].removesuffix("\r")
        if TABLE_RULE.fullmatch(line) or BLOCK_RULE.fullmatch(line) or REFERENCE.match(line):
            return start + len(line)
        prefix = BLOCK_PREFIX.match(line)[0]
        if prefix.strip():
            return start + len(prefix)
    if escaped(text, start):
        return None
    if text.startswith(("![", "["), start):
        spans = link_boundaries(text, start)
        if spans:
            boundaries.update(spans)
            return boundaries[start]
    if text.startswith("<!--", start):
        end = text.find("-->", start + 4)
        return len(text) if end < 0 else end + 3
    if text[start] == "<":
        match = HTML_TAG.match(text, start) or AUTOLINK.match(text, start)
        if match:
            return match.end()
    if text[start] == "|":
        return start + 1
    if text[start] in "*_~":
        character = text[start]
        cursor = start + 1
        while cursor < len(text) and text[cursor] == character:
            cursor += 1
        before = text[start - 1] if start else " "
        after = text[cursor] if cursor < len(text) else " "
        if (character == "~" and cursor - start != 2
                or character == "_" and before.isalnum() and after.isalnum()
                or before.isspace() and after.isspace()):
            return None
        return cursor
    return None


def split_block_prefix(body):
    """Keep one-line Markdown block structure out of the translation prompt."""
    if ("\n" in body or "\r" in body or TABLE_RULE.fullmatch(body)
            or BLOCK_RULE.fullmatch(body) or REFERENCE.match(body)):
        return "", body
    prefix = BLOCK_PREFIX.match(body)[0]
    if prefix.strip() and body[len(prefix):].strip():
        return prefix, body[len(prefix):]
    return "", body


class TableCell(str):
    """A visible table cell whose generated output must remain one cell."""

    def __new__(cls, value, reference_context=""):
        instance = super().__new__(cls, value)
        instance.reference_context = reference_context
        return instance


class SentenceText(str):
    """A source sentence translated with adjacent sentences as reference."""

    def __new__(cls, value, reference_context="", target_separator=""):
        instance = super().__new__(cls, value)
        instance.reference_context = reference_context
        instance.target_separator = target_separator
        return instance


class MermaidText(str):
    """Visible diagram text; graph grammar stays outside generation."""

    def __new__(cls, label, reference_context=""):
        instance = super().__new__(cls, label.text)
        instance.label = label
        instance.reference_context = reference_context
        return instance


def unit_prefix(text, body):
    return ("", body) if isinstance(text, MermaidText) else split_block_prefix(body)


def unit_protect(text, visible):
    return protect(visible, table_cell=isinstance(text, TableCell),
                   mermaid_label=isinstance(text, MermaidText))


def finish_unit(text, translated):
    if isinstance(text, MermaidText):
        protected = unit_protect(text, str(text))
        return render_label(text.label, translated, protected_spans=protected.mapping.values())
    if isinstance(text, SentenceText):
        return text.target_separator + translated
    return translated


@dataclass(frozen=True)
class Protected:
    text: str
    mapping: dict
    tag_prefix: str
    table_cell: bool = False
    kinds: dict = field(default_factory=dict)

    def normalize(self, translated):
        """Canonicalize generated padding around proven paired emphasis."""
        pattern = re.escape(self.tag_prefix) + r"\d{3,}__"
        expected = list(self.mapping)
        observed = re.findall(pattern, translated)
        if observed != expected:
            raise ProtectedContentError("Protected math/code or Markdown was missing, changed, duplicated or reordered.",
                                        self, translated)
        # A damaged marker must not slip through because it fails the tag regex.
        remaining = translated
        for tag, original in self.mapping.items():
            remaining = remaining.replace(tag, "")
        if self.tag_prefix in remaining:
            raise ProtectedContentError("Malformed protected-content marker in translation.", self, translated)
        pairs = _emphasis_pairs(self)
        for _ in range(len(pairs) + 1):
            previous = translated
            for opening, closing in pairs:
                # Only ASCII horizontal padding moves. A generated newline
                # inside a delimiter boundary requires an explicit retry.
                for marker, is_open in ((opening, True), (closing, False)):
                    position = translated.index(marker)
                    boundary = position + len(marker) if is_open else position
                    match = re.match(r"\s*", translated[boundary:]) if is_open else re.search(r"\s*$", translated[:boundary])
                    padding = match[0]
                    if "\r" in padding or "\n" in padding:
                        raise ProtectedContentError("Protected Markdown emphasis gained an inner line break.", self, translated)
                    if not padding or any(character not in " \t" for character in padding):
                        continue
                    if is_open:
                        translated = (translated[:position] + padding + marker
                                      + translated[boundary + len(padding):])
                    else:
                        translated = (translated[:position - len(padding)] + marker + padding
                                      + translated[position + len(marker):])
            if translated == previous:
                break
        # A model may drop an outside source space even while retaining every
        # marker. After punctuation, that can turn a closing ** into literal
        # Markdown before adjacent text. Preserve the source's proven paired
        # boundaries on both fresh generation and existing cache restoration.
        for opening, closing in pairs:
            for marker, is_open in ((opening, True), (closing, False)):
                source_position = self.text.index(marker)
                source_boundary = source_position if is_open else source_position + len(marker)
                source_padding = (re.search(r"[ \t]+$", self.text[:source_boundary]) if is_open
                                  else re.match(r"[ \t]+", self.text[source_boundary:]))
                if source_padding is None:
                    continue
                position = translated.index(marker)
                boundary = position if is_open else position + len(marker)
                adjacent = translated[:boundary] if is_open else translated[boundary:]
                character = adjacent[-1:] if is_open else adjacent[:1]
                for tag, original in self.mapping.items():
                    if (adjacent.endswith(tag) if is_open else adjacent.startswith(tag)):
                        character = original[-1:] if is_open else original[:1]
                        break
                if character and not character.isspace():
                    translated = translated[:boundary] + source_padding[0] + translated[boundary:]
        return translated

    def restore(self, translated):
        translated = self.normalize(translated)
        for tag, original in self.mapping.items():
            translated = translated.replace(tag, original)
        if self.table_cell:
            opaque = protect(translated, markup=False)
            if ("\n" in opaque.text or "\r" in opaque.text
                    or any(character == "|" and not escaped(opaque.text, index)
                           for index, character in enumerate(opaque.text))):
                raise ProtectedContentError("Translated table cell added an unescaped separator or line break.")
        return translated

    def source_fragment(self, fragment):
        """Restore markers in a slice of masked source while planning a document."""
        if not self.mapping or self.tag_prefix not in fragment:
            return fragment
        return re.sub(re.escape(self.tag_prefix) + r"[0-9]{3,}__",
                      lambda match: self.mapping[match[0]], fragment)

    def readable_italics(self):
        """Expose simple paired italics to the model, keeping all opaque markers protected."""
        if not any(value in ("*", "_") for value in self.mapping.values()):
            return ()
        # Only expose complete, unnested pairs. Other Markdown, math and code
        # already have an ordered-marker recovery path.
        pairs = _emphasis_pairs(self)
        if len(pairs) * 2 != len(self.mapping):
            return ()
        tags = tuple(self.mapping)
        if any(self.mapping[op] not in ("*", "_") for op, _ in pairs):
            return ()
        if pairs != list(zip(tags[::2], tags[1::2])):
            return ()
        # A literal asterisk in the prose would make the mapping ambiguous.
        markers = re.compile(re.escape(self.tag_prefix) + r"\d{3,}__")
        if "*" in markers.sub("", self.text):
            return ()
        return tags

    def encode_italics(self, raw, tags):
        """Recover source delimiters only from corresponding Markdown emphasis in the result."""
        output = protect(raw)
        pairs = _emphasis_pairs(output)
        delimiters = [tag for pair in pairs for tag in pair]
        if (len(delimiters) != len(tags) or delimiters != list(output.mapping)
                or any(output.mapping[tag] != "*" for tag in delimiters)):
            raise ProtectedContentError("Inline italics were missing or damaged.", self, raw)
        pieces = output.text
        # Replace in one pass so a namespace shared by source and target is safe.
        replacements = dict(zip(delimiters, tags))
        return re.sub(re.escape(output.tag_prefix) + r"\d{3,}__", lambda m: replacements[m[0]], pieces)

    def contains_only_protected(self):
        remaining = self.text
        for tag in self.mapping:
            remaining = remaining.replace(tag, "")
        return not remaining.strip()


def protect(text, markup=True, table_cell=False, mermaid_label=False):
    # Include a content-derived namespace: repeated paragraphs use stable tags,
    # and literal marker-looking text cannot collide with generated markers.
    salt = 0
    while True:
        prefix = "__K_" + digest(text + str(salt))[:3 + salt // 4096] + "_"
        if prefix not in text:
            break
        salt += 1
    mapping, kinds, parts, boundaries = {}, {}, [], {}
    position, plain_start = 0, 0
    while position < len(text):
        end, kind = None, None
        if text.startswith(REDACTION_MARKER, position):
            end, kind = position + len(REDACTION_MARKER), "redaction"
        elif text[position] in ("`", "~") and not escaped(text, position):
            end = code_end(text, position)
            if end is not None:
                kind = "code"
        if end is None and text.startswith("\\|", position) and not escaped(text, position):
            end = position + 2  # A literal cell pipe must keep its Markdown escape.
            kind = "markdown"
        if end is None and mermaid_label:
            entity = re.match(r"#(?:\d+|[A-Za-z][A-Za-z0-9]*);"
                              r"|&(?:#\d+|#x[0-9a-fA-F]+|[A-Za-z][A-Za-z0-9]*);",
                              text[position:])
            if entity:
                end, kind = position + entity.end(), "code"
        if end is None and not escaped(text, position):
            end = math_environment_end(text, position)
            if end is not None:
                kind = "math"
        if end is None and not escaped(text, position):
            for opening, closing in (("\\(", "\\)"), ("\\[", "\\]"),
                                     ("$$", "$$"), ("$", "$")):
                if not text.startswith(opening, position):
                    continue
                end = math_end(text, position, opening, closing)
                if end is None and opening != "$":
                    raise TranslationError(f"Unclosed math delimiter {opening!r} at character {position}.")
                if end is not None:
                    kind = "math"
                break
        if end is None and markup:
            end = markdown_end(text, position, boundaries)
            if end is not None:
                kind = "markdown"
        if end is None:
            candidate = PROTECTION_START.search(text, position + 1)
            position = candidate.start() if candidate else len(text)
            continue
        tag = f"{prefix}{len(mapping):03d}__"
        mapping[tag] = text[position:end]
        kinds[tag] = kind
        parts.extend((text[plain_start:position], tag))
        position = plain_start = end
    parts.append(text[plain_start:])
    return Protected("".join(parts), mapping, prefix, table_cell, kinds)


def protected_fallback_parts(protected, hold_code=False):
    """Hold Markdown, redactions and optionally code outside prose runs."""
    cursor = 0
    for marker, kind in protected.kinds.items():
        if kind not in ("markdown", "redaction") and not (hold_code and kind == "code"):
            continue
        position = protected.text.index(marker, cursor)
        if position > cursor:
            yield True, protected.text[cursor:position]
        yield False, marker
        cursor = position + len(marker)
    if cursor < len(protected.text):
        yield True, protected.text[cursor:]


def inline_fallback_eligible(protected, hold_code=False):
    return (any(kind in ("markdown", "redaction") or (hold_code and kind == "code")
                for kind in protected.kinds.values())
            and sum(translate for translate, _ in protected_fallback_parts(protected, hold_code)) <= 32)


def _markdown_damage_only(error):
    protected, raw = error.protected, error.raw
    if protected is None or raw is None or not inline_fallback_eligible(protected):
        return False
    opaque = [tag for tag, kind in protected.kinds.items() if kind in ("math", "code")]
    observed = re.findall(re.escape(protected.tag_prefix) + r"\d{3,}__", raw)
    return [tag for tag in observed if tag in opaque] == opaque


def _code_fallback_eligible(error):
    """Discard damaged code output and rebuild around source-held code spans.

    Formula damage still fails. The failed output is only inspected for this
    gate; none of its translated prose or damaged markers are reused.
    """
    protected, raw = error.protected, error.raw
    if (protected is None or raw is None
            or "code" not in protected.kinds.values()
            or not inline_fallback_eligible(protected, hold_code=True)):
        return False
    formulas = [tag for tag, kind in protected.kinds.items() if kind == "math"]
    observed = re.findall(re.escape(protected.tag_prefix) + r"\d{3,}__", raw)
    return [tag for tag in observed if tag in formulas] == formulas


def _fallback_leaf(protected, text):
    mapping = {tag: value for tag, value in protected.mapping.items() if tag in text}
    return Protected(text, mapping, protected.tag_prefix, protected.table_cell,
                     {tag: protected.kinds[tag] for tag in mapping})


def _emphasis_pairs(protected):
    positions, source, cursor = {}, [], 0
    original_end = 0
    for tag, value in protected.mapping.items():
        position = protected.text.index(tag, cursor)
        source.append(protected.text[cursor:position])
        start = original_end + position - cursor
        positions[tag] = start
        source.append(value)
        original_end = start + len(value)
        cursor = position + len(tag)
    source.append(protected.text[cursor:])
    original = "".join(source)
    stack, pairs = [], []
    for tag, kind in protected.kinds.items():
        value = protected.mapping[tag]
        if kind != "markdown" or value not in ("*", "**", "***", "_", "__", "___", "~~"):
            continue
        start, end = positions[tag], positions[tag] + len(value)
        before = original[start - 1] if start else " "
        after = original[end] if end < len(original) else " "
        left_punctuation = unicodedata.category(before).startswith(("P", "S"))
        right_punctuation = unicodedata.category(after).startswith(("P", "S"))
        opens = not after.isspace() and (not right_punctuation or before.isspace() or left_punctuation)
        closes = not before.isspace() and (not left_punctuation or after.isspace() or right_punctuation)
        if value[0] == "_":
            opens = opens and (not closes or left_punctuation)
            closes = closes and (not opens or right_punctuation)
        if closes and stack and stack[-1][0] == value:
            _, opening = stack.pop()
            pairs.append((opening, tag))
        elif opens:
            stack.append((value, tag))
    return pairs


def _fallback_roles(protected):
    roles, openings = {}, []
    for tag, kind in protected.kinds.items():
        if kind != "markdown":
            continue
        value = protected.mapping[tag]
        if value in ("*", "**", "***", "_", "__", "___", "~~"):
            closing = bool(openings and openings[-1] == value)
            roles[tag] = "close" if closing else "open"
            if closing:
                openings.pop()
            else:
                openings.append(value)
        elif value in ("[", "!["):
            roles[tag] = "open"
        elif value.startswith("](") or value.startswith("]["):
            roles[tag] = "close"
    return roles


def _append_fallback_prose(parts, translated, roles, protected, target_language):
    """Add target word spacing outside held inline Markdown delimiters."""
    index = len(parts)
    while index > 0 and parts[index - 1] in roles:
        index -= 1
    previous = parts[index - 1] if index else ""
    for tag, value in protected.mapping.items():
        previous = previous.replace(tag, value)
    previous_opaque = next((tag for tag in protected.mapping if index and parts[index - 1].endswith(tag)), None)
    next_opaque = next((tag for tag in protected.mapping if translated.startswith(tag)), None)
    previous_word = bool(previous and previous[-1].isalnum() or previous_opaque)
    next_word = bool(translated and translated[0].isalnum() or next_opaque)
    code_boundary = (previous_opaque and protected.kinds[previous_opaque] == "code"
                     or next_opaque and protected.kinds[next_opaque] == "code")
    if ((index < len(parts) or code_boundary)
            and index > 0 and previous_word and next_word):
        boundary = next((position for position in range(index, len(parts))
                         if roles[parts[position]] == "open"), len(parts))
        parts.insert(boundary, " ")
    parts.append(translated)


def paragraph_parts(text):
    # Only opaque blocks hide blank lines here. Markdown newlines must remain
    # visible to this splitter, then be protected inside each translated part.
    protected = protect(text, markup=False)
    parts = re.split(r"(\r?\n[ \t]*\r?\n(?:[ \t]*\r?\n)*)", protected.text)
    for index, part in enumerate(parts):
        if index % 2:
            yield False, part
        else:
            yield True, protected.source_fragment(part)


def _table_cells(line):
    """Find cell spans in a row whose opaque math/code is already masked."""
    if "|" not in line or len(line) - len(line.lstrip(" ")) > 3 or line.startswith("\t"):
        return None
    pipes = [position for position, character in enumerate(line)
             if character == "|" and not escaped(line, position)]
    if not pipes:
        return None
    start, end = 0, len(line)
    if not line[:pipes[0]].strip():
        start = pipes.pop(0) + 1
    if pipes and not line[pipes[-1] + 1:].strip():
        end = pipes.pop()
    boundaries = [start, *(position + 1 for position in pipes)]
    ends = [*pipes, end]
    return list(zip(boundaries, ends))


def diagram_document_parts(text):
    """Expose only supported Mermaid labels inside otherwise opaque fences."""
    for should_translate, paragraph in paragraph_parts(text):
        if not should_translate or ("```" not in paragraph and "~~~" not in paragraph):
            yield should_translate, paragraph
            continue
        opaque = protect(paragraph, markup=False)

        cursor = 0
        for marker, source in opaque.mapping.items():
            if opaque.kinds[marker] != "code":
                continue
            opening = re.match(r"(`{3,}|~{3,})[ \t]*mermaid[ \t]*\r?\n", source, re.I)
            if opening is None:
                continue
            closing = re.search(r"(?m)^ {0,3}" + re.escape(opening[1][0])
                                + "{" + str(len(opening[1])) + r",}[ \t]*\r?$", source[opening.end():])
            body_end = opening.end() + closing.start() if closing else len(source)
            body = source[opening.end():body_end]
            labels = extract_labels(body)
            if not labels:
                continue
            position = opaque.text.index(marker, cursor)
            if position > cursor:
                yield True, opaque.source_fragment(opaque.text[cursor:position])
            yield False, source[:opening.end()]
            previous = 0
            # Whole diagrams are reference only; never cut a label or directive
            # in half to squeeze it into a prompt's context budget.
            reference = "Original Mermaid diagram:\n" + body if len(body) <= 768 else ""
            for label in labels:
                yield False, body[previous:label.start]
                context = f"Mermaid {label.kind} label (label-only-v1)."
                if reference:
                    context += "\n\n" + reference
                yield True, MermaidText(label, context)
                previous = label.end
            yield False, body[previous:] + source[body_end:]
            cursor = position + len(marker)
        if cursor < len(opaque.text):
            yield True, opaque.source_fragment(opaque.text[cursor:])


def translation_parts(text):
    """Translate prose units while copying table/list block syntax externally.

    Ordinary prose paragraphs remain intact. Tables require a header followed
    by an actual delimiter row; arithmetic pipes and opaque math/code pipes
    cannot create a table or split a cell. The concatenated parts equal input.
    """
    heading, introduction = "", ""
    for should_translate, paragraph in diagram_document_parts(text):
        if isinstance(paragraph, MermaidText):
            yield True, paragraph
            continue
        if not should_translate or not paragraph:
            yield should_translate, paragraph
            continue
        opaque = protect(paragraph, markup=False)
        lines = opaque.text.splitlines(keepends=True)
        original = opaque.source_fragment

        def line_body(line):
            return line.removesuffix("\n").removesuffix("\r")

        def external_row(line, cells, reference_context):
            cursor = 0
            for start, end in cells:
                yield False, original(line[cursor:start])
                cell = original(line[start:end])
                left = len(cell) - len(cell.lstrip(" \t"))
                right = len(cell.rstrip(" \t"))
                if left < right:
                    yield False, cell[:left]
                    yield True, TableCell(cell[left:right], reference_context)
                    yield False, cell[right:]
                else:
                    yield False, cell
                cursor = end
            yield False, original(line[cursor:])

        cursor, plain = 0, []
        while cursor < len(lines):
            line = line_body(lines[cursor])
            cells = _table_cells(line)
            following = line_body(lines[cursor + 1]) if cursor + 1 < len(lines) else ""
            rule_cells = _table_cells(following)
            table = (cells is not None and rule_cells is not None
                     and len(cells) == len(rule_cells)
                     and all(re.fullmatch(r"[ \t]*:?-{3,}:?[ \t]*", following[start:end])
                             for start, end in rule_cells))
            block_prefix = BLOCK_PREFIX.match(line)[0]
            # Single-line block prefixes already stay outside inference in
            # paragraph(); preserve their exact existing cache identities.
            structured_line = (len(lines) > 1 and bool(block_prefix.strip())
                               and not BLOCK_RULE.fullmatch(line))
            if not table and not structured_line:
                plain.append(lines[cursor])
                cursor += 1
                continue
            if plain:
                value = original("".join(plain))
                yield True, value
                if len(value.strip()) <= 256:
                    introduction = value.strip()
                plain = []
            if table:
                end = cursor + 2
                rows = [(cursor, cells)]
                while end < len(lines):
                    body = line_body(lines[end])
                    row_cells = _table_cells(body)
                    if row_cells is None:
                        break
                    rows.append((end, row_cells))
                    end += 1
                header = original(line)
                whole_table = original("".join(lines[cursor:end])).rstrip()
                for index, row_cells in rows:
                    reference = table_reference_context(heading, introduction, header,
                                                        original(line_body(lines[index])), whole_table)
                    yield from external_row(lines[index], row_cells, reference)
                    if index == cursor:
                        yield False, original(lines[cursor + 1])
                cursor = end
                continue
            visible = line[len(block_prefix):]
            if re.match(r"^[ \t]{0,3}#{1,6}[ \t]+", line):
                heading, introduction = original(visible), ""
            yield False, original(block_prefix)
            yield True, original(visible)
            yield False, original(lines[cursor][len(line):])
            cursor += 1
        if plain:
            value = original("".join(plain))
            yield True, value
            title = re.match(r"^[ \t]{0,3}#{1,6}[ \t]+([^\r\n]+)", value)
            if title:
                heading, introduction = title[1], ""
            elif len(value.strip()) <= 256:
                introduction = value.strip()


def table_reference_context(heading, introduction, header, row, whole_table):
    """Select complete reference units, without cutting source cells in half."""
    sections, remaining = [], 768
    for label, value in (("Section", heading), ("Introduction", introduction),
                         ("Table column headings", header), ("Current table row", row),
                         ("Original table", whole_table if len(whole_table) <= 768 else "")):
        section = f"{label}:\n{value}" if value else ""
        if section and len(section) <= remaining:
            sections.append(section)
            remaining -= len(section) + 2
    return "\n\n".join(sections)


def unit_context(text, caller_context=""):
    reference = text.reference_context if isinstance(text, (TableCell, MermaidText, SentenceText)) else ""
    return "\n\n".join(value for value in (caller_context, reference) if value)


def unit_identity(runtime, prompt, source, source_language, target_language, table_cell=False):
    fields = {"runtime": runtime, "prompt": prompt, "source": source,
              "source_language": source_language, "target_language": target_language}
    if table_cell:
        fields["table_cell"] = True
    return digest(canonical(fields))


def make_prompt(protected, source_language, target_language, glossary, context, fragment=False):
    terminology = "\n".join(f"{source} -> {target}"
                            for source, target in sorted(glossary.items()))
    prompt = ""
    if terminology:
        prompt += f"Reference terminology:\n{terminology}\n\n"
    if context:
        prompt += f"Reference context:\n{context}\n\n"
    source = "" if source_language.casefold() == "auto" else f" from {source_language}"
    prompt += f"Translate the following text{source} into {target_language}. "
    if fragment:
        prompt += "Keep this fragment incomplete and preserve its punctuation. "
    elif context.startswith(SENTENCE_REFERENCE_PREFIX):
        prompt += "Translate only the sentence below. "
    if protected.mapping:
        prompt += "Copy all placeholder tokens exactly and in order. "
    return prompt + "Return only the translation.\n\n" + protected.text


def prose_only(protected, text=None):
    """Exclude protected source spans and newly emitted math/code from checks."""
    plain = protected.text if text is None else text
    for tag in protected.mapping:
        plain = plain.replace(tag, " ")
    if text is not None:
        # New code/math surrounding a target term must not satisfy a prose
        # requirement either. The exact original markers are checked first.
        generated = protect(plain)
        plain = generated.text
        for tag in generated.mapping:
            plain = plain.replace(tag, " ")
    return plain


def literal_term_present(text, term, language):
    if any(unicodedata.category(char) == "Lo" for char in term):
        return term.casefold() in text.casefold()
    return re.search(r"(?<!\w)" + re.escape(term.casefold()) + r"(?!\w)",
                     text.casefold()) is not None


def applicable_terms(protected, glossary, source_language, target_language):
    plain, selected, targets = prose_only(protected), [], set()
    for source, target in sorted(glossary.items()):
        normalized = target.casefold()
        if normalized not in targets and literal_term_present(plain, source, source_language):
            selected.append((source, target))
            targets.add(normalized)
    return tuple(selected)


def missing_terms(protected, raw, required_terms, target_language):
    if not required_terms:
        return ()
    plain = prose_only(protected, raw)
    return tuple((source, target) for source, target in required_terms
                 if not literal_term_present(plain, target, target_language))


def targeted_glossary_prompt(prompt, missing):
    terms = "\n".join(f"{source} -> {target}" for source, target in missing)
    return f"Use these exact terms:\n{terms}\n\n" + prompt


def format_repair_prompt(prompt):
    return "Keep every placeholder unchanged and in order.\n\n" + prompt


class ExactCache:
    def __init__(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(path)
        self.connection.execute(
            "CREATE TABLE IF NOT EXISTS translations "
            "(identity TEXT PRIMARY KEY, raw TEXT NOT NULL, sha256 TEXT NOT NULL)"
        )

    def get(self, identity):
        row = self.connection.execute(
            "SELECT raw, sha256 FROM translations WHERE identity=?", (identity,)
        ).fetchone()
        if row is None:
            return None
        if digest(row[0]) != row[1]:
            raise TranslationError("Translation cache integrity check failed.")
        return row[0]

    def put(self, identity, raw):
        with self.connection:
            self.connection.execute("INSERT OR REPLACE INTO translations VALUES (?, ?, ?)",
                                    (identity, raw, digest(raw)))

    def close(self):
        self.connection.close()


@dataclass
class ParagraphWork:
    protected: Protected
    prompt: str
    identity: str
    prompt_tokens: int = 0
    completion_requests: int = 0
    generation_ms: float = 0.0
    required_terms: tuple = ()
    target_language: str = ""
    glossary_retries: int = 0
    glossary_failures: int = 0
    format_retries: int = 0
    format_failures: int = 0
    format_fallbacks: int = 0
    fallback_units: int = 0
    source_language: str = "auto"
    glossary: dict = field(default_factory=dict)
    context: str = ""
    code_held: bool = False
    mermaid_label: bool = False


class TranslationClient:
    def __init__(self, model_port, *, cache=None,
                 generation_tokens=512, context_limit=None, sampling=None,
                 runtime_id="", timeout=180, workers=1, strict_glossary=False,
                 repair_format=True):
        startup = time.perf_counter()
        self._owner_thread = threading.get_ident()
        self._translating = False
        if not isinstance(strict_glossary, bool):
            raise TranslationError("Strict glossary must be a boolean.")
        self.strict_glossary = strict_glossary
        if not isinstance(repair_format, bool):
            raise TranslationError("Format repair must be a boolean.")
        self.repair_format = repair_format
        if isinstance(workers, bool) or not isinstance(workers, int) or not 1 <= workers <= 4:
            raise TranslationError("Choose between 1 and 4 translation workers.")
        if type(model_port) is not int or not 1 <= model_port <= 65535:
            raise TranslationError("Specify a local model port from 1 to 65535.")
        if cache and not runtime_id.strip():
            raise TranslationError("Set --runtime-id to identify the model before enabling the cache.")
        self.model_port, self.timeout = model_port, timeout
        props = self.http("/props")
        server_slots = props.get("total_slots", 1)
        if (isinstance(server_slots, bool) or not isinstance(server_slots, int)
                or server_slots < 1):
            raise TranslationError("Server did not report a valid slot count.")
        if workers > server_slots:
            raise TranslationError(f"Requested {workers} workers but server exposes {server_slots} slots.")
        self.workers = workers
        actual_context = props.get("default_generation_settings", {}).get("n_ctx")
        if isinstance(actual_context, bool) or not isinstance(actual_context, int) or actual_context < 1:
            raise TranslationError("Server did not report an actual per-slot context size.")
        if context_limit is not None and not 1 <= context_limit <= actual_context:
            raise TranslationError("Requested context limit exceeds the server's actual per-slot context.")
        self.context = context_limit if context_limit is not None else actual_context
        if not 1 <= generation_tokens < self.context:
            raise TranslationError("Output reservation must be positive and smaller than context size.")
        self.generation_tokens = generation_tokens
        self.sampling = checked_sampling(sampling or {})
        models = self.http("/v1/models").get("data", [])
        if len(models) != 1 or not models[0].get("id"):
            raise TranslationError("Expected one active server model and a nonempty model alias.")
        self.identity = {"model_alias": models[0]["id"],
                         "build_info": props.get("build_info"), "runtime_id": runtime_id,
                         "chat_template": props.get("chat_template"), "context": self.context,
                         "server_slots": server_slots,
                         "workers": workers,
                         "server_defaults": props.get("default_generation_settings", {}).get("params"),
                         "prompt_version": PROMPT_VERSION, "sampling": self.sampling,
                         "generation_tokens": generation_tokens}
        if strict_glossary:
            self.identity["strict_glossary_policy"] = {"strict": True, **STRICT_GLOSSARY_POLICY}
        if repair_format:
            self.identity["format_repair_policy"] = {"enabled": True, **FORMAT_REPAIR_POLICY}
        self.cache = ExactCache(cache) if cache else None
        self.stats = {"paragraphs": 0, "completion_requests": 0, "cache_hits": 0,
                      "protected_only": 0, "prompt_tokens": 0, "generation_ms": 0.0,
                      "coalesced_paragraphs": 0, "workers": workers, "max_inflight": 0}
        self.stats.update({"glossary_retries": 0, "glossary_failures": 0})
        self.stats.update({"format_retries": 0, "format_failures": 0})
        self.stats.update({"format_fallbacks": 0, "fallback_units": 0})
        self.stats["startup_ms"] = (time.perf_counter() - startup) * 1000

    def http(self, endpoint, body=None):
        data = None if body is None else json.dumps(body, ensure_ascii=False).encode("utf-8")
        # A direct loopback connection ignores environment proxies and redirects.
        with closing(http.client.HTTPConnection("127.0.0.1", self.model_port,
                                                timeout=self.timeout)) as connection:
            try:
                connection.request("GET" if body is None else "POST", endpoint, data,
                                   {"Content-Type": "application/json"})
                with connection.getresponse() as response:
                    if response.status != 200:
                        raise TranslationError(f"Local server {endpoint} returned HTTP {response.status}.")
                    return json.load(response)
            except (OSError, http.client.HTTPException, ValueError) as exc:
                raise TranslationError(f"Check the local model server at port {self.model_port}.") from exc

    def _check_owner(self):
        if threading.get_ident() != self._owner_thread:
            raise TranslationError("TranslationClient must be used from its owning thread.")

    def _generate_once(self, work, prompt, sampling, cancellation=None):
        def check_cancelled():
            if cancellation is not None and cancellation.is_set():
                raise TranslationError("Translation batch was cancelled after a paragraph failed.")

        check_cancelled()
        rendered = self.http("/apply-template", {"messages": [{"role": "user", "content": prompt}]})["prompt"]
        check_cancelled()
        tokens = self.http("/tokenize", {"content": rendered, "add_special": True,
                                         "parse_special": True})["tokens"]
        if len(tokens) + self.generation_tokens > self.context:
            raise TranslationError(
                f"Paragraph needs {len(tokens)} prompt tokens plus {self.generation_tokens} output "
                f"tokens. The context limit is {self.context}. Split this paragraph at a reviewed boundary "
                "or launch with a larger validated context."
            )
        work.prompt_tokens += len(tokens)
        check_cancelled()
        started = time.perf_counter()
        work.completion_requests += 1
        try:
            result = self.http("/completion", {"prompt": rendered, "n_predict": self.generation_tokens,
                                               **sampling, "cache_prompt": bool(self.cache), "stream": False})
        finally:
            work.generation_ms += (time.perf_counter() - started) * 1000
        check_cancelled()
        # Current native llama.cpp uses stop_type; older versions use boolean
        # stopped_eos. Prefer the modern field and reject contradictory flags.
        finished_eos = (result.get("stop_type") == "eos" if "stop_type" in result
                        else result.get("stopped_eos") is True)
        if (result.get("truncated") is not False or not finished_eos
                or ("stopped_eos" in result and result["stopped_eos"] is not True)
                or result.get("stopped_limit") is True):
            raise TranslationError("The model stopped early. Check the output token limit.")
        raw = result.get("content")
        if not isinstance(raw, str) or not raw.strip():
            raise TranslationError("Server returned an empty or invalid translation.")
        raw = work.protected.normalize(raw)
        work.protected.restore(raw)
        if (work.code_held
                and "code" in protect(raw, markup=False).kinds.values()):
            raise GeneratedCodeError("Translated prose fragment added code from reference context.",
                                     work.protected, raw)
        return raw

    def _generate(self, work, sampling, cancellation=None):
        def checked_generation(prompt):
            try:
                return self._generate_once(work, prompt, sampling, cancellation)
            except ProtectedContentError as exc:
                if not self.repair_format:
                    raise
                if work.format_retries >= FORMAT_REPAIR_POLICY["max_retries"]:
                    work.format_failures += 1
                    return self._recover_format(work, exc, sampling, cancellation)
                work.format_retries += 1
                try:
                    return self._generate_once(work, format_repair_prompt(prompt), sampling, cancellation)
                except ProtectedContentError as retry_error:
                    work.format_failures += 1
                    return self._recover_format(work, retry_error, sampling, cancellation)

        raw = checked_generation(work.prompt)
        missing = missing_terms(work.protected, raw, work.required_terms, work.target_language)
        if missing:
            work.glossary_retries += 1
            raw = checked_generation(targeted_glossary_prompt(work.prompt, missing))
            missing = missing_terms(work.protected, raw, work.required_terms, work.target_language)
            if missing:
                work.glossary_failures += 1
                raise StrictGlossaryError("Strict glossary terms missing after one retry. "
                                          "Review literal glossary variants.")
        return raw

    def _recover_format(self, work, error, sampling, cancellation=None):
        if _markdown_damage_only(error):
            try:
                return self._generate_fallback(work, sampling, cancellation)
            except ProtectedContentError as leaf_error:
                # A Markdown-only recovery still asks prose leaves to retain
                # code. If that fails, restart from the parent source once,
                # holding code too. Damaged formulas remain fatal.
                if (not _code_fallback_eligible(leaf_error)
                        or not inline_fallback_eligible(work.protected, hold_code=True)):
                    raise
                return self._generate_fallback(work, sampling, cancellation, hold_code=True)
        if _code_fallback_eligible(error):
            return self._generate_fallback(work, sampling, cancellation, hold_code=True)
        raise error

    def _generate_subunit(self, parent, leaf, raw_prefix, sampling, cancellation=None):
        """Streaming adapters may display this leaf after a host-held prefix."""
        return self._generate_once(leaf, leaf.prompt, sampling, cancellation)

    def _generate_fallback(self, work, sampling, cancellation=None, hold_code=False):
        work.format_fallbacks += 1
        source = work.protected.restore(work.protected.text)
        reference = f"Original paragraph:\n{source}" if len(source) <= 768 else ""
        context = "\n\n".join(value for value in (work.context, reference) if value)
        parts, roles = [], _fallback_roles(work.protected)
        for translate, part in protected_fallback_parts(work.protected, hold_code):
            if cancellation is not None and cancellation.is_set():
                raise TranslationError("Translation batch was cancelled after a paragraph failed.")
            if not translate:
                if hold_code and work.protected.kinds[part] == "code":
                    _append_fallback_prose(parts, part, roles, work.protected, work.target_language)
                else:
                    parts.append(part)
                continue
            leaf = _fallback_leaf(work.protected, part.strip())
            plain = prose_only(leaf)
            if not any(character.isalpha() for character in plain):
                parts.append(part)
                continue
            leading = part[:len(part) - len(part.lstrip())]
            trailing = part[len(part.rstrip()):]
            if leading:
                parts.append(leading)
            child = ParagraphWork(leaf, make_prompt(leaf, work.source_language, work.target_language,
                                                   work.glossary, context, fragment=hold_code), "",
                                  target_language=work.target_language, code_held=hold_code)
            work.fallback_units += 1
            try:
                try:
                    raw = self._generate_subunit(work, child, "".join(parts), sampling, cancellation)
                except GeneratedCodeError:
                    if not context:
                        raise
                    # Remove reference text once if the model copied a code
                    # snippet into a prose gap. Both attempts must pass the
                    # same math/marker gate and reject any generated code.
                    child.prompt = make_prompt(leaf, work.source_language, work.target_language,
                                               work.glossary, "", fragment=True)
                    raw = self._generate_subunit(work, child, "".join(parts), sampling, cancellation)
            finally:
                for field in ("prompt_tokens", "completion_requests", "generation_ms"):
                    setattr(work, field, getattr(work, field) + getattr(child, field))
            _append_fallback_prose(parts, raw.strip(), roles, work.protected, work.target_language)
            if trailing:
                parts.append(trailing)
        raw = "".join(parts)
        work.protected.restore(raw)
        return raw

    def _validate_cached_terms(self, protected, raw, required_terms, target_language):
        if missing_terms(protected, raw, required_terms, target_language):
            raise TranslationError("Cached translation does not satisfy the strict glossary contract.")

    def _record_work(self, work):
        for field in ("prompt_tokens", "completion_requests", "generation_ms",
                      "glossary_retries", "glossary_failures", "format_retries", "format_failures",
                      "format_fallbacks", "fallback_units"):
            self.stats[field] += getattr(work, field)

    def paragraph(self, text, source_language, target_language, glossary, context):
        self._check_owner()
        if not text.strip():
            return text
        self.stats["paragraphs"] += 1
        leading = text[:len(text) - len(text.lstrip())]
        trailing = text[len(text.rstrip()):]
        body = text.strip()
        block_prefix, visible = unit_prefix(text, body)
        protected = unit_protect(text, visible)
        if protected.contains_only_protected():
            self.stats["protected_only"] += 1
            return text
        leading += block_prefix
        prompt = make_prompt(protected, source_language, target_language, glossary, unit_context(text, context))
        required = (applicable_terms(protected, glossary, source_language, target_language)
                    if self.strict_glossary else ())
        identity = unit_identity(self.identity, prompt, body, source_language, target_language,
                                 protected.table_cell)
        cached = self.cache.get(identity) if self.cache else None
        if cached is not None:
            restored = protected.restore(cached)
            self._validate_cached_terms(protected, cached, required, target_language)
            self.stats["cache_hits"] += 1
            return finish_unit(text, leading + restored.strip() + trailing)
        work = ParagraphWork(protected, prompt, identity, required_terms=required,
                             target_language=target_language, source_language=source_language,
                             glossary=dict(glossary), context=unit_context(text, context),
                             mermaid_label=isinstance(text, MermaidText))
        try:
            raw = self._generate(work, self.sampling)
        finally:
            self._record_work(work)
        restored = protected.restore(raw)
        if self.cache:
            self.cache.put(identity, raw)
        return finish_unit(text, leading + restored.strip() + trailing)

    def _translate_parallel(self, text, source_language, target_language, glossary, context):
        # Only the owner touches SQLite, stats and final output. Workers perform
        # independent HTTP requests; no connection crosses a thread boundary.
        runtime = json.loads(canonical(self.identity))
        sampling = dict(self.sampling)
        output, groups = [], {}
        for translate, part in translation_parts(text):
            if not translate or not part.strip():
                output.append(part)
                continue
            self.stats["paragraphs"] += 1
            body = part.strip()
            leading = part[:len(part) - len(part.lstrip())]
            trailing = part[len(part.rstrip()):]
            block_prefix, visible = unit_prefix(part, body)
            protected = unit_protect(part, visible)
            if protected.contains_only_protected():
                self.stats["protected_only"] += 1
                output.append(part)
                continue
            leading += block_prefix
            prompt = make_prompt(protected, source_language, target_language, glossary, unit_context(part, context))
            required = (applicable_terms(protected, glossary, source_language, target_language)
                        if self.strict_glossary else ())
            identity = unit_identity(runtime, prompt, body, source_language, target_language,
                                     protected.table_cell)
            cached = self.cache.get(identity) if self.cache else None
            if cached is not None:
                restored = protected.restore(cached)
                self._validate_cached_terms(protected, cached, required, target_language)
                output.append(finish_unit(part, leading + restored.strip() + trailing))
                self.stats["cache_hits"] += 1
                continue
            if identity in groups:
                self.stats["coalesced_paragraphs"] += 1
            else:
                groups[identity] = ParagraphWork(protected, prompt, identity,
                    required_terms=required, target_language=target_language, source_language=source_language,
                    glossary=dict(glossary), context=unit_context(part, context),
                    mermaid_label=isinstance(part, MermaidText))
            output.append((identity, protected, leading, trailing, part))
        if not groups:
            return "".join(output)
        cancellation = threading.Event()
        raw_results = {}
        with ThreadPoolExecutor(max_workers=self.workers, thread_name_prefix="translation") as executor:
            pending = iter(groups.items())
            futures = {}

            def admit():
                while len(futures) < self.workers:
                    item = next(pending, None)
                    if item is None:
                        break
                    identity, work = item
                    futures[executor.submit(self._generate, work, sampling, cancellation)] = identity
                    self.stats["max_inflight"] = max(self.stats["max_inflight"], len(futures))

            try:
                admit()
                while futures:
                    completed, _ = wait(futures, return_when=FIRST_COMPLETED)
                    # Validate every finished request before admitting more;
                    # one failure stops new work even if a peer also finished.
                    for future in completed:
                        raw_results[futures.pop(future)] = future.result()
                    admit()
            except BaseException:
                cancellation.set()
                for future in futures:
                    future.cancel()
                raise
            finally:
                # Running HTTP calls cannot be interrupted safely. Drain them
                # before reading their metrics; subsequent stages see the flag.
                executor.shutdown(wait=True, cancel_futures=cancellation.is_set())
                for work in groups.values():
                    self._record_work(work)
        for index, part in enumerate(output):
            if isinstance(part, tuple):
                identity, protected, leading, trailing, source = part
                output[index] = finish_unit(source, leading + protected.restore(raw_results[identity]).strip() + trailing)
        # A failed document contributes no new entries. Commit only after every
        # generation and every ordered protected-content check has succeeded.
        if self.cache:
            with self.cache.connection:
                self.cache.connection.executemany("INSERT OR REPLACE INTO translations VALUES (?, ?, ?)",
                    [(identity, raw, digest(raw)) for identity, raw in raw_results.items()])
        return "".join(output)

    def translate(self, text, source_language="auto", target_language="", glossary=None, context=""):
        self._check_owner()
        if self._translating:
            raise TranslationError("A TranslationClient cannot translate overlapping documents.")
        source_language, target_language = document_languages(source_language, target_language)
        glossary = {} if glossary is None else glossary
        if (not isinstance(glossary, dict) or any(not isinstance(key, str) or not key or
                not isinstance(value, str) or not value for key, value in glossary.items())):
            raise TranslationError("Glossary must be a JSON object of nonempty source/target strings.")
        glossary = dict(glossary)
        if not isinstance(context, str):
            raise TranslationError("Reference context must be text.")
        self._translating = True
        try:
            if self.workers > 1:
                return self._translate_parallel(text, source_language, target_language, glossary, context)
            return "".join(self.paragraph(part, source_language, target_language, glossary, context)
                           if translate else part for translate, part in translation_parts(text))
        finally:
            self._translating = False

    def close(self):
        self._check_owner()
        if self.cache:
            self.cache.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="UTF-8 Markdown, plain text, or PDF")
    parser.add_argument("--extract-only", action="store_true",
                        help="Extract PDF text to Markdown without connecting to a translation backend")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--model-port", type=int, help="Port of llama-server on 127.0.0.1")
    parser.add_argument("--source", default="auto", help="Source language (optional)")
    parser.add_argument("--target", default="", help="Target language (required for translation)")
    parser.add_argument("--glossary", type=Path, help="Reviewed source -> target JSON object")
    parser.add_argument("--strict-glossary", action="store_true",
                        help="Require literal terms in prose with one retry for missing terms.")
    parser.add_argument("--context-file", type=Path, help="Reference text included in cache identity")
    parser.add_argument("--redact", action="store_true", help="Mask detected private information before translation")
    parser.add_argument("--redact-terms-file", type=Path,
                        help="UTF-8 list of additional exact terms, one per line (enables redaction)")
    parser.add_argument("--cache", type=Path, help="Optional SQLite file. Requires --runtime-id.")
    parser.add_argument("--generation-tokens", type=int, default=512)
    parser.add_argument("--workers", type=int, default=1, help="1 to 4 concurrent paragraphs within the server slot limit")
    parser.add_argument("--context-limit", type=int, help="Optional limit within the server context")
    parser.add_argument("--temperature", type=float, default=SAMPLING["temperature"])
    parser.add_argument("--seed", type=int, default=SAMPLING["seed"])
    parser.add_argument("--runtime-id", default="", help="Change this identifier whenever the model or server settings change")
    args = parser.parse_args()
    if args.output and args.input.resolve() == args.output.resolve():
        parser.error("Choose an output file separate from the input.")
    if args.input.suffix.lower() == ".pdf":
        from pdf_documents import extract_pdf

        if args.output and args.output.suffix.lower() == ".pdf":
            parser.error("PDF translations are text. Use an output extension such as .md or .txt.")
        source_text = extract_pdf(args.input).text
    else:
        if args.extract_only:
            parser.error("--extract-only requires a PDF input.")
        source_text = read_utf8(args.input)
    glossary, context = None, ""
    if not args.extract_only:
        source, target = document_languages(args.source, args.target)
        glossary = json.loads(read_utf8(args.glossary)) if args.glossary else None
        context = read_utf8(args.context_file) if args.context_file else ""
    redact = args.redact or args.redact_terms_file is not None
    if redact:
        terms = []
        if args.redact_terms_file:
            terms.extend(read_utf8(args.redact_terms_file).splitlines())
        source_text, glossary, context = redact_translation_inputs(source_text, terms, glossary, context)
    result = source_text
    if not args.extract_only:
        client = TranslationClient(args.model_port, cache=None if redact else args.cache,
                                   generation_tokens=args.generation_tokens, context_limit=args.context_limit,
                                   sampling={"temperature": args.temperature, "seed": args.seed},
                                   runtime_id=args.runtime_id, workers=args.workers,
                                   strict_glossary=args.strict_glossary)
        try:
            result = client.translate(source_text, source, target, glossary, context)
        finally:
            client.close()
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary_name = tempfile.mkstemp(prefix=args.output.name + ".",
                                                     suffix=".partial", dir=args.output.parent)
        temporary = Path(temporary_name)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as stream:
                stream.write(result)
            temporary.replace(args.output)
        finally:
            temporary.unlink(missing_ok=True)
    else:
        sys.stdout.write(result)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (TranslationError, OSError, ValueError, KeyError, sqlite3.Error) as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(1)
