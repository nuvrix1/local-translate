"""Conservative sentence units with provenance for source/translation matching.

Pairs are established before generation, never by comparing sentence counts in
two independently generated paragraphs. A formatted span crossing a sentence
boundary stays together as a passage. Offsets use Unicode code points.
"""

from bisect import bisect_left, bisect_right
from itertools import accumulate
import re

from translate import (MermaidText, SentenceText, TableCell, SENTENCE_REFERENCE_PREFIX,
                       _emphasis_pairs,
                       _fallback_roles, protect, translation_parts)


# Sentence punctuation can occur without a separating space. Retain closing marks.
_TERMINALS = ("\u0589\u061f\u06d4\u0700\u0701\u0702\u0964\u0965\u104a\u104b"
              "\u1362\u1367\u166e\u1803\u1809\u203c\u2047\u2048\u2049\u3002"
              "\ufe52\ufe56\ufe57\uff01\uff0e\uff1f\uff61")
_CLOSERS = "\"'\u00bb\u2019\u201d\u203a\u3009\u300b\u300d\u300f\uff09)]*_~"
_END = re.compile(rf"[.!?{_TERMINALS}]+[{re.escape(_CLOSERS)}]*")
_ABBREVIATION = re.compile(
    r"(?:\b(?:Mr|Mrs|Ms|Mx|Dr|Prof|Sr|Jr|St|vs|etc|Fig|Figs|Eq|Eqs|No|Nos|"
    r"Vol|pp|approx|dept|Inc|Ltd)|\b(?:e\.g|i\.e)|\b[A-Za-z](?:\.[A-Za-z])*)\.$", re.I)


def _protected_ranges(text, protected):
    """Locate opaque spans and complete inline markup constructs in source."""
    positions, ranges, original_cursor, cursor = {}, [], 0, 0
    for marker, value in protected.mapping.items():
        position = protected.text.index(marker, cursor)
        original_cursor += position - cursor
        positions[marker] = original_cursor
        ranges.append((original_cursor, original_cursor + len(value)))
        original_cursor += len(value)
        cursor = position + len(marker)
    for opening, closing in _emphasis_pairs(protected):
        ranges.append((positions[opening], positions[closing] + len(protected.mapping[closing])))
    # Link destinations and labels form one source construct, even when a label
    # contains punctuation or whole sentences.
    stack = []
    for marker, role in _fallback_roles(protected).items():
        value = protected.mapping[marker]
        if value in ("[", "!["):
            stack.append(marker)
        elif (value.startswith("](") or value.startswith("][")) and stack:
            opening = stack.pop()
            ranges.append((positions[opening], positions[marker] + len(value)))
    return ranges


def _candidates(text):
    for match in _END.finditer(text):
        end = match.end()
        punctuation = text[match.start()]
        if punctuation == ".":
            if match.start() and text[match.start() - 1].isdigit() and end < len(text) and text[end].isdigit():
                continue
            # The pattern is anchored at this period. Searching the entire
            # growing paragraph prefix once per sentence made a 128 KiB plain
            # document take seconds. Abbreviations need only local context;
            # preserve the original word boundary when the window cuts a word.
            window_start = max(0, match.start() - 64)
            abbreviation = _ABBREVIATION.search(text[window_start:match.start() + 1])
            if (abbreviation is not None and (abbreviation.start() > 0 or window_start == 0
                    or not (text[window_start - 1].isalnum() or text[window_start - 1] == "_"))):
                continue
        if end < len(text) and not text[end].isspace() and punctuation not in _TERMINALS:
            continue
        yield match


def sentence_spans(text):
    """Yield safe, exhaustive source spans; whitespace belongs to its sentence.

    Latin abbreviations, initials, decimals, opaque code/math, Markdown links,
    and paired emphasis are kept whole. This favors a grouped passage over
    breaking protected syntax when a boundary is ambiguous.
    """
    if not text:
        return []
    protected = protect(text)
    ranges = sorted(_protected_ranges(text, protected))
    starts = [start for start, _ in ranges]
    # Ranges can nest. A prefix maximum retains the outer end when the most
    # recent start belongs to a shorter range.
    farthest_ends = list(accumulate((stop for _, stop in ranges), max, initial=0))
    ends = []
    for match in _candidates(text):
        end = match.end()
        # Punctuation may finish a formatted construct if the match reaches
        # its closing boundary.
        if farthest_ends[bisect_right(starts, match.start())] > end:
            continue
        while end < len(text) and text[end].isspace():
            end += 1
        if end < len(text) and farthest_ends[bisect_left(starts, end)] <= end:
            ends.append(end)
    ends.append(len(text))
    spans, cursor = [], 0
    for end in sorted(set(ends)):
        if cursor < end:
            spans.append((cursor, end))
            cursor = end
    return spans


def _reference(text, spans, index):
    # Repeating the requested sentence inside a whole-paragraph reference made
    # the real model translate that paragraph as well as the requested sentence.
    # Keep only complete adjacent sentences, explicitly marked as reference.
    chosen, size = [], 0
    for neighbor in (index - 1, index + 1):
        if 0 <= neighbor < len(spans):
            start, end = spans[neighbor]
            if size + end - start <= 768:
                label = "Previous source sentence" if neighbor < index else "Following source sentence"
                chosen.append((neighbor, label + ":\n" + text[start:end].strip()))
                size += end - start
    reference = "\n".join(value for _, value in sorted(chosen))
    return SENTENCE_REFERENCE_PREFIX + "\n" + reference if reference else ""


def aligned_parts(text, enabled=False, target_language=None):
    """Yield (translate, source_unit, kind) retaining the original document."""
    for should_translate, part in translation_parts(text):
        if not enabled:
            yield should_translate, part, None
            continue
        if not should_translate or not part.strip():
            yield should_translate, part, "protected"
            continue
        if isinstance(part, (TableCell, MermaidText)):
            yield True, part, "passage"
            continue
        protected = protect(str(part))
        if protected.contains_only_protected():
            yield True, part, "protected"
            continue
        spans = sentence_spans(str(part))
        for index, (start, end) in enumerate(spans):
            value = part[start:end]
            # More than one apparent sentence inside an indivisible markup
            # construct is represented honestly as one passage.
            opaque = protect(value, markup=False)
            visible = opaque.text
            for marker in opaque.mapping:
                visible = visible.replace(marker, "")
            count = sum(1 for _ in _candidates(visible))
            kind = "passage" if count > 1 and len(sentence_spans(value)) == 1 else "sentence"
            context = _reference(str(part), spans, index) if len(spans) > 1 else ""
            separator = (" " if target_language
                         and index > 0 and start and not part[start - 1].isspace() else "")
            yield True, SentenceText(value, context, separator), kind


def alignment_entry(source_start, source_end, target_start, target_end, kind):
    return {"source_start": source_start, "source_end": source_end,
            "target_start": target_start, "target_end": target_end, "kind": kind}
