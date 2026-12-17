"""Translate Mermaid's displayed labels while keeping its program in the host.

This is a deliberately bounded scanner, not a Mermaid grammar implementation.
It supports flowchart/graph labels and sequence participant aliases, messages,
notes and section captions. Other diagram types and bare identifiers stay exact.
Offsets refer to the original fence body, including any frontmatter/header.
"""

from dataclasses import dataclass
import re


@dataclass(frozen=True)
class MermaidLabel:
    start: int
    end: int
    text: str
    kind: str
    quoted: bool = False
    markdown: bool = False


_ID = re.compile(r"\w+(?:-(?![-.=>])\w+)*", re.UNICODE)
_ENTITY = re.compile(r"#(?:\d+|[A-Za-z][A-Za-z0-9]*);|&(?:#\d+|#x[0-9a-fA-F]+|[A-Za-z][A-Za-z0-9]*);")
_HTML = re.compile(r"</?[A-Za-z][A-Za-z0-9:-]*(?:\s+(?:[^<>\"']|\"[^\"]*\"|'[^']*')*)?\s*/?>")
_SKIP_FLOW = re.compile(r"(?:classDef|class|style|linkStyle|click|direction|accTitle|accDescr)\b")
_ATTRIBUTE_LABEL = re.compile(r"\blabel\s*:\s*")
_SUBGRAPH = re.compile(r"subgraph[ \t]+")
_CONTROL_FLOW = re.compile(r"(?:end|graph|flowchart)\b")
_LEGACY_START = re.compile(r"(--|\-\.|==)[ \t]+")
_LEGACY_END = {"--": re.compile(r"--[>ox-]"), "-.": re.compile(r"\.->"), "==": re.compile(r"==>")}
_EDGE = re.compile(r"(?:[ox<]?(?:-{2,}|={2,}|-\.+-)[>ox]?|~{3,})")
_SHAPES = (
    ("(((", (")))",)), ("[[", ("]]",)), ("([", ("])",)),
    ("[(", (")]",)), ("((", ("))",)), ("{{", ("}}",)),
    ("[/", ("/]", "\\]")), ("[\\", ("\\]", "/]")),
    ("[", ("]",)), ("(", (")",)), ("{", ("}",)), (">", ("]",)),
)


def _quote_end(source, position):
    """Return the end of a double-quoted string (including its quotes)."""
    cursor = position + 1
    while cursor < len(source):
        if source[cursor] == "\\":
            cursor += 2
        elif source[cursor] == '"':
            return cursor + 1
        else:
            cursor += 1
    return None


def _math_end(source, position):
    for opening, closing in (("$$", "$$"), ("\\(", "\\)"), ("\\[", "\\]")):
        if source.startswith(opening, position):
            end = source.find(closing, position + len(opening))
            if end >= 0:
                return end + len(closing)
    return None


def _label(source, start, end, kind):
    while start < end and source[start].isspace():
        start += 1
    while end > start and source[end - 1].isspace():
        end -= 1
    quoted = end > start + 1 and source[start] == '"' and _quote_end(source, start) == end
    if quoted:
        start, end = start + 1, end - 1
    markdown = quoted and end > start + 1 and source[start] == source[end - 1] == "`"
    if markdown:
        start, end = start + 1, end - 1
    return MermaidLabel(start, end, source[start:end], kind, quoted, markdown) if start < end else None


def _shape_end(source, position, closings):
    cursor = position
    while cursor < len(source):
        if source[cursor] == '"':
            end = _quote_end(source, cursor)
            if end is None:
                return None
            cursor = end
            continue
        end = _math_end(source, cursor)
        if end is not None:
            cursor = end
            continue
        tag = _HTML.match(source, cursor)
        if tag:
            cursor = tag.end()
            continue
        for closing in closings:
            if source.startswith(closing, cursor):
                return cursor, cursor + len(closing)
        cursor += 1
    return None


def _attribute_node(source, start, kind):
    """New flowchart syntax: A@{ shape: rect, label: \"display text\" }."""
    cursor, depth, labels = start + 2, 1, []
    while cursor < len(source):
        if source[cursor] == '"':
            end = _quote_end(source, cursor)
            if end is None:
                return None
            cursor = end
            continue
        label = _ATTRIBUTE_LABEL.match(source, cursor)
        if label:
            value = label.end()
            if source[value:value + 1] == '"':
                end = _quote_end(source, value)
                if end is None:
                    return None
                labels.append(_label(source, value, end, kind))
                cursor = end
                continue
        if source[cursor] == "{":
            depth += 1
        elif source[cursor] == "}":
            depth -= 1
            if not depth:
                return [label for label in labels if label], cursor + 1
        cursor += 1
    return None


def _node_at(source, position, kind="flowchart-node"):
    identifier = _ID.match(source, position)
    if identifier is None:
        return None
    cursor = identifier.end()
    while cursor < len(source) and source[cursor] in " \t":
        cursor += 1
    if source.startswith("@{", cursor):
        return _attribute_node(source, cursor, kind) or ([], len(source))
    for opening, closings in _SHAPES:
        if source.startswith(opening, cursor):
            bounds = _shape_end(source, cursor + len(opening), closings)
            if bounds is not None:
                end, after = bounds
                label = _label(source, cursor + len(opening), end, kind)
                return [label] if label else [], after
            # Stop at the first unclosed construct rather than rescanning all
            # of its contents as possible nodes (quadratic on malformed input).
            return [], len(source)
    return None


def _line_end(source, position):
    end = source.find("\n", position)
    return len(source) if end < 0 else end


def _statement_end(source, position):
    """Keep a semicolon inside a quote, entity or HTML attribute as label text."""
    while position < len(source):
        if source[position] == '"':
            end = _quote_end(source, position)
            if end is None:
                return _line_end(source, position)
            position = end
            continue
        opaque = _ENTITY.match(source, position) or _HTML.match(source, position)
        if opaque:
            position = opaque.end()
            continue
        if source[position] in ";\r\n" or source.startswith("%%", position):
            return position
        position += 1
    return position


def _flow_labels(source, position):
    labels, statement_start = [], True
    while position < len(source):
        character = source[position]
        if character in "\r\n;":
            statement_start = True
            position += 1
            continue
        if character.isspace():
            position += 1
            continue
        if source.startswith("%%", position):
            if source.startswith("%%{", position):
                end = source.find("}%%", position + 3)
                position = len(source) if end < 0 else end + 3
            else:
                position = _line_end(source, position)
            continue
        if statement_start:
            statement_start = False
            if _SKIP_FLOW.match(source, position):
                position = _statement_end(source, position)
                continue
            subgraph = _SUBGRAPH.match(source, position)
            if subgraph:
                title = subgraph.end()
                explicit = _node_at(source, title, "flowchart-subgraph")
                if explicit is not None:
                    found, position = explicit
                    labels.extend(found)
                    continue
                end = _statement_end(source, title)
                # A one-word bare title is also an identifier. Do not rename it.
                content = source[title:end].strip()
                if content.startswith('"') or re.search(r"\s", content):
                    label = _label(source, title, end, "flowchart-subgraph")
                    if label:
                        labels.append(label)
                position = end
                continue
            if _CONTROL_FLOW.match(source, position):
                position = _statement_end(source, position)
                continue
        node = _node_at(source, position)
        if node is not None:
            found, position = node
            labels.extend(found)
            continue
        # Legacy labelled edges: A -- a label --> B (also -. text .-> / == text ==>).
        legacy = _LEGACY_START.match(source, position)
        if legacy:
            start = legacy.end()
            closing = _LEGACY_END[legacy[1]]
            cursor, limit = start, _line_end(source, start)
            while cursor < limit:
                if source[cursor] == '"':
                    quoted_end = _quote_end(source, cursor)
                    if quoted_end is None or quoted_end > limit:
                        break
                    cursor = quoted_end
                    continue
                end = closing.match(source, cursor)
                if end:
                    label = _label(source, start, cursor, "flowchart-edge")
                    if label:
                        labels.append(label)
                    position = end.end()
                    break
                cursor += 1
            else:
                position = limit
                continue
            if cursor < limit and closing.match(source, cursor):
                continue
            position = limit
            continue
        edge = _EDGE.match(source, position)
        if edge:
            cursor = edge.end()
            while cursor < len(source) and source[cursor] in " \t":
                cursor += 1
            if source[cursor:cursor + 1] == "|":
                start, cursor = cursor + 1, cursor + 1
                while cursor < len(source) and source[cursor] not in "\r\n":
                    if source[cursor] == '"':
                        quoted_end = _quote_end(source, cursor)
                        if quoted_end is None:
                            break
                        cursor = quoted_end
                        continue
                    if source[cursor] == "|":
                        label = _label(source, start, cursor, "flowchart-edge")
                        if label:
                            labels.append(label)
                        position = cursor + 1
                        break
                    cursor += 1
                else:
                    position = edge.end()
                    continue
                if cursor < len(source) and source[cursor] == "|":
                    continue
            position = edge.end()
            continue
        identifier = _ID.match(source, position)
        position = identifier.end() if identifier else position + 1
    return labels


def _sequence_labels(source, position):
    labels = []
    for line in source[position:].splitlines(keepends=True):
        content = line.rstrip("\r\n")
        offset = len(content) - len(content.lstrip())
        body = content[offset:]
        start, kind = None, None
        if not body or body.startswith("%%"):
            position += len(line)
            continue
        participant = re.match(r"(?:participant|actor)[ \t]+[\w-]+[ \t]+as[ \t]+", body)
        note = re.match(r"[Nn]ote[ \t]+(?:left of|right of|over)[ \t]+[^:]+:", body)
        message = re.match(r"[\w-]+[ \t]*(?:<<-?--?>>|<<-?->>|<<--?>>|<<->>|--?>>?|--?x|--?\)|--?\))[+-]?[ \t]*[\w-]+[ \t]*:", body)
        section = re.match(r"(?:loop|alt|else|opt|par|and|critical|option|break)[ \t]+", body)
        box = re.match(r"box[ \t]+(?:(?:rgba?\([^)]*\)|#[\da-fA-F]+|transparent|rgb|[a-z]+)[ \t]+)?", body)
        if participant:
            start, kind = participant.end(), "sequence-participant"
        elif note:
            start, kind = note.end(), "sequence-note"
        elif message:
            start, kind = message.end(), "sequence-message"
        elif section:
            start, kind = section.end(), "sequence-section"
        elif box:
            start, kind = box.end(), "sequence-box"
        if start is not None:
            label = _label(source, position + offset + start, position + len(content), kind)
            if label:
                labels.append(label)
        position += len(line)
    return labels


def extract_labels(source):
    """Return ordered, nonoverlapping displayed-label spans from a fence body.

    Unknown diagram types are returned as an empty list. No part of Mermaid's
    identifiers, directives, styles or comments is sent for translation.
    """
    position = 0
    if source.startswith("\ufeff"):
        position = 1
    if re.match(r"[ \t]*---[ \t]*(?:\r?\n)", source[position:]):
        opening = re.match(r"[ \t]*---[ \t]*(?:\r?\n)", source[position:])
        closing = re.search(r"(?m)^[ \t]*---[ \t]*\r?$", source[position + opening.end():])
        if closing is None:
            return []
        position += opening.end() + closing.end()
    while position < len(source):
        if source[position].isspace():
            position += 1
        elif source.startswith("%%{", position):
            end = source.find("}%%", position + 3)
            if end < 0:
                return []
            position = end + 3
        elif source.startswith("%%", position):
            position = _line_end(source, position)
        else:
            break
    header = re.match(r"(flowchart|graph|sequenceDiagram)\b", source[position:])
    if header is None:
        return []
    body = position + header.end()
    if header[1] != "sequenceDiagram":
        direction = re.match(r"[ \t]+(?:TB|TD|BT|RL|LR)\b", source[body:])
        if direction:
            body += direction.end()
        labels = _flow_labels(source, body)
    else:
        labels = _sequence_labels(source, body)
    return sorted(labels, key=lambda label: label.start)


def render_label(label, translated, *, protected_spans=()):
    """Escape generated Mermaid syntax while retaining proven source markup.

    Callers should supply their validated math/code/Markdown protection mapping
    values as ``protected_spans``. Only spans present in this label are trusted.
    Source HTML tags and Mermaid/HTML entities are retained automatically.
    """
    if translated == label.text:
        return translated
    keep = {span for span in protected_spans if span and span in label.text}
    keep.update(match[0] for match in _ENTITY.finditer(label.text))
    keep.update(match[0] for match in _HTML.finditer(label.text))
    # Also keep ordinary Mermaid math for callers without a protection layer.
    cursor = 0
    while cursor < len(label.text):
        end = _math_end(label.text, cursor)
        if end is not None:
            keep.add(label.text[cursor:end])
            cursor = end
        else:
            cursor += 1
    tokens = sorted(keep, key=len, reverse=True)
    result, cursor = [], 0
    # Encoding the grammar punctuation also protects unquoted edge/subgraph
    # text. Mermaid decodes numeric entities after parsing its graph structure.
    reserved = '"`[]{}()|;<>#&\\%'
    while cursor < len(translated):
        token = next((token for token in tokens if translated.startswith(token, cursor)), None)
        if token:
            result.append(token)
            cursor += len(token)
            continue
        character = translated[cursor]
        if character in "\r\n":
            if character == "\r" and translated[cursor:cursor + 2] == "\r\n":
                cursor += 1
            result.append("\n" if label.markdown else "<br/>")
        elif (translated.startswith("end", cursor)
              and (cursor == 0 or not translated[cursor - 1].isalnum())
              and (cursor + 3 == len(translated) or not translated[cursor + 3].isalnum())):
            result.append("#101;")
        elif character in reserved:
            result.append(f"#{ord(character)};")
        else:
            result.append(character)
        cursor += 1
    return "".join(result)
