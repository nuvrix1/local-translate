"""Recover the reading order of clear two-column prose from Poppler geometry."""

from dataclasses import dataclass, field
from itertools import islice
import math
import re
from unicodedata import bidirectional


_IGNORED = re.compile(r"[\s\-\u00ad]+")
_CHARACTER = re.compile(r"[^\s\-\u00ad]")


@dataclass
class _Block:
    left: float
    top: float
    width: float
    height: float
    lines: int = 0
    words: list[str] = field(default_factory=list)

    @property
    def right(self):
        return self.left + self.width

    @property
    def bottom(self):
        return self.top + self.height


def _column_order(width, height, blocks):
    # Require a clear gutter and sustained prose on each side. Short labels
    # and adjacent form fields alone do not establish a reading order.
    center = width / 2
    prose = [block for block in blocks
             if block.lines >= 3 and len(block.words) >= 15 and block.width >= width * 0.26]
    left = [block for block in prose if block.right <= center]
    right = [block for block in prose if block.left >= center]
    if len(left) < 2 or len(right) < 2:
        return None
    left_top, right_top = min(b.top for b in left), min(b.top for b in right)
    left_bottom, right_bottom = max(b.bottom for b in left), max(b.bottom for b in right)
    if min(left_bottom, right_bottom) - max(left_top, right_top) < height * 0.14:
        return None

    prose_top, prose_bottom = min(left_top, right_top), max(left_bottom, right_bottom)
    body_top = prose_top - height * 0.04
    body_bottom = max(prose_bottom, height * 0.94)
    for block in blocks:
        if block.left < center < block.right:
            if block.bottom <= prose_top:
                body_top = max(body_top, block.bottom)
            elif block.top >= prose_bottom:
                body_bottom = min(body_bottom, block.top)
            else:
                return None

    positions = [index for index, block in enumerate(blocks) if body_top <= block.top < body_bottom]
    if not positions or positions != list(range(positions[0], positions[-1] + 1)):
        return None
    left_positions = [index for index in positions if blocks[index].right <= center]
    right_positions = [index for index in positions if blocks[index].left >= center]
    gutter = min(blocks[index].left for index in right_positions) - max(
        blocks[index].right for index in left_positions)
    if gutter < width * 0.018:
        return None
    reordered = left_positions + right_positions
    if reordered == positions:
        return None
    return [*range(positions[0]), *reordered, *range(positions[-1] + 1, len(blocks))]


def _reorder_text(text, width, height, blocks):
    order = _column_order(width, height, blocks)
    if order is None:
        return text

    if any(bidirectional(char) in ("R", "AL") for char in text):
        return text
    block_text = [_IGNORED.sub("", "".join(block.words)) for block in blocks]
    if not all(block_text) or "".join(block_text) != _IGNORED.sub("", text):
        return text

    # Move spans of the ordinary extraction so Poppler's punctuation,
    # hyphenation and other formatting survive inside each column.
    starts = [0]
    characters = _CHARACTER.finditer(text)
    next(characters)
    for value in block_text[:-1]:
        start = next(islice(characters, len(value) - 1, None)).start()
        while start and text[start - 1] in "-\u00ad":
            start -= 1
        if not start or not text[start - 1].isspace():
            return text
        starts.append(start)
    ends = [*starts[1:], len(text)]

    parts = []
    for index, following in zip(order, [*order[1:], len(order)]):
        piece = text[starts[index]:ends[index]]
        if following != index + 1:
            piece = piece.rstrip() + "\n\n"
        parts.append(piece)
    return "".join(parts).strip()


def improve_pdf_reading_order(pages: list[str], tsv: str) -> list[str]:
    """Use text bounding boxes from `pdftotext -tsv` to reorder eligible pages."""
    if not tsv.startswith("level\tpage_num\t"):
        return pages

    result = pages.copy()
    page, width, height, blocks = 0, 0.0, 0.0, []
    try:
        for row in tsv.split("\n")[1:]:
            fields = row.split("\t", 11)
            level = fields[0]
            if level == "1":
                if 1 <= page <= len(result) and width > 0 and height > 0:
                    result[page - 1] = _reorder_text(pages[page - 1], width, height, blocks)
                page = int(fields[1])
                width, height = map(float, fields[8:10])
                if not math.isfinite(width) or not math.isfinite(height):
                    return pages
                blocks = []
            elif level == "3" and 1 <= page <= len(result):
                bounds = tuple(map(float, fields[6:10]))
                if not all(map(math.isfinite, bounds)):
                    return pages
                blocks.append(_Block(*bounds))
            elif level == "4" and blocks:
                blocks[-1].lines += 1
            elif level == "5" and blocks:
                blocks[-1].words.append(fields[11])
        if 1 <= page <= len(result) and width > 0 and height > 0:
            result[page - 1] = _reorder_text(pages[page - 1], width, height, blocks)
    except (IndexError, TypeError, ValueError):
        return pages
    return result
