"""Extract embedded text from local PDFs."""

from dataclasses import dataclass
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryFile
import time

from pdf_text_layout import improve_pdf_reading_order


class PDFError(ValueError):
    pass


@dataclass(frozen=True)
class PDFText:
    text: str
    pages: int


def _poppler(command, *arguments, cancelled, max_output=1024 * 1024):
    with TemporaryFile() as output, TemporaryFile() as errors:
        try:
            process = subprocess.Popen(
                [command, *map(str, arguments)], stdin=subprocess.DEVNULL,
                stdout=output, stderr=errors, env={**os.environ, "LC_ALL": "C"},
            )
        except FileNotFoundError as exc:
            raise PDFError("PDF import needs Poppler. Install poppler-utils and try again.") from exc
        deadline = time.monotonic() + 120
        with process:
            try:
                while True:
                    if cancelled():
                        raise PDFError("PDF import cancelled.")
                    if time.monotonic() >= deadline:
                        raise PDFError("Reading the PDF timed out. Try importing a smaller section.")
                    if max_output is not None and os.fstat(output.fileno()).st_size > max_output:
                        raise PDFError("The extracted PDF text is too long. Split the PDF into smaller sections.")
                    try:
                        process.wait(timeout=0.1)
                    except subprocess.TimeoutExpired:
                        continue
                    break
            finally:
                if process.poll() is None:
                    process.kill()
            if process.returncode:
                errors.seek(0)
                if b"Incorrect password" in errors.read(16384):
                    raise PDFError("This PDF requires a password. Open an unlocked copy.")
                raise PDFError("This PDF could not be read. Check that it is a valid PDF.")
        if max_output is not None and os.fstat(output.fileno()).st_size > max_output:
            raise PDFError("The extracted PDF text is too long. Split the PDF into smaller sections.")
        output.seek(0)
        return output.read().decode("utf-8", errors="replace")


def extract_pdf(path, *, max_text_bytes=None, cancelled=None):
    path = Path(path).resolve()
    cancelled = cancelled or (lambda: False)
    with path.open("rb") as source:
        if b"%PDF-" not in source.read(1024):
            raise PDFError("This file is not a valid PDF.")
    info = _poppler("pdfinfo", path, cancelled=cancelled)
    match = re.search(r"^Pages:[ \t]+([0-9]+)$", info, flags=re.MULTILINE)
    if not match or int(match[1]) < 1:
        raise PDFError("This PDF does not contain any readable pages.")
    page_count = int(match[1])

    extracted = _poppler("pdftotext", "-enc", "UTF-8", "-eol", "unix",
                         path, "-", cancelled=cancelled,
                         max_output=max_text_bytes * 4 if max_text_bytes is not None else None)
    pages = [page.strip() for page in extracted.removesuffix("\f").split("\f")]
    if len(pages) != page_count:
        raise PDFError("The PDF text could not be matched to its pages.")
    if any(page.strip() for page in pages):
        try:
            geometry = _poppler("pdftotext", "-tsv", "-enc", "UTF-8",
                                path, "-", cancelled=cancelled, max_output=32 * 1024 * 1024)
        except PDFError:
            if cancelled():
                raise
        else:
            pages = improve_pdf_reading_order(pages, geometry)
    scan_pages = [number for number, page in enumerate(pages, start=1)
                  if not any(char.isprintable() and not char.isspace() and char != "\ufffd" for char in page)]
    if scan_pages:
        raise PDFError("Some pages have no extractable text. Apply OCR or remove blank pages first.")
    text = "\n\n".join(page for page in pages if page)
    if not text:
        raise PDFError("No text was found in this PDF.")
    if max_text_bytes is not None and len(text.encode("utf-8")) > max_text_bytes:
        raise PDFError(f"The extracted PDF text exceeds {max_text_bytes // 1024} KiB. "
                       "Split the PDF into smaller sections.")
    return PDFText(text, page_count)
