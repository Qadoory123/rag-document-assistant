"""Download and load the public domain corpus from Project Gutenberg.

The three books are fetched at setup time into ``data/raw/`` (gitignored)
and are never committed to this repo. See ``data/SOURCES.md`` for the
source and licence notes.
"""

from __future__ import annotations

import re
import urllib.request
from dataclasses import dataclass
from pathlib import Path

USER_AGENT = "rag-document-assistant/0.2 (educational project)"


@dataclass(frozen=True)
class Book:
    gutenberg_id: int
    title: str
    author: str

    @property
    def slug(self) -> str:
        return re.sub(r"[^a-z0-9]+", "-", self.title.lower()).strip("-")

    @property
    def url(self) -> str:
        return f"https://www.gutenberg.org/files/{self.gutenberg_id}/{self.gutenberg_id}-0.txt"

    def filename(self) -> str:
        return f"{self.gutenberg_id}-{self.slug}.txt"


BOOKS: tuple[Book, ...] = (
    Book(11, "Alice's Adventures in Wonderland", "Lewis Carroll"),
    Book(35, "The Time Machine", "H. G. Wells"),
    Book(84, "Frankenstein", "Mary Shelley"),
)


@dataclass
class Chapter:
    book: Book
    label: str  # e.g. "Chapter 5", "Letter 2", "Epilogue"
    title: str  # chapter title if the book gives one, else ""
    text: str

    @property
    def display(self) -> str:
        return f"{self.label}: {self.title}" if self.title else self.label


def download_books(data_dir: Path, force: bool = False) -> list[Path]:
    """Download any missing books into ``data_dir``. Returns local paths."""
    data_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for book in BOOKS:
        path = data_dir / book.filename()
        if force or not path.exists() or path.stat().st_size == 0:
            request = urllib.request.Request(book.url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(request, timeout=60) as response:  # nosec B310 - hardcoded https URL
                raw = response.read()
            # Write via a temp file so an interrupted download never leaves
            # a truncated book that later looks complete.
            tmp = path.with_suffix(".txt.part")
            tmp.write_bytes(raw)
            tmp.replace(path)
        paths.append(path)
    return paths


_START_RE = re.compile(r"^\*\*\* START OF .* \*\*\*\s*$", re.MULTILINE)
_END_RE = re.compile(r"^\*\*\* END OF .* \*\*\*\s*$", re.MULTILINE)


def strip_gutenberg(raw_text: str) -> str:
    """Remove the Project Gutenberg header and footer, if present."""
    start = _START_RE.search(raw_text)
    if start:
        raw_text = raw_text[start.end():]
    end = _END_RE.search(raw_text)
    if end:
        raw_text = raw_text[:end.start()]
    return raw_text.strip()


def clean_text(text: str) -> str:
    """Normalise whitespace while keeping paragraph breaks."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Join hard-wrapped lines inside a paragraph, keep blank lines as breaks.
    paragraphs = re.split(r"\n\s*\n", text)
    cleaned = []
    for paragraph in paragraphs:
        joined = re.sub(r"\s+", " ", paragraph).strip()
        if joined:
            cleaned.append(joined)
    return "\n\n".join(cleaned)


# Heading styles across the three books:
#   Alice:        "CHAPTER I." then a title line
#   Frankenstein: "Letter 1" / "Chapter 1"
#   Time Machine: " I." then a title line, plus a final "Epilogue"
_NAMED_HEADING_RE = re.compile(
    r"^\s*(CHAPTER|Chapter|LETTER|Letter)\s+([IVXLCDM]+|\d+)\.?\s*$"
)
_ROMAN_HEADING_RE = re.compile(r"^\s*([IVXLCDM]+)\.\s*$")
_EPILOGUE_RE = re.compile(r"^\s*Epilogue\s*$")


def _looks_like_title(line: str) -> bool:
    line = line.strip()
    return (
        0 < len(line) <= 70
        # Titles may end in "?" (Alice ch. XI) but not in prose punctuation.
        # A leading underscore is Gutenberg italics markup, e.g. the
        # Frankenstein letter salutation "_To Mrs. Saville, England._",
        # which is not a chapter title.
        and not line.startswith("_")
        and not line.endswith((".", ",", ";", ":"))
        and len(line.split()) <= 10
    )


def split_chapters(book: Book, body: str) -> list[Chapter]:
    """Split a cleaned-of-header book body into chapters.

    Text before the first chapter heading (title page, contents) is
    dropped when headings are found, so contents pages never pollute
    retrieval. If no headings are found the whole body is one chapter.
    """
    lines = body.split("\n")
    headings: list[tuple[int, str]] = []  # (line index, label)
    for i, line in enumerate(lines):
        named = _NAMED_HEADING_RE.match(line)
        if named:
            kind = named.group(1).capitalize()
            headings.append((i, f"{kind} {named.group(2)}"))
            continue
        roman = _ROMAN_HEADING_RE.match(line)
        if roman:
            # Require a short title on the next non-empty line, which is
            # how The Time Machine prints its headings. This avoids
            # treating a stray roman numeral in prose as a heading.
            following = next((ln for ln in lines[i + 1:i + 4] if ln.strip()), "")
            previous_blank = i == 0 or not lines[i - 1].strip()
            if previous_blank and _looks_like_title(following):
                headings.append((i, f"Chapter {roman.group(1)}"))
            continue
        if _EPILOGUE_RE.match(line):
            headings.append((i, "Epilogue"))

    if not headings:
        text = clean_text(body)
        return [Chapter(book, "Full text", "", text)] if text else []

    chapters: list[Chapter] = []
    for pos, (line_index, label) in enumerate(headings):
        end_line = headings[pos + 1][0] if pos + 1 < len(headings) else len(lines)
        section_lines = lines[line_index + 1:end_line]
        # Capture a chapter title: first non-empty line, if it looks like
        # one and is followed by a blank line (Alice, The Time Machine).
        title = ""
        for j, candidate in enumerate(section_lines[:4]):
            if not candidate.strip():
                continue
            after = section_lines[j + 1] if j + 1 < len(section_lines) else ""
            if _looks_like_title(candidate) and not after.strip():
                title = candidate.strip()
                section_lines = section_lines[j + 1:]
            break
        text = clean_text("\n".join(section_lines))
        if text:
            chapters.append(Chapter(book, label, title, text))
    return chapters


def load_book(book: Book, data_dir: Path) -> list[Chapter]:
    path = data_dir / book.filename()
    raw = path.read_text(encoding="utf-8", errors="replace")
    return split_chapters(book, strip_gutenberg(raw))


def load_corpus(data_dir: Path, download: bool = True) -> list[Chapter]:
    """Load all books, downloading them first if any are missing."""
    if download:
        download_books(data_dir)
    chapters: list[Chapter] = []
    for book in BOOKS:
        chapters.extend(load_book(book, data_dir))
    return chapters


def main() -> None:
    data_dir = Path(__file__).resolve().parent.parent / "data" / "raw"
    for book in BOOKS:
        chapters = load_book(book, data_dir) if (data_dir / book.filename()).exists() else []
        if not chapters:
            download_books(data_dir)
            chapters = load_book(book, data_dir)
        words = sum(len(chapter.text.split()) for chapter in chapters)
        print(f"{book.title}: {len(chapters)} chapters, {words:,} words")
        print(f"  source: {book.url}")


if __name__ == "__main__":
    main()
