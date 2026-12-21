from src.loader import BOOKS, clean_text, split_chapters, strip_gutenberg

ALICE = BOOKS[0]
TIME_MACHINE = BOOKS[1]
FRANKENSTEIN = BOOKS[2]


def test_strip_gutenberg_removes_header_and_footer():
    raw = (
        "The Project Gutenberg eBook of Example\n"
        "*** START OF THE PROJECT GUTENBERG EBOOK 11 ***\n"
        "Real body text.\n"
        "*** END OF THE PROJECT GUTENBERG EBOOK 11 ***\n"
        "Licence footer that must not be indexed.\n"
    )
    body = strip_gutenberg(raw)
    assert body == "Real body text."


def test_clean_text_joins_wrapped_lines_keeps_paragraphs():
    text = "line one\nline two\n\nsecond   paragraph"
    assert clean_text(text) == "line one line two\n\nsecond paragraph"


def test_split_alice_style_chapters_with_titles():
    body = (
        "Contents page noise\n\n"
        "CHAPTER I.\nDown the Rabbit-Hole\n\n"
        "Alice was beginning to get very tired.\n\n"
        "CHAPTER II.\nThe Pool of Tears\n\n"
        "Curiouser and curiouser cried Alice.\n"
    )
    chapters = split_chapters(ALICE, body)
    assert [c.label for c in chapters] == ["Chapter I", "Chapter II"]
    assert chapters[0].title == "Down the Rabbit-Hole"
    assert "Contents" not in chapters[0].text
    assert "Alice was beginning" in chapters[0].text


def test_split_frankenstein_letters_and_chapters():
    body = (
        "Letter 1\n\nTo Mrs. Saville, England. You will rejoice to hear.\n\n"
        "Chapter 1\n\nI am by birth a Genevese.\n"
    )
    chapters = split_chapters(FRANKENSTEIN, body)
    assert [c.label for c in chapters] == ["Letter 1", "Chapter 1"]
    assert chapters[0].title == ""


def test_split_time_machine_roman_headings_and_epilogue():
    body = (
        " I.\n Introduction\n\nThe Time Traveller spoke.\n\n"
        " II.\n The Machine\n\nThe machine was nearly finished.\n\n"
        "Epilogue\n\nAnd so the story ends.\n"
    )
    chapters = split_chapters(TIME_MACHINE, body)
    assert [c.label for c in chapters] == ["Chapter I", "Chapter II", "Epilogue"]
    assert chapters[1].title == "The Machine"


def test_no_headings_falls_back_to_full_text():
    chapters = split_chapters(ALICE, "Just one block of prose with no headings.")
    assert len(chapters) == 1
    assert chapters[0].label == "Full text"
