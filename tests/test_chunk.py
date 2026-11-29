from __future__ import annotations

from app.ingest.chunk import chunk_pages, clean_page, detect_boilerplate, is_heading, split_text


def test_is_heading() -> None:
    assert is_heading("1. Introduction")
    assert is_heading("3.2 Data Contracts")
    assert is_heading("METHODOLOGY")
    assert not is_heading("This is a sentence of ordinary prose.")
    assert not is_heading("x")


def test_clean_page_drops_stamps_and_numbers() -> None:
    page = (
        "arXiv:2401.12345v2 [cs.LG] 10 Jan 2024\n"
        "1. Introduction\n"
        "Data pipelines fail in production.\n"
        "17\n"
        "We repair them with agents.\n"
    )
    cleaned = clean_page(page)
    assert "arXiv" not in cleaned
    assert "17" not in cleaned.split()
    assert "Introduction" in cleaned
    assert "Data pipelines fail" in cleaned


def test_detect_boilerplate() -> None:
    pages = [f"Proceedings of the Conference\nBody text number {index}." for index in range(10)]
    boilerplate = detect_boilerplate(pages, threshold=0.3)
    assert "Proceedings of the Conference" in boilerplate


def test_split_text_respects_size_and_overlap() -> None:
    text = "Sentence one is here. " * 200
    chunks = split_text(text, size=1000, overlap=100)
    assert len(chunks) >= 4
    assert all(len(chunk) <= 1000 for chunk in chunks)
    assert all(chunk.strip() for chunk in chunks)


def test_chunks_keep_page_numbers() -> None:
    pages = [
        "1. Introduction\n" + "Pipelines fail because of data quality. " * 60,
        "2. Method\n" + "We detect and repair incidents with agents. " * 60,
    ]
    chunks = chunk_pages("2401.00001", "Title", pages, size=600, overlap=80)
    assert chunks
    assert {chunk.page for chunk in chunks} == {1, 2}
    assert [chunk.page for chunk in chunks] == sorted(chunk.page for chunk in chunks)
    assert all(chunk.chunk_id.startswith("2401.00001#p") for chunk in chunks)
    assert all(chunk.corpus_version == "" for chunk in chunks)


def test_duplicate_pages_are_deduplicated() -> None:
    page = "1. Introduction\n" + "The same content appears twice in this document. " * 40
    chunks = chunk_pages("2401.00002", "Title", [page, page], size=800, overlap=50)
    hashes = [chunk.text_hash for chunk in chunks]
    assert len(hashes) == len(set(hashes))
    assert all(chunk.page == 1 for chunk in chunks)


def test_references_section_is_skipped() -> None:
    pages = [
        "1. Introduction\n" + "Useful body text about pipelines. " * 40,
        "References\n" + "[1] A. Author. A paper. 2024. " * 40,
    ]
    chunks = chunk_pages("2401.00003", "Title", pages, size=800, overlap=50)
    assert chunks
    assert all(chunk.page == 1 for chunk in chunks)


def test_letter_spaced_references_are_skipped() -> None:
    pages = [
        "1. Introduction\n" + "Useful body text about pipelines. " * 40,
        "R EFERENCES\n" + "[1] A. Author. A paper. 2024. " * 40,
    ]
    chunks = chunk_pages("2401.00004", "Title", pages, size=800, overlap=50)
    assert chunks
    assert all(chunk.page == 1 for chunk in chunks)
