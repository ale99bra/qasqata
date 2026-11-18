import pytest

from src.chunking import split_text


def test_short_text_produces_one_chunk():
    chunks = split_text("short text", chunk_size=100, overlap=10)

    assert len(chunks) == 1
    assert chunks[0].text == "short text"


def test_long_text_respects_size_and_overlap():
    text = " ".join(f"word{i}" for i in range(50))
    overlap = 5

    chunks = split_text(text, chunk_size=30, overlap=overlap)

    assert len(chunks) > 1
    assert all(len(chunk.text) <= 30 for chunk in chunks)
    assert chunks[0].text + "".join(chunk.text[overlap:] for chunk in chunks[1:]) == text


@pytest.mark.parametrize(
    ("chunk_size", "overlap"),
    [(0, 0), (10, -1), (10, 10)],
)
def test_invalid_chunk_parameters_are_rejected(chunk_size, overlap):
    with pytest.raises(ValueError):
        split_text("text", chunk_size=chunk_size, overlap=overlap)
