import pytest

from proofreel.chunking import chunk_sentences
from proofreel.preprocessing import Sentence, clean_segments, segment_sentences


def make(n, words=10):
    return [Sentence(i, " ".join(["word"] * words), float(i), float(i) + 1, i) for i in range(n)]


def test_every_sentence_once_in_order():
    sents = make(50)
    chunks = chunk_sentences(sents, 60)
    flat = [s for c in chunks for s in c.sentences]
    assert flat == sents
    assert all(s.chunk_index == c.index for c in chunks for s in c.sentences)
    assert [c.index for c in chunks] == list(range(len(chunks)))
    assert all(c.word_count <= 60 for c in chunks[:-1])


def test_chunk_times():
    chunks = chunk_sentences(make(12), 60)
    assert chunks[0].start == 0 and chunks[0].end == 6
    assert chunks[1].start == 6


def test_small_trailing_chunk_merged():
    chunks = chunk_sentences(make(7), 60)  # 6 sentences fill a chunk, 1 left (10 < 15 words)
    assert len(chunks) == 1 and len(chunks[0].sentences) == 7


def test_oversized_sentence_gets_own_chunk():
    sents = make(1, 10) + make(1, 200) + make(1, 10)
    chunks = chunk_sentences([Sentence(i, s.text, s.start, s.end, i) for i, s in enumerate(sents)], 50)
    assert [len(c.sentences) for c in chunks] == [1, 2]


def test_configurable_and_validated():
    assert len(chunk_sentences(make(100), 500)) < len(chunk_sentences(make(100), 50))
    with pytest.raises(ValueError):
        chunk_sentences(make(3), 5)
    assert chunk_sentences([], 100) == []


def test_untimed_chunks():
    chunks = chunk_sentences([Sentence(0, "no time here", None, None, 0)], 50)
    assert chunks[0].start is None and chunks[0].end is None


def test_sample_chunks_cover_whole_video(sample_segments):
    sents = segment_sentences(clean_segments(sample_segments))
    chunks = chunk_sentences(sents, 120)
    assert len(chunks) >= 3
    assert chunks[0].start < 60 and chunks[-1].end > 1700
