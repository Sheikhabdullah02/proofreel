"""Split sentences into ordered chunks of roughly ``max_words`` words."""
from __future__ import annotations

from dataclasses import dataclass, field

from .preprocessing import Sentence

MIN_CHUNK_WORDS = 20


@dataclass
class Chunk:
    index: int
    sentences: list[Sentence] = field(default_factory=list)

    @property
    def start(self) -> float | None:
        return next((s.start for s in self.sentences if s.start is not None), None)

    @property
    def end(self) -> float | None:
        """End of the last timed sentence (falls back to its start)."""
        for s in reversed(self.sentences):
            if s.end is not None or s.start is not None:
                return s.end if s.end is not None else s.start
        return None

    @property
    def text(self) -> str:
        return " ".join(s.text for s in self.sentences)

    @property
    def word_count(self) -> int:
        return sum(s.word_count for s in self.sentences)


def chunk_sentences(sentences: list[Sentence], max_words: int = 250) -> list[Chunk]:
    """Greedy, order-preserving chunking that never splits a sentence.

    Every sentence lands in exactly one chunk and gets its ``chunk_index`` set.
    A trailing chunk under a quarter of ``max_words`` is merged into the previous one.
    """
    if max_words < MIN_CHUNK_WORDS:
        raise ValueError(f"max_words must be at least {MIN_CHUNK_WORDS}")
    chunks: list[Chunk] = []
    current: list[Sentence] = []
    words = 0
    for sentence in sentences:
        if current and words + sentence.word_count > max_words:
            chunks.append(Chunk(len(chunks), current))
            current, words = [], 0
        current.append(sentence)
        words += sentence.word_count
    if current:
        if chunks and words < max_words / 4:
            chunks[-1].sentences.extend(current)
        else:
            chunks.append(Chunk(len(chunks), current))
    for chunk in chunks:
        for sentence in chunk.sentences:
            sentence.chunk_index = chunk.index
    return chunks
