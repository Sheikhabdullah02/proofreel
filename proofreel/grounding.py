"""Evidence grounding: find the transcript passage that best supports a statement.

The score is a *lexical evidence score* in [0, 1]. It measures how much of a statement's
specific vocabulary, word pairs and numbers appear in one place in the transcript.
It is NOT a probability that the statement is true, and it cannot detect paraphrased
contradictions; it is a guard against statements with no traceable source.
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from .preprocessing import Sentence, content_terms, tokenize

STRONG_THRESHOLD = 0.6
PARTIAL_THRESHOLD = 0.35
STRONG, PARTIAL, UNSUPPORTED = "strong", "partial", "unsupported"
NEGATIONS = {"not", "no", "never", "none", "nothing", "cannot", "without", "neither", "nor"}
NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)?")
MAX_CANDIDATES = 25


@dataclass
class Grounding:
    label: str
    score: float
    start: float | None = None
    evidence: str = ""
    sentence_indices: list[int] = field(default_factory=list)
    chunk_index: int = -1
    notes: list[str] = field(default_factory=list)


def label_for(score: float) -> str:
    if score >= STRONG_THRESHOLD:
        return STRONG
    return PARTIAL if score >= PARTIAL_THRESHOLD else UNSUPPORTED


def _bigrams(terms: list[str]) -> set[tuple[str, str]]:
    return set(zip(terms, terms[1:]))


def _negated(text: str) -> bool:
    return any(t in NEGATIONS or t.endswith("n't") for t in tokenize(text))


class GroundingIndex:
    """Pre-computed term sets, IDF and an inverted index over transcript sentences."""

    def __init__(self, sentences: list[Sentence], window: int = 2):
        self.sentences = sentences
        self.window = max(1, window)
        self.terms = [content_terms(s.text) for s in sentences]
        self.term_sets = [set(t) for t in self.terms]
        self.numbers = [set(NUMBER_RE.findall(s.text)) for s in sentences]
        self.negated = [_negated(s.text) for s in sentences]
        df: Counter[str] = Counter()
        self.postings: dict[str, list[int]] = defaultdict(list)
        for i, terms in enumerate(self.term_sets):
            df.update(terms)
            for term in terms:
                self.postings[term].append(i)
        n = max(1, len(sentences))
        self.idf = {t: math.log((n + 1) / (c + 0.5)) + 1 for t, c in df.items()}
        self.max_idf = math.log(n + 1) + 1 + math.log(2)

    def _window_score(self, claim_terms: list[str], claim_numbers: set[str], claim_negated: bool,
                      lo: int, hi: int) -> tuple[float, list[str]]:
        ev_terms: set[str] = set().union(*self.term_sets[lo:hi])
        ev_seq = [t for i in range(lo, hi) for t in self.terms[i]]
        claim_set = set(claim_terms)
        weights = {t: self.idf.get(t, self.max_idf) for t in claim_set}
        recall = sum(weights[t] for t in claim_set & ev_terms) / sum(weights.values())
        claim_pairs = _bigrams(claim_terms)
        pair_recall = len(claim_pairs & _bigrams(ev_seq)) / len(claim_pairs) if claim_pairs else recall
        score = 0.75 * recall + 0.25 * pair_recall
        notes: list[str] = []
        ev_numbers = set().union(*self.numbers[lo:hi])
        if claim_numbers - ev_numbers:
            score = min(score, PARTIAL_THRESHOLD + 0.1)
            notes.append("numbers not found in evidence: " + ", ".join(sorted(claim_numbers - ev_numbers)))
        if claim_negated != any(self.negated[lo:hi]):
            score = min(score, STRONG_THRESHOLD - 0.05)
            notes.append("negation differs between statement and evidence")
        return score, notes

    def ground(self, statement: str) -> Grounding:
        """Best supporting passage (1 to ``window`` consecutive sentences) for ``statement``."""
        claim_terms = content_terms(statement)
        if not claim_terms or not self.sentences:
            return Grounding(UNSUPPORTED, 0.0, notes=["no content words to check"])
        # Rank sentences by IDF-weighted overlap and only score windows around the best few,
        # which keeps grounding fast on transcripts with thousands of sentences.
        overlap: dict[int, float] = defaultdict(float)
        for t in set(claim_terms):
            for i in self.postings.get(t, ()):
                overlap[i] += self.idf[t]
        if not overlap:
            return Grounding(UNSUPPORTED, 0.0, notes=["no matching words in transcript"])
        candidates = sorted(sorted(overlap, key=overlap.get, reverse=True)[:MAX_CANDIDATES])
        claim_numbers = set(NUMBER_RE.findall(statement))
        claim_negated = _negated(statement)
        best: tuple[float, int, int, list[str]] = (-1.0, 0, 1, [])
        for i in candidates:
            for lo in range(max(0, i - self.window + 1), i + 1):
                for hi in range(i + 1, min(len(self.sentences), lo + self.window) + 1):
                    score, notes = self._window_score(claim_terms, claim_numbers, claim_negated, lo, hi)
                    # prefer the shorter window on ties so evidence stays tight
                    if score > best[0] + 1e-9 or (abs(score - best[0]) <= 1e-9 and hi - lo < best[2] - best[1]):
                        best = (score, lo, hi, notes)
        score, lo, hi, notes = best
        score = round(min(1.0, score), 3)
        label = label_for(score)
        window = self.sentences[lo:hi]
        if label == UNSUPPORTED:
            # a weak match is not evidence: do not attach a misleading timestamp
            return Grounding(UNSUPPORTED, score, notes=notes or ["too little overlap with the transcript"])
        start = next((s.start for s in window if s.start is not None), None)
        return Grounding(label, score, start, " ".join(s.text for s in window),
                         [s.index for s in window], window[0].chunk_index, notes)
