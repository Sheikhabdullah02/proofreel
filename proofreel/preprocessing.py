"""Transcript cleaning, timestamp validation, sentence segmentation and tokenisation."""
from __future__ import annotations

import html
import math
import re
from bisect import bisect_left, bisect_right
from dataclasses import dataclass, replace

from .transcript import Segment

NOISE_RE = re.compile(
    r"\[[^\]]*\]"                                    # [Music], [Applause], [inaudible]
    r"|\((?:music|applause|laughter|laughs|laughing|inaudible|crosstalk|silence|cheering|coughs?)[^)]*\)"
    r"|[♪♫♬]+"
    r"|^\s*>>+\s*"                                   # speaker-change markers
    r"|<[^>]+>",                                     # leftover markup
    re.IGNORECASE)
# Only unambiguous hesitation sounds. "like", "you know", "I mean" carry meaning too often to delete.
FILLER_RE = re.compile(r"(?<![\w'-])(?:u+m+|u+h+|e+r+m+|e+r|a+h+|h+m+|m+h+m+|uh-huh)(?![\w'-])[,.]?\s*", re.IGNORECASE)
STUTTER_RE = re.compile(r"\b(\w+)(?:\s+\1\b)+", re.IGNORECASE)
LEGIT_REPEATS = {"had", "that", "is", "no", "very", "bye", "ha"}
SENTENCE_END_RE = re.compile(r"(?<=[.!?…])([\"')\]]*)\s+(?=[\"'(\[]?[A-Z0-9À-ÖØ-Þ])")
WORD_RE = re.compile(r"[^\W_]+(?:['’][^\W_]+)*")

STOPWORDS = frozenset("""
a about above after again against all also am an and any are aren't as at be because been before being below
between both but by can can't cannot could couldn't did didn't do does doesn't doing don't down during each
few for from further get gets getting go going gonna got had hadn't has hasn't have haven't having he he'd
he'll he's her here here's hers herself him himself his how how's i i'd i'll i'm i've if in into is isn't it
it's its itself just know let's like lot lots me more most mustn't my myself no nor not now of off on once only
or other ought our ours ourselves out over own really right same shan't she she'd she'll she's should
shouldn't so some such than that that's the their theirs them themselves then there there's these they
they'd they'll they're they've thing things this those through to today too under until up us very want was
wasn't way we we'd we'll we're we've well were weren't what what's when when's where where's which while who
who's whom why why's will with won't would wouldn't yeah yes you you'd you'll you're you've your yours
yourself yourselves okay ok also actually basically just maybe one two kind sort mean see say said
something anything everything someone anyone everyone stuff guys gotta wanna even still
""".split())


@dataclass
class Sentence:
    """A sentence with the timestamp of the caption segment where it begins."""

    index: int
    text: str
    start: float | None
    end: float | None
    segment_index: int
    chunk_index: int = -1

    @property
    def word_count(self) -> int:
        return len(self.text.split())


def word_count(text: str) -> int:
    return len(text.split())


def tokenize(text: str) -> list[str]:
    """Lower-case Unicode word tokens (apostrophes kept inside words)."""
    return [w.replace("’", "'") for w in WORD_RE.findall(text.lower())]


def stem(word: str) -> str:
    """Very light suffix stripping so 'reactions'/'reaction' and 'stored'/'stores' match."""
    if len(word) <= 4 or not word.isalpha():
        return word
    for suffix, repl in (("ies", "y"), ("sses", "ss"), ("ing", ""), ("ed", ""), ("es", "e"), ("s", "")):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3 and not word.endswith("ss"):
            return word[: -len(suffix)] + repl
    return word


def content_terms(text: str) -> list[str]:
    """Stemmed tokens without stopwords: the vocabulary used for scoring and grounding."""
    return [stem(w) for w in tokenize(text) if w not in STOPWORDS and (len(w) > 1 or w.isdigit())]


def normalise_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def clean_text(text: str, remove_fillers: bool = True) -> str:
    """Remove markup, sound tags, hesitation fillers and stutters; normalise whitespace."""
    text = html.unescape(text)
    text = NOISE_RE.sub(" ", text)
    if remove_fillers:
        text = FILLER_RE.sub(" ", text)
    text = STUTTER_RE.sub(lambda m: m.group(0) if m.group(1).lower() in LEGIT_REPEATS else m.group(1), text)
    text = normalise_whitespace(text)
    text = re.sub(r"\s+([,.!?;:])", r"\1", text)
    return re.sub(r"^[,.;:]\s*", "", text)


def validate_timestamps(segments: list[Segment], duration: float | None = None) -> list[Segment]:
    """Return copies where impossible times (negative, NaN, beyond the video) become ``None``."""
    valid: list[Segment] = []
    for seg in segments:
        start, end = seg.start, seg.end
        if start is not None and (not math.isfinite(start) or start < 0 or (duration and start > duration)):
            start = None
        if end is not None and (not math.isfinite(end) or start is None or end < start):
            end = None
        if end is not None and duration:
            end = min(end, duration)
        valid.append(replace(seg, start=start, end=end))
    return valid


def order_segments(segments: list[Segment]) -> list[Segment]:
    """Sort by start time when every segment is timed; otherwise keep file order."""
    if segments and all(s.start is not None for s in segments):
        return sorted(segments, key=lambda s: s.start)  # stable for equal starts
    return list(segments)


def _norm(text: str) -> str:
    return " ".join(tokenize(text))


def _strip_overlap(previous: str, current: str) -> str:
    """Remove the part of ``current`` that repeats the end of ``previous`` (rolling auto-captions)."""
    prev_words, cur_words = previous.split(), current.split()
    prev_norm, cur_norm = [_norm(w) for w in prev_words], [_norm(w) for w in cur_words]
    for k in range(min(len(prev_words), len(cur_words)), 2, -1):
        if prev_norm[-k:] == cur_norm[:k]:
            return " ".join(cur_words[k:])
    return current


def clean_segments(segments: list[Segment], remove_fillers: bool = True,
                   duration: float | None = None) -> list[Segment]:
    """Validate timestamps, order, clean text and drop empty, duplicate and overlapping captions."""
    cleaned: list[Segment] = []
    for seg in order_segments(validate_timestamps(segments, duration)):
        text = clean_text(seg.text, remove_fillers)
        if cleaned:
            text = _strip_overlap(cleaned[-1].text, text)
        if not any(ch.isalnum() for ch in text):
            continue
        if not cleaned or cleaned[-1].text.rstrip().endswith((".", "!", "?", "…")):
            text = text[:1].upper() + text[1:]  # a new sentence starts here (often after a removed filler)
        if cleaned and _norm(cleaned[-1].text) == _norm(text):
            if seg.end is not None:
                cleaned[-1].end = max(cleaned[-1].end or seg.end, seg.end)
            continue
        cleaned.append(Segment(text, seg.start, seg.end))
    return cleaned


def segment_sentences(segments: list[Segment], max_words: int = 50) -> list[Sentence]:
    """Split cleaned segments into sentences, each mapped back to its source segment's timestamp.

    Unpunctuated auto-captions are grouped at caption boundaries into pieces of at most
    ``max_words`` words, so long caption runs never become one giant "sentence".
    Exact repeated sentences (after normalisation) are dropped.
    """
    if not segments:
        return []
    texts = [s.text for s in segments]
    seg_offsets: list[int] = []
    pos = 0
    for t in texts:
        seg_offsets.append(pos)
        pos += len(t) + 1
    full = " ".join(texts)
    words = [(m.start(), m.end()) for m in re.finditer(r"\S+", full)]
    word_starts = [w[0] for w in words]
    boundary_starts = set(seg_offsets)

    spans: list[tuple[int, int]] = []
    last = 0
    for m in SENTENCE_END_RE.finditer(full):
        spans.append((last, m.end(1)))
        last = m.end()
    spans.append((last, len(full)))

    pieces: list[tuple[int, int]] = []
    for s_start, s_end in spans:
        span_words = words[bisect_left(word_starts, s_start):bisect_left(word_starts, s_end)]
        if not span_words:
            continue
        if len(span_words) <= max_words:
            pieces.append((span_words[0][0], span_words[-1][1]))
            continue
        current: list[tuple[int, int]] = []
        for w in span_words:
            if current and (len(current) >= max_words or (len(current) >= max_words * 0.5 and w[0] in boundary_starts)):
                pieces.append((current[0][0], current[-1][1]))
                current = []
            current.append(w)
        if current:
            pieces.append((current[0][0], current[-1][1]))

    sentences: list[Sentence] = []
    seen: set[str] = set()
    for p_start, p_end in pieces:
        text = full[p_start:p_end].strip()
        text = text[:1].upper() + text[1:]  # captions often start lower-case after filler removal
        key = _norm(text)
        if not key or key in seen:
            continue
        seen.add(key)
        first = bisect_right(seg_offsets, p_start) - 1
        last_seg = bisect_right(seg_offsets, max(p_start, p_end - 1)) - 1
        end = segments[last_seg].end
        if end is None and last_seg + 1 < len(segments):
            end = segments[last_seg + 1].start
        sentences.append(Sentence(len(sentences), text, segments[first].start, end, first))
    return sentences
