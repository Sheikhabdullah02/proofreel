"""Summarisation engine: pluggable backends plus single-pass and hierarchical strategies.

Backends share one tiny interface, ``summarise(units, n, purpose) -> list[str]``:
* :class:`ExtractiveBackend` - offline, picks central, non-redundant transcript sentences.
* :class:`AIBackend` - optional abstractive summaries from Anthropic or any
  OpenAI-compatible API. Its statements are grounded against the transcript and
  unsupported ones are rejected.
"""
from __future__ import annotations

import json
import logging
import math
import re
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable, Protocol

from .chunking import Chunk
from .config import LENGTH_PRESETS, Settings
from .grounding import STRONG, PARTIAL, UNSUPPORTED, GroundingIndex
from .preprocessing import STOPWORDS, Sentence, content_terms, tokenize
from .youtube import format_time, timestamp_link

log = logging.getLogger(__name__)

PURPOSES = {
    "abstract": "concise sentences forming an executive summary of the whole text",
    "key_points": "distinct, specific key points (one fact or idea each)",
    "detail": "sentences forming a detailed summary that covers the text from start to end in order",
    "section": "sentences summarising this section",
    "conclusions": "sentences stating the conclusions or final takeaways",
}
CONCLUSION_CUES = re.compile(r"\b(in conclusion|to (?:summari[sz]e|sum up|conclude)|in summary|overall|"
                             r"the (?:key|main) (?:takeaway|point)|finally|therefore|ultimately)\b", re.I)
PLEASANTRY_RE = re.compile(r"\b(thank(?:s| you) for (?:watching|listening)|subscribe|like and|see you next|"
                           r"bye\b|welcome (?:back )?to)\b", re.I)


class SummariserError(Exception):
    """Summarisation could not run; the message is safe to show to users."""


class AIBackendError(SummariserError):
    pass


class SummaryBackend(Protocol):
    name: str

    def summarise(self, units: list[str], n: int, purpose: str) -> list[str]:
        ...


# ---------------------------------------------------------------- summary units

OPENER_RE = re.compile(r"^(?:(?:and|but|so|now|well|okay|ok|right|also|then|anyway|basically|actually|you see)\b[,]?\s+)+",
                       re.I)
REFERRING_RE = re.compile(r"^(?:it|this|that|these|those|they|which|he|she)\b", re.I)


def trim_opener(text: str) -> str:
    """Drop spoken lead-ins ("So, now ...", "And then ...") when a full sentence remains."""
    trimmed = OPENER_RE.sub("", text)
    if trimmed == text or len(trimmed.split()) < 4:
        return text
    return trimmed[:1].upper() + trimmed[1:]


def merge_units(texts: list[str], max_words: int = 45) -> list[str]:
    """Build summary units from consecutive transcript sentences.

    A sentence that leans on the previous one ("It was ...", "This means ...") or follows a very
    short sentence is joined to it, so a picked unit makes sense on its own. At most two
    sentences are joined, which keeps every unit within the grounding window.
    """
    units: list[str] = []
    joined: list[bool] = []
    for text in texts:
        if units and not joined[-1] and len(units[-1].split()) + len(text.split()) <= max_words \
                and (REFERRING_RE.match(text) or len(units[-1].split()) < 8):
            units[-1] = f"{units[-1]} {text}"
            joined[-1] = True
            continue
        units.append(trim_opener(text))
        joined.append(False)
    return units


# ---------------------------------------------------------------- extractive backend

def _tfidf_vectors(units: list[str]) -> list[dict[str, float]]:
    term_lists = [content_terms(u) for u in units]
    df = Counter(t for terms in term_lists for t in set(terms))
    n = len(units)
    vectors = []
    for terms in term_lists:
        tf = Counter(terms)
        vec = {t: (1 + math.log(c)) * (math.log((n + 1) / (df[t] + 0.5)) + 1) for t, c in tf.items()}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        vectors.append({t: v / norm for t, v in vec.items()})
    return vectors


def _cosine(a: dict[str, float], b: dict[str, float]) -> float:
    if len(a) > len(b):
        a, b = b, a
    return sum(v * b.get(t, 0.0) for t, v in a.items())


class ExtractiveBackend:
    """Centrality (similarity to the document centroid) + Maximal Marginal Relevance."""

    name = "extractive"

    def __init__(self, diversity: float = 0.3, duplicate_threshold: float = 0.75):
        self.diversity = diversity
        self.duplicate_threshold = duplicate_threshold

    def summarise(self, units: list[str], n: int, purpose: str = "key_points") -> list[str]:
        units = [u for u in units if u.strip()]
        if n <= 0 or not units:
            return []
        vectors = _tfidf_vectors(units)
        centroid: dict[str, float] = defaultdict(float)
        for vec in vectors:
            for t, v in vec.items():
                centroid[t] += v
        relevance = []
        for unit, vec in zip(units, vectors):
            words = len(unit.split())
            length_factor = min(1.0, words / 12) if words < 12 else (1.0 if words <= 45 else 45 / words)
            question_factor = 0.6 if unit.rstrip().endswith("?") else 1.0  # questions rarely summarise well
            relevance.append(_cosine(vec, centroid) * length_factor * question_factor)
        top = max(relevance) or 1.0
        relevance = [r / top for r in relevance]

        selected: list[int] = []
        remaining = set(range(len(units)))
        while remaining and len(selected) < n:
            def mmr(i: int) -> float:
                redundancy = max((_cosine(vectors[i], vectors[j]) for j in selected), default=0.0)
                return (1 - self.diversity) * relevance[i] - self.diversity * redundancy
            best = max(sorted(remaining), key=mmr)
            remaining.discard(best)
            if any(_cosine(vectors[best], vectors[j]) >= self.duplicate_threshold for j in selected):
                continue
            if not vectors[best] and len(units) > n:
                continue  # sentence of only stopwords
            selected.append(best)
        return [units[i] for i in sorted(selected)]


# ---------------------------------------------------------------- AI backend

HttpPost = Callable[[str, dict, dict, float], dict]


def _http_post_json(url: str, headers: dict, body: dict, timeout: float) -> dict:
    request = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"),
                                     headers={"Content-Type": "application/json", **headers}, method="POST")
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


class AIBackend:
    """Abstractive summaries from Anthropic or an OpenAI-compatible endpoint (incl. local servers)."""

    MAX_INPUT_CHARS = 60_000

    def __init__(self, settings: Settings, http_post: HttpPost = _http_post_json):
        if not settings.ai_enabled:
            raise AIBackendError("AI summarisation is not configured. Set AI_PROVIDER, AI_API_KEY and AI_MODEL in .env.")
        self.settings = settings
        self.http_post = http_post
        self.name = f"ai:{settings.ai_provider}:{settings.ai_model}"
        self.truncated = False

    def _prompt(self, text: str, n: int, purpose: str) -> str:
        return (f"Below is a video transcript (or part of one). Write exactly {n} {PURPOSES.get(purpose, purpose)}.\n"
                "Rules: use only information stated in the transcript; do not add outside facts, opinions or "
                "speculation; keep the speaker's terminology and numbers; one sentence per line; no numbering, "
                "bullets or headings.\n\nTRANSCRIPT:\n" + text)

    def _call(self, prompt: str) -> str:
        s = self.settings
        if s.ai_provider == "anthropic":
            url = f"{s.ai_base_url}/v1/messages"
            headers = {"x-api-key": s.ai_api_key, "anthropic-version": "2023-06-01"}
            body = {"model": s.ai_model, "max_tokens": 1500, "messages": [{"role": "user", "content": prompt}]}
        else:
            url = f"{s.ai_base_url}/chat/completions"
            headers = {"Authorization": f"Bearer {s.ai_api_key}"}
            body = {"model": s.ai_model, "messages": [{"role": "user", "content": prompt}]}
        try:
            data = self.http_post(url, headers, body, s.ai_timeout)
        except urllib.error.HTTPError as exc:
            hint = {401: " (check AI_API_KEY)", 403: " (access denied)", 404: " (check AI_MODEL / AI_BASE_URL)",
                    429: " (rate limited; try again later)"}.get(exc.code, "")
            raise AIBackendError(f"AI provider returned HTTP {exc.code}{hint}.") from None
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise AIBackendError(f"Could not reach the AI provider ({type(exc).__name__}).") from None
        except ValueError:
            raise AIBackendError("AI provider returned an invalid response.") from None
        try:
            if s.ai_provider == "anthropic":
                return "".join(b.get("text", "") for b in data["content"] if b.get("type") == "text")
            return data["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError):
            raise AIBackendError("AI provider response had an unexpected format.") from None

    def summarise(self, units: list[str], n: int, purpose: str = "key_points") -> list[str]:
        if n <= 0 or not units:
            return []
        text = " ".join(units)
        if len(text) > self.MAX_INPUT_CHARS:
            self.truncated = True
            text = text[: self.MAX_INPUT_CHARS]
        lines = []
        for line in self._call(self._prompt(text, n, purpose)).splitlines():
            line = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line).strip()
            if line and not line.endswith(":"):
                lines.append(line)
        return lines[:n]


def make_backend(name: str, settings: Settings) -> SummaryBackend:
    if name == "extractive":
        return ExtractiveBackend()
    if name == "ai":
        return AIBackend(settings)
    raise SummariserError(f"Unknown backend '{name}'. Choose 'extractive' or 'ai'.")


# ---------------------------------------------------------------- summary model

@dataclass
class KeyPoint:
    text: str
    timestamp: float | None
    time_label: str
    link: str
    evidence: str
    support_score: float
    support_label: str
    chunk_index: int


@dataclass
class Section:
    index: int
    title: str
    start: float | None
    end: float | None
    time_label: str
    link: str
    summary: str
    word_count: int


@dataclass
class Term:
    term: str
    count: int
    first_timestamp: float | None
    link: str


@dataclass
class Summary:
    video_id: str | None
    title: str | None
    author: str | None
    source: str
    method: str
    backend: str
    length: str
    executive_summary: str
    detailed_summary: list[str]
    main_topics: list[str]
    key_points: list[KeyPoint]
    sections: list[Section]
    terminology: list[Term]
    conclusions: list[str]
    statistics: dict
    evidence: dict
    warnings: list[str] = field(default_factory=list)
    generated_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))


# ---------------------------------------------------------------- topics and terminology

def _phrases(text: str, max_len: int = 3) -> list[str]:
    """Candidate phrases: runs of 1-3 non-stopwords inside one clause."""
    found: list[str] = []
    for clause in re.split(r"[,.;:!?()\"]+", text):
        run: list[str] = []
        for word in tokenize(clause) + [""]:
            if word and word not in STOPWORDS and not word.isdigit() and len(word) > 2:
                run.append(word)
                continue
            for size in range(1, max_len + 1):
                found.extend(" ".join(run[i:i + size]) for i in range(len(run) - size + 1))
            run = []
    return found


def _rank_phrases(texts: list[str]) -> list[tuple[str, int, int]]:
    """(phrase, total count, number of texts containing it), best first; sub-phrases removed."""
    counts: Counter[str] = Counter()
    spread: Counter[str] = Counter()
    for text in texts:
        phrases = _phrases(text)
        counts.update(phrases)
        spread.update(set(phrases))
    scored = sorted(counts, key=lambda p: (spread[p] * (1 + 0.6 * (p.count(" "))), counts[p]), reverse=True)
    kept: list[str] = []
    for phrase in scored:
        if counts[phrase] < 2:
            continue
        if any(phrase in k and counts[k] >= counts[phrase] * 0.6 for k in kept):
            continue  # covered by a longer phrase
        kept = [k for k in kept if not (k in phrase and counts[phrase] >= counts[k] * 0.6)]
        kept.append(phrase)
    return [(p, counts[p], spread[p]) for p in kept]


def _display_case(phrase: str, text: str) -> str:
    match = re.search(r"\b" + re.escape(phrase).replace(r"\ ", r"\s+") + r"\b", text, re.I)
    return match.group(0) if match else phrase


def _terminology(sentences: list[Sentence], video_id: str | None, limit: int = 12) -> list[Term]:
    """Specialist terms: acronyms, mid-sentence capitalised words and recurring multi-word phrases."""
    full = " ".join(s.text for s in sentences)
    candidates: Counter[str] = Counter()
    for s in sentences:
        for i, word in enumerate(re.findall(r"[^\W_]+(?:-[^\W_]+)*", s.text)):
            if (len(word) >= 2 and word.isupper() and word.isalpha()) or (i > 0 and word[:1].isupper() and word.lower() not in STOPWORDS and len(word) > 2):
                candidates[word] += 1
    for phrase, count, _ in _rank_phrases([s.text for s in sentences]):
        if " " in phrase and count >= 3:  # recurring multi-word phrases only; pairs seen twice are mostly verb phrases
            shown = _display_case(phrase, full)
            candidates[shown] = max(candidates[shown], count)
    chosen: list[tuple[str, int]] = []
    for term, count in sorted(candidates.items(), key=lambda kv: (-kv[1], -kv[0].count(" "), kv[0])):
        low = term.lower()
        if any(low in t.lower() for t, _ in chosen):
            continue  # already covered by a longer term
        chosen = [(t, c) for t, c in chosen if t.lower() not in low]
        chosen.append((term, count))
    terms: list[Term] = []
    for term, count in chosen[:limit]:
        first = next((s.start for s in sentences if re.search(r"\b" + re.escape(term) + r"\b", s.text, re.I)), None)
        terms.append(Term(term, count, first, timestamp_link(video_id, first)))
    return terms


def _section_titles(chunks: list[Chunk]) -> list[str]:
    """Two phrases per chunk that are frequent in it and rare in other chunks."""
    per_chunk = [Counter(_phrases(c.text)) for c in chunks]
    chunk_df = Counter(p for own in per_chunk for p in own)
    n = len(chunks)
    titles = []
    for chunk, own in zip(chunks, per_chunk):
        ranked = sorted(own, key=lambda p: (own[p] * (1 + p.count(" ")) * math.log((n + 1) / chunk_df[p] + 1) ** 2,
                                            own[p]), reverse=True)
        picked: list[str] = []
        for phrase in ranked:
            if not any(set(phrase.split()) & set(p.split()) for p in picked):
                picked.append(phrase)
            if len(picked) == 2:
                break
        shown = [_display_case(p, chunk.text) for p in picked]
        titles.append(" / ".join(s[:1].upper() + s[1:] for s in shown) or f"Part {chunk.index + 1}")
    return titles


# ---------------------------------------------------------------- strategies

def _ground_all(statements: list[str], index: GroundingIndex, video_id: str | None,
                rejected: list[dict]) -> list[KeyPoint]:
    points: list[KeyPoint] = []
    seen_evidence: set[tuple[int, ...]] = set()
    for text in statements:
        g = index.ground(text)
        if g.label == UNSUPPORTED:
            rejected.append({"statement": text, "score": g.score, "notes": g.notes})
            continue
        key = tuple(g.sentence_indices)
        if key in seen_evidence:
            continue
        seen_evidence.add(key)
        points.append(KeyPoint(text, g.start, format_time(g.start), timestamp_link(video_id, g.start),
                               g.evidence, g.score, g.label, g.chunk_index))
    points.sort(key=lambda p: (p.timestamp is None, p.timestamp or 0))
    return points


def build_summary(sentences: list[Sentence], chunks: list[Chunk], backend: SummaryBackend, *,
                  method: str = "hierarchical", length: str = "medium", video_id: str | None = None,
                  title: str | None = None, author: str | None = None, source: str = "upload",
                  statistics: dict | None = None, warnings: list[str] | None = None) -> Summary:
    """Run a summarisation strategy and assemble every section of the report."""
    if method not in ("hierarchical", "single_pass"):
        raise SummariserError(f"Unknown method '{method}'. Choose 'hierarchical' or 'single_pass'.")
    if length not in LENGTH_PRESETS:
        raise SummariserError(f"Unknown length '{length}'. Choose one of: {', '.join(LENGTH_PRESETS)}.")
    if not sentences or not chunks:
        raise SummariserError("The transcript has no usable text after cleaning.")
    preset = LENGTH_PRESETS[length]
    warnings = list(warnings or [])
    index = GroundingIndex(sentences)
    rejected: list[dict] = []
    all_units = merge_units([s.text for s in sentences])
    extractive = ExtractiveBackend()

    if method == "single_pass":
        abstract = backend.summarise(all_units, preset.abstract, "abstract")
        detail_statements = backend.summarise(all_units, preset.detail, "detail")
        point_statements = backend.summarise(all_units, preset.key_points, "key_points")
        section_texts = [" ".join(extractive.summarise(merge_units([s.text for s in c.sentences]), 1, "section")) for c in chunks]
    else:
        per_chunk = max(1, math.ceil(preset.detail / len(chunks)))
        chunk_summaries = [backend.summarise(merge_units([s.text for s in c.sentences]), per_chunk, "section") for c in chunks]
        section_texts = [" ".join(cs) for cs in chunk_summaries]
        pool = [statement for cs in chunk_summaries for statement in cs]
        detail_statements = pool
        # Key points: the best statement of every chunk first (so late sections are never dropped),
        # then the most central remaining ones.
        firsts = [cs[0] for cs in chunk_summaries if cs]
        if len(firsts) >= preset.key_points:
            # More chunks than key points: split the video into equal stretches, best point from each.
            k = preset.key_points
            bins = [firsts[i * len(firsts) // k:(i + 1) * len(firsts) // k] for i in range(k)]
            point_statements = [p for b in bins for p in extractive.summarise(b, 1, "key_points")]
        else:
            rest = [p for p in pool if p not in firsts]
            extra = extractive.summarise(rest, preset.key_points - len(firsts), "key_points")
            point_statements = firsts + extra
        abstract = backend.summarise(pool, preset.abstract, "abstract")

    tail_start = int(len(sentences) * 0.8)
    tail = [trim_opener(s.text) for s in sentences if s.index >= tail_start or CONCLUSION_CUES.search(s.text)]
    tail = [t for t in tail if not PLEASANTRY_RE.search(t)] or tail
    cue_lines = [t for t in tail if CONCLUSION_CUES.search(t)]
    conclusion_statements = backend.summarise(cue_lines or tail, preset.conclusions, "conclusions")

    key_points = _ground_all(point_statements, index, video_id, rejected)
    detailed = [kp.text for kp in sorted(_ground_all(detail_statements, index, video_id, rejected),
                                         key=lambda k: (k.timestamp is None, k.timestamp or 0))]
    conclusions = [kp.text for kp in _ground_all(conclusion_statements, index, video_id, rejected)]
    abstract_checks = [index.ground(s) for s in abstract]
    if any(g.label == UNSUPPORTED for g in abstract_checks):
        warnings.append("Some executive-summary sentences could not be matched to the transcript; treat them with caution.")
    if not key_points:
        warnings.append("No key point could be supported by the transcript.")

    sections = []
    for chunk, text, sec_title in zip(chunks, section_texts, _section_titles(chunks)):
        sections.append(Section(chunk.index, sec_title, chunk.start, chunk.end,
                                format_time(chunk.start), timestamp_link(video_id, chunk.start),
                                text, chunk.word_count))
    topics = [_display_case(p, " ".join(all_units)) for p, _, _ in _rank_phrases([c.text for c in chunks])[:6]]

    labels = Counter(kp.support_label for kp in key_points)
    evidence = {
        "method": "Lexical evidence score: IDF-weighted term recall + word-pair recall against the best "
                  "1-2 sentence transcript passage, capped when numbers or negation differ.",
        "disclaimer": "Scores measure textual overlap with the transcript, not the probability that a statement is true.",
        "thresholds": {STRONG: 0.6, PARTIAL: 0.35},
        "key_points": {STRONG: labels[STRONG], PARTIAL: labels[PARTIAL], "rejected_unsupported": len(rejected)},
        "executive_summary_support": [g.label for g in abstract_checks],
        "rejected_statements": rejected,
    }
    if getattr(backend, "truncated", False):
        warnings.append("The transcript was too long for one AI request and was truncated; use hierarchical mode.")

    return Summary(
        video_id=video_id, title=title, author=author, source=source, method=method, backend=backend.name,
        length=length, executive_summary=" ".join(abstract), detailed_summary=detailed, main_topics=topics,
        key_points=key_points, sections=sections, terminology=_terminology(sentences, video_id),
        conclusions=conclusions, statistics=statistics or {}, evidence=evidence, warnings=warnings)
