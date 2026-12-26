"""End-to-end workflow: input -> transcript -> cleaning -> chunks -> summary."""
from __future__ import annotations

import logging
from typing import Callable, Sequence

from .chunking import chunk_sentences
from .config import BACKENDS, LENGTH_PRESETS, METHODS, Settings, get_settings
from .preprocessing import clean_segments, segment_sentences, validate_timestamps, word_count
from .summarisation import (AIBackendError, ExtractiveBackend, Summary, SummariserError,
                            SummaryBackend, build_summary, make_backend)
from .transcript import Segment, load_transcript
from .youtube import (VideoMetadata, fetch_metadata, fetch_transcript, format_time, parse_video_id)

log = logging.getLogger(__name__)


def _validate_options(method: str, length: str, backend: str) -> None:
    if method not in METHODS:
        raise SummariserError(f"Unknown method '{method}'. Choose one of: {', '.join(METHODS)}.")
    if length not in LENGTH_PRESETS:
        raise SummariserError(f"Unknown length '{length}'. Choose one of: {', '.join(LENGTH_PRESETS)}.")
    if backend not in BACKENDS:
        raise SummariserError(f"Unknown backend '{backend}'. Choose one of: {', '.join(BACKENDS)}.")


def summarise_segments(segments: list[Segment], *, video_id: str | None = None, title: str | None = None,
                       author: str | None = None, source: str = "upload", method: str = "hierarchical",
                       length: str = "medium", backend: str = "extractive", duration: float | None = None,
                       remove_fillers: bool = True, settings: Settings | None = None,
                       backend_impl: SummaryBackend | None = None,
                       progress: Callable[[str], None] | None = None) -> Summary:
    """Clean, segment, chunk and summarise raw transcript segments."""
    _validate_options(method, length, backend)
    settings = settings or get_settings()
    report = progress or (lambda message: None)
    warnings: list[str] = []

    report("Cleaning transcript")
    cleaned = clean_segments(segments, remove_fillers=remove_fillers, duration=duration)
    if not cleaned:
        raise SummariserError("The transcript has no usable text after removing noise and duplicates.")
    sentences = segment_sentences(cleaned)
    report("Chunking transcript")
    chunks = chunk_sentences(sentences, settings.chunk_words)

    timed = sum(s.start is not None for s in sentences)
    if timed == 0:
        warnings.append("The transcript has no timestamps, so key points cannot link to moments in the video.")
    elif timed < len(sentences):
        warnings.append(f"{len(sentences) - timed} of {len(sentences)} sentences have no valid timestamp.")
    if video_id is None:
        warnings.append("No YouTube URL was given, so timestamp links are not available.")
    invalid_times = sum(1 for raw, ok in zip(segments, validate_timestamps(segments, duration))
                        if raw.start is not None and ok.start is None)
    starts = [s.start for s in cleaned if s.start is not None]
    ends = [s.end for s in cleaned if s.end is not None]
    raw_words = sum(word_count(s.text) for s in segments)
    clean_words = sum(s.word_count for s in sentences)
    if clean_words < 30:
        warnings.append("The transcript is very short, so the summary is necessarily limited.")
    stats = {
        "raw_segments": len(segments),
        "clean_segments": len(cleaned),
        "removed_segments": len(segments) - len(cleaned),
        "sentences": len(sentences),
        "chunks": len(chunks),
        "raw_words": raw_words,
        "clean_words": clean_words,
        "timed_sentences": timed,
        "transcript_start": format_time(min(starts)) if starts else None,
        "transcript_end": format_time(max(ends + starts)) if starts else None,
        "known_duration": format_time(duration) if duration else None,
        "estimated_reading_minutes": round(clean_words / 230, 1),
    }
    if invalid_times > 0:
        stats["dropped_or_invalid_timestamps"] = invalid_times

    impl = backend_impl or make_backend(backend, settings)
    report(f"Summarising with {impl.name}")
    common = dict(method=method, length=length, video_id=video_id, title=title, author=author,
                  source=source, statistics=stats)
    try:
        return build_summary(sentences, chunks, impl, warnings=warnings, **common)
    except AIBackendError as exc:
        # External failure: fall back to the offline engine and say so plainly.
        log.warning("AI backend failed: %s", exc)
        warnings.append(f"AI summarisation failed ({exc}). This summary was produced offline by the extractive engine.")
        return build_summary(sentences, chunks, ExtractiveBackend(), warnings=warnings, **common)


def summarise_youtube(url: str, *, languages: Sequence[str] = ("en",), transcript_api: object | None = None,
                      metadata_fn: Callable[[str], VideoMetadata] = fetch_metadata,
                      progress: Callable[[str], None] | None = None, **options) -> Summary:
    """Fetch captions for a YouTube URL and summarise them. Raises ``ValueError``/``YouTubeError``."""
    report = progress or (lambda message: None)
    video_id = parse_video_id(url)
    report("Fetching video details")
    meta = metadata_fn(video_id)
    report("Retrieving captions")
    segments, track = fetch_transcript(video_id, languages, api=transcript_api)
    source = f"youtube captions ({track.language_code}{', auto-generated' if track.is_generated else ''})"
    summary = summarise_segments(segments, video_id=video_id, title=meta.title, author=meta.author,
                                 source=source, progress=progress, **options)
    if meta.note:
        summary.warnings.append(meta.note)
    if track.is_generated:
        summary.warnings.append("Captions are auto-generated, so names and terms may be mis-transcribed.")
    return summary


def summarise_upload(filename: str, data: bytes, *, url: str | None = None,
                     metadata_fn: Callable[[str], VideoMetadata] | None = None,
                     progress: Callable[[str], None] | None = None, **options) -> Summary:
    """Summarise an uploaded transcript. ``url`` (optional) enables timestamp links."""
    settings = options.get("settings") or get_settings()
    options["settings"] = settings
    segments = load_transcript(filename, data, settings.max_upload_bytes)
    video_id = parse_video_id(url) if url and url.strip() else None
    title = author = None
    if video_id and metadata_fn:
        meta = metadata_fn(video_id)
        title, author = meta.title, meta.author
    return summarise_segments(segments, video_id=video_id, title=title, author=author,
                              source=f"uploaded file ({filename})", progress=progress, **options)
