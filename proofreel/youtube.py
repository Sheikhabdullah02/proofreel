"""YouTube URL parsing, metadata lookup (oEmbed) and caption retrieval.

Kept separate from the summarisation engine: everything here talks to YouTube,
nothing else does.
"""
from __future__ import annotations

import json
import logging
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Callable, Sequence
from urllib.parse import parse_qs, quote, urlparse

from .transcript import Segment

log = logging.getLogger(__name__)

VIDEO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")
YOUTUBE_HOSTS = {"youtube.com", "m.youtube.com", "music.youtube.com", "youtube-nocookie.com"}
PATH_PREFIXES = ("embed", "shorts", "live", "v", "e")


class YouTubeError(Exception):
    """Retrieval failed; the message is safe to show to users."""


def parse_video_id(url: str) -> str:
    """Return the 11-character video ID from a YouTube URL (or a bare ID).

    Supports watch, youtu.be, Shorts, embed, live and nocookie links. Raises ``ValueError``.
    """
    if not isinstance(url, str) or not url.strip():
        raise ValueError("Please enter a YouTube URL.")
    text = url.strip()
    if VIDEO_ID_RE.match(text):
        return text
    if "://" not in text:
        text = "https://" + text
    parsed = urlparse(text)
    host = (parsed.hostname or "").lower().removeprefix("www.")
    if parsed.scheme not in ("http", "https") or not (host == "youtu.be" or host in YOUTUBE_HOSTS):
        raise ValueError(f"Not a YouTube link: {url.strip()[:100]}")
    parts = [p for p in parsed.path.split("/") if p]
    candidate = ""
    if host == "youtu.be":
        candidate = parts[0] if parts else ""
    elif parts == ["watch"]:
        candidate = parse_qs(parsed.query).get("v", [""])[0]
    elif len(parts) >= 2 and parts[0] in PATH_PREFIXES:
        candidate = parts[1]
    if not VIDEO_ID_RE.match(candidate):
        raise ValueError(f"No valid video ID found in this YouTube link: {url.strip()[:100]}")
    return candidate


def format_time(seconds: float | None) -> str:
    """``125 -> '2:05'``, ``3725 -> '1:02:05'``, ``None -> '--:--'``."""
    if seconds is None:
        return "--:--"
    total = max(0, int(seconds))
    hours, rest = divmod(total, 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes}:{secs:02d}"


def timestamp_link(video_id: str | None, seconds: float | None) -> str:
    """Deep link to a moment in the video, or ``''`` if the ID or time is unknown."""
    if not video_id or seconds is None:
        return ""
    return f"https://www.youtube.com/watch?v={video_id}&t={max(0, int(seconds))}s"


@dataclass
class VideoMetadata:
    video_id: str
    title: str | None = None
    author: str | None = None
    note: str = ""


def fetch_metadata(video_id: str, timeout: float = 10,
                   opener: Callable = urllib.request.urlopen) -> VideoMetadata:
    """Title and channel via YouTube's public oEmbed endpoint (no API key). Never raises."""
    url = "https://www.youtube.com/oembed?format=json&url=" + quote(f"https://www.youtube.com/watch?v={video_id}", safe="")
    request = urllib.request.Request(url, headers={"User-Agent": "video-summariser/2.0"})
    try:
        with opener(request, timeout=timeout) as response:
            data = json.loads(response.read().decode("utf-8"))
        return VideoMetadata(video_id, data.get("title"), data.get("author_name"))
    except urllib.error.HTTPError as exc:
        note = {401: "Video is private or restricted.", 403: "Video is private or restricted.",
                404: "Video not found; it may have been deleted.",
                400: "Video not found; it may have been deleted."}.get(exc.code, f"Metadata request failed (HTTP {exc.code}).")
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        note = f"Metadata unavailable ({type(exc).__name__})."
    log.info("Metadata for %s: %s", video_id, note)
    return VideoMetadata(video_id, note=note)


@dataclass
class CaptionTrack:
    language_code: str
    language: str
    is_generated: bool


def _api(api: object | None):
    if api is not None:
        return api
    try:
        from youtube_transcript_api import YouTubeTranscriptApi
    except ImportError as exc:  # pragma: no cover - dependency is in requirements.txt
        raise YouTubeError("youtube-transcript-api is not installed. Run: pip install -r requirements.txt") from exc
    return YouTubeTranscriptApi()


def _friendly_error(exc: Exception, video_id: str) -> YouTubeError:
    name = type(exc).__name__
    messages = {
        "TranscriptsDisabled": "Captions are disabled for this video. Upload a transcript file instead.",
        "NoTranscriptFound": "No captions exist in the requested language.",
        "VideoUnavailable": "The video is unavailable (private, deleted or region-restricted).",
        "VideoUnplayable": "The video cannot be played (it may be private or restricted).",
        "AgeRestricted": "The video is age-restricted, so its captions cannot be fetched without signing in.",
        "InvalidVideoId": "YouTube rejected this video ID.",
        "RequestBlocked": "YouTube blocked the caption request from this network. Try again later or upload a transcript.",
        "IpBlocked": "YouTube blocked the caption request from this network. Try again later or upload a transcript.",
        "PoTokenRequired": "YouTube requires extra verification for this video's captions. Upload a transcript instead.",
    }
    message = messages.get(name)
    if message is None:
        message = f"Could not retrieve captions for {video_id} ({name}). Check your connection or upload a transcript."
    return YouTubeError(message)


def list_caption_tracks(video_id: str, api: object | None = None) -> list[CaptionTrack]:
    """Caption tracks YouTube offers for the video."""
    try:
        tracks = _api(api).list(video_id)
        return [CaptionTrack(t.language_code, t.language, bool(t.is_generated)) for t in tracks]
    except YouTubeError:
        raise
    except Exception as exc:  # library raises many error types; map them all to a clear message
        raise _friendly_error(exc, video_id) from exc


def fetch_transcript(video_id: str, languages: Sequence[str] = ("en",),
                     api: object | None = None) -> tuple[list[Segment], CaptionTrack]:
    """Download captions, preferring manual tracks, in the first available requested language.

    Raises :class:`YouTubeError` on any failure; never returns an invented transcript.
    """
    languages = [code.strip() for code in languages if code and code.strip()] or ["en"]
    client = _api(api)
    try:
        track_list = client.list(video_id)
        transcript = track_list.find_transcript(languages)
        fetched = transcript.fetch()
    except Exception as exc:
        error = _friendly_error(exc, video_id)
        if type(exc).__name__ == "NoTranscriptFound":
            try:
                available = ", ".join(sorted({t.language_code for t in track_list}))  # type: ignore[possibly-undefined]
            except Exception:
                available = ""
            wanted = ", ".join(languages)
            error = YouTubeError(f"No captions in {wanted}." + (f" Available languages: {available}." if available else ""))
        log.warning("Caption retrieval failed for %s: %s", video_id, type(exc).__name__)
        raise error from exc
    segments = [Segment(s.text, float(s.start), float(s.start) + float(s.duration)) for s in fetched]
    if not segments:
        raise YouTubeError("The caption track was empty.")
    track = CaptionTrack(transcript.language_code, transcript.language, bool(transcript.is_generated))
    return segments, track
