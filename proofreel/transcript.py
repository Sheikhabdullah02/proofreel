"""Transcript data model and parsers for uploaded SRT, VTT, TXT and JSON files.

Uploaded content is only ever parsed as text; it is never executed or stored.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

SUPPORTED_EXTENSIONS = (".srt", ".vtt", ".txt", ".json")
TAG_RE = re.compile(r"<[^>]+>")
TXT_TIME_RE = re.compile(r"^\s*[\[(]?(\d{1,2}(?::\d{2}){1,2}(?:[.,]\d{1,3})?)[\])]?\s*(?:[-–—:|]\s*)?(.*)$")


class TranscriptError(ValueError):
    """A transcript could not be read; the message is safe to show to users."""


@dataclass
class Segment:
    """One caption cue. ``start``/``end`` are seconds, or ``None`` when unknown or invalid."""

    text: str
    start: float | None = None
    end: float | None = None


def parse_timestamp(value: str) -> float | None:
    """Parse ``hh:mm:ss,mmm`` / ``mm:ss.mmm`` / ``h:mm:ss`` into seconds; ``None`` if invalid."""
    value = value.strip().replace(",", ".")
    main, _, frac = value.partition(".")
    parts = main.split(":")
    if not 2 <= len(parts) <= 3 or not all(p.isdigit() for p in parts) or (frac and not frac.isdigit()):
        return None
    nums = [int(p) for p in parts]
    if nums[-1] >= 60 or (len(nums) == 3 and nums[1] >= 60):
        return None
    seconds = sum(n * 60 ** i for i, n in enumerate(reversed(nums)))
    return seconds + (float(f"0.{frac}") if frac else 0.0)


def _cue_time_line(line: str) -> tuple[float | None, float | None]:
    left, _, right = line.partition("-->")
    end_token = right.strip().split()[0] if right.strip() else ""
    return parse_timestamp(left), parse_timestamp(end_token)


def _clean_cue_text(lines: list[str]) -> str:
    return " ".join(TAG_RE.sub("", ln).strip() for ln in lines if ln.strip()).strip()


def _parse_cues(text: str, skip_block_prefixes: tuple[str, ...] = ()) -> list[Segment]:
    segments: list[Segment] = []
    for block in re.split(r"\n\s*\n", text):
        lines = [ln for ln in block.strip().splitlines()]
        if not lines or lines[0].strip().startswith(skip_block_prefixes):
            continue
        idx = next((i for i, ln in enumerate(lines) if "-->" in ln), None)
        if idx is None:
            continue
        start, end = _cue_time_line(lines[idx])
        body = _clean_cue_text(lines[idx + 1:])
        if body:
            segments.append(Segment(body, start, end))
    return segments


def parse_srt(text: str) -> list[Segment]:
    segments = _parse_cues(text)
    if not segments:
        raise TranscriptError("No subtitle cues were found. Is this a valid SRT file?")
    return segments


def parse_vtt(text: str) -> list[Segment]:
    if not text.lstrip().startswith("WEBVTT"):
        raise TranscriptError("This VTT file is missing the 'WEBVTT' header.")
    segments = _parse_cues(text, skip_block_prefixes=("WEBVTT", "NOTE", "STYLE", "REGION"))
    if not segments:
        raise TranscriptError("No caption cues were found in this VTT file.")
    return segments


def parse_txt(text: str) -> list[Segment]:
    """Plain text. Lines starting with a timestamp (``[01:23] text`` or ``1:02:03 text``) keep it."""
    segments: list[Segment] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        match = TXT_TIME_RE.match(line)
        start = parse_timestamp(match.group(1)) if match else None
        if match and start is not None:
            if match.group(2).strip():
                segments.append(Segment(match.group(2).strip(), start))
        elif segments and segments[-1].start is not None:
            segments[-1].text += " " + line  # continuation of the previous timed line
        else:
            segments.append(Segment(line))
    if not segments:
        raise TranscriptError("The text file is empty.")
    return segments


def _as_seconds(value: object) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return parse_timestamp(value)
    return None


def parse_json(text: str) -> list[Segment]:
    """A list of ``{"text", "start", "duration"|"end"}`` objects, optionally under ``"segments"``."""
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise TranscriptError(f"Invalid JSON transcript: {exc.msg} (line {exc.lineno}).") from None
    if isinstance(data, dict):
        data = data.get("segments") or data.get("transcript")
    if not isinstance(data, list):
        raise TranscriptError("JSON transcript must be a list of segments with a 'text' field.")
    segments = []
    for item in data:
        if not isinstance(item, dict) or not isinstance(item.get("text"), str):
            raise TranscriptError("Every JSON segment must be an object with a 'text' string.")
        start = _as_seconds(item.get("start"))
        end = _as_seconds(item.get("end"))
        duration = _as_seconds(item.get("duration"))
        if end is None and start is not None and duration is not None:
            end = start + duration
        segments.append(Segment(item["text"], start, end))
    return segments


def decode_bytes(data: bytes) -> str:
    """Decode uploaded bytes as text, rejecting binary files."""
    if b"\x00" in data[:4096]:
        raise TranscriptError("This looks like a binary file, not a text transcript.")
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("latin-1")


PARSERS = {".srt": parse_srt, ".vtt": parse_vtt, ".txt": parse_txt, ".json": parse_json}


def load_transcript(filename: str, data: bytes, max_bytes: int = 5 * 1024 * 1024) -> list[Segment]:
    """Validate and parse an uploaded transcript file."""
    ext = Path(filename or "").suffix.lower()
    if ext not in PARSERS:
        raise TranscriptError(f"Unsupported file type '{ext or 'none'}'. Use one of: {', '.join(SUPPORTED_EXTENSIONS)}.")
    if not data:
        raise TranscriptError("The uploaded file is empty.")
    if len(data) > max_bytes:
        raise TranscriptError(f"File is too large ({len(data) / 1e6:.1f} MB). The limit is {max_bytes / 1e6:.0f} MB.")
    text = decode_bytes(data).replace("\r\n", "\n").replace("\r", "\n")
    segments = PARSERS[ext](text)
    if not any(s.text.strip() for s in segments):
        raise TranscriptError("The transcript contains no text.")
    return segments


def load_transcript_path(path: str | Path, max_bytes: int = 5 * 1024 * 1024) -> list[Segment]:
    path = Path(path)
    if not path.is_file():
        raise TranscriptError(f"File not found: {path}")
    if path.stat().st_size > max_bytes:
        raise TranscriptError(f"File is too large. The limit is {max_bytes / 1e6:.0f} MB.")
    return load_transcript(path.name, path.read_bytes(), max_bytes)
