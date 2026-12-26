"""Command-line interface.

Examples (from the project folder, with the virtual environment active):
    python main.py --demo
    python main.py --url "https://youtu.be/VIDEO_ID" --format all
    python main.py --file samples/sample_transcript.srt --method single_pass --length short
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from proofreel.config import BACKENDS, LENGTH_PRESETS, METHODS, PROJECT_ROOT, get_settings, setup_logging
from proofreel.exporters import FORMATS, export, save
from proofreel.pipeline import summarise_upload, summarise_youtube
from proofreel.summarisation import SummariserError
from proofreel.transcript import TranscriptError
from proofreel.youtube import YouTubeError, fetch_metadata

SAMPLE_FILE = PROJECT_ROOT / "samples" / "sample_transcript.srt"
SAMPLE_URL = "https://www.youtube.com/watch?v=aBcDeFgHiJk"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Summarise a YouTube video or transcript file with timestamped key points.")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--url", help="YouTube URL (captions are downloaded automatically)")
    src.add_argument("--file", help="transcript file (.srt, .vtt, .txt, .json)")
    src.add_argument("--demo", action="store_true", help="summarise the bundled sample transcript")
    p.add_argument("--video-url", help="with --file: the video's URL, to enable timestamp links")
    p.add_argument("--language", default="en", help="caption languages in preference order, e.g. 'en,en-GB,de'")
    p.add_argument("--method", choices=METHODS, default="hierarchical")
    p.add_argument("--length", choices=list(LENGTH_PRESETS), default="medium")
    p.add_argument("--backend", choices=BACKENDS, default="extractive")
    p.add_argument("--duration", type=float, help="video length in seconds, if known (rejects later timestamps)")
    p.add_argument("--keep-fillers", action="store_true", help="do not remove um/uh hesitation sounds")
    p.add_argument("--format", default="markdown", help="json, markdown, txt or all (comma-separated allowed)")
    p.add_argument("--output-dir", default="output", help="folder for exported files")
    p.add_argument("--print", dest="print_format", choices=list(FORMATS), help="also print this format to the console")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = get_settings()
    setup_logging(settings.log_level)
    formats = list(FORMATS) if args.format.strip().lower() == "all" else [f.strip() for f in args.format.split(",") if f.strip()]
    options = dict(method=args.method, length=args.length, backend=args.backend, duration=args.duration,
                   remove_fillers=not args.keep_fillers, settings=settings,
                   progress=lambda msg: print(f"... {msg}", file=sys.stderr))
    try:
        if args.url:
            summary = summarise_youtube(args.url, languages=args.language.split(","), **options)
        else:
            path = SAMPLE_FILE if args.demo else Path(args.file)
            if not path.is_file():
                raise TranscriptError(f"File not found: {path}")
            if path.stat().st_size > settings.max_upload_bytes:
                raise TranscriptError("File is larger than MAX_UPLOAD_MB.")
            video_url = SAMPLE_URL if args.demo else args.video_url
            summary = summarise_upload(path.name, path.read_bytes(), url=video_url,
                                       metadata_fn=None if args.demo else fetch_metadata, **options)
        written = [save(summary, fmt, args.output_dir) for fmt in formats]
    except (ValueError, TranscriptError, YouTubeError, SummariserError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    except Exception:  # unexpected: keep the traceback in the log, show a short message
        logging.getLogger(__name__).exception("Unexpected failure")
        print("Error: an unexpected problem occurred; see the log above.", file=sys.stderr)
        return 1
    if args.print_format:
        print(export(summary, args.print_format))
    for path in written:
        print(f"Saved {path}")
    for warning in summary.warnings:
        print(f"Warning: {warning}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
