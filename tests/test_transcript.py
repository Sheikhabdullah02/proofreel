import json

import pytest

from conftest import FakeApi, FakeSnippet, FakeTranscript, TranscriptsDisabled, VideoUnavailable
from proofreel.transcript import (TranscriptError, load_transcript, parse_json, parse_srt,
                                         parse_timestamp, parse_txt, parse_vtt)
from proofreel.youtube import YouTubeError, fetch_transcript, list_caption_tracks

SRT = """1
00:00:01,000 --> 00:00:04,500
Hello <i>world</i>.

2
00:01:02,250 --> 00:01:05,000
Second line
continues here.
"""

VTT = """WEBVTT
Kind: captions

NOTE this is a comment

STYLE
::cue { color: red }

00:00:01.000 --> 00:00:03.000 align:start position:0%
<00:00:01.200><c>Hello</c> there

01:02.500 --> 01:04.000
Short form time
"""


@pytest.mark.parametrize("text,expected", [
    ("00:00:01,500", 1.5), ("01:02:03.250", 3723.25), ("1:02:03", 3723), ("02:05", 125),
    ("00:61:00", None), ("00:00:75", None), ("abc", None), ("12", None), ("-1:00", None), ("", None),
])
def test_parse_timestamp(text, expected):
    assert parse_timestamp(text) == expected


def test_srt():
    segs = parse_srt(SRT)
    assert [(s.text, s.start, s.end) for s in segs] == [
        ("Hello world.", 1.0, 4.5), ("Second line continues here.", 62.25, 65.0)]


def test_srt_invalid_timestamp_kept_as_none():
    segs = parse_srt("1\n00:99:00,000 --> 00:99:01,000\nBad time\n")
    assert segs[0].start is None and segs[0].text == "Bad time"


def test_vtt_skips_header_note_style_and_tags():
    segs = parse_vtt(VTT)
    assert [(s.text, s.start) for s in segs] == [("Hello there", 1.0), ("Short form time", 62.5)]


def test_vtt_requires_header():
    with pytest.raises(TranscriptError):
        parse_vtt("00:00:01.000 --> 00:00:02.000\nx")


def test_txt_with_and_without_timestamps():
    segs = parse_txt("[00:10] Intro\n1:02:03 - Late point\ncontinued line\n\n")
    assert [(s.text, s.start) for s in segs] == [("Intro", 10), ("Late point continued line", 3723)]
    plain = parse_txt("Just text.\nMore text.")
    assert all(s.start is None for s in plain) and len(plain) == 2


def test_json_formats():
    raw = json.dumps([{"text": "a", "start": 1, "duration": 2}, {"text": "b", "start": "0:05", "end": 7}])
    segs = parse_json(raw)
    assert [(s.text, s.start, s.end) for s in segs] == [("a", 1.0, 3.0), ("b", 5.0, 7.0)]
    assert parse_json(json.dumps({"segments": [{"text": "x"}]}))[0].start is None


@pytest.mark.parametrize("raw", ["{not json", "[1, 2]", '{"a": 1}', '[{"text": 5}]'])
def test_json_malformed(raw):
    with pytest.raises(TranscriptError):
        parse_json(raw)


def test_load_transcript_validation():
    with pytest.raises(TranscriptError, match="Unsupported"):
        load_transcript("notes.docx", b"hello")
    with pytest.raises(TranscriptError, match="Unsupported"):
        load_transcript("script.py", b"print(1)")
    with pytest.raises(TranscriptError, match="empty"):
        load_transcript("a.txt", b"")
    with pytest.raises(TranscriptError, match="too large"):
        load_transcript("a.txt", b"x" * 101, max_bytes=100)
    with pytest.raises(TranscriptError, match="binary"):
        load_transcript("a.srt", b"\x00\x01\x02binary")
    with pytest.raises(TranscriptError):
        load_transcript("a.srt", b"no cues at all")


def test_load_transcript_encodings_and_unicode():
    text = "1\n00:00:01,000 --> 00:00:02,000\nCafé — naïve 日本語 ✓\n"
    assert load_transcript("a.srt", text.encode("utf-8-sig"))[0].text == "Café — naïve 日本語 ✓"
    assert load_transcript("a.srt", "1\n00:00:01,000 --> 00:00:02,000\nCafé\n".encode("cp1252"))[0].text == "Café"
    windows = "1\r\n00:00:01,000 --> 00:00:02,000\r\nCRLF line\r\n"
    assert load_transcript("A.SRT", windows.encode())[0].text == "CRLF line"


# ---------------------------------------------------------------- YouTube captions (mocked)

def test_fetch_transcript_success(fake_api):
    segments, track = fetch_transcript("aBcDeFgHiJk", ["de", "en"], api=fake_api)
    assert track.language_code == "en" and not track.is_generated
    assert segments[1].start == 5.0 and segments[1].end == 12.0
    assert fake_api.calls == ["aBcDeFgHiJk"]


def test_fetch_transcript_language_missing_lists_available(fake_api):
    with pytest.raises(YouTubeError, match="No captions in fr.*Available languages: en"):
        fetch_transcript("aBcDeFgHiJk", ["fr"], api=fake_api)


@pytest.mark.parametrize("error,fragment", [
    (TranscriptsDisabled(), "disabled"), (VideoUnavailable(), "unavailable"), (ConnectionError(), "Could not retrieve"),
])
def test_fetch_transcript_errors_are_clear(error, fragment):
    with pytest.raises(YouTubeError, match=fragment):
        fetch_transcript("aBcDeFgHiJk", api=FakeApi(error=error))


def test_empty_caption_track_is_an_error():
    with pytest.raises(YouTubeError, match="empty"):
        fetch_transcript("aBcDeFgHiJk", api=FakeApi([FakeTranscript("en", True, [])]))


def test_list_caption_tracks():
    api = FakeApi([FakeTranscript("en", True, [FakeSnippet("x", 0, 1)]), FakeTranscript("de")])
    tracks = list_caption_tracks("aBcDeFgHiJk", api=api)
    assert [(t.language_code, t.is_generated) for t in tracks] == [("en", True), ("de", False)]
