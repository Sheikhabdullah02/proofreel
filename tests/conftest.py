import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from proofreel.config import Settings  # noqa: E402
from proofreel.transcript import Segment, load_transcript_path  # noqa: E402

SAMPLE_PATH = ROOT / "samples" / "sample_transcript.srt"
VIDEO_ID = "aBcDeFgHiJk"


@pytest.fixture
def sample_segments() -> list[Segment]:
    return load_transcript_path(SAMPLE_PATH)


@pytest.fixture
def settings() -> Settings:
    return Settings()  # no AI, defaults; independent of any local .env


@pytest.fixture
def ai_settings() -> Settings:
    return Settings(ai_provider="anthropic", ai_api_key="test-key", ai_model="test-model",
                    ai_base_url="https://api.example.test")


# --- fakes standing in for youtube-transcript-api (no network in tests) ---

class FakeSnippet:
    def __init__(self, text, start, duration):
        self.text, self.start, self.duration = text, start, duration


class FakeTranscript:
    def __init__(self, code="en", generated=False, snippets=None):
        self.language_code, self.language, self.is_generated = code, code.upper(), generated
        self._snippets = snippets or []

    def fetch(self):
        return list(self._snippets)


class NoTranscriptFound(Exception):
    pass


class TranscriptsDisabled(Exception):
    pass


class VideoUnavailable(Exception):
    pass


class FakeTranscriptList(list):
    def find_transcript(self, codes):
        for code in codes:
            for t in self:
                if t.language_code == code:
                    return t
        raise NoTranscriptFound(codes)


class FakeApi:
    def __init__(self, tracks=None, error=None):
        self.tracks, self.error, self.calls = tracks or [], error, []

    def list(self, video_id):
        self.calls.append(video_id)
        if self.error:
            raise self.error
        return FakeTranscriptList(self.tracks)


@pytest.fixture
def fake_api(sample_segments):
    snippets = [FakeSnippet(s.text, s.start, (s.end or s.start) - s.start) for s in sample_segments]
    return FakeApi([FakeTranscript("en", False, snippets)])
