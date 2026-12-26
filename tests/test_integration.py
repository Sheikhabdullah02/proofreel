"""End-to-end workflows with deterministic fakes: no real YouTube or paid API is contacted."""
import json
import subprocess
import sys

import pytest

from conftest import ROOT, SAMPLE_PATH, FakeApi, TranscriptsDisabled, VideoUnavailable
from proofreel.exporters import to_json, to_markdown, to_text
from proofreel.pipeline import summarise_segments, summarise_upload, summarise_youtube
from proofreel.summarisation import SummariserError
from proofreel.transcript import Segment, TranscriptError
from proofreel.youtube import VideoMetadata, YouTubeError

URL = "https://youtu.be/aBcDeFgHiJk"


def meta(video_id):
    return VideoMetadata(video_id, "Photosynthesis Lecture", "Bio Channel")


def test_url_to_summary_to_every_export(fake_api, settings):
    steps = []
    s = summarise_youtube(URL, transcript_api=fake_api, metadata_fn=meta, settings=settings, progress=steps.append)
    assert s.video_id == "aBcDeFgHiJk" and s.title == "Photosynthesis Lecture"
    assert s.source.startswith("youtube captions (en")
    assert steps[:2] == ["Fetching video details", "Retrieving captions"]
    assert all(kp.link.startswith("https://www.youtube.com/watch?v=aBcDeFgHiJk&t=") for kp in s.key_points)
    assert json.loads(to_json(s))["title"] == "Photosynthesis Lecture"
    assert "Photosynthesis Lecture" in to_markdown(s) and "Photosynthesis Lecture" in to_text(s)


def test_auto_generated_captions_warn(sample_segments, settings):
    from conftest import FakeSnippet, FakeTranscript
    api = FakeApi([FakeTranscript("en", True, [FakeSnippet(x.text, x.start, 2) for x in sample_segments])])
    s = summarise_youtube(URL, transcript_api=api, metadata_fn=meta, settings=settings)
    assert any("auto-generated" in w for w in s.warnings)


@pytest.mark.parametrize("error", [TranscriptsDisabled(), VideoUnavailable()])
def test_url_without_captions_fails_honestly(error, settings):
    with pytest.raises(YouTubeError):
        summarise_youtube(URL, transcript_api=FakeApi(error=error), metadata_fn=meta, settings=settings)


def test_invalid_url_fails_before_network(settings):
    api = FakeApi()
    with pytest.raises(ValueError):
        summarise_youtube("https://vimeo.com/123", transcript_api=api, metadata_fn=meta, settings=settings)
    assert api.calls == []


def test_upload_to_summary(settings):
    s = summarise_upload("lecture.srt", SAMPLE_PATH.read_bytes(), url=URL, metadata_fn=meta, settings=settings,
                         method="single_pass", length="short")
    assert s.source == "uploaded file (lecture.srt)" and s.method == "single_pass" and s.title
    assert len(s.key_points) <= 4 and s.key_points[0].link


def test_upload_without_url_has_no_links(settings):
    vtt = b"WEBVTT\n\n00:00:01.000 --> 00:00:05.000\nSolar panels turn sunlight into electricity.\n\n" \
          b"00:00:06.000 --> 00:00:09.000\nBatteries store the electricity for night use.\n"
    s = summarise_upload("talk.vtt", vtt, settings=settings)
    assert s.video_id is None and all(kp.link == "" for kp in s.key_points)
    assert s.key_points[0].time_label == "0:01"
    assert any("No YouTube URL" in w for w in s.warnings)


@pytest.mark.parametrize("name,data,error", [
    ("empty.txt", b"", TranscriptError),
    ("noise.srt", b"1\n00:00:01,000 --> 00:00:02,000\n[Music]\n", SummariserError),
    ("bad.pdf", b"%PDF", TranscriptError),
    ("bad.json", b"{oops", TranscriptError),
])
def test_upload_errors(name, data, error, settings):
    with pytest.raises(error):
        summarise_upload(name, data, settings=settings)


def test_single_sentence_and_repeated_entries(settings):
    s = summarise_segments([Segment("Water boils at 100 degrees Celsius at sea level.", 3, 6)] * 5, settings=settings)
    assert len(s.key_points) == 1 and s.statistics["clean_segments"] == 1
    assert any("very short" in w for w in s.warnings)


def test_missing_and_invalid_timestamps(settings):
    segs = [Segment("Engines convert fuel into motion.", None), Segment("Gearboxes change the torque.", -4),
            Segment("Brakes turn motion into heat.", 30, 35)]
    s = summarise_segments(segs, video_id="aBcDeFgHiJk", duration=20, settings=settings)
    assert s.statistics["timed_sentences"] == 0 and s.statistics["dropped_or_invalid_timestamps"] == 2
    assert all(kp.timestamp is None and kp.link == "" for kp in s.key_points)


def test_timestamps_respect_known_duration(sample_segments, settings):
    s = summarise_segments(sample_segments, video_id="aBcDeFgHiJk", duration=1500, settings=settings)
    assert all(kp.timestamp is None or kp.timestamp <= 1500 for kp in s.key_points)


def test_very_long_transcript(settings):
    topics = ["solar energy", "wind turbines", "battery storage", "grid balancing", "hydrogen fuel"]
    segs = [Segment(f"Part {i}: {topics[i % 5]} improves efficiency number {i} in region {i % 13}.", i * 3.0, i * 3.0 + 3)
            for i in range(4000)]
    import time
    t = time.perf_counter()
    s = summarise_segments(segs, video_id="aBcDeFgHiJk", settings=settings)
    assert time.perf_counter() - t < 60
    assert s.statistics["chunks"] > 50 and s.key_points
    assert max(kp.timestamp for kp in s.key_points) > 6000  # later parts are represented


def test_ai_failure_falls_back_to_offline(sample_segments, ai_settings):
    from proofreel.summarisation import AIBackend

    def broken(*args):
        raise TimeoutError()
    s = summarise_segments(sample_segments, settings=ai_settings, backend="ai",
                           backend_impl=AIBackend(ai_settings, broken))
    assert s.backend == "extractive" and any("AI summarisation failed" in w for w in s.warnings)


def test_cli_demo_writes_all_formats(tmp_path):
    result = subprocess.run([sys.executable, str(ROOT / "main.py"), "--demo", "--format", "all",
                             "--output-dir", str(tmp_path)], capture_output=True, text=True, cwd=ROOT, timeout=120)
    assert result.returncode == 0, result.stderr
    assert sorted(p.suffix for p in tmp_path.iterdir()) == [".json", ".md", ".txt"]


def test_cli_reports_bad_input(tmp_path):
    result = subprocess.run([sys.executable, str(ROOT / "main.py"), "--url", "https://example.com/x"],
                            capture_output=True, text=True, cwd=ROOT, timeout=60)
    assert result.returncode == 2 and "Not a YouTube link" in result.stderr


def test_streamlit_app_sample_flow():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not at.exception
    assert any("No summary yet" in i.value for i in at.info)
    next(b for b in at.button if b.label == "Try the sample transcript").click().run()
    assert not at.exception
    assert any(h.value == "Key points" for h in at.subheader)
    assert len(at.get("download_button")) == 3
