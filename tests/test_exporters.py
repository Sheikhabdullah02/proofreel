import json

import pytest

from proofreel.exporters import export, file_stem, save, to_json, to_markdown, to_text
from proofreel.pipeline import summarise_segments
from proofreel.transcript import Segment


@pytest.fixture
def summary(sample_segments, settings):
    s = summarise_segments(sample_segments, video_id="aBcDeFgHiJk", title='Photo*synthesis | "Lecture"',
                           author="Bio_Channel", settings=settings)
    return s


def test_json_round_trip(summary):
    data = json.loads(to_json(summary))
    assert data["video_id"] == "aBcDeFgHiJk" and data["title"] == 'Photo*synthesis | "Lecture"'
    kp = data["key_points"][0]
    assert {"text", "timestamp", "link", "evidence", "support_score", "support_label", "chunk_index"} <= kp.keys()
    assert data["statistics"]["raw_segments"] == 35
    assert "not the probability" in data["evidence"]["disclaimer"]


def test_json_unicode_is_readable(settings):
    s = summarise_segments([Segment("Café naïve résumé discussions continue here today.", 0, 2)], settings=settings)
    out = to_json(s)
    assert "Café" in out and json.loads(out)["key_points"][0]["text"].startswith("Café")


def test_markdown_contains_all_sections_and_escapes(summary):
    md = to_markdown(summary)
    for heading in ["# Photo\\*synthesis \\| \"Lecture\"", "## Executive summary", "## Detailed summary",
                    "## Main topics", "## Key points", "## Timestamped sections", "## Important terminology",
                    "## Conclusions", "## Transcript statistics", "## Evidence support"]:
        assert heading in md
    assert "](https://www.youtube.com/watch?v=aBcDeFgHiJk&t=" in md
    assert "Bio\\_Channel" in md


def test_text_export(summary):
    txt = to_text(summary)
    for heading in ["EXECUTIVE SUMMARY", "KEY POINTS", "SECTIONS", "TERMINOLOGY", "CONCLUSIONS", "TRANSCRIPT STATISTICS"]:
        assert heading in txt
    assert "support: strong" in txt


def test_export_dispatch_and_save(summary, tmp_path):
    assert export(summary, "md") == to_markdown(summary) and export(summary, "TEXT") == to_text(summary)
    with pytest.raises(ValueError):
        export(summary, "pdf")
    for fmt, ext in [("json", "json"), ("markdown", "md"), ("txt", "txt")]:
        path = save(summary, fmt, tmp_path / "out")
        assert path.suffix == f".{ext}" and path.read_text(encoding="utf-8").strip()
    assert file_stem(summary) == "Photo_synthesis_Lecture_summary"


def test_untimed_export_has_no_links(settings):
    s = summarise_segments([Segment("Plain text transcript about solar panels and batteries. "
                                     "Solar panels convert sunlight into electricity.")], settings=settings)
    assert "](" not in to_markdown(s) and "--:--" in to_text(s)
    assert json.loads(to_json(s))["key_points"][0]["timestamp"] is None
