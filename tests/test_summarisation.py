import urllib.error

import pytest

from proofreel.chunking import chunk_sentences
from proofreel.config import LENGTH_PRESETS, Settings
from proofreel.preprocessing import clean_segments, segment_sentences
from proofreel.summarisation import (AIBackend, AIBackendError, ExtractiveBackend, SummariserError,
                                            build_summary, make_backend)

VIDEO_ID = "aBcDeFgHiJk"


@pytest.fixture
def prepared(sample_segments):
    sentences = segment_sentences(clean_segments(sample_segments))
    return sentences, chunk_sentences(sentences, 120)


def test_extractive_picks_n_in_original_order_without_duplicates():
    units = ["Cats are mammals that purr.", "Cats are mammals that purr loudly.", "Dogs bark at strangers.",
             "Cats and dogs are common pets.", "The weather is sunny."]
    picked = ExtractiveBackend().summarise(units, 3)
    assert len(picked) <= 3 and picked == sorted(picked, key=units.index)
    assert not ({units[0], units[1]} <= set(picked))  # near-duplicates are not both chosen


def test_trim_opener():
    from proofreel.summarisation import trim_opener
    assert trim_opener("So, now the cell divides into two parts.") == "The cell divides into two parts."
    assert trim_opener("And then it stops.") == "And then it stops."  # too little would remain
    assert trim_opener("Nowhere is this clearer than here.") == "Nowhere is this clearer than here."


def test_merge_units_joins_dependent_and_short_sentences():
    from proofreel.summarisation import merge_units
    rubisco = "Rubisco fixes carbon dioxide inside the leaves of most plants."
    units = merge_units(["The thesis was due in May.", "It was very late.", rubisco,
                         "Yes.", "Plants grow towards the light every day.", "This is phototropism."])
    assert units == ["The thesis was due in May. It was very late.", rubisco,
                     "Yes. Plants grow towards the light every day.", "This is phototropism."]


def test_extractive_edge_cases():
    b = ExtractiveBackend()
    assert b.summarise([], 3) == []
    assert b.summarise(["Only one sentence here."], 3) == ["Only one sentence here."]
    assert b.summarise(["x"], 0) == []


@pytest.mark.parametrize("method", ["hierarchical", "single_pass"])
@pytest.mark.parametrize("length", list(LENGTH_PRESETS))
def test_summary_structure(prepared, method, length):
    sentences, chunks = prepared
    s = build_summary(sentences, chunks, ExtractiveBackend(), method=method, length=length, video_id=VIDEO_ID)
    preset = LENGTH_PRESETS[length]
    assert s.executive_summary and s.detailed_summary and s.main_topics and s.terminology
    assert 1 <= len(s.key_points) <= preset.key_points
    assert len(s.sections) == len(chunks)
    starts = {x.start for x in sentences}
    for kp in s.key_points:
        assert kp.support_label in ("strong", "partial")
        assert kp.timestamp in starts and kp.link.endswith(f"&t={int(kp.timestamp)}s")
        assert 0 <= kp.chunk_index < len(chunks) and kp.evidence
    times = [kp.timestamp for kp in s.key_points]
    assert times == sorted(times)


def test_hierarchical_covers_late_sections(prepared):
    sentences, chunks = prepared
    s = build_summary(sentences, chunks, ExtractiveBackend(), method="hierarchical", length="medium", video_id=VIDEO_ID)
    covered = {kp.chunk_index for kp in s.key_points}
    assert covered == set(range(len(chunks)))
    assert max(kp.timestamp for kp in s.key_points) > 1200


def test_terminology_and_conclusions(prepared):
    sentences, chunks = prepared
    s = build_summary(sentences, chunks, ExtractiveBackend(), video_id=VIDEO_ID)
    terms = [t.term for t in s.terminology]
    assert "Calvin cycle" in terms and "ATP" in terms and "Calvin" not in terms
    assert any("summarise" in c.lower() or "glucose" in c.lower() for c in s.conclusions)
    assert not any("thank you" in c.lower() for c in s.conclusions)


def test_invalid_options(prepared):
    sentences, chunks = prepared
    with pytest.raises(SummariserError):
        build_summary(sentences, chunks, ExtractiveBackend(), method="magic")
    with pytest.raises(SummariserError):
        build_summary(sentences, chunks, ExtractiveBackend(), length="huge")
    with pytest.raises(SummariserError):
        build_summary([], [], ExtractiveBackend())


# ---------------------------------------------------------------- AI backend (HTTP mocked)

def fake_post(reply: str, calls: list):
    def post(url, headers, body, timeout):
        calls.append((url, headers, body))
        return {"content": [{"type": "text", "text": reply}]}
    return post


def test_ai_backend_requires_configuration():
    with pytest.raises(AIBackendError):
        AIBackend(Settings())
    assert isinstance(make_backend("extractive", Settings()), ExtractiveBackend)
    with pytest.raises(SummariserError):
        make_backend("gpt", Settings())


def test_ai_request_shape_and_parsing(ai_settings):
    calls = []
    backend = AIBackend(ai_settings, fake_post("1. First point.\n- Second point.\nHeading:\n\n• Third point.", calls))
    assert backend.summarise(["Some transcript text."], 2, "key_points") == ["First point.", "Second point."]
    url, headers, body = calls[0]
    assert url == "https://api.example.test/v1/messages" and headers["x-api-key"] == "test-key"
    assert body["model"] == "test-model" and "Some transcript text." in body["messages"][0]["content"]


def test_openai_compatible_provider():
    settings = Settings(ai_provider="openai", ai_api_key="k", ai_model="m", ai_base_url="http://localhost:11434/v1")
    calls = []

    def post(url, headers, body, timeout):
        calls.append((url, headers))
        return {"choices": [{"message": {"content": "A point."}}]}
    assert AIBackend(settings, post).summarise(["text"], 1) == ["A point."]
    assert calls[0] == ("http://localhost:11434/v1/chat/completions", {"Authorization": "Bearer k"})


@pytest.mark.parametrize("error,fragment", [
    (urllib.error.HTTPError("u", 401, "x", {}, None), "AI_API_KEY"),
    (urllib.error.HTTPError("u", 429, "x", {}, None), "rate limited"),
    (urllib.error.URLError("down"), "Could not reach"),
    (TimeoutError(), "Could not reach"),
], ids=["http401", "http429", "offline", "timeout"])
def test_ai_errors_are_clean_and_hide_key(ai_settings, error, fragment):
    def post(*args):
        raise error
    with pytest.raises(AIBackendError, match=fragment) as info:
        AIBackend(ai_settings, post).summarise(["text"], 1)
    assert "test-key" not in str(info.value)


def test_ai_unexpected_response(ai_settings):
    with pytest.raises(AIBackendError, match="unexpected format"):
        AIBackend(ai_settings, lambda *a: {"nope": 1}).summarise(["text"], 1)


def test_ai_hallucinations_are_rejected(prepared, ai_settings):
    sentences, chunks = prepared
    reply = ("Photosynthesis takes place inside the chloroplasts of plant cells.\n"
             "Plants absorb nitrogen gas from the soil at night.\n"
             "The Calvin cycle uses ATP and NADPH from the light reactions.")
    s = build_summary(sentences, chunks, AIBackend(ai_settings, fake_post(reply, [])),
                      method="single_pass", video_id=VIDEO_ID)
    texts = [kp.text for kp in s.key_points]
    assert "Plants absorb nitrogen gas from the soil at night." not in texts
    assert any("chloroplasts" in t for t in texts)
    assert any(r["statement"].startswith("Plants absorb nitrogen") for r in s.evidence["rejected_statements"])
    assert s.backend == "ai:anthropic:test-model"
    assert "unsupported" in s.evidence["executive_summary_support"]
    assert any("caution" in w for w in s.warnings)


def test_long_input_truncated_with_flag(ai_settings):
    calls = []
    backend = AIBackend(ai_settings, fake_post("Point.", calls))
    backend.summarise(["word " * 20000], 1)
    assert backend.truncated and len(calls[0][2]["messages"][0]["content"]) < AIBackend.MAX_INPUT_CHARS + 1000
