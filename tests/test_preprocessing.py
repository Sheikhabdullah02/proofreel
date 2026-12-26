import math

from proofreel.preprocessing import (clean_segments, clean_text, content_terms, segment_sentences,
                                            stem, validate_timestamps)
from proofreel.transcript import Segment


def test_noise_and_markup_removed():
    assert clean_text("[Music] Hello (laughs) ♪ <b>world</b> &amp; friends") == "Hello world & friends"
    assert clean_text(">> SPEAKER: yes") == "SPEAKER: yes"


def test_fillers_removed_but_meaning_kept():
    assert clean_text("Um, today we, uh, look at plants") == "today we, look at plants"
    assert clean_text("Do you know the answer? I like it") == "Do you know the answer? I like it"
    assert clean_text("Uhm the umbrella and the hummingbird") == "Uhm the umbrella and the hummingbird"
    assert clean_text("um", remove_fillers=False) == "um"


def test_stutters_collapsed_except_legitimate_repeats():
    assert clean_text("the the the cell") == "the cell"
    assert clean_text("I think that that is fine") == "I think that that is fine"


def test_duplicates_and_rolling_captions_removed():
    segs = [Segment("Hello there", 0, 2), Segment("hello there!", 1, 3),
            Segment("we study plants today", 4, 6), Segment("study plants today and their cells", 6, 8),
            Segment("[Applause]", 9, 10)]
    cleaned = clean_segments(segs)
    assert [s.text for s in cleaned] == ["Hello there", "we study plants today", "and their cells"]
    assert cleaned[0].end == 3  # duplicate extends the time range


def test_sentence_start_recapitalised_after_filler_but_not_mid_sentence():
    segs = clean_segments([Segment("Panels make power.", 0), Segment("Um, batteries store it", 2),
                           Segment("for use at night.", 4)])
    assert [s.text for s in segs] == ["Panels make power.", "Batteries store it", "for use at night."]
    assert [s.text for s in segment_sentences(segs)] == ["Panels make power.", "Batteries store it for use at night."]


def test_short_overlap_is_not_stripped():
    cleaned = clean_segments([Segment("the cell", 0), Segment("the cell wall is rigid", 2)])
    assert cleaned[1].text == "the cell wall is rigid"  # only 2 shared words: not a rolling caption


def test_timestamp_validation():
    segs = [Segment("a", -1, 2), Segment("b", math.nan), Segment("c", 5, 3), Segment("d", 50, 60), Segment("e", 8, 20)]
    v = validate_timestamps(segs, duration=30)
    assert [(s.start, s.end) for s in v] == [(None, None), (None, None), (5, None), (None, None), (8, 20)]
    assert validate_timestamps([Segment("x", 10, 99)], duration=30)[0].end == 30


def test_ordering_only_when_all_timed():
    timed = clean_segments([Segment("Second part", 10), Segment("First part", 1)])
    assert [s.text for s in timed] == ["First part", "Second part"]
    mixed = clean_segments([Segment("Second part", 10), Segment("No time"), Segment("First part", 1)])
    assert [s.text for s in mixed] == ["Second part", "No time", "First part"]


def test_sentences_map_to_source_timestamps():
    segs = [Segment("Plants need light. They also", 0, 5), Segment("need water. Animals eat plants.", 5, 9)]
    sents = segment_sentences(segs)
    assert [(s.text, s.start) for s in sents] == [
        ("Plants need light.", 0), ("They also need water.", 0), ("Animals eat plants.", 5)]
    assert sents[1].end == 9


def test_quotes_and_abbreviation_safe_split():
    sents = segment_sentences([Segment('He said "stop." Then he left. Values were 3.5 units.', 0)])
    assert [s.text for s in sents] == ['He said "stop."', "Then he left.", "Values were 3.5 units."]


def test_unpunctuated_captions_are_split_at_caption_boundaries():
    segs = [Segment(f"word{i} " * 8, i * 4.0) for i in range(20)]
    sents = segment_sentences(segs, max_words=40)
    assert all(s.word_count <= 40 for s in sents)
    assert sum(s.word_count for s in sents) == 160
    assert [s.start for s in sents] == sorted(s.start for s in sents)


def test_repeated_sentences_dropped():
    sents = segment_sentences([Segment("Light matters. Light matters. Water too.", 0)])
    assert [s.text for s in sents] == ["Light matters.", "Water too."]


def test_tokens_unicode_and_stemming():
    assert content_terms("Die Zellen enthalten Chloroplasten") == ["die", "zellen", "enthalten", "chloroplasten"]
    assert stem("reactions") == stem("reaction") and stem("stored") == "stor" and stem("class") == "class"
    assert content_terms("") == []
