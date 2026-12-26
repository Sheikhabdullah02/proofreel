import pytest

from proofreel.chunking import chunk_sentences
from proofreel.grounding import PARTIAL, STRONG, UNSUPPORTED, GroundingIndex, label_for
from proofreel.preprocessing import Sentence, clean_segments, segment_sentences


@pytest.fixture
def index(sample_segments):
    sentences = segment_sentences(clean_segments(sample_segments))
    chunk_sentences(sentences, 120)
    return GroundingIndex(sentences)


def test_verbatim_statement_is_strong_with_correct_timestamp(index):
    g = index.ground("Photosynthesis takes place inside the chloroplasts of plant cells.")
    assert g.label == STRONG and g.score == 1.0 and g.start == 120.0
    assert g.chunk_index == 0 and "chloroplasts" in g.evidence


def test_paraphrase_is_supported(index):
    g = index.ground("Rubisco fixes carbon dioxide into sugar in the Calvin cycle.")
    assert g.label in (STRONG, PARTIAL) and g.start == 840.0


def test_unrelated_claim_is_unsupported_without_timestamp(index):
    g = index.ground("Plants absorb nitrogen gas from the soil at night.")
    assert g.label == UNSUPPORTED and g.start is None and g.evidence == ""


def test_wrong_numbers_cannot_be_strong(index):
    g = index.ground("A single leaf cell can contain between 400 and 500 chloroplasts.")
    assert g.label != STRONG and any("numbers" in n for n in g.notes)
    assert index.ground("A single leaf cell can contain between 40 and 50 chloroplasts.").label == STRONG


def test_negation_mismatch_cannot_be_strong(index):
    g = index.ground("Chlorophyll does not absorb sunlight.")
    assert g.label != STRONG and any("negation" in n for n in g.notes)


def test_statement_spanning_two_sentences(index):
    g = index.ground("The electron transport chain pumps protons, and ATP synthase uses the proton gradient to make ATP.")
    assert g.label == STRONG and len(g.sentence_indices) == 2 and g.start == 660.0


def test_empty_and_stopword_statements(index):
    assert index.ground("").label == UNSUPPORTED
    assert index.ground("and the of it").label == UNSUPPORTED
    assert GroundingIndex([]).ground("anything").label == UNSUPPORTED


def test_untimed_evidence_has_no_timestamp():
    idx = GroundingIndex([Sentence(0, "Mitochondria produce cellular energy.", None, None, 0)])
    g = idx.ground("Mitochondria produce cellular energy.")
    assert g.label == STRONG and g.start is None


def test_labels():
    assert label_for(0.6) == STRONG and label_for(0.35) == PARTIAL and label_for(0.34) == UNSUPPORTED


def test_long_transcript_is_fast():
    import time
    sents = [Sentence(i, f"Topic {i % 50} discusses item{i} with detail{i % 7} and value {i}.", float(i), None, i)
             for i in range(5000)]
    idx = GroundingIndex(sents)
    t = time.perf_counter()
    g = idx.ground("Topic 7 discusses item4007 with detail3 and value 4007.")
    assert g.label == STRONG and g.start == 4007.0
    assert time.perf_counter() - t < 2.0
