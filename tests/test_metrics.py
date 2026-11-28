import pytest

from hybrid_voice_kit.metrics import cer, normalize_ptbr, percentile, wer


def test_normalize_ptbr_removes_case_punctuation_and_extra_spaces():
    assert normalize_ptbr("Olá, Mundo!  ") == "olá mundo"


def test_normalize_ptbr_keeps_accents_and_composes_nfc():
    assert normalize_ptbr("cafe\u0301") == "café"


def test_normalize_ptbr_turns_inner_punctuation_into_one_space():
    assert normalize_ptbr("Será?!  Sim...") == "será sim"


def test_wer_counts_one_substitution():
    assert wer(["o gato dorme"], ["o cão dorme"]) == pytest.approx(1 / 3)


def test_wer_counts_one_insertion():
    assert wer(["bom dia"], ["bom dia amigo"]) == pytest.approx(1 / 2)


def test_wer_counts_one_deletion():
    assert wer(["bom dia amigo"], ["bom dia"]) == pytest.approx(1 / 3)


def test_wer_of_an_empty_hypothesis_is_one():
    assert wer(["bom dia"], [""]) == pytest.approx(1.0)


def test_wer_is_a_corpus_total_not_a_mean_of_utts():
    refs = ["bom dia", "bom dia amigo"]
    hyps = ["bom dia", "bom dia"]
    assert wer(refs, hyps) == pytest.approx(1 / 5)


def test_wer_after_normalize_ptbr_is_zero():
    refs = [normalize_ptbr("Olá, Mundo!")]
    hyps = [normalize_ptbr("olá mundo")]
    assert wer(refs, hyps) == 0.0


def test_wer_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        wer(["um"], ["um", "dois"])


def test_cer_counts_characters():
    assert cer(["abc"], ["abd"]) == pytest.approx(1 / 3)


def test_cer_of_an_empty_hypothesis_is_one():
    assert cer(["abc"], [""]) == pytest.approx(1.0)


def test_percentile_interpolates_between_ranks():
    assert percentile([1, 2, 3, 4], 25) == pytest.approx(1.75)
    assert percentile([1, 2, 3, 4], 50) == pytest.approx(2.5)


def test_percentile_returns_the_extremes():
    assert percentile([1, 2, 3, 4], 0) == pytest.approx(1.0)
    assert percentile([1, 2, 3, 4], 100) == pytest.approx(4.0)


def test_percentile_of_a_single_value():
    assert percentile([5], 95) == pytest.approx(5.0)


def test_percentile_rejects_empty_input_and_bad_q():
    with pytest.raises(ValueError):
        percentile([], 50)
    with pytest.raises(ValueError):
        percentile([1, 2], 101)
