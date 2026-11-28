import numpy as np
import pytest

from hybrid_voice_kit.decision.intents import INTENT_IDS, OTHER_INDEX
from hybrid_voice_kit.decision.metrics import (
    NO_THRESHOLD,
    TEMPERATURE_BOUNDS,
    accuracy,
    confusion,
    ece,
    fit_temperature,
    macro_f1,
    pick_threshold,
    reliability_bins,
    route_stats,
    softmax,
)

HAND_PROBS = np.array(
    [
        [0.9, 0.025, 0.025, 0.025, 0.025],
        [0.15, 0.4, 0.15, 0.15, 0.15],
        [0.3, 0.175, 0.175, 0.175, 0.175],
        [0.05, 0.05, 0.05, 0.05, 0.8],
    ]
)
HAND_LABELS = [0, 1, 2, 4]


def _calibrated_probs(n, seed):
    """Return rows whose confidence and accuracy agree on average.

    Each row names a top intent at random and gives it a confidence drawn from
    the row's own interval; the label is that intent with probability equal to
    the confidence. The top intent therefore varies across rows, and the share
    of correct turns inside a confidence band is that band's confidence.
    """
    rng = np.random.default_rng(seed)
    confidence = rng.uniform(0.3, 1.0, n)
    top = rng.integers(0, len(INTENT_IDS), n)
    spacing = (1.0 - confidence) / (len(INTENT_IDS) - 1)
    probs = np.repeat(spacing[:, None], len(INTENT_IDS), axis=1)
    probs[np.arange(n), top] = confidence
    correct = rng.random(n) < confidence
    label = np.where(correct, top, (top + 1) % len(INTENT_IDS))
    return probs, label


def _overconfident_logits(n, seed, wrong_share=0.2):
    """Return peaked logits whose accuracy is about ``1 - wrong_share``."""
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, 3, n)
    logits = rng.normal(0.0, 0.5, (n, len(INTENT_IDS)))
    logits[np.arange(n), labels] += 10.0
    flipped = rng.random(n) < wrong_share
    logits[flipped, labels[flipped]] -= 10.0
    logits[flipped, (labels[flipped] + 1) % 3] += 10.0
    return logits, labels


def test_the_hand_example_gives_the_exact_ece():
    assert ece(HAND_PROBS, HAND_LABELS, bins=2) == pytest.approx(0.15)


def test_the_hand_example_gives_the_exact_macro_f1():
    assert macro_f1(HAND_PROBS, HAND_LABELS) == pytest.approx(2 / 3)


def test_the_hand_example_gives_the_exact_accuracy():
    assert accuracy(HAND_PROBS, HAND_LABELS) == pytest.approx(0.75)


def test_the_hand_example_gives_the_exact_confusion_matrix():
    matrix = confusion(HAND_PROBS, HAND_LABELS)

    expected = np.zeros((len(INTENT_IDS), len(INTENT_IDS)), dtype=np.int64)
    expected[0, 0] = 1
    expected[1, 1] = 1
    expected[2, 0] = 1
    expected[4, 4] = 1
    assert np.array_equal(matrix, expected)


def test_the_hand_example_gives_the_exact_ece_with_narrow_bins():
    assert ece(HAND_PROBS, HAND_LABELS, bins=15) == pytest.approx(0.3)


def test_the_empty_bins_of_a_single_confidence_do_not_add_error():
    probs = np.zeros((4, len(INTENT_IDS)))
    probs[:, 0] = 1.0

    assert ece(probs, [0, 0, 0, 0], bins=15) == pytest.approx(0.0)


def test_perfectly_calibrated_data_has_a_low_ece():
    probs, labels = _calibrated_probs(20_000, seed=7)

    assert labels.shape[0] >= 10_000
    assert ece(probs, labels) < 0.02


def test_the_reliability_bins_add_up_to_the_ece_of_the_same_bins():
    probs, labels = _calibrated_probs(2_000, seed=7)

    rows = reliability_bins(probs, labels, bins=15)

    assert sum(row["share"] * row["gap"] for row in rows) == pytest.approx(
        ece(probs, labels, bins=15)
    )
    assert all(0.0 <= row["lower"] < row["upper"] <= 1.0 for row in rows)
    assert all(row["count"] > 0 for row in rows)


def test_the_reliability_bins_keep_the_ece_boundary_convention():
    probs = np.zeros((3, len(INTENT_IDS)))
    probs[0, 0] = 1.0
    probs[1, 0] = 1.0
    probs[2, 0] = 0.4
    probs[2, 1] = 0.3
    probs[2, 2] = 0.3

    rows = reliability_bins(probs, [0, 0, 0], bins=2)

    assert [row["bin"] for row in rows] == [0, 1]
    assert rows[0]["count"] == 1
    assert rows[1]["count"] == 2
    assert rows[1]["lower"] == pytest.approx(0.5)
    assert rows[1]["upper"] == 1.0


def test_overconfident_logits_get_a_temperature_above_one():
    logits, labels = _overconfident_logits(5_000, seed=11)

    assert fit_temperature(logits, labels) > 1.0


def test_temperature_scaling_lowers_the_ece_of_overconfident_logits():
    logits, labels = _overconfident_logits(5_000, seed=11)
    temperature = fit_temperature(logits, labels)

    before = ece(softmax(logits), labels)
    after = ece(softmax(logits / temperature), labels)
    assert after < before


def test_the_fitted_temperature_stays_inside_its_bounds():
    logits, labels = _overconfident_logits(2_000, seed=3)

    temperature = fit_temperature(logits, labels)
    assert TEMPERATURE_BOUNDS[0] <= temperature <= TEMPERATURE_BOUNDS[1]


def _superconfident_logits(scale, n, wrong_rows, seed=4):
    """Return ``n`` rows peaked at ``scale`` with ``wrong_rows`` of them wrong.

    The margin is far wider than any temperature in the bounds can soften, so
    the loss of a wrong row underflows a plain ``softmax`` to zero.
    """
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, 3, n)
    logits = np.zeros((n, len(INTENT_IDS)))
    logits[np.arange(n), labels] = scale
    logits[:wrong_rows, labels[:wrong_rows]] = 0.0
    logits[:wrong_rows, (labels[:wrong_rows] + 1) % 3] = scale
    return logits, labels


def test_a_huge_margin_with_errors_still_softens_the_temperature():
    logits, labels = _superconfident_logits(1_500.0, 5, wrong_rows=1)

    temperature = fit_temperature(logits, labels)

    assert temperature > 1.0
    assert temperature == pytest.approx(TEMPERATURE_BOUNDS[1])


def test_a_single_outlier_does_not_pin_the_temperature_to_the_lower_bound():
    n = 1_000
    labels = np.zeros(n, dtype=np.int64)
    logits = np.zeros((n, len(INTENT_IDS)))
    logits[:, 0] = 0.3
    logits[0, 0] = 0.0
    logits[0, 1] = 100.0

    temperature = fit_temperature(logits, labels)

    assert temperature == pytest.approx(0.1444, abs=1e-3)


def test_pick_threshold_meets_the_target_on_its_own_data():
    probs, labels = _calibrated_probs(5_000, seed=5)

    tau = pick_threshold(probs, labels, target_precision=0.9)

    assert tau != NO_THRESHOLD
    assert route_stats(probs, labels, tau)["precision"] >= 0.9 - 1e-9


def test_a_threshold_above_one_keeps_nothing_on_the_phone():
    probs, labels = _calibrated_probs(1_000, seed=2)

    stats = route_stats(probs, labels, 1.5)

    assert stats["kept"] == 0
    assert stats["coverage"] == pytest.approx(0.0)
    assert stats["server_share"] == pytest.approx(1.0)
    assert stats["precision"] is None


def test_a_top_intent_of_other_always_goes_to_the_server():
    probs = np.zeros((2, len(INTENT_IDS)))
    probs[0, OTHER_INDEX] = 1.0
    probs[1, 0] = 1.0
    labels = [OTHER_INDEX, 0]

    stats = route_stats(probs, labels, tau=0.0)

    assert stats["kept"] == 1
    assert stats["coverage"] == pytest.approx(0.5)
    assert stats["precision"] == pytest.approx(1.0)


def test_pick_threshold_never_keeps_an_other_turn():
    probs = np.zeros((2, len(INTENT_IDS)))
    probs[0, OTHER_INDEX] = 0.99
    probs[1, 0] = 0.5
    probs[1, 1] = 0.5
    labels = [OTHER_INDEX, 0]

    tau = pick_threshold(probs, labels, target_precision=0.95)

    assert route_stats(probs, labels, tau)["kept"] == 1


def test_pick_threshold_falls_back_when_no_threshold_reaches_the_target():
    probs = np.zeros((3, len(INTENT_IDS)))
    probs[0, 0] = 0.9
    probs[1, 1] = 0.9
    probs[2, 0] = 0.9
    labels = [1, 0, 1]

    assert pick_threshold(probs, labels, target_precision=0.95) == NO_THRESHOLD


def test_pick_threshold_falls_back_when_every_turn_is_other():
    probs = np.zeros((2, len(INTENT_IDS)))
    probs[:, OTHER_INDEX] = 1.0

    assert pick_threshold(probs, [OTHER_INDEX, OTHER_INDEX]) == NO_THRESHOLD


def test_route_stats_reports_the_share_sent_to_the_server():
    probs = np.zeros((4, len(INTENT_IDS)))
    probs[0, 0] = 0.9
    probs[1, 1] = 0.9
    probs[2, 2] = 0.9
    probs[3, OTHER_INDEX] = 0.9
    labels = [0, 1, 2, OTHER_INDEX]

    stats = route_stats(probs, labels, tau=0.95)

    assert stats["n"] == 4
    assert stats["kept"] == 0
    assert stats["server_share"] == pytest.approx(1.0)


def test_softmax_rows_sum_to_one_and_keep_the_order():
    logits = np.array([[1.0, 2.0, 3.0, 0.0, -1.0], [0.0, 0.0, 0.0, 0.0, 0.0]])

    probs = softmax(logits)

    assert np.allclose(probs.sum(axis=1), 1.0)
    assert (probs.argmax(axis=1) == logits.argmax(axis=1)).all()
    assert np.allclose(probs[1], 1.0 / len(INTENT_IDS))


def test_softmax_is_stable_on_large_logits():
    probs = softmax([[1000.0, 1001.0, -1000.0, 0.0, 0.0]])

    assert np.isfinite(probs).all()
    assert probs.sum() == pytest.approx(1.0)


def test_softmax_rejects_an_empty_or_non_finite_input():
    with pytest.raises(ValueError):
        softmax(np.zeros((0, len(INTENT_IDS))))
    with pytest.raises(ValueError):
        softmax([[np.nan] * len(INTENT_IDS)])


def test_a_probability_matrix_with_the_wrong_width_is_rejected():
    with pytest.raises(ValueError, match="columns"):
        accuracy([[0.5, 0.5]], [0])


def test_probabilities_outside_zero_and_one_are_rejected():
    with pytest.raises(ValueError, match="between 0 and 1"):
        accuracy([[1.5] + [0.0] * (len(INTENT_IDS) - 1)], [0])


def test_labels_outside_the_closed_list_are_rejected():
    probs = np.full((1, len(INTENT_IDS)), 1.0 / len(INTENT_IDS))

    with pytest.raises(ValueError, match="between 0 and"):
        accuracy(probs, [len(INTENT_IDS)])


def test_labels_with_a_different_length_are_rejected():
    probs = np.full((2, len(INTENT_IDS)), 1.0 / len(INTENT_IDS))

    with pytest.raises(ValueError, match="rows"):
        accuracy(probs, [0])


def test_a_bad_precision_target_is_rejected():
    probs, labels = _calibrated_probs(100, seed=1)

    with pytest.raises(ValueError, match="target_precision"):
        pick_threshold(probs, labels, target_precision=0.0)


def test_a_negative_threshold_is_rejected():
    probs, labels = _calibrated_probs(100, seed=1)

    with pytest.raises(ValueError, match="tau"):
        route_stats(probs, labels, -0.1)
