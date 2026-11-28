"""Calibration and routing metrics of the v0 decision model (B3).

The decision head writes one probability column per intent, in the order of
:data:`hybrid_voice_kit.decision.intents.INTENT_IDS`, so the rows of ``probs``
and the label indices share that order and every function here reads the width
of the closed list from it. A label is an index, never an intent id: the
dataset, the head and the score of T16 all speak the same integers.

Two kinds of number come out of here:

* quality of the classifier, whatever the routing: ``accuracy``,
  ``macro_f1`` and ``confusion``;
* quality of its confidence: ``ece`` before and after ``fit_temperature``, and
  the routing decision built on the confidence, ``pick_threshold`` and
  ``route_stats``.

Temperature scaling is fitted on validation logits only. The test set is
scored once, with the T and the tau that validation chose (principle 6 of the
plan), so nothing here ever looks at the test labels to pick a parameter.
"""

import math

import numpy as np

from hybrid_voice_kit.decision.intents import INTENT_IDS, OTHER_INDEX

TEMPERATURE_BOUNDS = (0.05, 20.0)
"""Closed interval searched by :func:`fit_temperature`."""

NO_THRESHOLD = 2.0
"""Threshold returned when no reachable precision meets the target.

Every probability is at most 1, so a threshold above it keeps no turn and sends
all of them to the server. It stays finite on purpose, so it can be written to
a result JSON without breaking a strict parser.
"""

_EPS = 1e-12
_GOLDEN_RATIO = (math.sqrt(5.0) - 1.0) / 2.0


def softmax(logits):
    """Return ``softmax`` of ``logits`` along the last axis, shifted for stability."""
    values = np.asarray(logits, dtype=np.float64)
    if values.ndim < 1:
        raise ValueError("softmax needs at least one dimension")
    if values.size == 0:
        raise ValueError("softmax of an empty array")
    if not np.all(np.isfinite(values)):
        raise ValueError("softmax of non-finite logits")
    shifted = values - values.max(axis=-1, keepdims=True)
    exponentials = np.exp(shifted)
    return exponentials / exponentials.sum(axis=-1, keepdims=True)


def fit_temperature(logits, labels):
    """Return the temperature that minimises the NLL of ``logits`` on ``labels``.

    The search is a golden-section search on ``log T`` over
    :data:`TEMPERATURE_BOUNDS`. Overconfident logits (too peaked for their
    accuracy) get ``T > 1``, which softens them; underconfident ones get
    ``T < 1``. An optimum outside the interval is clamped to its bound.
    """
    logits = _as_logits(logits)
    labels = _as_labels(labels, logits.shape[0])
    low = math.log(TEMPERATURE_BOUNDS[0])
    high = math.log(TEMPERATURE_BOUNDS[1])
    left = high - _GOLDEN_RATIO * (high - low)
    right = low + _GOLDEN_RATIO * (high - low)
    nll_left = _nll(logits, labels, math.exp(left))
    nll_right = _nll(logits, labels, math.exp(right))
    while high - low > 1e-9:
        if nll_left <= nll_right:
            high, right, nll_right = right, left, nll_left
            left = high - _GOLDEN_RATIO * (high - low)
            nll_left = _nll(logits, labels, math.exp(left))
        else:
            low, left, nll_left = left, right, nll_right
            right = low + _GOLDEN_RATIO * (high - low)
            nll_right = _nll(logits, labels, math.exp(right))
    fitted = math.exp((low + high) / 2.0)
    return float(min(max(fitted, TEMPERATURE_BOUNDS[0]), TEMPERATURE_BOUNDS[1]))


def reliability_bins(probs, labels, bins=15):
    """Return the non-empty confidence bins behind :func:`ece`, lowest first.

    A row falls in bin ``b`` when its top probability is in
    ``[b / bins, (b + 1) / bins)``, except the last bin, which is closed on the
    right so a confidence of 1.0 sits in it. Each row is one dict with the bin
    index, its interval, the row count and share, the mean confidence, the
    accuracy (share of those rows whose top intent is the right one) and the
    absolute gap between the last two. Empty bins are left out, because they
    contribute nothing to :func:`ece`.

    The table is the same data the scalar reads, exposed for the result JSON
    and the report of T16 and T17, so the two can never use a different
    boundary rule. The report of T17 writes the last interval as ``[a, 1.0]``,
    because that is what this boundary rule does with a confidence of 1.0.
    """
    probs = _as_probs(probs)
    labels = _as_labels(labels, probs.shape[0])
    if bins < 1:
        raise ValueError("bins must be at least 1")
    confidence = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == labels).astype(np.float64)
    index = np.minimum((confidence * bins).astype(np.int64), bins - 1)
    rows = []
    for b in range(bins):
        in_bin = index == b
        count = int(in_bin.sum())
        if count == 0:
            continue
        mean_confidence = float(confidence[in_bin].mean())
        accuracy_of_bin = float(correct[in_bin].mean())
        rows.append(
            {
                "bin": b,
                "lower": b / bins,
                "upper": (b + 1) / bins,
                "count": count,
                "share": count / labels.shape[0],
                "mean_confidence": mean_confidence,
                "accuracy": accuracy_of_bin,
                "gap": abs(accuracy_of_bin - mean_confidence),
            }
        )
    return rows


def ece(probs, labels, bins=15):
    """Return the expected calibration error, on equal-width confidence bins.

    Each row contributes its top probability as the confidence and whether its
    top intent is the right one as the accuracy. The bins are equal-width over
    ``[0, 1]``; the error is the sum over the non-empty bins of the bin's share
    of the rows times the absolute gap between its mean confidence and its
    accuracy. It is the weighted sum of :func:`reliability_bins` on the same
    bins, so the scalar and the table share one boundary rule.
    """
    rows = reliability_bins(probs, labels, bins)
    return float(sum(row["share"] * row["gap"] for row in rows))


def accuracy(probs, labels):
    """Return the share of rows whose top intent is the right one."""
    probs = _as_probs(probs)
    labels = _as_labels(labels, probs.shape[0])
    return float((probs.argmax(axis=1) == labels).mean())


def macro_f1(probs, labels):
    """Return the macro F1 over the intents present in ``labels`` or predicted.

    An intent that is neither a label nor a prediction is left out of the mean,
    so a tiny example does not carry a hard zero for an intent it never shows.
    An intent that is a label but never predicted has recall 0, and one that is
    predicted but never a label has precision 0; either way its F1 is 0.
    """
    probs = _as_probs(probs)
    labels = _as_labels(labels, probs.shape[0])
    matrix = confusion(probs, labels, checked=True)
    true_positive = np.diag(matrix).astype(np.float64)
    predicted_total = matrix.sum(axis=0).astype(np.float64)
    support = matrix.sum(axis=1).astype(np.float64)
    present = (predicted_total + support) > 0
    precision = np.divide(
        true_positive, predicted_total, out=np.zeros_like(true_positive), where=predicted_total > 0
    )
    recall = np.divide(
        true_positive, support, out=np.zeros_like(true_positive), where=support > 0
    )
    denominator = precision + recall
    f1 = np.divide(
        2.0 * precision * recall, denominator, out=np.zeros_like(true_positive), where=denominator > 0
    )
    return float(f1[present].mean())


def confusion(probs, labels, checked=False):
    """Return the confusion matrix: rows are the true intent, columns the top one."""
    if not checked:
        probs = _as_probs(probs)
        labels = _as_labels(labels, probs.shape[0])
    size = len(INTENT_IDS)
    matrix = np.zeros((size, size), dtype=np.int64)
    np.add.at(matrix, (labels, probs.argmax(axis=1)), 1)
    return matrix


def pick_threshold(probs, labels, target_precision=0.95):
    """Return the smallest tau that keeps the on-phone turns precise enough.

    A turn is kept on the phone when its top intent is not ``other`` and its top
    probability is at least ``tau``; every other turn goes to the server. The
    candidates for ``tau`` are the top probabilities of those turns, so only
    values that can change the decision are tried, in ascending order (the
    widest kept set first). The first one whose kept turns are right at least
    ``target_precision`` of the time is returned.

    When no candidate reaches the target, or when no turn is a candidate at
    all, it returns :data:`NO_THRESHOLD`, which keeps nothing.
    """
    probs = _as_probs(probs)
    labels = _as_labels(labels, probs.shape[0])
    if not 0.0 < target_precision <= 1.0:
        raise ValueError("target_precision must be in (0, 1]")
    top = probs.argmax(axis=1)
    confidence = probs.max(axis=1)
    candidate = top != OTHER_INDEX
    if not candidate.any():
        return NO_THRESHOLD
    for tau in np.unique(confidence[candidate]):
        kept = candidate & (confidence >= tau)
        precision = (top[kept] == labels[kept]).mean()
        if precision >= target_precision - _EPS:
            return float(tau)
    return NO_THRESHOLD


def route_stats(probs, labels, tau):
    """Return the share sent to the server and the phone's coverage and precision."""
    probs = _as_probs(probs)
    labels = _as_labels(labels, probs.shape[0])
    if not tau >= 0.0:
        raise ValueError("tau must be zero or more")
    top = probs.argmax(axis=1)
    confidence = probs.max(axis=1)
    kept = (top != OTHER_INDEX) & (confidence >= tau)
    total = labels.shape[0]
    n_kept = int(kept.sum())
    return {
        "n": total,
        "kept": n_kept,
        "coverage": n_kept / total,
        "server_share": 1.0 - n_kept / total,
        "precision": float((top[kept] == labels[kept]).mean()) if n_kept else None,
    }


def _nll(logits, labels, temperature):
    """Return the mean NLL of ``logits / temperature`` through ``log_softmax``.

    The log-sum-exp is done directly instead of taking the log of ``softmax``,
    so a margin far wider than one temperature keeps its real loss: underflow of
    the picked probability to zero would clamp every such row to the same
    artificial ceiling and flatten the curve the search follows.
    """
    scaled = logits / temperature
    shifted = scaled - scaled.max(axis=1, keepdims=True)
    log_normaliser = np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    log_probs = shifted - log_normaliser
    return float(-log_probs[np.arange(labels.shape[0]), labels].mean())


def _as_logits(logits):
    return _as_matrix(logits, "logits")


def _as_probs(probs):
    matrix = _as_matrix(probs, "probs")
    if matrix.min() < 0.0 or matrix.max() > 1.0:
        raise ValueError("probs must hold values between 0 and 1")
    return matrix


def _as_matrix(values, name):
    matrix = np.asarray(values, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError(f"{name} must be a 2-D array, got {matrix.ndim} dimension(s)")
    if matrix.shape[0] == 0:
        raise ValueError(f"{name} has no row")
    if matrix.shape[1] != len(INTENT_IDS):
        raise ValueError(f"{name} must have {len(INTENT_IDS)} columns, got {matrix.shape[1]}")
    if not np.all(np.isfinite(matrix)):
        raise ValueError(f"{name} has a non-finite value")
    return matrix


def _as_labels(labels, n_rows):
    array = np.asarray(labels)
    if array.ndim != 1:
        raise ValueError("labels must be a 1-D array")
    if array.shape[0] != n_rows:
        raise ValueError(f"labels has {array.shape[0]} rows but the matrix has {n_rows}")
    if not np.issubdtype(array.dtype, np.integer):
        raise ValueError("labels must be label indices from the closed intent list")
    if array.min() < 0 or array.max() >= len(INTENT_IDS):
        raise ValueError(f"labels must be between 0 and {len(INTENT_IDS) - 1}")
    return array.astype(np.int64)
