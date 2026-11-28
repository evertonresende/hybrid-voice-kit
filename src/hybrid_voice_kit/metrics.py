"""Text scoring shared by the benchmarks and the decision model (B2, B3, B4).

Pure Python on purpose: the light test job imports it without any speech or
machine-learning library. Callers normalise the text with ``normalize_ptbr``
before scoring, so WER and CER count words and characters, not punctuation.
"""

import math
import unicodedata


def normalize_ptbr(text):
    """Normalise pt-BR text for scoring: NFC, lowercase, single spaces.

    Punctuation and symbols become separators. Accents are kept, because the
    benchmark must count a missing diacritic as an error.
    """
    text = unicodedata.normalize("NFC", text).lower()
    text = "".join(
        " " if unicodedata.category(char)[0] in {"P", "S"} else char
        for char in text
    )
    return " ".join(text.split())


def wer(refs, hyps):
    """Corpus word error rate: total word edits over total reference words."""
    return _corpus_error(refs, hyps, str.split)


def cer(refs, hyps):
    """Corpus character error rate: total edits over total reference chars."""
    return _corpus_error(refs, hyps, list)


def percentile(values, q):
    """Return the ``q`` percentile of ``values`` (0 to 100), linear between ranks.

    It matches the default interpolation of ``numpy.percentile`` so the
    reported p50 and p95 do not depend on which library computed them.
    """
    data = sorted(values)
    if not data:
        raise ValueError("percentile of an empty sequence")
    if not 0 <= q <= 100:
        raise ValueError("q must be between 0 and 100")
    position = (len(data) - 1) * (q / 100.0)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(data[lower])
    return float(data[lower] + (data[upper] - data[lower]) * (position - lower))


def _corpus_error(refs, hyps, tokenize):
    refs = list(refs)
    hyps = list(hyps)
    if len(refs) != len(hyps):
        raise ValueError("refs and hyps must have the same length")
    edits = 0
    reference_units = 0
    for ref, hyp in zip(refs, hyps):
        ref_units = tokenize(ref)
        hyp_units = tokenize(hyp)
        edits += _edit_distance(ref_units, hyp_units)
        reference_units += len(ref_units)
    return edits / reference_units if reference_units else 0.0


def _edit_distance(reference, hypothesis):
    if len(reference) < len(hypothesis):
        reference, hypothesis = hypothesis, reference
    previous = list(range(len(hypothesis) + 1))
    for i, ref_item in enumerate(reference, start=1):
        current = [i]
        for j, hyp_item in enumerate(hypothesis, start=1):
            substitution = previous[j - 1] + (ref_item != hyp_item)
            current.append(
                min(previous[j] + 1, current[j - 1] + 1, substitution)
            )
        previous = current
    return previous[-1]
