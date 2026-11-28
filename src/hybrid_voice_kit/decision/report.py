"""Render the M3 v0 results as markdown, for ``docs/DECISION_MODEL.md`` (T17).

Every number in the page comes from ``benchmarks/results/decision_v0.json``,
which the M3 run of T16b wrote on Colab and T16c committed unchanged. The
module reads that file and nothing else, so the page and the JSON cannot
disagree: the test of T17 renders the committed JSON and compares the result
with the tables pasted into the doc.

The notes next to the tables carry the reading rules of the plan. They are
rendered from the JSON alone, because the run records no validation metric:

* a τ equal to :data:`~hybrid_voice_kit.decision.metrics.NO_THRESHOLD` is
  written as every turn going to the server, not as a number to tune;
* a fitted temperature on a bound of the search is named next to T, with the
  warning that the run put in the ``warnings`` list;
* an ECE that rose after temperature scaling is said to have risen, with the
  mean top probability before and after and the accuracy on test;
* a phone precision below the target is given as the count of right turns
  against the count of kept turns, below the target on test.

Print the page block with::

    python -m hybrid_voice_kit.decision.report

The routing rule and the confusion note are always rendered, the routing rule
as the fallback alone when τ is :data:`~hybrid_voice_kit.decision.metrics.NO_THRESHOLD`.
The temperature, ECE and precision notes are each rendered only when their own
condition holds, independently of one another, and the precision note also
needs a τ other than that sentinel.
"""

import argparse
import json
import string
from pathlib import Path

from hybrid_voice_kit.decision.metrics import NO_THRESHOLD

DEFAULT_RESULT_PATH = Path("benchmarks") / "results" / "decision_v0.json"

BEGIN = "<!-- report:begin -->"
END = "<!-- report:end -->"
"""The markers of the rendered block inside the doc."""

NO_THRESHOLD_TEXT = "100% to the server"
"""How a τ of :data:`NO_THRESHOLD` is written, whatever else the line says."""


def load_result(path=DEFAULT_RESULT_PATH):
    """Read a result JSON written by :mod:`hybrid_voice_kit.decision.train`."""
    path = Path(path)
    document = json.loads(path.read_text(encoding="utf-8"))
    for key in ("labels", "temperature", "routing", "test", "warnings"):
        if key not in document:
            raise ValueError(f"{path}: the result has no {key!r}")
    return document


def render(document):
    """Return the whole generated block, from :data:`BEGIN` to :data:`END`."""
    blocks = [
        BEGIN,
        "### Headline numbers",
        headline_table(document),
        *[note for note in (temperature_note(document), calibration_note(document)) if note],
        routing_rule(document),
        *[note for note in (precision_note(document),) if note],
        "### Confusion matrix",
        confusion_table(document),
        confusion_note(document),
        "### Reliability before temperature scaling",
        reliability_table(document, "reliability_bins_before"),
        "### Reliability after temperature scaling",
        reliability_table(document, "reliability_bins"),
        "### The ten worst test errors",
        worst_errors_table(document),
        END,
    ]
    return "\n\n".join(blocks)


def headline_table(document):
    """Return the markdown table of the headline numbers of the run."""
    test = document["test"]
    routing = document["routing"]
    return "\n".join(
        [
            "| Metric | Value |",
            "|---|---|",
            f"| Test rows | {test['n']} |",
            f"| Accuracy | {_num(test['accuracy'])} |",
            f"| Macro-F1 | {_num(test['macro_f1'])} |",
            f"| Errors | {_errors(document)} |",
            f"| ECE before temperature scaling | {_num(test['ece_before'])} |",
            f"| ECE after temperature scaling | {_num(test['ece_after'])} |",
            f"| Temperature T | {_num(document['temperature']['value'])} |",
            f"| τ | {_tau_cell(document)} |",
            f"| Turns kept on the phone | {routing['kept']} ({_pct(routing['coverage'])}) |",
            (
                f"| Turns sent to the server | {routing['n'] - routing['kept']} "
                f"({_pct(routing['server_share'])}) |"
            ),
            f"| Precision of the kept turns | {_precision_cell(document)} |",
        ]
    )


def routing_rule(document):
    """Return the prose of the routing rule, with this run's τ."""
    routing = document["routing"]
    if _no_threshold(document):
        return (
            "No threshold met the target precision on validation, so nothing is kept "
            f"on the phone: τ is {_num(routing['tau'])}, above every probability, and "
            f"{NO_THRESHOLD_TEXT}."
        )
    return (
        "A turn stays on the phone when its top intent is not `other` and its top "
        "probability is at least τ; every other turn goes to the server. τ is the "
        "smallest of those thresholds that met the target precision on validation."
    )


def temperature_note(document):
    """Return the bound note of T, or ``None`` when T is inside the search."""
    temperature = document["temperature"]
    hit = temperature.get("hit")
    if hit is None:
        return None
    index = 0 if hit == "lower" else 1
    note = (
        f"T = {_num(temperature['value'])} sits on the {hit} bound of the search "
        f"({_num(temperature['bounds'][index])})."
    )
    warning = next((item for item in document.get("warnings", []) if "bound" in item), None)
    if warning:
        note += f' The run warned: "{warning}".'
    return note


def calibration_note(document):
    """Return the ECE note, or ``None`` when scaling did not raise the ECE."""
    test = document["test"]
    if test["ece_after"] <= test["ece_before"]:
        return None
    temperature = document["temperature"]["value"]
    before = _mean_confidence(test["reliability_bins_before"])
    after = _mean_confidence(test["reliability_bins"])
    return (
        "ECE rose after temperature scaling. "
        f"T = {_num(temperature)} was fitted on validation; T < 1 sharpens the "
        "probabilities (T > 1 softens them). "
        f"On test, the mean top probability went from {_pct(before)} to {_pct(after)}, "
        f"against an accuracy of {_pct(test['accuracy'])}."
    )


def precision_note(document):
    """Return the phone-precision note, or ``None`` when the target holds or τ is unset."""
    routing = document["routing"]
    precision = routing.get("precision")
    if _no_threshold(document) or precision is None:
        return None
    if precision >= routing["target_precision"]:
        return None
    right = round(routing["kept"] * precision)
    return (
        f"{right} of {routing['kept']} kept turns were right ({_pct(precision)}). "
        f"The target {_pct(routing['target_precision'])} is met on validation, "
        "where τ was chosen; on test it is not."
    )


def confusion_table(document):
    """Return the confusion matrix as a markdown table: rows true, columns predicted."""
    labels = document["labels"]
    matrix = document["test"]["confusion"]
    header = "| true \\ predicted | " + " | ".join(f"`{label}`" for label in labels) + " |"
    separator = "|" + "---|" * (len(labels) + 1)
    rows = [
        f"| `{labels[row]}` | " + " | ".join(str(value) for value in matrix[row]) + " |"
        for row in range(len(labels))
    ]
    return "\n".join([header, separator, *rows])


def confusion_note(document):
    """Return the reading of the ``order_status`` row of the confusion matrix."""
    labels = document["labels"]
    matrix = document["test"]["confusion"]
    row = labels.index("order_status")
    predicted_other = matrix[row][labels.index("other")]
    return (
        f"The {predicted_other} `order_status` rows predicted as `other` go to the server, "
        "so they cost accuracy and coverage, not phone precision. The phone precision "
        "comes from the wrong predictions that are not `other` and that pass τ."
    )


def reliability_table(document, key):
    """Return one reliability table, ``reliability_bins`` or ``reliability_bins_before``."""
    lines = [
        "| Bin | Interval | Count | Share | Mean confidence | Accuracy | Gap |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in document["test"][key]:
        close = "]" if row["upper"] == 1.0 else ")"
        lines.append(
            f"| {row['bin']} "
            f"| [{_num(row['lower'])}, {_num(row['upper'])}{close} "
            f"| {row['count']} "
            f"| {_pct(row['share'])} "
            f"| {_num(row['mean_confidence'])} "
            f"| {_num(row['accuracy'])} "
            f"| {_num(row['gap'])} |"
        )
    return "\n".join(lines)


def worst_errors_table(document):
    """Return the worst test errors, worst first, as a markdown table."""
    lines = [
        "| Text | True intent | Predicted | Confidence | Loss |",
        "|---|---|---|---|---|",
    ]
    for row in document["test"]["worst_errors"]:
        lines.append(
            f"| {_cell(row['text'])} "
            f"| `{row['intent']}` "
            f"| `{row['predicted']}` "
            f"| {_num(row['confidence'])} "
            f"| {_num(row['loss'])} |"
        )
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m hybrid_voice_kit.decision.report",
        description="Render the M3 v0 results as the markdown block of docs/DECISION_MODEL.md.",
    )
    parser.add_argument(
        "--result", default=str(DEFAULT_RESULT_PATH), help="result JSON written by the M3 run"
    )
    args = parser.parse_args(argv)
    print(render(load_result(args.result)))


def _tau_cell(document):
    routing = document["routing"]
    if _no_threshold(document):
        return (
            f"{_num(routing['tau'])} — not a fitted value: no threshold met the target "
            f"on validation, so {NO_THRESHOLD_TEXT}"
        )
    return _num(routing["tau"])


def _precision_cell(document):
    routing = document["routing"]
    if _no_threshold(document):
        return f"not measured: {NO_THRESHOLD_TEXT}"
    precision = routing.get("precision")
    if precision is None:
        return "not measured: no turn was kept"
    return _num(precision)


def _errors(document):
    matrix = document["test"]["confusion"]
    return sum(sum(row) for row in matrix) - sum(matrix[index][index] for index in range(len(matrix)))


def _no_threshold(document):
    routing = document["routing"]
    return bool(routing.get("no_threshold")) or routing["tau"] == NO_THRESHOLD


def _mean_confidence(rows):
    """Return the count-weighted mean of ``mean_confidence`` over the reliability bins."""
    total = sum(row["count"] for row in rows)
    if total == 0:
        raise ValueError("a reliability table with no row")
    return sum(row["count"] * row["mean_confidence"] for row in rows) / total


def _num(value):
    return f"{value:.4f}"


def _cell(text):
    """Return ``text`` as one markdown table cell that shows the text as it is.

    The lines are joined with a space, and every ASCII punctuation character is
    written as a numeric character reference (``|`` as ``&#124;``), so no pipe
    splits the row and no punctuation character is read as markup.
    """
    line = " ".join(str(text).splitlines())
    return "".join(f"&#{ord(char)};" if char in string.punctuation else char for char in line)


def _pct(value):
    return f"{value * 100:.1f}%"


if __name__ == "__main__":
    main()
