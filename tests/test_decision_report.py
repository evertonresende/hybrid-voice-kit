import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest

from hybrid_voice_kit.decision import report
from hybrid_voice_kit.decision.metrics import NO_THRESHOLD

ROOT = Path(__file__).resolve().parents[1]
RESULT_PATH = ROOT / "benchmarks" / "results" / "decision_v0.json"
DOC_PATH = ROOT / "docs" / "DECISION_MODEL.md"


@pytest.fixture(scope="module")
def document():
    return report.load_result(RESULT_PATH)


@pytest.fixture()
def fixture_document(document):
    return copy.deepcopy(document)


def _blocks(document):
    """Return the rendered block between the markers, as one string."""
    text = report.render(document)
    assert text.startswith(report.BEGIN)
    assert text.endswith(report.END)
    return text


def _cells(line):
    """Return the number of cells of one markdown row, escaped pipes included."""
    return len(line.strip().strip("|").replace("\\|", "").split("|"))


def test_the_committed_result_is_the_one_the_run_wrote(document):
    assert document["model"] == "decision_v0"
    assert document["run"]["git_sha"] == "e26c06fc992bf88e4fb1660bb67a57eb72cae9b5"
    assert document["run"]["git_dirty"] is False
    assert document["splits"] == {"train": 271, "valid": 66, "test": 179}


def test_the_doc_holds_the_rendered_block_of_the_committed_json(document):
    doc = DOC_PATH.read_text(encoding="utf-8")
    start = doc.index(report.BEGIN)
    end = doc.index(report.END) + len(report.END)

    assert doc[start:end] == _blocks(document)


def test_the_tables_in_the_doc_equal_the_report_output(document):
    doc = DOC_PATH.read_text(encoding="utf-8")

    for table in (
        report.headline_table(document),
        report.confusion_table(document),
        report.reliability_table(document, "reliability_bins_before"),
        report.reliability_table(document, "reliability_bins"),
        report.worst_errors_table(document),
    ):
        assert table in doc


def test_the_headline_table_has_accuracy_ece_and_the_server_share(document):
    table = report.headline_table(document)

    assert "| Accuracy | 0.8101 |" in table
    assert "| ECE before temperature scaling | 0.1383 |" in table
    assert "| ECE after temperature scaling | 0.1641 |" in table
    assert "| Turns sent to the server | 77 (43.0%) |" in table


def test_the_committed_json_renders_the_ece_and_precision_notes(document):
    text = _blocks(document)

    assert report.calibration_note(document) is not None
    assert "ECE rose after temperature scaling" in text
    assert "from 93.4% to 95.5%" in text
    assert report.precision_note(document) is not None
    assert "94 of 102 kept turns were right" in text
    assert report.NO_THRESHOLD_TEXT not in text


def test_a_committed_result_on_a_temperature_bound_renders_no_bound_note(document):
    assert document["temperature"]["hit"] is None

    assert report.temperature_note(document) is None


def test_a_result_with_no_threshold_says_all_turns_go_to_the_server(fixture_document):
    routing = fixture_document["routing"]
    routing["tau"] = NO_THRESHOLD
    routing["no_threshold"] = True

    text = _blocks(fixture_document)

    assert report.NO_THRESHOLD_TEXT in text
    assert report.NO_THRESHOLD_TEXT in report.headline_table(fixture_document)


def test_a_result_with_no_threshold_renders_no_precision_note(fixture_document):
    routing = fixture_document["routing"]
    routing["tau"] = NO_THRESHOLD
    routing["no_threshold"] = True
    routing["precision"] = 0.5

    assert report.precision_note(fixture_document) is None


def test_a_result_with_no_threshold_renders_no_precision_number(fixture_document):
    routing = fixture_document["routing"]
    routing["tau"] = NO_THRESHOLD
    routing["no_threshold"] = True

    assert "not measured: 100% to the server" in report.headline_table(fixture_document)


def test_a_result_with_no_threshold_does_not_say_a_threshold_met_the_target(fixture_document):
    routing = fixture_document["routing"]
    routing["tau"] = NO_THRESHOLD
    routing["no_threshold"] = True
    routing["kept"] = 0
    routing["coverage"] = 0.0
    routing["server_share"] = 1.0
    routing["precision"] = None

    rule = report.routing_rule(fixture_document)

    assert "No threshold met the target" in rule
    assert report.NO_THRESHOLD_TEXT in rule
    assert "smallest of those thresholds that met the target" not in rule

    text = _blocks(fixture_document)
    assert "smallest of those thresholds that met the target" not in text
    assert "No threshold met the target" in text


@pytest.mark.parametrize("hit,index", [("lower", 0), ("upper", 1)])
def test_a_result_on_a_temperature_bound_names_the_bound(fixture_document, hit, index):
    temperature = fixture_document["temperature"]
    temperature["hit"] = hit
    temperature["value"] = temperature["bounds"][index]

    note = report.temperature_note(fixture_document)

    assert note is not None
    assert f"T = {temperature['value']:.4f} sits on the {hit} bound" in note
    assert f"({temperature['bounds'][index]:.4f})" in note


def test_a_bound_note_carries_the_warning_of_the_run(fixture_document):
    temperature = fixture_document["temperature"]
    temperature["hit"] = "upper"
    temperature["value"] = temperature["bounds"][1]
    fixture_document["warnings"] = ["the fitted temperature reached the upper bound 20.0"]

    note = report.temperature_note(fixture_document)

    assert "the fitted temperature reached the upper bound 20.0" in note


def test_a_raised_ece_note_gives_both_mean_top_probabilities(fixture_document):
    test = fixture_document["test"]
    test["ece_before"] = 0.1
    test["ece_after"] = 0.2

    note = report.calibration_note(fixture_document)

    assert note == (
        "ECE rose after temperature scaling. "
        f"T = {fixture_document['temperature']['value']:.4f} was fitted on validation; "
        "T < 1 sharpens the probabilities (T > 1 softens them). "
        "On test, the mean top probability went from 93.4% to 95.5%, "
        "against an accuracy of 81.0%."
    )


def test_an_ece_that_did_not_rise_renders_no_note(fixture_document):
    test = fixture_document["test"]
    test["ece_before"] = 0.2
    test["ece_after"] = 0.2

    assert report.calibration_note(fixture_document) is None


def test_the_raised_ece_note_is_absent_when_scaling_did_not_raise_it(fixture_document):
    test = fixture_document["test"]
    test["ece_before"] = 0.2
    test["ece_after"] = 0.2

    assert "ECE rose" not in _blocks(fixture_document)


def test_a_precision_below_the_target_gives_the_count_of_right_turns(fixture_document):
    routing = fixture_document["routing"]
    routing["kept"] = 102
    routing["precision"] = 0.9215686274509803
    routing["target_precision"] = 0.95

    note = report.precision_note(fixture_document)

    assert note == (
        "94 of 102 kept turns were right (92.2%). "
        "The target 95.0% is met on validation, where τ was chosen; on test it is not."
    )


def test_a_precision_at_the_target_renders_no_note(fixture_document):
    routing = fixture_document["routing"]
    routing["precision"] = routing["target_precision"]

    assert report.precision_note(fixture_document) is None


def test_a_precision_above_the_target_renders_no_note(fixture_document):
    routing = fixture_document["routing"]
    routing["precision"] = routing["target_precision"] + 0.01

    assert report.precision_note(fixture_document) is None


def test_the_confusion_note_counts_the_order_status_rows_predicted_as_other(document):
    note = report.confusion_note(document)
    matrix = document["test"]["confusion"]
    expected = matrix[document["labels"].index("order_status")][
        document["labels"].index("other")
    ]

    assert note.startswith(f"The {expected} `order_status` rows predicted as `other`")
    assert "cost accuracy and coverage, not phone precision" in note


def test_the_worst_errors_table_keeps_the_order_of_the_json(document):
    rows = document["test"]["worst_errors"]
    table = report.worst_errors_table(document)
    lines = table.splitlines()[2:]

    assert len(lines) == len(rows) == 10
    for line, row in zip(lines, rows, strict=True):
        assert row["text"] in line
        assert f"`{row['predicted']}`" in line


def test_the_reliability_tables_keep_the_reading_of_the_json(document):
    before = report.reliability_table(document, "reliability_bins_before")
    after = report.reliability_table(document, "reliability_bins")

    assert len(before.splitlines()) == len(document["test"]["reliability_bins_before"]) + 2
    assert len(after.splitlines()) == len(document["test"]["reliability_bins"]) + 2


def test_the_last_reliability_bin_is_closed_on_the_right(document):
    for key in ("reliability_bins_before", "reliability_bins"):
        rows = document["test"][key]
        table = report.reliability_table(document, key)
        lower, upper = rows[-1]["lower"], rows[-1]["upper"]

        assert upper == 1.0
        assert f"| [{lower:.4f}, {upper:.4f}] " in table


def test_a_reliability_bin_below_one_keeps_the_open_interval(document):
    rows = document["test"]["reliability_bins"]
    table = report.reliability_table(document, "reliability_bins")
    lower, upper = rows[-2]["lower"], rows[-2]["upper"]

    assert upper < 1.0
    assert f"| [{lower:.4f}, {upper:.4f}) " in table


def test_a_text_with_a_pipe_and_a_newline_does_not_break_the_table(fixture_document):
    rows = fixture_document["test"]["worst_errors"]
    rows[0]["text"] = "qual | a minha\nencomenda"
    rows[1]["text"] = "linha\r\nseguinte | com pipe"

    table = report.worst_errors_table(fixture_document)
    lines = table.splitlines()

    assert len(lines) == len(rows) + 2
    assert "| qual \\| a minha encomenda |" in lines[2]
    assert "| linha seguinte \\| com pipe |" in lines[3]
    for line in lines[2:]:
        assert _cells(line) == 5


def test_a_literal_backslash_before_a_pipe_survives_the_cell(fixture_document):
    backslash = "\\"
    rows = fixture_document["test"]["worst_errors"]
    rows[0]["text"] = "antes " + backslash + "| depois"
    rows[1]["text"] = "so uma " + backslash + " barra"
    rows[2]["text"] = backslash + backslash + " duas barras | e um pipe"

    table = report.worst_errors_table(fixture_document)
    lines = table.splitlines()

    assert "| antes " + backslash * 3 + "| depois |" in lines[2]
    assert "| so uma " + backslash * 2 + " barra |" in lines[3]
    assert "| " + backslash * 4 + " duas barras \\| e um pipe |" in lines[4]
    for line in lines[2:]:
        assert _cells(line) == 5


def test_the_report_needs_no_result_beyond_the_json(tmp_path):
    path = tmp_path / "decision_v0.json"
    path.write_text(json.dumps(report.load_result(RESULT_PATH)), encoding="utf-8")

    assert report.render(report.load_result(path)) == report.render(report.load_result(RESULT_PATH))


def test_a_result_without_a_metric_is_rejected(tmp_path):
    document = report.load_result(RESULT_PATH)
    del document["routing"]
    path = tmp_path / "decision_v0.json"
    path.write_text(json.dumps(document), encoding="utf-8")

    with pytest.raises(ValueError, match="routing"):
        report.load_result(path)


def test_importing_report_loads_no_heavy_library():
    code = (
        "import sys\n"
        "import hybrid_voice_kit.decision.report\n"
        "heavy = [name for name in ('torch', 'transformers', 'onnxruntime', "
        "'sherpa_onnx') if name in sys.modules]\n"
        "print(','.join(heavy))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )

    assert result.stdout.strip() == ""
