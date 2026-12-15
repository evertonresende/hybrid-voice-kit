import copy
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from hybrid_voice_kit.bench import report

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "benchmarks" / "results"
DOC_PATH = ROOT / "docs" / "BENCHMARKS.md"

STT_IDS = ("parakeet-v3-int8", "whisper-small-ct2", "whisper-small-int8")
TTS_IDS = ("kokoro-pt-pf_dora", "kokoro-pt-pm_alex", "piper-pt-cadu", "piper-pt-faber")


@pytest.fixture(scope="module")
def results():
    return report.load_results(RESULTS)


@pytest.fixture()
def fixture_results(results):
    stt, tts = results
    return copy.deepcopy(stt), copy.deepcopy(tts)


def _block(doc, begin, end):
    start = doc.index(begin)
    stop = doc.index(end) + len(end)
    return doc[start:stop]


def test_every_confirmed_backend_and_voice_has_a_committed_result(results):
    stt, tts = results

    assert tuple(sorted(stt)) == STT_IDS
    assert tuple(sorted(tts)) == TTS_IDS


def test_the_committed_results_come_from_the_t08b_sha_and_a_clean_tree(results):
    stt, tts = results
    records = [document["run"] for document in stt.values()]
    records += [document["run"] for document in tts.values()]
    records += [document["score_run"] for document in tts.values()]

    for record in records:
        assert record["git_sha"] == "8e0b223ec21f737060bec8551f48d1fd8843096b"
        assert record["git_dirty"] is False


def test_every_result_file_carries_the_same_machine(results):
    stt, tts = results
    first = next(iter(stt.values()))["run"]
    machine = {
        key: value for key, value in first.items()
        if key not in {"utc", "command", "packages"}
    }

    for document in (*stt.values(), *tts.values()):
        for record in (document["run"], document.get("score_run")):
            if record is None:
                continue
            for key, value in machine.items():
                assert record[key] == value, key


def test_the_doc_holds_the_rendered_blocks_of_the_committed_json(results):
    stt, tts = results
    m4 = report.load_m4(RESULTS)
    doc = DOC_PATH.read_text(encoding="utf-8")

    for begin, end, block in (
        (report.RUN_BEGIN, report.RUN_END, report.run_block(stt, tts)),
        (report.STT_BEGIN, report.STT_END, report.stt_block(stt)),
        (report.TTS_BEGIN, report.TTS_END, report.tts_block(tts)),
        (report.LIMITS_BEGIN, report.LIMITS_END, report.limits_block(stt, tts)),
        (report.PIPELINE_BEGIN, report.PIPELINE_END, report.m4_block(m4)),
    ):
        assert _block(doc, begin, end) == block


def test_every_table_of_the_report_is_in_the_doc(results):
    stt, tts = results
    doc = DOC_PATH.read_text(encoding="utf-8")

    for table in (
        report.machine_table(stt, tts),
        report.run_table(stt, tts),
        report.stt_results_table(stt),
        report.tts_results_table(tts),
        report.tts_modes_table(tts),
    ):
        assert table in doc


def test_the_rendered_blocks_come_in_the_order_of_the_page(results):
    """The CLI prints the blocks in the doc's order, not in the order it computes them."""
    stt, tts = results
    rendered = report.render(stt, tts, report.load_m4(RESULTS))
    positions = [
        rendered.index(begin)
        for begin in (
            report.RUN_BEGIN,
            report.STT_BEGIN,
            report.TTS_BEGIN,
            report.PIPELINE_BEGIN,
            report.LIMITS_BEGIN,
        )
    ]

    assert positions == sorted(positions), "the blocks are not in the page order"


def test_the_doc_holds_the_blocks_in_the_same_order():
    doc = DOC_PATH.read_text(encoding="utf-8")
    positions = [
        doc.index(begin)
        for begin in (
            report.RUN_BEGIN,
            report.STT_BEGIN,
            report.TTS_BEGIN,
            report.PIPELINE_BEGIN,
            report.LIMITS_BEGIN,
        )
    ]

    assert positions == sorted(positions)


def test_the_top_of_the_doc_lists_every_generated_block():
    """§6 is generated too, so the list of generated sections must name it.

    The list is compared whole, in order: a list that names only §6 says the
    other four blocks are not rendered, which is not what this page does.
    """
    doc = DOC_PATH.read_text(encoding="utf-8")
    intro = doc[: doc.index(report.RUN_BEGIN)]

    listed = re.findall(r"§\d+", _rendered_sentence(intro))

    assert listed == ["§1", "§2", "§3", "§6", "§7"], (
        "the top of the document does not list every rendered block, in page order"
    )


def _rendered_sentence(intro):
    """Return the sentence of ``intro`` that lists the blocks the page renders."""
    match = re.search(r"The blocks of (.*?) are rendered", intro, flags=re.DOTALL)
    assert match, "the top of the document has no list of the rendered blocks"
    return match.group(1)


def test_the_stt_table_names_every_backend_with_its_measured_numbers(results):
    stt, _ = results
    table = report.stt_results_table(stt)

    assert "| `parakeet-v3-int8` |" in table
    assert "| 0.049753 |" in table
    assert "| `whisper-small-ct2` |" in table
    assert "| 0.059404 |" in table
    assert "| `whisper-small-int8` |" in table
    assert "| 0.066695 |" in table
    assert "not run" not in table


def test_the_tts_table_keeps_the_time_to_first_audio_of_each_voice(results):
    _, tts = results
    table = report.tts_results_table(tts)
    rows = {line.split("|")[1].strip(): line for line in table.splitlines()[2:]}

    assert "| not measured |" in rows["`kokoro-pt-pf_dora`"]
    assert "| not measured |" in rows["`kokoro-pt-pm_alex`"]
    assert "| 0.745421 |" in rows["`piper-pt-cadu`"]
    assert "| 0.721165 |" in rows["`piper-pt-faber`"]


def test_the_run_table_gives_every_file_its_command_and_date(results):
    stt, tts = results
    table = report.run_table(stt, tts)
    lines = table.splitlines()[2:]

    assert len(lines) == len(stt) + 2 * len(tts)
    assert "`-m hybrid_voice_kit.bench.stt --backend whisper-small-ct2" in table
    assert "`-m hybrid_voice_kit.bench.tts score --manifest" in table
    assert "2026-11-29T11:28:14Z" in table
    assert "2026-11-29T13:28:56Z" in table


def test_the_stt_cut_note_names_the_row_the_cut_touched(results):
    stt, _ = results
    note = report.stt_cut_note(stt)

    assert "1 of the 200 rows" in note
    assert "`12126840954183360354`" in note
    assert "29.64" in note


def test_the_stt_cut_note_is_not_run_without_the_whisper_int8_result(fixture_results):
    """The cut belongs to ``whisper-small-int8``; no other backend can stand in."""
    stt, _ = fixture_results
    del stt["whisper-small-int8"]

    note = report.stt_cut_note(stt)

    assert "29.5 s" in note
    assert "not run" in note
    assert "1 of the 200 rows" not in note
    assert "`12126840954183360354`" not in note


def test_the_modes_table_counts_only_the_rows_score_attempted(fixture_results):
    """A ``synth`` row `score` never reached has an ``audio_s`` but no attempt."""
    _, tts = fixture_results
    document = tts["piper-pt-cadu"]
    for row in document["utterances"]:
        _drop_score_fields(row)
    document["score"] = None

    line = next(
        line
        for line in report.tts_modes_table(tts).splitlines()
        if "`piper-pt-cadu`" in line
    )

    assert line == (
        "| `piper-pt-cadu` | 0 | not run | not run | not run | not run | not run |"
    )


def test_a_score_with_a_limit_counts_only_the_rows_it_attempted(fixture_results):
    _, tts = fixture_results
    document = tts["piper-pt-cadu"]
    first = document["utterances"][0]
    first["audio_s"] = 30.01
    first["sample_rate"] = 24000
    for row in document["utterances"][1:]:
        _drop_score_fields(row)

    line = next(
        line
        for line in report.tts_modes_table(tts).splitlines()
        if "`piper-pt-cadu`" in line
    )

    assert line == "| `piper-pt-cadu` | 1 | not run | not run | 1 row: 1 / 0 | 480,160 | 30.01 |"


def test_the_modes_table_follows_the_f03_count_formula(results):
    _, tts = results
    table = report.tts_modes_table(tts)

    for voice_id in TTS_IDS:
        row = next(line for line in table.splitlines() if f"`{voice_id}`" in line)
        assert "| 100 | 100 rows: 100 / 0 | not run | not run |" in row


@pytest.mark.parametrize(
    "audio_s,sample_rate,count",
    [
        (30.0, 24000, 480_000),
        (30.01, 24000, 480_160),
        (30.009977324263037, 22050, 480_160),
    ],
)
def test_the_count_16k_matches_the_resample_of_the_boundary(audio_s, sample_rate, count):
    assert report.count_16k(audio_s, sample_rate) == count


@pytest.mark.parametrize("sample_rate", [16_000, 22_050, 24_000])
def test_the_count_16k_is_the_size_the_resample_gives(sample_rate):
    """The count of F-03 Facts is the size of ``resample_to_16k`` on the same samples.

    The samples are the raw counts around the two cuts, not the whole 1,864-count
    interval of F-03 Facts, so the light suite stays fast.
    """
    import math

    import numpy

    from hybrid_voice_kit.bench.tts import resample_to_16k

    low = math.ceil(29.99 * sample_rate)
    high = math.floor(30.02 * sample_rate)
    middle = round(30 * sample_rate)
    samples = {low, middle, middle + 1, high, high - 1}
    for count in samples:
        audio_s = count / sample_rate
        expected = resample_to_16k(numpy.zeros(count, dtype="float32"), sample_rate).size
        assert report.count_16k(audio_s, sample_rate) == expected


@pytest.mark.parametrize(
    "audio_s,sample_rate,mode",
    [
        (29.0, 24000, "plain"),
        (30.0, 24000, "plain"),
        (30.002, 24000, "flagged"),
        (30.01, 24000, "long"),
        (30.009977324263037, 22050, "long"),
    ],
)
def test_the_mode_is_read_from_the_count_not_from_audio_s(fixture_results, audio_s, sample_rate, mode):
    _, tts = fixture_results
    row = tts["piper-pt-cadu"]["utterances"][0]
    row["audio_s"] = audio_s
    row["sample_rate"] = sample_rate

    modes = report.tts_modes(tts["piper-pt-cadu"])

    assert modes["bands"][mode][0]["id"] == row["id"]


def test_a_decimal_cut_on_audio_s_would_misread_the_boundary(fixture_results):
    """30.01 s at 24 kHz is long form, and a `> 30.01` test on audio_s misses it."""
    _, tts = fixture_results
    row = tts["piper-pt-cadu"]["utterances"][0]
    row["audio_s"] = 30.01
    row["sample_rate"] = 24000

    modes = report.tts_modes(tts["piper-pt-cadu"])

    assert modes["bands"]["long"] == [row]
    assert not row["audio_s"] > 30.01
    assert report.count_16k(row["audio_s"], row["sample_rate"]) == report.LONG_FORM_SAMPLES


def test_a_mode_with_rows_counts_hypothesis_and_score_error_apart(fixture_results):
    _, tts = fixture_results
    document = tts["piper-pt-cadu"]
    row = document["utterances"][0]
    row["audio_s"] = 30.01
    row["sample_rate"] = 24000
    del row["hypothesis"]
    row["score_error"] = "ValueError: boom"

    table = report.tts_modes_table(tts)
    row_line = next(line for line in table.splitlines() if "`piper-pt-cadu`" in line)

    assert "| 1 row: 0 / 1 |" in row_line


def test_a_voice_with_no_result_renders_not_run(fixture_results):
    stt, tts = fixture_results
    del stt["whisper-small-int8"]
    del tts["piper-pt-cadu"]

    stt_table = report.stt_results_table(stt)
    tts_table = report.tts_results_table(tts)
    modes_table = report.tts_modes_table(tts)

    assert "| `whisper-small-int8` |" in stt_table
    assert "| `whisper-small-int8` | `small-encoder.int8.onnx`" in stt_table
    assert all(cell == "not run" for cell in _cells(stt_table, "`whisper-small-int8`")[3:])
    assert "not run" in _cells(tts_table, "`piper-pt-cadu`")
    assert "| `piper-pt-cadu` | not run | not run | not run | not run | not run | not run |" in modes_table


def test_every_confirmed_id_is_in_the_tables_with_a_number_or_not_run(results):
    stt, tts = results
    stt_table = report.stt_results_table(stt)
    tts_table = report.tts_results_table(tts)

    for backend_id in STT_IDS:
        assert f"| `{backend_id}` |" in stt_table
    for voice_id in TTS_IDS:
        assert f"| `{voice_id}` |" in tts_table


def test_the_modes_table_is_not_run_for_a_voice_with_no_row(fixture_results):
    _, tts = fixture_results
    tts["kokoro-pt-pf_dora"]["utterances"] = []

    line = next(
        line
        for line in report.tts_modes_table(tts).splitlines()
        if "`kokoro-pt-pf_dora`" in line
    )

    assert line == "| `kokoro-pt-pf_dora` | 0 | not run | not run | not run | not run | not run |"


def test_a_document_without_a_table_key_is_rejected(tmp_path):
    document = json.loads((RESULTS / "stt-parakeet-v3-int8.json").read_text(encoding="utf-8"))
    del document["summary"]
    (tmp_path / "stt-parakeet-v3-int8.json").write_text(json.dumps(document), encoding="utf-8")

    with pytest.raises(ValueError, match="summary"):
        report.load_results(tmp_path)


def test_the_results_dir_without_files_renders_not_run_in_the_tables_but_no_report(tmp_path):
    """The isolated tables render ``not run``; the full report has no machine to name."""
    stt, tts = report.load_results(tmp_path)

    assert stt == {} and tts == {}
    assert "not run" in report.stt_results_table(stt)
    assert "not run" in report.tts_results_table(tts)
    assert "not run" in report.tts_modes_table(tts)
    with pytest.raises(ValueError):
        report.render(stt, tts)


def test_the_report_reads_no_result_beyond_the_json(tmp_path, results):
    stt, tts = results
    for path in RESULTS.glob("stt-*.json"):
        (tmp_path / path.name).write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
    for path in RESULTS.glob("tts-*.json"):
        (tmp_path / path.name).write_text(path.read_text(encoding="utf-8"), encoding="utf-8")

    copy_stt, copy_tts = report.load_results(tmp_path)

    assert report.render(copy_stt, copy_tts) == report.render(stt, tts)


def test_importing_report_loads_no_heavy_library():
    code = (
        "import sys\n"
        "import hybrid_voice_kit.bench.report\n"
        "heavy = [name for name in ('torch', 'transformers', 'onnxruntime', "
        "'sherpa_onnx', 'faster_whisper', 'kokoro_onnx', 'piper') if name in sys.modules]\n"
        "print(','.join(heavy))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )

    assert result.stdout.strip() == ""


def test_the_candidates_table_row_of_each_backend_carries_its_file_and_size():
    """Each candidate row of §2 carries its own files and its own size.

    The sizes also appear in the results table, so a check for the string alone
    would pass with the candidates table corrupted; this one compares the two
    cells of the candidate row itself.
    """
    doc = DOC_PATH.read_text(encoding="utf-8")
    candidates = doc[doc.index("## 2. Speech to text"):doc.index(report.STT_BEGIN)]

    for backend_id in STT_IDS:
        cells = _cells(candidates, f"`{backend_id}`")
        assert cells[1].endswith(report.STT_MODEL_FILES[backend_id])
        assert cells[2] == report.STT_MODEL_SIZES[backend_id]


def _cells(table, label):
    """Return the cells of the first table line that starts with ``label``."""
    line = next(line for line in table.splitlines() if line.startswith(f"| {label} |"))
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def _drop_score_fields(row):
    """Strip a row down to what ``synth`` wrote, as an unscored row is."""
    for key in ("hypothesis", "floor_hypothesis", "asr_s", "score_error"):
        row.pop(key, None)


def _run(**overrides):
    record = {
        "utc": "2026-11-29T00:00:00Z",
        "command": "-m fake --threads 2",
        "git_sha": "a" * 40,
        "git_dirty": False,
        "python": "3.13.0",
        "platform": "Linux",
        "cpu": "Fake CPU",
        "cores": 2,
        "ram_mb": 1024,
        "gpu": "none",
        "packages": {"fake": "1.0"},
    }
    record.update(overrides)
    return record


def _write_fixture(tmp_path):
    """Write one small STT and one small TTS result file, hand-built."""
    stt = {
        "backend": "whisper-small-ct2",
        "summary": {
            "n": 2,
            "scored": 2,
            "failures": 0,
            "wer": 0.5,
            "cer": 0.25,
            "rtf_mean": 0.4,
            "rtf_p50": 0.3,
            "rtf_p95": 0.5,
            "first_latency_s": 1.0,
            "load_s": 2.0,
            "peak_rss_mb": 100.0,
            "threads": 2,
        },
        "utterances": [
            {"id": "1", "audio_s": 1.0, "decode_s": 0.3, "rtf": 0.3, "reference": "a", "hypothesis": "a"},
            {"id": "2", "audio_s": 1.0, "decode_s": 0.5, "rtf": 0.5, "reference": "b", "hypothesis": "c"},
        ],
        "run": _run(),
    }
    tts = {
        "voice": "piper-pt-cadu",
        "synth": {
            "n": 1,
            "synthesized": 1,
            "failures": 0,
            "audio_s": 2.0,
            "synth_s": 1.0,
            "rtf_mean": 0.5,
            "rtf_p50": 0.5,
            "rtf_p95": 0.5,
            "time_to_first_audio_s": 0.1,
            "load_s": 0.2,
            "peak_rss_mb": 50.0,
            "threads": 2,
        },
        "score": {
            "n": 1,
            "scored": 1,
            "failures": 0,
            "wer": 0.0,
            "cer": 0.0,
            "floor_wer": 0.0,
            "floor_cer": 0.0,
            "load_s": 3.0,
            "peak_rss_mb": 400.0,
        },
        "utterances": [
            {
                "id": "1",
                "reference": "a",
                "audio_s": 30.01,
                "sample_rate": 24000,
                "hypothesis": "a",
                "floor_hypothesis": "a",
                "asr_s": 1.0,
            }
        ],
        "run": _run(),
        "score_run": _run(command="-m fake score"),
    }
    (tmp_path / "stt-whisper-small-ct2.json").write_text(json.dumps(stt), encoding="utf-8")
    (tmp_path / "tts-piper-pt-cadu.json").write_text(json.dumps(tts), encoding="utf-8")
    return tmp_path


def test_fixture_json_files_give_the_expected_tables(tmp_path):
    stt, tts = report.load_results(_write_fixture(tmp_path))
    stt_table = report.stt_results_table(stt)

    assert _cells(stt_table, "`whisper-small-ct2`") == [
        "`whisper-small-ct2`",
        "`config.json`, `model.bin`, `tokenizer.json`, `vocabulary.txt`",
        "486,212,372 B (463.7 MiB)",
        "0.5",
        "0.25",
        "0.3",
        "0.5",
        "1",
        "2",
        "100",
    ]
    assert _cells(stt_table, "`parakeet-v3-int8`")[3:] == ["not run"] * 7

    assert _cells(report.tts_results_table(tts), "`kokoro-pt-pm_alex`")[1:] == ["not run"] * 9
    assert (
        "| `piper-pt-cadu` | 1 | not run | not run | 1 row: 1 / 0 | 480,160 | 30.01 |"
        in report.tts_modes_table(tts)
    )


def test_fixture_tables_carry_the_same_machine_and_run_rows(tmp_path):
    stt, tts = report.load_results(_write_fixture(tmp_path))

    machine = report.machine_table(stt, tts)
    run_table = report.run_table(stt, tts)

    assert "| Git SHA | `" + "a" * 40 + "` |" in machine
    assert "| GPU | `none` |" in machine
    assert "| `stt-whisper-small-ct2.json` | `stt` | 2026-11-29T00:00:00Z |" in run_table
    assert "| `tts-piper-pt-cadu.json` | `score` | 2026-11-29T00:00:00Z |" in run_table
    assert "fake 1.0" in run_table


def _m4_document():
    """A small M4 document: two stages, two turns, a route per repetition."""
    return {
        "wake": "stub",
        "reps": 2,
        "stages": {
            "wake": {"n": 4, "p50_ms": 1.0, "p95_ms": 1.0},
            "stt": {"n": 4, "p50_ms": 2.0, "p95_ms": 2.9},
        },
        "turns": [
            {
                "turn": 1,
                "text": "coloca um timer",
                "expected_route": "local",
                "repetitions": [
                    {"rep": 1, "route": "local", "total_ms": 15.0},
                    {"rep": 2, "route": "local", "total_ms": 15.0},
                ],
            },
            {
                "turn": 2,
                "text": "qual é a previsão",
                "expected_route": "server",
                "repetitions": [
                    {"rep": 1, "route": "server", "total_ms": 21.0},
                    {"rep": 2, "route": "local", "total_ms": 15.0},
                ],
            },
        ],
        "run": _run(),
    }


def test_the_m4_block_is_not_run_without_the_result():
    block = report.m4_block(None)

    assert report.PIPELINE_BEGIN in block
    assert report.PIPELINE_END in block
    assert block.count("not run") >= 3
    assert "The pipeline has not been measured" in block


def test_the_m4_stage_table_reads_each_stage_of_the_document():
    table = report.m4_stage_table(_m4_document())

    assert "| `wake` | 1 | 1 | 4 |" in table
    assert "| `stt` | 2 | 2.9 | 4 |" in table
    assert "| `decide`" not in table


def test_the_m4_turns_table_reports_each_seen_route():
    table = report.m4_turns_table(_m4_document())

    assert "| 1 | coloca um timer | `local` | `local`, `local` | 2 |" in table
    assert "| 2 | qual é a previsão | `server` | `server`, `local` | 2 |" in table


def test_the_m4_note_names_the_stub_wake_word():
    note = report.m4_note(_m4_document())

    assert "`stub`" in note
    assert "real wake" in note
    assert "not run" in note


HEAD_DIGEST = "a" * 64
"""The synthetic head digest of the real M4 document; never a real one."""

OTHER_HEAD = HEAD_DIGEST[:12] + "d" * 52
"""Another digest that shares the first 12 hex digits with :data:`HEAD_DIGEST`."""


def _m4_real_document(turn_voice="kokoro-pt-pf_dora", head=HEAD_DIGEST):
    """A real M4 document: the stub fixture plus its head, operating point and voice."""
    document = _m4_document()
    document["wake"] = "real"
    document["wake_model"] = {
        "sha256": {"head": head, "melspec": "b" * 64, "embedding": "c" * 64},
        "threshold": 0.62,
        "patience": 2,
        "warmup_blocks": 3,
    }
    if turn_voice is not None:
        document["turn_voice"] = turn_voice
    return document


VOICE_SENTENCE = "the turn voice is a training voice of this head"


def test_the_m4_note_of_a_real_run_names_the_head_and_the_operating_point():
    note = report.m4_note(_m4_real_document())

    assert f"`{HEAD_DIGEST[:12]}`" in note
    assert "0.62" in note
    assert "patience 2" in note
    assert "warm-up 3" in note
    assert "latency and integration evidence, not accuracy" in note
    assert VOICE_SENTENCE not in note


def test_the_m4_note_names_the_training_voice_for_the_confirmed_pair(monkeypatch):
    monkeypatch.setattr(
        report, "TRAINING_VOICE_PAIRS", ((HEAD_DIGEST, "kokoro-pt-pf_dora"),)
    )

    assert VOICE_SENTENCE in report.m4_note(_m4_real_document())


def test_the_m4_note_keeps_the_training_voice_sentence_off_another_pair(monkeypatch):
    monkeypatch.setattr(
        report, "TRAINING_VOICE_PAIRS", ((OTHER_HEAD, "kokoro-pt-pf_dora"),)
    )
    assert VOICE_SENTENCE not in report.m4_note(_m4_real_document())

    monkeypatch.setattr(
        report, "TRAINING_VOICE_PAIRS", ((HEAD_DIGEST, "voice-other"),)
    )
    assert VOICE_SENTENCE not in report.m4_note(_m4_real_document())


def test_the_m4_note_keeps_the_training_voice_sentence_off_a_document_without_voice(
    monkeypatch,
):
    monkeypatch.setattr(
        report, "TRAINING_VOICE_PAIRS", ((HEAD_DIGEST, "kokoro-pt-pf_dora"),)
    )

    assert VOICE_SENTENCE not in report.m4_note(
        _m4_real_document(turn_voice=None)
    )


def test_the_empty_training_voice_constant_leaves_the_real_note_without_the_sentence(
    monkeypatch,
):
    monkeypatch.setattr(report, "TRAINING_VOICE_PAIRS", ())

    assert VOICE_SENTENCE not in report.m4_note(_m4_real_document())


def test_the_m4_note_keeps_the_whole_threshold_it_stored():
    """A threshold with more than six decimals must not be rounded in the note."""
    document = _m4_real_document()
    document["wake_model"]["threshold"] = 0.1234567

    assert "threshold 0.1234567," in report.m4_note(document)


def test_m4_is_loaded_from_the_committed_result_or_none(tmp_path):
    assert report.load_m4(tmp_path) is None

    (tmp_path / report.M4_FILE).write_text(json.dumps(_m4_document()), encoding="utf-8")
    assert report.load_m4(tmp_path)["wake"] == "stub"


def test_a_truncated_m4_result_is_rejected(tmp_path):
    document = _m4_document()
    del document["stages"]
    (tmp_path / report.M4_FILE).write_text(json.dumps(document), encoding="utf-8")

    with pytest.raises(ValueError, match="stages"):
        report.load_m4(tmp_path)


def test_a_real_m4_result_without_wake_model_is_rejected(tmp_path):
    document = _m4_real_document()
    del document["wake_model"]
    (tmp_path / report.M4_FILE).write_text(json.dumps(document), encoding="utf-8")

    with pytest.raises(ValueError, match="wake_model"):
        report.load_m4(tmp_path)


def _m4_microwakeword_document(turn_voice="kokoro-pt-pf_dora-direct", model_digest=HEAD_DIGEST):
    document = _m4_document()
    document["wake"] = "real"
    document["turn_voice"] = turn_voice
    document["wake_model"] = {
        "format": report.MICROWAKEWORD_FORMAT,
        "sha256": {"model": model_digest},
        "threshold": 0.85,
        "sliding_window_size": 5,
        "patience": 2,
        "warmup_blocks": 3,
    }
    return document


def test_the_m4_note_of_a_microwakeword_run_names_the_model_and_sliding_window():
    note = report.m4_note(_m4_microwakeword_document())

    assert "microWakeWord" in note
    assert "D-R2-1" in note
    assert f"`{HEAD_DIGEST[:12]}`" in note
    assert "threshold 0.85" in note
    assert "sliding window 5" in note
    assert "patience 2" in note
    assert "warm-up 3" in note
    assert "latency and integration evidence, not accuracy" in note
    assert VOICE_SENTENCE not in note


def test_the_m4_pipeline_block_renders_a_microwakeword_run():
    block = report.m4_block(_m4_microwakeword_document())

    assert "microWakeWord" in block
    assert f"`{HEAD_DIGEST[:12]}`" in block
    assert "| `wake` |" in block
