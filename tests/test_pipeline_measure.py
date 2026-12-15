"""Tests of the M4 measurement, with a stub voice and a stub CLI (T23a).

No model runs here: the voice is a stub, the CLI is replaced by a recorder that
returns a canned log, and the three request texts are generic pt-BR phrases. The
audio is synthetic, never a recording of a person.
"""

import argparse
import hashlib
import json
import shlex
import subprocess
import sys
import tomllib
from pathlib import Path

import numpy as np
import pytest

from hybrid_voice_kit.pipeline import __main__ as cli
from hybrid_voice_kit.pipeline import audio_io, measure

ROOT = Path(__file__).resolve().parents[1]

HEAVY_MODULES = (
    "ctranslate2",
    "faster_whisper",
    "kokoro_onnx",
    "onnxruntime",
    "openwakeword",
    "piper",
    "pymicro_features",
    "pymicro_wakeword",
    "sherpa_onnx",
    "silero_vad",
    "torch",
    "transformers",
)


class StubVoice:
    """A voice that returns ``seconds`` of a constant at ``sample_rate``.

    Every text it is asked for is kept in ``texts``, in the order it came, so a
    test can check which text each position of a turn holds.
    """

    def __init__(self, sample_rate=24000, seconds=1.0, level=0.5):
        self.sample_rate = sample_rate
        self.samples = round(sample_rate * seconds)
        self.level = level
        self.texts = []

    def synthesize(self, text):
        self.texts.append(text)
        return np.full(self.samples, self.level, dtype="float32"), self.sample_rate


def _logs(entries):
    """Return ``argv -> (returncode, log)`` over ``entries``, once each, in order."""

    def runner(argv):
        returncode, log = entries[runner.calls]
        runner.calls += 1
        return returncode, log

    runner.calls = 0
    return runner


def _stage_log(**stages):
    return "".join(f"INFO stage={name} ms={value}\n" for name, value in stages.items())


def _local_log(stt=3.0):
    log = _stage_log(wake=1.0, vad=2.0, stt=stt, decide=4.0, tts=5.0)
    return log + "INFO route=local total_ms=15.0\n"


def _server_log(wake=1.0, stt=3.0, server=6.0):
    log = _stage_log(wake=wake, vad=2.0, stt=stt, decide=4.0, server=server, tts=5.0)
    return log + "INFO route=server total_ms=21.0\n"


def _stopped_log(with_vad=True):
    log = _stage_log(wake=1.0, vad=2.0) if with_vad else _stage_log(wake=1.0)
    total = 3.0 if with_vad else 1.0
    return log + f"INFO route=stopped total_ms={total}\n"


def _turns(out_dir):
    return measure.make_turns(
        "kokoro-pt-pf_dora", out_dir, load=lambda *a, **k: StubVoice()
    )


WAKE_PHRASE = "acorda"
"""A generic activation phrase of the synthetic wake folder; never a real one."""


def _wake_folder(folder, *, phrase=WAKE_PHRASE, threshold=0.62, patience=2, warmup_blocks=3):
    """Write three small model files and their ``wake.json``; return the digests by key."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    names = {
        "head": "head.onnx",
        "melspec": "melspectrogram.onnx",
        "embedding": "embedding_model.onnx",
    }
    digests = {}
    for key, name in names.items():
        path = folder / name
        path.write_bytes(key.encode())
        digests[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    document = {
        "format": "openwakeword-onnx/1",
        "sample_rate": 16_000,
        "block_samples": 1280,
        "head": names["head"],
        "melspec": names["melspec"],
        "embedding": names["embedding"],
        "threshold": threshold,
        "patience": patience,
        "warmup_blocks": warmup_blocks,
        "phrase": phrase,
        "sha256": digests,
    }
    (folder / "wake.json").write_text(json.dumps(document), encoding="utf-8")
    return folder, {key: digests[name] for key, name in names.items()}


def _real_turn(number=1, voice="kokoro-pt-pf_dora"):
    """A turn of the real-wake manifest, with the phrase and the voice that said it."""
    return {
        "turn": number,
        "text": "a",
        "expected_route": "local",
        "path": f"t{number}.wav",
        "wake": "real",
        "phrase": WAKE_PHRASE,
        "voice": voice,
    }


def test_the_three_request_texts_carry_their_expected_route():
    routes = [expected for _text, expected in measure.TURN_TEXTS]

    assert routes == ["local", "server", "server"]
    assert len({text for text, _route in measure.TURN_TEXTS}) == 3


def test_the_parser_reads_the_stage_lines_and_the_route():
    parsed = measure.parse_log(_server_log(wake=1.5, stt=2.5, server=3.5))

    assert parsed["stages"] == {
        "wake": 1.5,
        "vad": 2.0,
        "stt": 2.5,
        "decide": 4.0,
        "server": 3.5,
        "tts": 5.0,
    }
    assert parsed["route"] == "server"
    assert parsed["total_ms"] == 21.0


def test_the_parser_ignores_lines_without_a_stage_or_a_route():
    parsed = measure.parse_log("INFO nothing here\nINFO stage=wake ms=0.5\n")

    assert parsed["stages"] == {"wake": 0.5}
    assert parsed["route"] is None
    assert parsed["total_ms"] is None


@pytest.mark.parametrize("value", ["1.2e3", "1.2oops", ".5", "1.", "+1.2", "1,2"])
def test_the_parser_reads_only_a_plain_decimal_and_never_a_prefix(value):
    """``stage=wake ms=1.2oops`` is not the measurement ``1.2``."""
    parsed = measure.parse_log(
        f"INFO stage=wake ms={value}\nINFO route=local total_ms={value}\n"
    )

    assert parsed["stages"] == {}
    assert parsed["route"] is None
    assert parsed["total_ms"] is None


@pytest.mark.parametrize(
    "line",
    [
        "DEBUG quoted payload: stage=wake ms=1.5",
        "DEBUG quoted payload: route=local total_ms=2.5",
        "WARNING cache hit: stage=vad ms=2.5",
    ],
)
def test_a_foreign_message_that_ends_in_a_fragment_is_not_a_measurement(line):
    """A message that merely ends in the pattern measured no stage and no route."""
    parsed = measure.parse_log(line + "\n")

    assert parsed["stages"] == {}
    assert parsed["route"] is None
    assert parsed["total_ms"] is None


def test_a_line_outside_the_cli_format_is_not_read():
    """The CLI writes ``INFO stage=...``; a prefixed copy is another process."""
    parsed = measure.parse_log(
        "a) INFO stage=wake ms=1.5\n"
        "b) INFO route=local total_ms=2.5\n"
    )

    assert parsed["stages"] == {}
    assert parsed["route"] is None
    assert parsed["total_ms"] is None


def test_a_stage_line_with_a_trailing_field_is_not_read():
    parsed = measure.parse_log(
        "INFO stage=wake ms=1.5 note=x\n"
        "INFO stage=vad ms=2.5\n"
        "INFO route=local total_ms=3.5 extra\n"
    )

    assert parsed["stages"] == {"vad": 2.5}
    assert parsed["route"] is None


def test_make_turns_writes_the_silence_speech_silence_wav_of_each_text(tmp_path):
    out_dir = tmp_path / "turns"

    turns = _turns(out_dir)

    assert [turn["turn"] for turn in turns] == [1, 2, 3]
    assert [turn["expected_route"] for turn in turns] == ["local", "server", "server"]
    assert [turn["text"] for turn in turns] == [text for text, _route in measure.TURN_TEXTS]
    for turn in turns:
        path = out_dir / f"turn-{turn['turn']}.wav"
        assert turn["path"] == str(path)
        samples, rate = audio_io.read_wav(path)
        assert rate == 16_000
        assert samples.size == 8000 + 16000 + 8000
        assert np.all(samples[:8000] == 0.0)
        assert np.all(samples[-8000:] == 0.0)
        assert np.allclose(samples[8000:24000], 0.5)


def test_make_turns_writes_the_manifest_beside_the_wavs(tmp_path):
    out_dir = tmp_path / "turns"

    turns = _turns(out_dir)

    assert measure.read_turns(out_dir / measure.TURNS_FILE) == turns


def test_make_turns_refuses_a_voice_that_returns_no_audio(tmp_path):
    voice = StubVoice(seconds=0.0)

    with pytest.raises(ValueError, match="no audio"):
        measure.make_turns(
            "kokoro-pt-pf_dora", tmp_path / "turns", load=lambda *a, **k: voice
        )


def test_make_turns_with_a_real_wake_writes_the_lead_in_the_phrase_and_the_pause(tmp_path):
    """A real turn is the lead-in, the phrase, 0.3 s, the request and the trailing 0.5 s."""
    folder, _digests = _wake_folder(tmp_path / "wake")
    out_dir = tmp_path / "turns"
    voice = StubVoice()

    turns = measure.make_turns(
        "kokoro-pt-pf_dora",
        out_dir,
        load=lambda *a, **k: voice,
        wake="real",
        wake_dir=folder,
    )

    lead = 3 * 1280 + 8000
    speech = 16_000
    pause = 4_800
    assert [turn["turn"] for turn in turns] == [1, 2, 3]
    assert voice.texts == [
        text for request, _route in measure.TURN_TEXTS for text in (WAKE_PHRASE, request)
    ]
    for turn in turns:
        samples, rate = audio_io.read_wav(out_dir / f"turn-{turn['turn']}.wav")
        assert rate == 16_000
        assert samples.size == lead + speech + pause + speech + 8000
        assert np.all(samples[:lead] == 0.0)
        assert np.allclose(samples[lead:lead + speech], 0.5)
        assert np.all(samples[lead + speech:lead + speech + pause] == 0.0)
        assert np.allclose(samples[lead + speech + pause:lead + 2 * speech + pause], 0.5)
        assert np.all(samples[-8000:] == 0.0)
        assert turn["wake"] == "real"
        assert turn["phrase"] == WAKE_PHRASE
        assert turn["voice"] == "kokoro-pt-pf_dora"
    assert measure.read_turns(out_dir / measure.TURNS_FILE) == turns


def test_make_turns_with_a_real_wake_stops_on_a_wrong_digest_before_any_turn(tmp_path):
    folder, _digests = _wake_folder(tmp_path / "wake")
    document = json.loads((folder / "wake.json").read_text(encoding="utf-8"))
    document["sha256"]["head.onnx"] = "0" * 64
    (folder / "wake.json").write_text(json.dumps(document), encoding="utf-8")
    out_dir = tmp_path / "turns"
    loaded = []

    def load(*args, **kwargs):
        loaded.append(True)
        return StubVoice()

    with pytest.raises(ValueError, match="head.onnx"):
        measure.make_turns(
            "kokoro-pt-pf_dora",
            out_dir,
            load=load,
            wake="real",
            wake_dir=folder,
        )

    assert loaded == [], "the voice was loaded before the manifest was checked"
    assert not list(out_dir.glob("turn-*.wav"))


def test_make_turns_with_a_real_wake_names_the_folder_when_it_is_missing(tmp_path):
    with pytest.raises(ValueError, match="--wake-dir"):
        measure.make_turns(
            "kokoro-pt-pf_dora",
            tmp_path / "turns",
            load=lambda *a, **k: StubVoice(),
            wake="real",
        )

    assert not list((tmp_path / "turns").glob("turn-*.wav"))


def test_run_writes_the_p50_and_p95_of_each_stage(tmp_path):
    turns = [{"turn": 1, "text": "a", "expected_route": "local", "path": "t1.wav"}]
    runner = _logs([(0, _local_log(stt=stt)) for stt in (1.0, 2.0, 3.0)])

    document = measure.run(
        turns, 3, ["--stt", "x"], tmp_path / "m4-run.json", runner=runner
    )

    assert document["stages"]["stt"] == {"n": 3, "p50_ms": 2.0, "p95_ms": 2.9}
    assert document["stages"]["wake"] == {"n": 3, "p50_ms": 1.0, "p95_ms": 1.0}
    assert "server" not in document["stages"]


def test_run_records_the_expected_and_the_seen_route_of_each_repetition(tmp_path):
    turns = [
        {"turn": 1, "text": "a", "expected_route": "local", "path": "t1.wav"},
        {"turn": 2, "text": "b", "expected_route": "server", "path": "t2.wav"},
    ]
    runner = _logs(
        [(0, _local_log())] * 2 + [(0, _server_log())] * 2
    )

    document = measure.run(turns, 2, ["--stt", "x"], tmp_path / "m4-run.json", runner=runner)

    first, second = document["turns"]
    assert first["expected_route"] == "local"
    assert [rep["route"] for rep in first["repetitions"]] == ["local", "local"]
    assert second["expected_route"] == "server"
    assert [rep["route"] for rep in second["repetitions"]] == ["server", "server"]
    assert [rep["rep"] for rep in first["repetitions"]] == [1, 2]


def test_run_reports_an_unexpected_route_as_it_is(tmp_path):
    turns = [{"turn": 1, "text": "a", "expected_route": "local", "path": "t1.wav"}]
    runner = _logs([(0, _server_log())])

    document = measure.run(turns, 1, ["--stt", "x"], tmp_path / "m4-run.json", runner=runner)

    turn = document["turns"][0]
    assert turn["expected_route"] == "local"
    assert turn["repetitions"][0]["route"] == "server"


def test_run_writes_one_process_per_repetition_with_the_fixed_flags(tmp_path):
    turns = [{"turn": 1, "text": "a", "expected_route": "local", "path": "t1.wav"}]
    seen = []

    def runner(argv):
        seen.append(argv)
        return 0, _local_log()

    measure.run(turns, 2, ["--stt", "x"], tmp_path / "m4-run.json", runner=runner)

    assert len(seen) == 2
    for index, argv in enumerate(seen, start=1):
        assert argv[:2] == ["--backends", "real"]
        assert argv[2:4] == ["--wake", "stub"]
        assert argv[4] == "--stt"
        assert argv[argv.index("--in") + 1] == "t1.wav"
        assert argv[argv.index("--out") + 1].endswith(f"turn-1-rep-{index}.wav")


def test_run_gives_each_child_the_real_wake_flags(tmp_path):
    folder, _digests = _wake_folder(tmp_path / "wake")
    seen = []

    def runner(argv):
        seen.append(argv)
        return 0, _local_log()

    measure.run(
        [_real_turn()],
        1,
        ["--stt", "x"],
        tmp_path / "m4-run.json",
        wake="real",
        wake_dir=folder,
        runner=runner,
    )

    assert seen[0][:6] == ["--backends", "real", "--wake", "real", "--wake-dir", str(folder)]
    assert seen[0][6] == "--stt"


def test_a_real_run_writes_the_wake_model_and_the_turn_voice(tmp_path):
    folder, digests = _wake_folder(tmp_path / "wake")
    result = tmp_path / "m4-run.json"

    document = measure.run(
        [_real_turn()],
        1,
        ["--stt", "x", "--tts", "voice-reply"],
        result,
        wake="real",
        wake_dir=folder,
        runner=_logs([(0, _local_log())]),
    )

    assert set(document) == {
        "wake",
        "reps",
        "stages",
        "turns",
        "run",
        "wake_model",
        "turn_voice",
    }
    assert document["wake"] == "real"
    assert document["turn_voice"] == "kokoro-pt-pf_dora"
    assert document["turn_voice"] != "voice-reply"
    assert document["wake_model"] == {
        "sha256": digests,
        "threshold": 0.62,
        "patience": 2,
        "warmup_blocks": 3,
    }
    assert "openwakeword" in document["run"]["packages"]
    written = json.loads(result.read_text(encoding="utf-8"))
    assert written["turn_voice"] == "kokoro-pt-pf_dora"


def test_a_real_run_without_a_folder_names_the_flag(tmp_path):
    with pytest.raises(ValueError, match="--wake-dir"):
        measure.run(
            [_real_turn()],
            1,
            ["--stt", "x"],
            tmp_path / "m4-run.json",
            wake="real",
            runner=_logs([]),
        )


def test_run_refuses_a_turn_written_for_the_other_wake_mode(tmp_path):
    folder, _digests = _wake_folder(tmp_path / "wake")
    stub_turn = {"turn": 1, "text": "a", "expected_route": "local", "path": "t1.wav"}

    with pytest.raises(ValueError, match="stub wake word"):
        measure.run(
            [stub_turn],
            1,
            ["--stt", "x"],
            tmp_path / "m4-run.json",
            wake="real",
            wake_dir=folder,
            runner=_logs([]),
        )
    with pytest.raises(ValueError, match="real wake word"):
        measure.run(
            [_real_turn()],
            1,
            ["--stt", "x"],
            tmp_path / "m4-run.json",
            runner=_logs([]),
        )


def test_run_refuses_a_real_turn_without_a_voice(tmp_path):
    folder, _digests = _wake_folder(tmp_path / "wake")
    turn = _real_turn()
    del turn["voice"]

    with pytest.raises(ValueError, match="voice"):
        measure.run(
            [turn],
            1,
            ["--stt", "x"],
            tmp_path / "m4-run.json",
            wake="real",
            wake_dir=folder,
            runner=_logs([]),
        )


@pytest.mark.parametrize("voice", [7, {"speaker": "kokoro-pt-pf_dora"}])
def test_run_refuses_a_real_turn_whose_voice_is_not_a_non_empty_string(tmp_path, voice):
    """A numeric voice was grouped and written to the document; an object raised."""
    folder, _digests = _wake_folder(tmp_path / "wake")
    turn = _real_turn()
    turn["voice"] = voice

    with pytest.raises(ValueError, match="voice"):
        measure.run(
            [turn],
            1,
            ["--stt", "x"],
            tmp_path / "m4-run.json",
            wake="real",
            wake_dir=folder,
            runner=_logs([]),
        )


def test_run_refuses_a_real_turn_whose_voice_is_the_empty_string(tmp_path):
    folder, _digests = _wake_folder(tmp_path / "wake")
    turn = _real_turn()
    turn["voice"] = ""

    with pytest.raises(ValueError, match="voice"):
        measure.run(
            [turn],
            1,
            ["--stt", "x"],
            tmp_path / "m4-run.json",
            wake="real",
            wake_dir=folder,
            runner=_logs([]),
        )


def test_run_refuses_real_turns_of_more_than_one_voice(tmp_path):
    folder, _digests = _wake_folder(tmp_path / "wake")

    with pytest.raises(ValueError, match="more than one voice"):
        measure.run(
            [_real_turn(1), _real_turn(2, voice="voice-other")],
            1,
            ["--stt", "x"],
            tmp_path / "m4-run.json",
            wake="real",
            wake_dir=folder,
            runner=_logs([]),
        )


def test_run_refuses_to_override_the_backends_or_the_wake_flag(tmp_path):
    turns = [{"turn": 1, "text": "a", "expected_route": "local", "path": "t1.wav"}]

    for flag in ("--backends", "--wake", "--wake-dir"):
        with pytest.raises(ValueError, match=flag):
            measure.run(turns, 1, [flag, "x"], tmp_path / "m4-run.json", runner=_logs([]))


@pytest.mark.parametrize(
    "arg",
    [
        "--wake=real",
        "--wake=stub",
        "--backends=stub",
        "--backends=real",
        "--back=stub",
        "--wake-dir=x",
        "--wake-d=x",
        "--backends",
        "--wake",
    ],
)
def test_run_refuses_every_spelling_of_the_reserved_flags(tmp_path, arg):
    """The real parser accepts ``--wake=real`` and the unique prefix ``--back``."""
    turns = [{"turn": 1, "text": "a", "expected_route": "local", "path": "t1.wav"}]

    with pytest.raises(ValueError, match="reserved"):
        measure.run(turns, 1, [arg, "x"], tmp_path / "m4-run.json", runner=_logs([]))


@pytest.mark.parametrize("arg", ["--wak=real", "--wa=real"])
def test_run_refuses_an_ambiguous_reserved_prefix(tmp_path, arg):
    """``--wak`` matches two options, ``--wake`` and ``--wake-dir``, so the loop refuses it too."""
    turns = [{"turn": 1, "text": "a", "expected_route": "local", "path": "t1.wav"}]

    with pytest.raises(ValueError, match="ambiguous"):
        measure.run(turns, 1, [arg, "x"], tmp_path / "m4-run.json", runner=_logs([]))


@pytest.mark.parametrize("arg", ["--stt=x"])
def test_run_accepts_a_flag_that_is_not_reserved(tmp_path, arg):
    """``--stt`` is a flag of the loop, not one this measurement sets for itself."""
    turns = [{"turn": 1, "text": "a", "expected_route": "local", "path": "t1.wav"}]

    document = measure.run(
        turns, 1, [arg], tmp_path / "m4-run.json", runner=_logs([(0, _local_log())])
    )

    assert document["turns"][0]["repetitions"][0]["route"] == "local"


def test_run_refuses_zero_repetitions(tmp_path):
    with pytest.raises(ValueError, match="reps"):
        measure.run([], 0, [], tmp_path / "m4-run.json", runner=_logs([]))


def test_run_stops_when_the_cli_fails(tmp_path):
    turns = [{"turn": 1, "text": "a", "expected_route": "local", "path": "t1.wav"}]
    runner = _logs([(3, "python -m hybrid_voice_kit.pipeline: boom\n")])

    with pytest.raises(RuntimeError, match="exited 3"):
        measure.run(turns, 1, ["--stt", "x"], tmp_path / "m4-run.json", runner=runner)


def test_run_refuses_a_zero_exit_without_any_measurement(tmp_path):
    """Exit status 0 with no stage and no route line measured nothing."""
    turns = [{"turn": 1, "text": "a", "expected_route": "local", "path": "t1.wav"}]
    runner = _logs([(0, "INFO the process ran\n")])

    with pytest.raises(RuntimeError, match="no measurement"):
        measure.run(turns, 1, ["--stt", "x"], tmp_path / "m4-run.json", runner=runner)
    assert not (tmp_path / "m4-run.json").exists()


def test_run_refuses_a_turn_without_a_route_line(tmp_path):
    turns = [{"turn": 1, "text": "a", "expected_route": "local", "path": "t1.wav"}]
    log = _stage_log(wake=1.0, vad=2.0, stt=3.0, decide=4.0, tts=5.0)

    with pytest.raises(RuntimeError, match="route"):
        measure.run(turns, 1, ["--stt", "x"], tmp_path / "m4-run.json", runner=_logs([(0, log)]))


def test_run_refuses_a_local_turn_without_the_tts_stage(tmp_path):
    turns = [{"turn": 1, "text": "a", "expected_route": "local", "path": "t1.wav"}]
    log = _stage_log(wake=1.0, vad=2.0, stt=3.0, decide=4.0) + "INFO route=local total_ms=10.0\n"

    with pytest.raises(RuntimeError, match="tts"):
        measure.run(turns, 1, ["--stt", "x"], tmp_path / "m4-run.json", runner=_logs([(0, log)]))


def test_run_refuses_a_server_turn_without_the_server_stage(tmp_path):
    turns = [{"turn": 1, "text": "a", "expected_route": "server", "path": "t1.wav"}]
    log = _stage_log(wake=1.0, vad=2.0, stt=3.0, decide=4.0, tts=5.0) + (
        "INFO route=server total_ms=15.0\n"
    )

    with pytest.raises(RuntimeError, match="server"):
        measure.run(turns, 1, ["--stt", "x"], tmp_path / "m4-run.json", runner=_logs([(0, log)]))


def test_run_refuses_server_error_without_the_server_stage(tmp_path):
    """``server_error`` is a server route: the stage ran and raised, so it is timed."""
    turns = [{"turn": 1, "text": "a", "expected_route": "server", "path": "t1.wav"}]
    log = _stage_log(wake=1.0, vad=2.0, stt=3.0, decide=4.0, tts=5.0) + (
        "INFO route=server_error total_ms=15.0\n"
    )

    with pytest.raises(RuntimeError, match="server"):
        measure.run(turns, 1, ["--stt", "x"], tmp_path / "m4-run.json", runner=_logs([(0, log)]))


def test_run_refuses_a_stage_the_route_never_runs(tmp_path):
    """A ``local`` turn never calls the server, so a ``server`` stage is bogus."""
    turns = [{"turn": 1, "text": "a", "expected_route": "local", "path": "t1.wav"}]
    log = _stage_log(wake=1.0, vad=2.0, stt=3.0, decide=4.0, server=6.0, tts=5.0) + (
        "INFO route=local total_ms=21.0\n"
    )

    with pytest.raises(RuntimeError, match="route local needs the stages"):
        measure.run(turns, 1, ["--stt", "x"], tmp_path / "m4-run.json", runner=_logs([(0, log)]))


def test_run_refuses_a_stopped_turn_that_logs_a_stage_past_the_vad(tmp_path):
    turns = [{"turn": 1, "text": "a", "expected_route": "local", "path": "t1.wav"}]
    log = _stage_log(wake=1.0, vad=2.0, stt=3.0) + "INFO route=stopped total_ms=6.0\n"

    with pytest.raises(RuntimeError, match="stopped"):
        measure.run(turns, 1, ["--stt", "x"], tmp_path / "m4-run.json", runner=_logs([(0, log)]))


def test_run_accepts_a_complete_stopped_turn_beside_a_completed_one(tmp_path):
    """A wake word that does not fire is a valid turn; it just stops early."""
    turns = [
        {"turn": 1, "text": "a", "expected_route": "local", "path": "t1.wav"},
        {"turn": 2, "text": "b", "expected_route": "local", "path": "t2.wav"},
    ]
    runner = _logs([(0, _stopped_log(False)), (0, _local_log())])

    document = measure.run(turns, 1, ["--stt", "x"], tmp_path / "m4-run.json", runner=runner)

    stopped, completed = document["turns"]
    assert stopped["repetitions"][0]["route"] == "stopped"
    assert stopped["repetitions"][0]["total_ms"] == 1.0
    assert completed["repetitions"][0]["route"] == "local"
    assert document["stages"]["wake"]["n"] == 2
    assert document["stages"]["tts"]["n"] == 1


def test_run_refuses_stages_out_of_the_cli_order(tmp_path):
    turns = [{"turn": 1, "text": "a", "expected_route": "local", "path": "t1.wav"}]
    log = (
        "INFO stage=wake ms=1.0\n"
        "INFO stage=stt ms=3.0\n"
        "INFO stage=vad ms=2.0\n"
        "INFO stage=decide ms=4.0\n"
        "INFO stage=tts ms=5.0\n"
        "INFO route=local total_ms=15.0\n"
    )

    with pytest.raises(RuntimeError, match="in that order"):
        measure.run(turns, 1, ["--stt", "x"], tmp_path / "m4-run.json", runner=_logs([(0, log)]))



def test_run_keeps_a_valid_route_other_than_the_expected_one(tmp_path):
    """The stop and the server error are valid routes, reported as they came out."""
    turns = [
        {"turn": 1, "text": "a", "expected_route": "server", "path": "t1.wav"},
        {"turn": 2, "text": "b", "expected_route": "server", "path": "t2.wav"},
    ]
    server_error = _stage_log(wake=1.0, vad=2.0, stt=3.0, decide=4.0, server=6.0, tts=5.0) + (
        "INFO route=server_error total_ms=21.0\n"
    )
    runner = _logs([(0, _stopped_log()), (0, server_error)])

    document = measure.run(turns, 1, ["--stt", "x"], tmp_path / "m4-run.json", runner=runner)

    assert [turn["repetitions"][0]["route"] for turn in document["turns"]] == [
        "stopped",
        "server_error",
    ]


def test_run_fails_when_no_turn_completes_the_pipeline(tmp_path):
    """Every turn stopping at the wake word measures the loop's start, not the loop."""
    turns = [
        {"turn": 1, "text": "a", "expected_route": "local", "path": "t1.wav"},
        {"turn": 2, "text": "b", "expected_route": "server", "path": "t2.wav"},
    ]
    runner = _logs([(0, _stopped_log(False))] * 2)

    with pytest.raises(RuntimeError, match="no turn reached the TTS stage"):
        measure.run(turns, 1, ["--stt", "x"], tmp_path / "m4-run.json", runner=runner)


def test_run_accepts_one_turn_that_completes_the_pipeline(tmp_path):
    turns = [
        {"turn": 1, "text": "a", "expected_route": "local", "path": "t1.wav"},
        {"turn": 2, "text": "b", "expected_route": "server", "path": "t2.wav"},
    ]
    runner = _logs([(0, _stopped_log(False)), (0, _local_log())])

    document = measure.run(turns, 1, ["--stt", "x"], tmp_path / "m4-run.json", runner=runner)

    assert document["stages"]["tts"]["n"] == 1


def test_the_document_has_every_field_and_the_run_record(tmp_path):
    turns = [{"turn": 1, "text": "a", "expected_route": "local", "path": "t1.wav"}]

    document = measure.run(
        turns, 1, ["--stt", "x"], tmp_path / "m4-run.json", runner=_logs([(0, _local_log())])
    )

    assert set(document) == {"wake", "reps", "stages", "turns", "run"}
    assert document["wake"] == "stub"
    assert document["reps"] == 1
    assert set(document["run"]) == {
        "utc",
        "command",
        "git_sha",
        "git_dirty",
        "python",
        "platform",
        "cpu",
        "cores",
        "ram_mb",
        "gpu",
        "packages",
    }
    written = json.loads((tmp_path / "m4-run.json").read_text(encoding="utf-8"))
    assert written == document


def test_the_written_json_keeps_the_total_of_every_completed_turn(tmp_path):
    turns = [
        {"turn": 1, "text": "a", "expected_route": "local", "path": "t1.wav"},
        {"turn": 2, "text": "b", "expected_route": "server", "path": "t2.wav"},
    ]
    runner = _logs([(0, _local_log()), (0, _server_log())])

    measure.run(turns, 1, ["--stt", "x"], tmp_path / "m4-run.json", runner=runner)

    written = json.loads((tmp_path / "m4-run.json").read_text(encoding="utf-8"))
    totals = [turn["repetitions"][0]["total_ms"] for turn in written["turns"]]
    assert totals == [15.0, 21.0]
    assert None not in totals


def test_run_packages_names_the_backends_and_the_decision_stack():
    packages = measure.run_packages("parakeet-v3-int8", "kokoro-pt-pf_dora")

    assert "sherpa-onnx" in packages
    assert "onnxruntime" in packages
    assert "kokoro-onnx" in packages
    assert "silero-vad" in packages
    assert len(packages) == len(set(packages))


def test_run_packages_adds_openwakeword_only_for_a_real_wake():
    stub = measure.run_packages("parakeet-v3-int8", "kokoro-pt-pf_dora")
    real = measure.run_packages("parakeet-v3-int8", "kokoro-pt-pf_dora", wake="real")

    assert "openwakeword" not in stub
    assert "openwakeword" in real
    assert len(real) == len(set(real))


SECRET_URL = "https://texto.private.invalid/v1/marcador-sintetico-de-segredo"
SECRET_MARKERS = ("marcador-sintetico-de-segredo", "texto.private.invalid")
"""Synthetic markers of a private endpoint; never a real host, path or key."""

BAD_URL = "http://host-marcador-sintetico.invalid\u2100/v1"
"""A URL the parser refuses, whose host is the marker of a private endpoint.

``\u2100`` (``ACCOUNT OF``) is incompatible with NFKC, so :func:`urllib.parse.urlsplit`
raises a ``ValueError`` that carries the netloc, host included.
"""

BAD_URL_HOST = "host-marcador-sintetico.invalid"
"""The host alone, because the parser's error may carry only the netloc."""


def _record_stub(command):
    """Return a run record whose command line is ``command``."""
    return {
        "utc": "2026-11-29T00:00:00Z",
        "command": command,
        "git_sha": "a" * 40,
        "git_dirty": False,
        "python": "3.13.0",
        "platform": "Linux",
        "cpu": "Fake CPU",
        "cores": 2,
        "ram_mb": 1024,
        "gpu": "none",
        "packages": {},
    }


def test_the_run_record_redacts_the_server_url(tmp_path, monkeypatch):
    """The URL may come from Colab Secrets, so the record keeps no part of it."""
    turns = [{"turn": 1, "text": "a", "expected_route": "local", "path": "t1.wav"}]
    record = _record_stub(
        "python -m hybrid_voice_kit.pipeline.measure run --server-url " + SECRET_URL
    )
    monkeypatch.setattr(measure, "run_record", lambda packages: dict(record))

    document = measure.run(
        turns,
        1,
        ["--stt", "x"],
        tmp_path / "m4-run.json",
        runner=_logs([(0, _local_log())]),
    )

    written = (tmp_path / "m4-run.json").read_text(encoding="utf-8")
    for marker in SECRET_MARKERS:
        assert marker not in written
        assert marker not in json.dumps(document)
    command = document["run"]["command"]
    assert command.count("--server-url") == 1
    assert measure.REDACTED in command


def test_the_run_record_redacts_the_server_url_in_the_flag_equals_form():
    command = measure.redact_command_line(
        "python -m hybrid_voice_kit.pipeline.measure run --server-url=" + SECRET_URL
    )

    for marker in SECRET_MARKERS:
        assert marker not in command
    assert f"--server-url={measure.REDACTED}" in command


@pytest.mark.parametrize(
    "flag",
    ["--server-url", "--server-url=", "--server-u", "--server-u="],
)
def test_the_written_json_redacts_every_spelling_of_the_server_url_flag(
    tmp_path, monkeypatch, flag
):
    """The parser takes the unique prefix ``--server-u`` too, so the JSON must too."""
    turns = [{"turn": 1, "text": "a", "expected_route": "local", "path": "t1.wav"}]
    joiner = "" if flag.endswith("=") else " "
    command = "python -m measure run " + flag + joiner + SECRET_URL
    record = _record_stub(command)
    monkeypatch.setattr(measure, "run_record", lambda packages: dict(record))

    document = measure.run(
        turns,
        1,
        ["--stt", "x"],
        tmp_path / "m4-run.json",
        runner=_logs([(0, _local_log())]),
    )

    written = (tmp_path / "m4-run.json").read_text(encoding="utf-8")
    for marker in SECRET_MARKERS:
        assert marker not in written, f"{flag} left {marker!r} in the JSON"
        assert marker not in json.dumps(document)
    assert measure.REDACTED in document["run"]["command"]


def test_the_redaction_keeps_the_other_flags_of_the_command():
    command = measure.redact_command_line(
        "python -m measure run --stt parakeet-v3-int8 --server-url " + SECRET_URL + " --reps 5"
    )

    assert "--stt parakeet-v3-int8" in command
    assert "--reps 5" in command
    assert SECRET_URL not in command


def test_the_redaction_leaves_a_command_without_the_flag_alone():
    command = "python -m measure run --stt parakeet-v3-int8"

    assert measure.redact_command_line(command) == command


def test_the_measurement_process_gets_no_api_key(monkeypatch):
    """The fake server keeps the headers it receives in memory, so send no key."""
    seen = {}

    def fake_run(argv, **kwargs):
        seen["argv"] = argv
        seen.update(kwargs)

        class Completed:
            returncode = 0
            stdout = ""
            stderr = "INFO stage=wake ms=1.0\n"

        return Completed()

    monkeypatch.setenv("HVK_LLM_API_KEY", "marcador-sintetico-de-chave")
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    monkeypatch.setenv(measure.FAKE_SERVER_ENV, "1")
    monkeypatch.setattr(measure.subprocess, "run", fake_run)

    measure._run_cli(["--stt", "x"])

    env = seen.get("env")
    assert env is not None, "the child got the inherited environment, key included"
    assert "HVK_LLM_API_KEY" not in env
    assert "marcador-sintetico-de-chave" not in json.dumps(env)
    assert env.get("PATH") == "/usr/bin:/bin", "the rest of the environment is kept"
    assert seen["argv"][1:3] == ["-m", "hybrid_voice_kit.pipeline"]


def test_the_key_survives_into_a_measurement_against_a_real_endpoint(monkeypatch):
    """The fake keeps headers in memory; a real endpoint needs its bearer token."""
    seen = {}

    def fake_run(argv, **kwargs):
        seen.update(kwargs)

        class Completed:
            returncode = 0
            stdout = ""
            stderr = _local_log()

        return Completed()

    monkeypatch.setenv(measure.API_KEY_ENV, "marcador-sintetico-de-chave")
    monkeypatch.delenv(measure.FAKE_SERVER_ENV, raising=False)
    monkeypatch.setattr(measure.subprocess, "run", fake_run)

    measure._run_cli(["--stt", "x"])

    assert seen["env"][measure.API_KEY_ENV] == "marcador-sintetico-de-chave"


def test_the_scrubber_removes_the_host_when_the_error_quotes_only_the_netloc():
    """The parser's own message may carry the netloc alone, so scrub by part."""
    argv = ["--server-url", SECRET_URL]
    child = f"python -m hybrid_voice_kit.pipeline: netloc '{SECRET_URL}' is refused\n"

    scrubbed = measure._redact_text(child, argv)

    for marker in SECRET_MARKERS:
        assert marker not in scrubbed
    assert measure.REDACTED in scrubbed


def test_the_scrubber_removes_a_url_the_parent_cannot_parse():
    """A URL with an NFKC-incompatible host is refused by ``urlsplit`` too."""
    argv = ["--server-u=" + BAD_URL]
    child = "error: netloc 'host-marcador-sintetico.invalid\u2100' refused\n"

    scrubbed = measure._redact_text(child, argv)

    assert BAD_URL_HOST not in scrubbed
    assert measure.REDACTED in scrubbed


def test_the_scrubber_leaves_a_text_that_quotes_no_value_alone():
    """A text that holds no value of the command line comes back unchanged."""
    argv = ["--stt", "parakeet-v3-int8", "--server-model", "modelo-de-teste"]
    child = "INFO stage=wake ms=1.0\n"

    assert measure._redact_text(child, argv) == child


def test_a_host_named_like_a_stage_leaves_the_measurement_as_the_cli_logged_it(
    tmp_path, monkeypatch
):
    """The log is parsed as the CLI wrote it, so a host named ``server`` changes nothing."""

    class Completed:
        returncode = 0
        stdout = ""
        stderr = _server_log()

    monkeypatch.setattr(measure.subprocess, "run", lambda argv, **kwargs: Completed())
    turns = [{"turn": 1, "text": "a", "expected_route": "server", "path": "t1.wav"}]

    document = measure.run(
        turns, 1, ["--server-url", "http://server:8000/v1"], tmp_path / "m4-run.json"
    )

    assert document["turns"][0]["repetitions"][0]["route"] == "server"
    assert document["stages"]["server"]["n"] == 1


@pytest.mark.parametrize(
    "cli_args",
    [
        ["--server-url", SECRET_URL],
        ["--server-url=" + SECRET_URL],
        ["--server-u", SECRET_URL],
        ["--serverurl=" + SECRET_URL],
        ["--stt", SECRET_URL],
    ],
)
def test_a_failed_turn_quotes_the_cli_output_with_every_value_hidden(tmp_path, cli_args):
    """Whatever flag carried it, no value of ``cli_args`` reaches the error."""
    turns = [{"turn": 1, "text": "a", "expected_route": "local", "path": "t1.wav"}]
    log = f"python -m hybrid_voice_kit.pipeline: refused {SECRET_URL}\n"

    with pytest.raises(RuntimeError, match="exited 2") as info:
        measure.run(turns, 1, cli_args, tmp_path / "m4-run.json", runner=_logs([(2, log)]))

    for marker in SECRET_MARKERS:
        assert marker not in str(info.value)
    assert measure.REDACTED in str(info.value)


def test_a_refused_measurement_quotes_no_value_of_the_command_line(tmp_path):
    """The error names the route the log gave, and that word may be the host."""
    turns = [{"turn": 1, "text": "a", "expected_route": "local", "path": "t1.wav"}]
    log = _stage_log(wake=1.0, vad=2.0) + "INFO route=hostsintetico total_ms=3.0\n"

    with pytest.raises(RuntimeError, match="no known route") as info:
        measure.run(
            turns,
            1,
            ["--server-url", "http://hostsintetico:8000/v1"],
            tmp_path / "m4-run.json",
            runner=_logs([(0, log)]),
        )

    assert "hostsintetico" not in str(info.value)


def test_a_reserved_flag_is_named_without_its_value(tmp_path):
    turns = [{"turn": 1, "text": "a", "expected_route": "local", "path": "t1.wav"}]

    with pytest.raises(ValueError, match="--wake is reserved") as info:
        measure.run(
            turns, 1, ["--wake=" + SECRET_URL], tmp_path / "m4-run.json", runner=_logs([])
        )

    for marker in SECRET_MARKERS:
        assert marker not in str(info.value)


@pytest.mark.parametrize("flag", ["--server-url", "--server-url=", "--server-u", "--server-u="])
def test_a_bad_server_url_leaks_no_host_to_the_result_or_the_error(tmp_path, flag):
    """A URL the parser refuses must not put its host anywhere the run records."""
    in_path = audio_io.write_wav(tmp_path / "turn-1.wav", np.zeros(16000, dtype="float32"))
    in_path.with_suffix(".txt").write_text("coloca um timer\n", encoding="utf-8")
    turns = tmp_path / "turns.json"
    measure.write_turns(
        turns,
        [
            {
                "turn": 1,
                "text": "coloca um timer",
                "expected_route": "local",
                "path": str(in_path),
            }
        ],
    )
    result = tmp_path / "m4-run.json"
    joiner = "" if flag.endswith("=") else " "
    url_flag = flag + joiner + BAD_URL

    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "hybrid_voice_kit.pipeline.measure",
            "run",
            "--turns",
            str(turns),
            "--reps",
            "1",
            "--result",
            str(result),
            "--stt",
            "parakeet-v3-int8",
            "--tts",
            "kokoro-pt-pf_dora",
            "--server-model",
            "modelo-de-teste",
            *shlex.split(url_flag),
        ],
        capture_output=True,
        text=True,
        timeout=120,
        cwd=str(ROOT),
        check=False,
    )

    assert completed.returncode != 0, completed.stderr
    assert BAD_URL_HOST not in completed.stderr, "the host reached stderr"
    assert BAD_URL_HOST not in completed.stdout, "the host reached stdout"
    assert not result.exists(), "a run with a refused URL wrote a result"
    if result.exists():
        assert BAD_URL_HOST not in result.read_text(encoding="utf-8")


RUN_ARGV = [
    "run",
    "--turns",
    "out/turns/turns.json",
    "--result",
    "out/results/m4-run.json",
    "--stt",
    "parakeet-v3-int8",
    "--tts",
    "kokoro-pt-pf_dora",
    "--server-model",
    "modelo-de-teste",
]
"""Every flag of ``run`` but the server URL, so each case below fails on its URL word."""


ESCAPED_CHARACTERS = {"backslash": "\\", "both-quotes": "'\"", "newline": "\n", "control": "\x07"}
"""Characters that :func:`repr`, and so argparse's ``%r``, writes escaped."""

CREDENTIAL_MARKERS = ("usuario-sintetico", "senha-sintetica", "resto-sintetico", *SECRET_MARKERS)
"""The synthetic user and the two halves of the password of :func:`_credential_url`."""


def _credential_url(escaped):
    """Return a synthetic URL whose password holds ``escaped`` between two markers."""
    return (
        "https://usuario-sintetico:senha-sintetica"
        + escaped
        + "resto-sintetico@texto.private.invalid/v1/marcador-sintetico-de-segredo"
    )


HOSTILE_URL = (
    "https://usuario-sintetico:senha-sintetica'\\\n\x07resto-sintetico"
    '@texto.private.invalid/v1/marcador-sintetico-de-segredo"caminho'
)
"""A synthetic URL with a backslash, a newline, a control character and both quotes."""

REFUSED_LINES = {
    "ambiguous-prefix": lambda url: RUN_ARGV + ["--server-=" + url],
    "unknown-flag-equals": lambda url: RUN_ARGV + ["--server-url", "x", "--serverurl=" + url],
    "unknown-flag": lambda url: RUN_ARGV + ["--server-url", "x", "--serverurl", url],
    "extra-word": lambda url: RUN_ARGV + ["--server-url", "x", url],
    "invalid-int": lambda url: RUN_ARGV + ["--server-url", "x", "--reps", url],
    "invalid-int-after-equals": lambda url: RUN_ARGV + ["--server-url", "x", "--reps=" + url],
    "ignored-explicit-argument": lambda url: RUN_ARGV + ["--server-url", "x", "--help=" + url],
    "suffix-of-h": lambda url: RUN_ARGV + ["--server-url", "x", "-h--" + url],
    "invalid-choice": lambda url: [url],
    "choice-after-double-dash": lambda url: ["--", '-chave"sintetica=' + url.replace('"', "")],
    "single-dash": lambda url: RUN_ARGV + ["--server-url", "x", "-" + url.split("://", 1)[1]],
    "double-dash": lambda url: RUN_ARGV + ["--server-url", "x", "--" + url],
    "glued-to-the-flag": lambda url: RUN_ARGV + ["--server-url", "x", "--server-url" + url],
}
"""Command lines the measurement refuses, each on a word that holds the URL.

After ``--`` the double quote sits before the ``=`` only: the argparse of 3.12.12 and 3.13.9
then quotes the whole word with ``repr``, which escapes the single quote of the URL there and
not in the URL alone.
"""


def _measure_parsers():
    """Return the measurement's parser and the parsers of its two commands, by name."""
    parser = measure._build_parser()
    (commands,) = [a for a in parser._actions if isinstance(a, argparse._SubParsersAction)]
    return {"measure": parser, **commands.choices}


def _refusal(parser):
    """Return what a refusal by ``parser`` writes to stderr: its usage and one fixed line."""
    return parser.format_usage() + f"{parser.prog}: error: {cli.REFUSED}\n"


@pytest.mark.parametrize("name", ["measure", "turns", "run"])
def test_no_parser_of_the_measurement_prints_the_message_argparse_built(capsys, name):
    """argparse builds the message of ``error`` from the words it refused, in forms of its own."""
    parser = _measure_parsers()[name]

    with pytest.raises(SystemExit) as info:
        parser.error(f"argument --reps: invalid int value: {HOSTILE_URL!r}")

    captured = capsys.readouterr()
    assert info.value.code == 2
    assert captured.err == _refusal(parser)
    assert captured.out == ""


@pytest.mark.parametrize("url", [SECRET_URL, HOSTILE_URL], ids=["plain", "hostile"])
@pytest.mark.parametrize("argv_of", REFUSED_LINES.values(), ids=REFUSED_LINES.keys())
def test_a_refused_command_line_is_reported_with_nothing_taken_from_it(capsys, argv_of, url):
    """The refusal is a usage and a fixed line, so no form of the URL can reach it."""
    with pytest.raises(SystemExit) as info:
        measure.main(argv_of(url))

    captured = capsys.readouterr()
    assert info.value.code == 2
    for marker in CREDENTIAL_MARKERS:
        assert marker not in captured.err
        assert marker not in captured.out
    assert captured.err in {_refusal(parser) for parser in _measure_parsers().values()}


def test_a_refused_run_shows_the_usage_with_every_flag_of_run(capsys):
    """The usage names the flags, and argparse builds it from the parser, not from argv."""
    with pytest.raises(SystemExit):
        measure.main(RUN_ARGV + ["--server-url", "x", "--reps", SECRET_URL])

    err = capsys.readouterr().err
    assert err == _refusal(_measure_parsers()["run"])
    flags = ("--turns", "--reps", "--result", "--stt", "--tts", "--server-url", "--server-model")
    for flag in (*flags, "--threads"):
        assert flag in err


def test_a_word_the_loop_parser_refuses_reaches_no_error_of_run(tmp_path):
    """The real CLI refuses ``-h--URL`` with its usage and a fixed line, so ``run`` quotes no part.

    argparse quotes the suffix ``--URL`` with :func:`repr`, which escapes the single quote of
    the URL because the suffix also holds a double quote: no string of the redaction matches it.
    """
    turns = [{"turn": 1, "text": "a", "expected_route": "local", "path": str(tmp_path / "t1.wav")}]
    cli_args = ["--stt", "a", "--tts", "b", "--server-url", "x", "--server-model", "m"]

    with pytest.raises(RuntimeError, match="exited 2") as info:
        measure.run(turns, 1, [*cli_args, "-h--" + HOSTILE_URL], tmp_path / "m4-run.json")

    for marker in CREDENTIAL_MARKERS:
        assert marker not in str(info.value)
    assert cli.REFUSED in str(info.value)


NEWLINE_URL = (
    "https://usuario-sintetico:senha-sintetica\nresto-sintetico"
    "@texto.private.invalid/v1/marcador-sintetico-de-segredo"
)
"""A synthetic URL with a newline in its password, which ``%s`` and an f-string print as it is."""


def test_a_failed_turn_hides_a_value_the_cli_printed_across_two_lines(tmp_path):
    """The whole output is redacted before its tail is cut, so the two halves are hidden as one.

    The log holds six entries on seven lines: the entry with the URL spans the third and the
    fourth. Redacted first, the value is one ``<redacted>`` on one line, and the five-line tail
    is the one below. Cut first, the tail starts at the third line and keeps both halves, and
    the redaction after the cut hides only their host and path, which the whole-tail
    comparison below names.
    """
    turns = [{"turn": 1, "text": "a", "expected_route": "local", "path": "t1.wav"}]
    log = (
        "INFO stage=wake ms=1.0\n"
        "INFO stage=vad ms=2.0\n"
        f"ERROR refused {NEWLINE_URL}\n"
        "INFO stage=stt ms=3.0\n"
        "INFO stage=decide ms=4.0\n"
        "INFO stage=tts ms=5.0\n"
    )
    tail = (
        "INFO stage=vad ms=2.0 | ERROR refused <redacted> | INFO stage=stt ms=3.0"
        " | INFO stage=decide ms=4.0 | INFO stage=tts ms=5.0"
    )

    with pytest.raises(RuntimeError, match="exited 2") as info:
        measure.run(
            turns, 1, ["--server-url", NEWLINE_URL], tmp_path / "m4-run.json", runner=_logs([(2, log)])
        )

    for marker in CREDENTIAL_MARKERS:
        assert marker not in str(info.value)
    assert str(info.value).endswith(": " + tail)


@pytest.mark.parametrize("escaped", ESCAPED_CHARACTERS.values(), ids=ESCAPED_CHARACTERS.keys())
def test_the_scrubber_hides_a_value_and_its_netloc_as_repr_quotes_them(escaped):
    """The CLI output may quote the URL, or only its netloc, with ``%r`` as well."""
    url = _credential_url(escaped)
    netloc = url.split("://", 1)[1].split("/", 1)[0]
    child = f"error: url {url!r} refused, netloc {netloc!r}\n"

    scrubbed = measure._redact_text(child, ["--server-url", url])

    for marker in CREDENTIAL_MARKERS:
        assert marker not in scrubbed
    assert measure.REDACTED in scrubbed


def test_the_wake_extra_holds_openwakeword_and_the_pipeline_extra_does_not():
    with open(ROOT / "pyproject.toml", "rb") as handle:
        extras = tomllib.load(handle)["project"]["optional-dependencies"]

    assert not any(dep.startswith("openwakeword") for dep in extras["pipeline"])
    assert extras["wake"] == ["openwakeword==0.6.0"]


def test_the_turns_cli_writes_the_turns_and_the_manifest(tmp_path, monkeypatch):
    captured = {}

    def fake_make_turns(voice_id, out_dir, **kwargs):
        captured["voice_id"] = voice_id
        captured["out_dir"] = out_dir
        captured["threads"] = kwargs["threads"]
        return []

    monkeypatch.setattr(measure, "make_turns", fake_make_turns)
    measure.main(
        ["turns", "--tts", "kokoro-pt-pf_dora", "--out", "out/x", "--threads", "2"]
    )

    assert captured == {
        "voice_id": "kokoro-pt-pf_dora",
        "out_dir": "out/x",
        "threads": 2,
    }


def test_the_run_cli_passes_the_server_and_the_ids(tmp_path, monkeypatch):
    captured = {}

    def fake_run(turns, reps, cli_args, result_path, **kwargs):
        captured.update(
            turns=turns, reps=reps, cli_args=cli_args, result_path=result_path
        )
        return {"turns": [{"turn": 1}], "reps": reps, "wake": "stub", "stages": {}}

    monkeypatch.setattr(measure, "run", fake_run)
    monkeypatch.setattr(measure, "read_turns", lambda path: [{"turn": 1}])
    measure.main(
        [
            "run",
            "--turns",
            "out/turns/turns.json",
            "--reps",
            "5",
            "--result",
            "out/results/m4-run.json",
            "--stt",
            "parakeet-v3-int8",
            "--tts",
            "kokoro-pt-pf_dora",
            "--server-url",
            "http://127.0.0.1:8000/v1",
            "--server-model",
            "modelo",
            "--threads",
            "2",
        ]
    )

    assert captured["turns"] == [{"turn": 1}]
    assert captured["reps"] == 5
    assert captured["result_path"] == "out/results/m4-run.json"
    args = captured["cli_args"]
    assert args[args.index("--server-url") + 1] == "http://127.0.0.1:8000/v1"
    assert args[args.index("--stt") + 1] == "parakeet-v3-int8"
    assert args[args.index("--tts") + 1] == "kokoro-pt-pf_dora"
    assert args[args.index("--threads") + 1] == "2"


def test_both_commands_default_the_wake_to_the_stub_and_no_folder():
    turns = measure._build_parser().parse_args(
        ["turns", "--tts", "kokoro-pt-pf_dora", "--out", "out/x"]
    )
    assert turns.wake == "stub"
    assert turns.wake_dir is None

    run = measure._build_parser().parse_args(
        [
            "run",
            "--turns",
            "out/turns/turns.json",
            "--result",
            "out/results/m4-run.json",
            "--stt",
            "parakeet-v3-int8",
            "--tts",
            "kokoro-pt-pf_dora",
            "--server-url",
            "http://127.0.0.1:8000/v1",
            "--server-model",
            "modelo",
        ]
    )
    assert run.wake == "stub"
    assert run.wake_dir is None


def test_the_turns_cli_passes_the_wake_flags(monkeypatch):
    captured = {}

    def fake_make_turns(voice_id, out_dir, **kwargs):
        captured.update(kwargs)
        return []

    monkeypatch.setattr(measure, "make_turns", fake_make_turns)
    measure.main(
        [
            "turns",
            "--tts",
            "kokoro-pt-pf_dora",
            "--out",
            "out/x",
            "--wake",
            "real",
            "--wake-dir",
            "out/wake",
        ]
    )

    assert captured["wake"] == "real"
    assert captured["wake_dir"] == "out/wake"


def test_the_run_cli_passes_the_wake_flags(monkeypatch):
    captured = {}

    def fake_run(turns, reps, cli_args, result_path, **kwargs):
        captured.update(kwargs)
        return {"turns": [{"turn": 1}], "reps": reps, "wake": kwargs["wake"], "stages": {}}

    monkeypatch.setattr(measure, "run", fake_run)
    monkeypatch.setattr(measure, "read_turns", lambda path: [{"turn": 1}])
    measure.main(
        [
            "run",
            "--turns",
            "out/turns/turns.json",
            "--result",
            "out/results/m4-run.json",
            "--stt",
            "parakeet-v3-int8",
            "--tts",
            "kokoro-pt-pf_dora",
            "--server-url",
            "http://127.0.0.1:8000/v1",
            "--server-model",
            "modelo",
            "--wake",
            "real",
            "--wake-dir",
            "out/wake",
        ]
    )

    assert captured["wake"] == "real"
    assert captured["wake_dir"] == "out/wake"


def test_importing_measure_loads_no_heavy_library():
    code = (
        "import sys\n"
        "import hybrid_voice_kit.pipeline.measure\n"
        f"heavy = [name for name in {HEAVY_MODULES!r} if name in sys.modules]\n"
        "print(','.join(heavy))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )

    assert result.stdout.strip() == ""


def _microwakeword_folder(
    folder,
    *,
    phrase=WAKE_PHRASE,
    threshold=0.85,
    sliding_window_size=5,
    patience=2,
    warmup_blocks=3,
):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    model_path = folder / "wake.tflite"
    model_path.write_bytes(b"tflite-model")
    digest = hashlib.sha256(model_path.read_bytes()).hexdigest()
    document = {
        "format": "microwakeword-tflite/1",
        "sample_rate": 16_000,
        "block_samples": 1280,
        "model": "wake.tflite",
        "threshold": threshold,
        "sliding_window_size": sliding_window_size,
        "patience": patience,
        "warmup_blocks": warmup_blocks,
        "phrase": phrase,
        "sha256": {"wake.tflite": digest},
    }
    (folder / "wake.json").write_text(json.dumps(document), encoding="utf-8")
    return folder, {"model": digest}


def test_make_turns_with_a_microwakeword_manifest_writes_lead_in_and_phrase(tmp_path):
    folder, _digests = _microwakeword_folder(tmp_path / "wake", warmup_blocks=3)
    out_dir = tmp_path / "turns"
    voice = StubVoice()

    turns = measure.make_turns(
        "kokoro-pt-pf_dora-direct",
        out_dir,
        load=lambda *a, **k: voice,
        wake="real",
        wake_dir=folder,
    )

    assert len(turns) == 3
    assert all(turn["wake"] == "real" and turn["phrase"] == WAKE_PHRASE for turn in turns)
    assert all(turn["voice"] == "kokoro-pt-pf_dora-direct" for turn in turns)


def test_a_microwakeword_run_writes_format_sliding_window_and_commercial_packages(tmp_path):
    folder, digests = _microwakeword_folder(tmp_path / "wake")
    result = tmp_path / "m4-run.json"

    document = measure.run(
        [_real_turn(voice="kokoro-pt-pf_dora-direct")],
        1,
        ["--stt", "parakeet-v3-int8", "--tts", "kokoro-pt-pf_dora-direct"],
        result,
        wake="real",
        wake_dir=folder,
        runner=_logs([(0, _local_log())]),
    )

    assert document["wake_model"] == {
        "format": "microwakeword-tflite/1",
        "sha256": digests,
        "threshold": 0.85,
        "sliding_window_size": 5,
        "patience": 2,
        "warmup_blocks": 3,
    }
    packages = document["run"]["packages"]
    assert "pymicro-wakeword" in packages
    assert "pymicro-features" in packages
    assert "openwakeword" not in packages
    assert "kokoro-onnx" not in packages
    assert "onnxruntime" in packages


def test_run_packages_adds_pymicro_packages_for_microwakeword_and_rejects_unknown_format():
    commercial = measure.run_packages(
        "parakeet-v3-int8",
        "kokoro-pt-pf_dora-direct",
        wake="real",
        wake_format="microwakeword-tflite/1",
    )

    assert "pymicro-wakeword" in commercial
    assert "pymicro-features" in commercial
    assert "openwakeword" not in commercial
    assert len(commercial) == len(set(commercial))

    with pytest.raises(ValueError, match="unknown wake manifest format"):
        measure.run_packages(
            "parakeet-v3-int8",
            "kokoro-pt-pf_dora-direct",
            wake="real",
            wake_format="unknown/1",
        )


def test_the_wake_commercial_extra_holds_pymicro_wakeword_without_openwakeword():
    with open(ROOT / "pyproject.toml", "rb") as handle:
        extras = tomllib.load(handle)["project"]["optional-dependencies"]

    assert extras["wake-commercial"] == ["pymicro-wakeword==2.5.0"]
    assert not any(dep.startswith("pymicro") for dep in extras["pipeline"])
