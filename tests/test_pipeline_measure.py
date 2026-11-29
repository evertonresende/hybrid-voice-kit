"""Tests of the M4 measurement, with a stub voice and a stub CLI (T23a).

No model runs here: the voice is a stub, the CLI is replaced by a recorder that
returns a canned log, and the three request texts are generic pt-BR phrases. The
audio is synthetic, never a recording of a person.
"""

import json
import subprocess
import sys
import tomllib
from pathlib import Path

import numpy as np
import pytest

from hybrid_voice_kit.pipeline import audio_io, measure

ROOT = Path(__file__).resolve().parents[1]

HEAVY_MODULES = (
    "ctranslate2",
    "faster_whisper",
    "kokoro_onnx",
    "onnxruntime",
    "openwakeword",
    "piper",
    "sherpa_onnx",
    "silero_vad",
    "torch",
    "transformers",
)


class StubVoice:
    """A voice that returns ``seconds`` of a constant at ``sample_rate``."""

    def __init__(self, sample_rate=24000, seconds=1.0, level=0.5):
        self.sample_rate = sample_rate
        self.samples = round(sample_rate * seconds)
        self.level = level

    def synthesize(self, text):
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


def _turns(out_dir):
    return measure.make_turns(
        "kokoro-pt-pf_dora", out_dir, load=lambda *a, **k: StubVoice()
    )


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


def test_run_refuses_to_override_the_backends_or_the_wake_flag(tmp_path):
    turns = [{"turn": 1, "text": "a", "expected_route": "local", "path": "t1.wav"}]

    for flag in ("--backends", "--wake"):
        with pytest.raises(ValueError, match=flag):
            measure.run(turns, 1, [flag, "x"], tmp_path / "m4-run.json", runner=_logs([]))


def test_run_refuses_zero_repetitions(tmp_path):
    with pytest.raises(ValueError, match="reps"):
        measure.run([], 0, [], tmp_path / "m4-run.json", runner=_logs([]))


def test_run_stops_when_the_cli_fails(tmp_path):
    turns = [{"turn": 1, "text": "a", "expected_route": "local", "path": "t1.wav"}]
    runner = _logs([(3, "python -m hybrid_voice_kit.pipeline: boom\n")])

    with pytest.raises(RuntimeError, match="exited 3"):
        measure.run(turns, 1, ["--stt", "x"], tmp_path / "m4-run.json", runner=runner)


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


def test_run_packages_names_the_backends_and_the_decision_stack():
    packages = measure.run_packages("parakeet-v3-int8", "kokoro-pt-pf_dora")

    assert "sherpa-onnx" in packages
    assert "onnxruntime" in packages
    assert "kokoro-onnx" in packages
    assert "silero-vad" in packages
    assert len(packages) == len(set(packages))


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
