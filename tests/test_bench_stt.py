import itertools
import json
import struct
import subprocess
import sys
import types
import wave
from pathlib import Path

import numpy
import pytest

from hybrid_voice_kit.bench import stt
from hybrid_voice_kit.bench.fleurs import write_manifest, write_pcm16_wav

HEAVY_MODULES = (
    "ctranslate2",
    "datasets",
    "faster_whisper",
    "kokoro_onnx",
    "librosa",
    "onnxruntime",
    "pandas",
    "piper",
    "pyarrow",
    "sherpa_onnx",
    "soundfile",
    "torch",
    "transformers",
)

SUMMARY_FIELDS = {
    "n",
    "scored",
    "failures",
    "wer",
    "cer",
    "rtf_mean",
    "rtf_p50",
    "rtf_p95",
    "first_latency_s",
    "load_s",
    "peak_rss_mb",
    "threads",
}

RUN_FIELDS = {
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


class FakeClock:
    """A monotonic clock driven by a scripted list or by 0, 1, 2, ..."""

    def __init__(self, values=None):
        self._ticks = iter(values) if values is not None else itertools.count()

    def __call__(self):
        return next(self._ticks)


def _row(utterance_id, text, duration_s):
    return {
        "id": utterance_id,
        "audio": f"/data/audio/{utterance_id}.wav",
        "text": text,
        "duration_s": duration_s,
        "sample_rate": 16000,
    }


def _stub_loader(hypotheses):
    def transcribe(path):
        return hypotheses[path]

    return lambda: transcribe


def test_summary_has_the_exact_wer_cer_and_rtf():
    rows = [
        _row("1", "O gato subiu.", 2.0),
        _row("2", "Bom dia.", 0.5),
        _row("3", "Tudo bem.", 1.0),
        _row("4", "Até logo hoje.", 2.0),
    ]
    hypotheses = {
        "/data/audio/1.wav": "o gato subiu",
        "/data/audio/2.wav": "boa dia",
        "/data/audio/3.wav": "tudo bem",
        "/data/audio/4.wav": "até logo hoje",
    }
    clock = FakeClock(
        [0.0, 0.5, 10.0, 12.0, 20.0, 20.1, 30.0, 30.4, 40.0, 40.6]
    )

    result = stt.run("stub", rows, load=_stub_loader(hypotheses), clock=clock)

    summary = result["summary"]
    assert result["backend"] == "stub"
    assert summary["n"] == 4
    assert summary["scored"] == 4
    assert summary["failures"] == 0
    assert summary["wer"] == 0.1
    assert summary["cer"] == pytest.approx(0.025)
    assert summary["rtf_mean"] == 0.3
    assert summary["rtf_p50"] == 0.3
    assert summary["rtf_p95"] == pytest.approx(0.39)
    assert summary["first_latency_s"] == 2.0
    assert summary["load_s"] == 0.5
    assert summary["threads"] == 1
    assert summary["peak_rss_mb"] > 0
    assert result["utterances"] == [
        {
            "id": "1",
            "audio_s": 2.0,
            "decode_s": 2.0,
            "rtf": 1.0,
            "reference": "O gato subiu.",
            "hypothesis": "o gato subiu",
        },
        {
            "id": "2",
            "audio_s": 0.5,
            "decode_s": 0.1,
            "rtf": 0.2,
            "reference": "Bom dia.",
            "hypothesis": "boa dia",
        },
        {
            "id": "3",
            "audio_s": 1.0,
            "decode_s": 0.4,
            "rtf": 0.4,
            "reference": "Tudo bem.",
            "hypothesis": "tudo bem",
        },
        {
            "id": "4",
            "audio_s": 2.0,
            "decode_s": 0.6,
            "rtf": 0.3,
            "reference": "Até logo hoje.",
            "hypothesis": "até logo hoje",
        },
    ]


def test_the_first_utterance_is_kept_apart_from_the_rtf():
    rows = [
        _row("1", "O gato subiu.", 1.0),
        _row("2", "Bom dia.", 1.0),
        _row("3", "Tudo bem.", 1.0),
    ]
    hypotheses = {
        "/data/audio/1.wav": "o gato subiu",
        "/data/audio/2.wav": "bom dia",
        "/data/audio/3.wav": "tudo bem",
    }
    clock = FakeClock([0.0, 1.0, 2.0, 12.0, 20.0, 20.2, 30.0, 30.4])

    summary = stt.run(
        "stub", rows, load=_stub_loader(hypotheses), clock=clock
    )["summary"]

    assert summary["scored"] == 3
    assert summary["wer"] == 0.0
    assert summary["first_latency_s"] == 10.0
    assert summary["rtf_mean"] == 0.3
    assert summary["rtf_p50"] == 0.3
    assert summary["rtf_p95"] == pytest.approx(0.39)


def test_a_single_utterance_has_a_first_latency_and_no_rtf():
    rows = [_row("1", "O gato subiu.", 2.0)]
    clock = FakeClock([0.0, 0.5, 10.0, 11.0])

    summary = stt.run(
        "stub",
        rows,
        load=_stub_loader({"/data/audio/1.wav": "o gato subiu"}),
        clock=clock,
    )["summary"]

    assert summary["scored"] == 1
    assert summary["wer"] == 0.0
    assert summary["first_latency_s"] == 1.0
    assert summary["rtf_mean"] is None
    assert summary["rtf_p50"] is None
    assert summary["rtf_p95"] is None


def test_a_failed_utterance_is_counted_and_the_run_goes_on():
    rows = [
        _row("1", "O gato subiu.", 1.0),
        _row("2", "Bom dia.", 1.0),
        _row("3", "Tudo bem.", 1.0),
    ]

    def transcribe(path):
        if path.endswith("2.wav"):
            raise RuntimeError("boom")
        return "o gato subiu" if path.endswith("1.wav") else ""

    result = stt.run("stub", rows, load=lambda: transcribe, clock=FakeClock())

    summary = result["summary"]
    assert summary["n"] == 3
    assert summary["scored"] == 2
    assert summary["failures"] == 1
    assert summary["wer"] == 0.4
    assert result["utterances"][1] == {
        "id": "2",
        "audio_s": 1.0,
        "decode_s": 1.0,
        "error": "RuntimeError: boom",
    }
    assert [record["id"] for record in result["utterances"]] == ["1", "2", "3"]


def test_a_non_positive_duration_is_a_failure_and_the_run_goes_on():
    rows = [
        _row("1", "O gato subiu.", 0.0),
        _row("2", "Bom dia.", 1.0),
    ]
    hypotheses = {"/data/audio/1.wav": "o gato subiu", "/data/audio/2.wav": "bom dia"}

    result = stt.run("stub", rows, load=_stub_loader(hypotheses), clock=FakeClock())

    summary = result["summary"]
    assert summary["n"] == 2
    assert summary["scored"] == 1
    assert summary["failures"] == 1
    assert summary["wer"] == 0.0
    assert result["utterances"][0] == {
        "id": "1",
        "audio_s": 0.0,
        "decode_s": 1.0,
        "error": "ValueError: duration_s must be positive, got 0.0",
    }
    assert result["utterances"][1]["hypothesis"] == "bom dia"


def test_the_result_json_has_every_summary_field_and_the_run_record(tmp_path):
    rows = [_row("1", "O gato subiu.", 1.0)]
    result = stt.run(
        "whisper-small-ct2",
        rows,
        load=_stub_loader({"/data/audio/1.wav": "o gato subiu"}),
        clock=FakeClock(),
    )
    out = tmp_path / "results" / "stt-whisper-small-ct2.json"

    stt.write_result(out, result)

    written = json.loads(out.read_text(encoding="utf-8"))
    assert written == result
    assert set(written) == {"backend", "summary", "utterances", "run"}
    assert set(written["summary"]) == SUMMARY_FIELDS
    assert set(written["run"]) == RUN_FIELDS
    assert set(written["run"]["packages"]) == {"faster-whisper", "ctranslate2"}


def test_an_empty_run_has_no_scores():
    result = stt.run("stub", [], load=_stub_loader({}), clock=FakeClock())

    summary = result["summary"]
    assert summary["n"] == 0
    assert summary["scored"] == 0
    assert summary["failures"] == 0
    assert summary["wer"] is None
    assert summary["cer"] is None
    assert summary["rtf_mean"] is None
    assert summary["rtf_p50"] is None
    assert summary["rtf_p95"] is None
    assert summary["first_latency_s"] is None


def test_limit_takes_the_first_rows():
    rows = [_row(str(number), "texto", 1.0) for number in range(3)]
    seen = []

    def transcribe(path):
        seen.append(path)
        return "texto"

    result = stt.run("stub", rows, limit=2, load=lambda: transcribe, clock=FakeClock())

    assert result["summary"]["n"] == 2
    assert seen == [rows[0]["audio"], rows[1]["audio"]]


def test_bad_threads_and_limit_are_rejected():
    with pytest.raises(ValueError, match="threads"):
        stt.run("stub", [], threads=0, load=_stub_loader({}), clock=FakeClock())
    with pytest.raises(ValueError, match="limit"):
        stt.run("stub", [], limit=-1, load=_stub_loader({}), clock=FakeClock())


def test_the_registry_has_the_three_confirmed_stt_ids():
    assert set(stt.BACKENDS) == {
        "parakeet-v3-int8",
        "whisper-small-ct2",
        "whisper-small-int8",
    }
    assert set(stt.BACKEND_PACKAGES) == set(stt.BACKENDS)
    assert all(callable(loader) for loader in stt.BACKENDS.values())


def test_unknown_backend_lists_every_valid_id():
    with pytest.raises(ValueError) as error:
        stt.load_backend("no-such-backend")

    message = str(error.value)
    for backend_id in ("parakeet-v3-int8", "whisper-small-ct2", "whisper-small-int8"):
        assert backend_id in message


class FakeStream:
    def __init__(self, text, calls):
        self._text = text
        self._calls = calls
        self.accepted = None
        self.result = None

    def accept_waveform(self, sample_rate, samples):
        self.accepted = (sample_rate, samples.tolist())
        self._calls["accept_waveform"] = self.accepted

    def decode(self):
        if self.accepted is None:
            raise AssertionError("decode_stream was called before accept_waveform")
        self.result = type("Result", (), {"text": self._text})()


def _install_fake_sherpa_onnx(monkeypatch, text="bom dia"):
    """A fake ``sherpa_onnx`` that records ``from_whisper`` and the waveform it gets.

    A stream decodes its stub text only after ``accept_waveform``.
    """
    calls = {}
    module = types.ModuleType("sherpa_onnx")

    def from_whisper(**kwargs):
        calls["from_whisper"] = kwargs

        class Recognizer:
            def create_stream(self):
                return FakeStream(text, calls)

            def decode_stream(self, stream):
                stream.decode()

        return Recognizer()

    module.OfflineRecognizer = types.SimpleNamespace(from_whisper=from_whisper)
    monkeypatch.setitem(sys.modules, "sherpa_onnx", module)
    return calls


def test_whisper_small_int8_loads_portuguese_on_the_cpu(tmp_path, monkeypatch):
    calls = _install_fake_sherpa_onnx(monkeypatch)
    for name in stt.BACKEND_FILES["whisper-small-int8"]:
        (tmp_path / name).write_bytes(b"")
    audio = tmp_path / "a.wav"
    write_pcm16_wav(audio, struct.pack("<3h", 0, 16384, -32768))

    transcribe = stt.load_backend("whisper-small-int8", threads=2, model_dir=tmp_path)

    assert calls["from_whisper"] == {
        "encoder": str(tmp_path / "small-encoder.int8.onnx"),
        "decoder": str(tmp_path / "small-decoder.int8.onnx"),
        "tokens": str(tmp_path / "small-tokens.txt"),
        "language": "pt",
        "task": "transcribe",
        "num_threads": 2,
        "provider": "cpu",
    }
    assert transcribe(audio) == "bom dia"
    assert calls["accept_waveform"] == (16000, [0.0, 0.5, -1.0])


def test_whisper_small_int8_names_the_file_that_is_missing(tmp_path):
    for name in stt.BACKEND_FILES["whisper-small-int8"][1:]:
        (tmp_path / name).write_bytes(b"")

    with pytest.raises(FileNotFoundError, match="small-encoder.int8.onnx"):
        stt.load_backend("whisper-small-int8", model_dir=tmp_path)


def _install_fake_faster_whisper(monkeypatch):
    """A fake ``faster_whisper`` that fails on a path the way PyAV 19 does.

    ``WhisperModel.transcribe`` records its arguments and returns two segments.
    For any input that is not an ``np.ndarray`` it raises the error that
    faster-whisper 1.2.1 raises on PyAV 19, where ``av.open`` no longer takes
    ``metadata_errors``.
    """
    calls = {}
    module = types.ModuleType("faster_whisper")

    class WhisperModel:
        def __init__(self, model_size_or_path, **kwargs):
            calls["WhisperModel"] = (model_size_or_path, kwargs)

        def transcribe(self, audio, **kwargs):
            if not isinstance(audio, numpy.ndarray):
                raise TypeError("open() got an unexpected keyword argument 'metadata_errors'")
            calls["transcribe"] = (audio.dtype.name, audio.tolist(), kwargs)
            segments = [types.SimpleNamespace(text=" bom "), types.SimpleNamespace(text="dia ")]
            return segments, types.SimpleNamespace(language="pt")

    module.WhisperModel = WhisperModel
    monkeypatch.setitem(sys.modules, "faster_whisper", module)
    return calls


def test_whisper_small_ct2_gets_the_samples_not_the_path(tmp_path, monkeypatch):
    calls = _install_fake_faster_whisper(monkeypatch)
    for name in stt.BACKEND_FILES["whisper-small-ct2"]:
        (tmp_path / name).write_bytes(b"")
    audio = tmp_path / "a.wav"
    write_pcm16_wav(audio, struct.pack("<3h", 0, 16384, -32768))

    transcribe = stt.load_backend("whisper-small-ct2", threads=2, model_dir=tmp_path)

    assert calls["WhisperModel"] == (
        str(tmp_path),
        {
            "device": "cpu",
            "compute_type": "int8",
            "cpu_threads": 2,
            "local_files_only": True,
        },
    )
    assert transcribe(audio) == "bom dia"
    assert calls["transcribe"] == ("float32", [0.0, 0.5, -1.0], {"language": "pt"})


def test_read_wav_float32_gives_samples_between_minus_one_and_one(tmp_path):
    path = tmp_path / "a.wav"
    write_pcm16_wav(path, struct.pack("<3h", 0, 16384, -32768))

    samples, sample_rate = stt._read_wav_float32(path)

    assert sample_rate == 16000
    assert samples.dtype.name == "float32"
    assert samples.tolist() == [0.0, 0.5, -1.0]


@pytest.mark.parametrize("channels,sampwidth", [(2, 2), (1, 1)])
def test_read_wav_float32_rejects_audio_outside_the_contract(tmp_path, channels, sampwidth):
    path = tmp_path / "a.wav"
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(channels)
        handle.setsampwidth(sampwidth)
        handle.setframerate(16000)
        handle.writeframes(b"\x00\x00" * channels)

    with pytest.raises(ValueError, match="mono 16-bit"):
        stt._read_wav_float32(path)


def test_read_wav_float32_rejects_a_sample_rate_other_than_16_khz(tmp_path):
    path = tmp_path / "a.wav"
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(8000)
        handle.writeframes(b"\x00\x00" * 4)

    with pytest.raises(ValueError, match="16000 Hz, got 8000 Hz"):
        stt._read_wav_float32(path)


@pytest.mark.parametrize("backend_id", sorted(stt.BACKEND_FILES))
def test_the_loaders_reject_a_missing_model_dir(tmp_path, backend_id):
    with pytest.raises(FileNotFoundError, match="model directory not found"):
        stt.load_backend(backend_id, model_dir=tmp_path / "absent")


@pytest.mark.parametrize("backend_id", sorted(stt.BACKEND_FILES))
def test_the_loaders_reject_a_missing_model_file(tmp_path, backend_id):
    for name in stt.BACKEND_FILES[backend_id][1:]:
        (tmp_path / name).write_bytes(b"")
    missing = stt.BACKEND_FILES[backend_id][0]

    with pytest.raises(FileNotFoundError, match=missing):
        stt.load_backend(backend_id, model_dir=tmp_path)


def test_main_writes_the_result_through_the_cli(monkeypatch, tmp_path, capsys):
    def loader(model_dir, threads):
        assert isinstance(model_dir, Path)
        assert threads == 2
        return lambda path: "o gato subiu"

    monkeypatch.setitem(stt.BACKENDS, "stub-stt", loader)
    manifest = tmp_path / "manifest.jsonl"
    write_manifest(manifest, [_row("1", "O gato subiu.", 1.0)])
    out = tmp_path / "stt-stub-stt.json"

    stt.main(
        [
            "--backend",
            "stub-stt",
            "--manifest",
            str(manifest),
            "--out",
            str(out),
            "--threads",
            "2",
        ]
    )

    written = json.loads(out.read_text(encoding="utf-8"))
    assert written["backend"] == "stub-stt"
    assert written["summary"]["wer"] == 0.0
    assert written["summary"]["threads"] == 2
    assert "wrote" in capsys.readouterr().out


def test_importing_bench_stt_loads_no_heavy_library():
    code = (
        "import sys\n"
        "import hybrid_voice_kit.bench.stt\n"
        f"heavy = [name for name in {HEAVY_MODULES!r} if name in sys.modules]\n"
        "print(','.join(heavy))\n"
    )

    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )

    assert result.stdout.strip() == ""
