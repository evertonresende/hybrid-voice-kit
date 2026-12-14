import itertools
import json
import subprocess
import sys
import types
from pathlib import Path

import pytest

from hybrid_voice_kit.bench import tts
from hybrid_voice_kit.bench.fleurs import write_manifest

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

SYNTH_FIELDS = {
    "n",
    "synthesized",
    "failures",
    "audio_s",
    "synth_s",
    "rtf_mean",
    "rtf_p50",
    "rtf_p95",
    "time_to_first_audio_s",
    "load_s",
    "peak_rss_mb",
    "threads",
}

SCORE_FIELDS = {
    "n",
    "scored",
    "failures",
    "wer",
    "cer",
    "floor_wer",
    "floor_cer",
    "load_s",
    "peak_rss_mb",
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


def _row(utterance_id, text):
    return {
        "id": utterance_id,
        "audio": f"/data/audio/{utterance_id}.wav",
        "text": text,
        "duration_s": 1.0,
        "sample_rate": 16000,
    }


def _tone(text):
    """A stub tone whose length follows the text, at 1000 Hz for exact numbers."""
    return [0.1] * len(text), 1000


def _stub_loader():
    return tts.Voice(synthesize=_tone)


def _synth_document(tmp_path, rows=None):
    rows = rows or [_row("1", "bom dia"), _row("2", "tudo bem"), _row("3", "até logo")]
    clock = FakeClock([0.0, 0.5, 10.0, 10.007, 20.0, 20.016, 30.0, 30.016])
    return tts.synth(
        "stub", rows, tmp_path / "audio", load=_stub_loader, clock=clock
    )


def test_synth_has_the_exact_speed_memory_and_audio_numbers(tmp_path):
    document = _synth_document(tmp_path)

    summary = document["synth"]
    assert document["voice"] == "stub"
    assert summary["n"] == 3
    assert summary["synthesized"] == 3
    assert summary["failures"] == 0
    assert summary["audio_s"] == 0.023
    assert summary["synth_s"] == 0.039
    assert summary["rtf_mean"] == pytest.approx(1.666667)
    assert summary["rtf_p50"] == 2.0
    assert summary["rtf_p95"] == 2.0
    assert summary["time_to_first_audio_s"] is None
    assert summary["load_s"] == 0.5
    assert summary["peak_rss_mb"] > 0
    assert [record["id"] for record in document["utterances"]] == ["1", "2", "3"]
    assert document["utterances"][0]["audio_s"] == pytest.approx(0.007)
    assert document["utterances"][1]["rtf"] == 2.0
    assert (tmp_path / "audio" / "1.wav").is_file()


def test_a_streaming_voice_reports_the_time_to_the_first_audio(tmp_path):
    def stream(_text):
        yield [0.1], 1000
        yield [0.1, 0.1], 1000

    def loader():
        return tts.Voice(synthesize=_tone, stream=stream)

    clock = FakeClock([0.0, 0.5, 10.0, 10.001, 10.003])

    document = tts.synth(
        "stub",
        [_row("1", "abc")],
        tmp_path / "audio",
        load=loader,
        clock=clock,
    )

    summary = document["synth"]
    assert summary["synthesized"] == 1
    assert summary["audio_s"] == pytest.approx(0.003)
    assert summary["time_to_first_audio_s"] == pytest.approx(0.001)
    assert summary["rtf_mean"] == pytest.approx(1.0)


def test_a_failed_text_is_counted_and_the_run_goes_on(tmp_path):
    def synthesize(text):
        if text == "tudo bem":
            raise RuntimeError("boom")
        return _tone(text)

    clock = FakeClock()
    rows = [_row("1", "bom dia"), _row("2", "tudo bem"), _row("3", "até logo")]

    document = tts.synth(
        "stub", rows, tmp_path / "audio", load=lambda: tts.Voice(synthesize), clock=clock
    )

    summary = document["synth"]
    assert summary["n"] == 3
    assert summary["synthesized"] == 2
    assert summary["failures"] == 1
    assert document["utterances"][1] == {
        "id": "2",
        "reference": "tudo bem",
        "error": "RuntimeError: boom",
    }
    assert not (tmp_path / "audio" / "2.wav").exists()


def test_a_voice_that_returns_no_audio_is_a_failure(tmp_path):
    def synthesize(text):
        return [], 1000

    document = tts.synth(
        "stub",
        [_row("1", "bom dia")],
        tmp_path / "audio",
        load=lambda: tts.Voice(synthesize),
        clock=FakeClock(),
    )

    assert document["synth"]["failures"] == 1
    assert document["utterances"][0]["error"] == (
        "ValueError: the voice returned no audio"
    )


def test_score_gives_the_round_trip_wer_cer_and_the_floor(tmp_path):
    rows = [_row("1", "bom dia"), _row("2", "tudo bem"), _row("3", "até logo")]
    document = _synth_document(tmp_path, rows)
    audio_dir = tmp_path / "audio"
    round_trip = {"1": "bom dia", "2": "tudo bom", "3": "até logo"}
    floor = {"1": "bom dia", "2": "tudo bem", "3": "até logo"}

    def transcribe(path):
        path = Path(path)
        name = path.stem
        return round_trip[name] if path.parent == audio_dir else floor[name]

    clock = FakeClock([0.0, 2.0, 10.0, 10.5, 20.0, 20.5, 30.0, 30.5])

    result = tts.score(
        document,
        rows,
        audio_dir,
        load=lambda: transcribe,
        clock=clock,
    )

    summary = result["score"]
    assert summary["n"] == 3
    assert summary["scored"] == 3
    assert summary["failures"] == 0
    assert summary["wer"] == pytest.approx(0.166667)
    assert summary["cer"] == pytest.approx(0.043478)
    assert summary["floor_wer"] == 0.0
    assert summary["floor_cer"] == 0.0
    assert summary["load_s"] == 2.0
    assert summary["peak_rss_mb"] > 0
    assert result["utterances"][1]["hypothesis"] == "tudo bom"
    assert result["utterances"][1]["floor_hypothesis"] == "tudo bem"
    assert result["utterances"][1]["asr_s"] == 0.5


def test_a_failed_transcription_is_counted_and_the_run_goes_on(tmp_path):
    rows = [_row("1", "bom dia"), _row("2", "tudo bem")]
    document = _synth_document(tmp_path, rows)
    audio_dir = tmp_path / "audio"

    def transcribe(path):
        if Path(path).stem == "2":
            raise RuntimeError("boom")
        return "bom dia"

    result = tts.score(
        document, rows, audio_dir, load=lambda: transcribe, clock=FakeClock()
    )

    summary = result["score"]
    assert summary["n"] == 2
    assert summary["scored"] == 1
    assert summary["failures"] == 1
    assert result["utterances"][1]["score_error"] == "RuntimeError: boom"


def test_the_result_json_has_every_field_and_the_run_record(tmp_path):
    rows = [_row("1", "bom dia")]
    document = tts.synth(
        "piper-pt-cadu",
        rows,
        tmp_path / "audio",
        load=_stub_loader,
        clock=FakeClock(),
    )

    out = tmp_path / "results" / "tts-piper-pt-cadu.json"
    tts.write_result(out, document)

    written = json.loads(out.read_text(encoding="utf-8"))
    assert written == document
    assert set(written) == {
        "voice",
        "synth",
        "score",
        "utterances",
        "run",
        "score_run",
    }
    assert set(written["synth"]) == SYNTH_FIELDS
    assert written["score"] is None
    assert written["score_run"] is None
    assert set(written["run"]) == RUN_FIELDS
    assert set(written["run"]["packages"]) == {"piper-tts", "onnxruntime"}


def test_a_scored_document_carries_both_run_records(tmp_path):
    rows = [_row("1", "bom dia")]
    document = _synth_document(tmp_path, rows)
    audio_dir = tmp_path / "audio"

    result = tts.score(
        document,
        rows,
        audio_dir,
        load=lambda: (lambda path: "bom dia"),
        clock=FakeClock(),
    )

    assert set(result["score"]) == SCORE_FIELDS
    assert set(result["score_run"]) == RUN_FIELDS
    assert set(result["score_run"]["packages"]) == {"transformers", "torch"}
    assert result["run"]["packages"] == {}


def test_an_empty_synth_run_has_no_speed_numbers(tmp_path):
    document = tts.synth(
        "stub", [], tmp_path / "audio", load=_stub_loader, clock=FakeClock()
    )

    summary = document["synth"]
    assert summary["n"] == 0
    assert summary["synthesized"] == 0
    assert summary["audio_s"] is None
    assert summary["rtf_mean"] is None
    assert summary["rtf_p50"] is None
    assert summary["rtf_p95"] is None
    assert summary["time_to_first_audio_s"] is None


def test_limit_takes_the_first_rows(tmp_path):
    rows = [_row(str(number), "texto") for number in range(3)]

    document = tts.synth(
        "stub",
        rows,
        tmp_path / "audio",
        limit=2,
        load=_stub_loader,
        clock=FakeClock(),
    )

    assert document["synth"]["n"] == 2


def test_bad_limit_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="limit"):
        tts.synth("stub", [], tmp_path, limit=-1, load=_stub_loader, clock=FakeClock())


def test_the_registry_has_the_confirmed_voices():
    assert set(tts.VOICES) == {
        "kokoro-pt-pf_dora",
        "kokoro-pt-pm_alex",
        "kokoro-pt-pf_dora-direct",
        "kokoro-pt-pm_alex-direct",
        "piper-pt-faber",
        "piper-pt-cadu",
        "piper-pt-cadu-direct",
    }
    assert set(tts.BACKEND_FILES) == set(tts.VOICES)
    assert set(tts.BACKEND_PACKAGES) == set(tts.VOICES)
    for direct_id in (
        "kokoro-pt-pf_dora-direct",
        "kokoro-pt-pm_alex-direct",
        "piper-pt-cadu-direct",
    ):
        assert tts.BACKEND_PACKAGES[direct_id] == ("onnxruntime",)


def test_unknown_voice_lists_the_valid_ids():
    with pytest.raises(ValueError, match="piper-pt-faber"):
        tts.load_voice("no-such-voice")


@pytest.mark.parametrize("voice_id", sorted(tts.BACKEND_FILES))
def test_the_loaders_reject_a_missing_model_dir(tmp_path, voice_id):
    with pytest.raises(FileNotFoundError, match="model directory not found"):
        tts.load_voice(voice_id, model_dir=tmp_path / "absent")


@pytest.mark.parametrize("voice_id", sorted(tts.BACKEND_FILES))
def test_the_loaders_reject_a_missing_model_file(tmp_path, voice_id):
    for name in tts.BACKEND_FILES[voice_id][1:]:
        (tmp_path / name).write_bytes(b"")
    missing = tts.BACKEND_FILES[voice_id][0]

    with pytest.raises(FileNotFoundError, match=missing):
        tts.load_voice(voice_id, model_dir=tmp_path)


def test_the_reference_asr_rejects_a_missing_model_dir(tmp_path):
    with pytest.raises(FileNotFoundError, match="model directory not found"):
        tts.load_asr(tmp_path / "absent")


def test_main_synth_writes_the_result_through_the_cli(monkeypatch, tmp_path, capsys):
    def loader(voice_id, model_dir, threads):
        assert voice_id == "stub-voice"
        assert isinstance(model_dir, Path)
        assert threads == 3
        return tts.Voice(synthesize=_tone)

    monkeypatch.setitem(tts.VOICES, "stub-voice", loader)
    manifest = tmp_path / "manifest.jsonl"
    write_manifest(manifest, [_row("1", "bom dia")])
    result_path = tmp_path / "tts-stub-voice.json"

    tts.main(
        [
            "synth",
            "--voice",
            "stub-voice",
            "--manifest",
            str(manifest),
            "--out",
            str(tmp_path / "audio"),
            "--result",
            str(result_path),
            "--model-dir",
            str(tmp_path),
            "--threads",
            "3",
        ]
    )

    written = json.loads(result_path.read_text(encoding="utf-8"))
    assert written["voice"] == "stub-voice"
    assert written["synth"]["synthesized"] == 1
    assert written["synth"]["threads"] == 3
    assert written["score"] is None
    assert "wrote" in capsys.readouterr().out


def test_main_score_updates_the_result_through_the_cli(monkeypatch, tmp_path, capsys):
    rows = [_row("1", "bom dia")]
    manifest = tmp_path / "manifest.jsonl"
    write_manifest(manifest, rows)
    result_path = tmp_path / "tts-stub-voice.json"
    document = tts.synth(
        "stub",
        rows,
        tmp_path / "audio",
        load=_stub_loader,
        clock=FakeClock(),
    )
    tts.write_result(result_path, document)

    monkeypatch.setattr(
        tts, "load_asr", lambda model_dir, *, device: (lambda path: "bom dia")
    )

    tts.main(
        [
            "score",
            "--manifest",
            str(manifest),
            "--audio-dir",
            str(tmp_path / "audio"),
            "--result",
            str(result_path),
        ]
    )

    written = json.loads(result_path.read_text(encoding="utf-8"))
    assert written["score"]["scored"] == 1
    assert written["score"]["wer"] == 0.0
    assert written["score"]["floor_wer"] == 0.0
    assert written["utterances"][0]["hypothesis"] == "bom dia"
    assert "wrote" in capsys.readouterr().out


def test_importing_bench_tts_loads_no_heavy_library():
    code = (
        "import sys\n"
        "import hybrid_voice_kit.bench.tts\n"
        f"heavy = [name for name in {HEAVY_MODULES!r} if name in sys.modules]\n"
        "print(','.join(heavy))\n"
    )

    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )

    assert result.stdout.strip() == ""


def test_the_synth_summary_records_the_thread_count(tmp_path):
    document = tts.synth(
        "stub",
        [_row("1", "bom dia")],
        tmp_path / "audio",
        threads=2,
        load=_stub_loader,
        clock=FakeClock(),
    )

    assert document["synth"]["threads"] == 2


def test_bad_threads_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="threads"):
        tts.synth("stub", [], tmp_path, threads=0, load=_stub_loader, clock=FakeClock())


@pytest.mark.parametrize("sample_rate", [24_000, 22_050])
def test_a_synthesized_wav_outside_16_khz_reaches_the_asr_at_16_khz(
    tmp_path, sample_rate
):
    """Kokoro writes 24 kHz and the Piper voices 22.05 kHz, the ASR wants 16 kHz."""
    seen = []
    samples = [0.0, 0.5, -0.5, 0.25] * (sample_rate // 4)

    def transcribe(path):
        read, rate = tts._read_wav(path)
        assert rate == sample_rate
        seen.append((len(read), rate))
        resampled = tts.resample_to_16k(read, rate)
        assert len(resampled) == pytest.approx(
            len(read) * tts.ASR_SAMPLE_RATE / sample_rate, rel=1e-3
        )
        return "bom dia"

    path = tmp_path / f"a-{sample_rate}.wav"
    tts._write_wav(path, samples, sample_rate)

    assert tts.ASR_SAMPLE_RATE == 16_000
    assert transcribe(path) == "bom dia"
    assert seen == [(len(samples), sample_rate)]


def test_resample_to_16k_keeps_the_duration_and_the_signal_shape():
    import numpy

    sample_rate = 24_000
    tone = numpy.sin(2 * numpy.pi * 440 * numpy.arange(sample_rate) / sample_rate)

    resampled = tts.resample_to_16k(tone.astype("float32"), sample_rate)

    assert resampled.dtype.name == "float32"
    assert resampled.size == tts.ASR_SAMPLE_RATE
    assert numpy.max(numpy.abs(resampled)) == pytest.approx(1.0, rel=1e-3)


def test_resample_to_16k_returns_the_samples_unchanged_at_16_khz():
    samples = [0.0, 0.5, -1.0]

    resampled = tts.resample_to_16k(samples, 16_000)

    assert resampled.tolist() == samples


def test_resample_to_16k_rejects_a_non_positive_rate():
    with pytest.raises(ValueError, match="sample_rate"):
        tts.resample_to_16k([0.0, 0.5], 0)


def test_the_asr_files_include_the_generation_config():
    """Whisper keeps the language and task maps in generation_config.json."""
    assert "generation_config.json" in tts.ASR_FILES


def test_the_asr_files_include_the_tokenizer_config():
    """Without tokenizer_config.json the tokenizer has one special id, so a language or task token decodes as text."""
    assert "tokenizer_config.json" in tts.ASR_FILES


def test_a_re_run_drops_the_score_fields_of_the_earlier_run(tmp_path):
    rows = [_row("1", "bom dia")]
    document = _synth_document(tmp_path, rows)
    audio_dir = tmp_path / "audio"
    first = tts.score(
        document,
        rows,
        audio_dir,
        load=lambda: (lambda path: "bom dia"),
        clock=FakeClock(),
    )
    assert "hypothesis" in first["utterances"][0]

    def failing_transcribe(path):
        raise RuntimeError("boom")

    second = tts.score(
        first,
        rows,
        audio_dir,
        load=lambda: failing_transcribe,
        clock=FakeClock(),
    )

    record = second["utterances"][0]
    assert record["score_error"] == "RuntimeError: boom"
    assert "hypothesis" not in record
    assert "floor_hypothesis" not in record
    assert "asr_s" not in record
    assert second["score"]["scored"] == 0
    assert second["score"]["failures"] == 1
    assert second["score"]["wer"] is None


def test_limit_bounds_the_scored_rows_without_dropping_the_synth_rows(tmp_path):
    rows = [_row("1", "bom dia"), _row("2", "tudo bem"), _row("3", "até logo")]
    document = _synth_document(tmp_path, rows)
    audio_dir = tmp_path / "audio"

    result = tts.score(
        document,
        rows,
        audio_dir,
        limit=2,
        load=lambda: (lambda path: "bom dia"),
        clock=FakeClock(),
    )

    assert [record["id"] for record in result["utterances"]] == ["1", "2", "3"]
    assert result["synth"]["n"] == 3
    assert result["score"]["n"] == 2
    assert result["score"]["scored"] == 2
    assert "hypothesis" not in result["utterances"][2]


def test_a_negative_score_limit_is_rejected(tmp_path):
    document = _synth_document(tmp_path)

    with pytest.raises(ValueError, match="limit"):
        tts.score(document, [], tmp_path, limit=-1, load=lambda: (lambda path: ""))


class _FakeOptions:
    """Records what the loaders pin on an ONNX Runtime session."""

    def __init__(self):
        self.intra_op_num_threads = 0
        self.inter_op_num_threads = 0


class _FakeSession:
    def __init__(self, path, *, sess_options, providers):
        self.path = path
        self.sess_options = sess_options
        self.providers = providers
        self._model_path = path


def _install_fake_onnxruntime(monkeypatch):
    module = types.ModuleType("onnxruntime")
    module.SessionOptions = _FakeOptions
    module.InferenceSession = _FakeSession
    monkeypatch.setitem(sys.modules, "onnxruntime", module)
    return module


def test_both_voices_load_on_the_cpu_with_the_fixed_thread_count(tmp_path, monkeypatch):
    sessions = []
    loaded = {}

    def make_session(path, *, sess_options, providers):
        session = _FakeSession(path, sess_options=sess_options, providers=providers)
        sessions.append(session)
        return session

    onnxruntime = _install_fake_onnxruntime(monkeypatch)
    onnxruntime.InferenceSession = make_session

    kokoro = types.ModuleType("kokoro_onnx")
    kokoro.Kokoro = types.SimpleNamespace(
        from_session=lambda session, voices: loaded.setdefault(
            "kokoro", (session, voices)
        )
    )
    monkeypatch.setitem(sys.modules, "kokoro_onnx", kokoro)

    piper = types.ModuleType("piper")
    piper.PiperVoice = lambda config, session: loaded.setdefault(
        "piper", (config, session)
    )
    piper.PiperConfig = types.SimpleNamespace(
        from_dict=lambda config: loaded.setdefault("config", config)
    )
    monkeypatch.setitem(sys.modules, "piper", piper)

    for voice_id in ("kokoro-pt-pf_dora", "piper-pt-faber"):
        for name in tts.BACKEND_FILES[voice_id]:
            (tmp_path / name).write_text('{"audio": {"sample_rate": 22050}}')
        tts.load_voice(voice_id, threads=4, model_dir=tmp_path)

    assert len(sessions) == 2
    for session in sessions:
        assert session.providers == ["CPUExecutionProvider"]
        assert session.sess_options.intra_op_num_threads == 4
        assert session.sess_options.inter_op_num_threads == 1
    assert loaded["kokoro"][1] == str(tmp_path / "voices-v1.0.bin")
    assert loaded["piper"][1] is sessions[1]
    assert loaded["config"] == {"audio": {"sample_rate": 22050}}


def test_the_reference_asr_loads_the_local_files_and_builds_the_pipeline(
    tmp_path, monkeypatch
):
    """The model and the processor load offline, and the pipeline gets them loaded.

    Passing ``local_files_only`` to ``pipeline`` instead would make
    ``transformers`` pass it to ``AutoConfig.from_pretrained`` next to its own
    copy and raise ``TypeError``, so the flag must stay on the two loads.
    """
    calls = {}
    loaded = {}

    def fake_model_loader(path, *, local_files_only):
        calls["model"] = (path, local_files_only)
        loaded["model"] = types.SimpleNamespace(name="model")
        return loaded["model"]

    def fake_processor_loader(path, *, local_files_only):
        calls["processor"] = (path, local_files_only)
        tokenizer = types.SimpleNamespace(name="tokenizer")
        feature_extractor = types.SimpleNamespace(name="feature_extractor")
        loaded["processor"] = types.SimpleNamespace(
            tokenizer=tokenizer, feature_extractor=feature_extractor
        )
        return loaded["processor"]

    def fake_pipeline(task, **kwargs):
        calls["pipeline"] = (task, kwargs)
        return lambda audio, generate_kwargs: {"text": " bom dia "}

    transformers = types.ModuleType("transformers")
    transformers.AutoModelForSpeechSeq2Seq = types.SimpleNamespace(
        from_pretrained=fake_model_loader
    )
    transformers.AutoProcessor = types.SimpleNamespace(
        from_pretrained=fake_processor_loader
    )
    transformers.pipeline = fake_pipeline
    monkeypatch.setitem(sys.modules, "transformers", transformers)

    for name in tts.ASR_FILES:
        (tmp_path / name).write_text("")
    tts._write_wav(tmp_path / "a.wav", [0.0, 0.5, -0.5], 24_000)

    transcribe = tts.load_asr(tmp_path)

    assert calls["model"] == (str(tmp_path), True)
    assert calls["processor"] == (str(tmp_path), True)
    task, kwargs = calls["pipeline"]
    assert task == "automatic-speech-recognition"
    assert kwargs["model"] is loaded["model"]
    assert kwargs["tokenizer"] is loaded["processor"].tokenizer
    assert kwargs["feature_extractor"] is loaded["processor"].feature_extractor
    assert "local_files_only" not in kwargs
    assert "model_kwargs" not in kwargs
    assert transcribe(tmp_path / "a.wav") == "bom dia"


@pytest.mark.parametrize(
    ("sample_rate", "n_samples", "flagged"),
    [
        (16_000, 480_000, False),
        (16_000, 480_001, True),
        (24_000, 720_000, False),
        (24_000, 720_001, True),
    ],
)
def test_a_clip_over_30_s_reaches_the_asr_with_the_timestamps_flag(
    tmp_path, monkeypatch, sample_rate, n_samples, flagged
):
    """The cut of the call is 480,000 samples: past it, the call carries the flag.

    ``generate`` needs the flag only past 3,000 mel frames, which the pinned
    extractor reaches at 480,160 samples, so a clip of 480,001 to 480,159
    samples carries the flag without needing it, and the flag still changes the
    generation there. The test proves which calls carry the flag, and nothing
    about the decoding mode or the transcript of that band, which is `not run`.
    """
    import numpy

    seen = {}

    def recognizer(audio, **kwargs):
        seen["size"] = audio["array"].size
        seen["kwargs"] = kwargs
        return {"text": " bom dia "}

    def fake_model_loader(path, *, local_files_only):
        return types.SimpleNamespace(name="model")

    def fake_processor_loader(path, *, local_files_only):
        return types.SimpleNamespace(
            tokenizer=types.SimpleNamespace(name="tokenizer"),
            feature_extractor=types.SimpleNamespace(name="feature_extractor"),
        )

    transformers = types.ModuleType("transformers")
    transformers.AutoModelForSpeechSeq2Seq = types.SimpleNamespace(
        from_pretrained=fake_model_loader
    )
    transformers.AutoProcessor = types.SimpleNamespace(
        from_pretrained=fake_processor_loader
    )
    transformers.pipeline = lambda task, **kwargs: recognizer
    monkeypatch.setitem(sys.modules, "transformers", transformers)

    for name in tts.ASR_FILES:
        (tmp_path / name).write_text("")
    tts._write_wav(
        tmp_path / "a.wav", numpy.zeros(n_samples, dtype="float32"), sample_rate
    )

    transcribe = tts.load_asr(tmp_path)

    assert transcribe(tmp_path / "a.wav") == "bom dia"
    expected = {"generate_kwargs": {"language": "portuguese", "task": "transcribe"}}
    if flagged:
        expected["return_timestamps"] = True
    assert seen["kwargs"] == expected
    assert seen["size"] == (480_001 if flagged else 480_000)
