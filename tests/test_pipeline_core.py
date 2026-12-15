"""Tests of the turn loop, the routing rules and the wav edge of B4."""

import itertools
import json
import logging
import subprocess
import sys
import warnings
import wave

import numpy as np
import pytest

from hybrid_voice_kit.decision.intents import INTENT_IDS, KNOWN_INTENT_IDS, OTHER
from hybrid_voice_kit.decision.metrics import NO_THRESHOLD
from hybrid_voice_kit.pipeline import audio_io, core

HEAVY_MODULES = (
    "ctranslate2",
    "datasets",
    "faster_whisper",
    "kokoro_onnx",
    "librosa",
    "onnxruntime",
    "openwakeword",
    "pandas",
    "piper",
    "pyarrow",
    "pymicro_features",
    "pymicro_wakeword",
    "sherpa_onnx",
    "silero_vad",
    "soundfile",
    "torch",
    "transformers",
)

OPEN_QUESTION = "quantos dias tem um ano"
"""An open question with no proper noun, so no place, person or brand is named."""


class FakeClock:
    """A monotonic clock that advances by one second on every read."""

    def __init__(self, values=None):
        self._ticks = iter(values) if values is not None else itertools.count()

    def __call__(self):
        return next(self._ticks)


class Recorder:
    """A stage that records its calls and answers with a scripted value."""

    def __init__(self, name, answer, calls):
        self.name = name
        self.answer = answer
        self.calls = calls

    def __call__(self, argument):
        self.calls.append((self.name, argument))
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


_DEFAULT_SPEECH = object()


def _stages(calls=None, *, wake=True, speech=_DEFAULT_SPEECH, transcript=OPEN_QUESTION,
            decision=None, reply="uma resposta", audio=None):
    """Build the six stages around a recorder list, so a test can read the calls.

    ``speech`` defaults to a short array because ``None`` and an empty array both
    mean "no speech". ``decision`` is a ``(intent, probability)`` pair.
    """
    calls = [] if calls is None else calls
    decision = decision if decision is not None else (OTHER, 0.4)
    audio = [0.25] * 8 if audio is None else audio
    if speech is _DEFAULT_SPEECH:
        speech = [0.1] * 4
    return core.Stages(
        wake=Recorder("wake", wake, calls),
        vad=Recorder("vad", speech, calls),
        stt=Recorder("stt", transcript, calls),
        decide=Recorder("decide", decision, calls),
        server=Recorder("server", reply, calls),
        tts=Recorder("tts", audio, calls),
    ), calls


def _names(calls):
    return [name for name, _argument in calls]


def _run(stages, *, tau=0.5, clock=None):
    return core.run_turn([0.1] * 16, stages, tau, clock=clock or FakeClock())


def test_a_confident_known_intent_stays_on_the_phone_and_skips_the_server():
    stages, calls = _stages(decision=("set_timer", 0.95))

    result = _run(stages)

    assert result.route == core.LOCAL_ROUTE
    assert result.intent == "set_timer"
    assert result.probability == 0.95
    assert result.transcript == OPEN_QUESTION
    assert result.reply == core.LOCAL_REPLIES["set_timer"]
    assert "server" not in _names(calls)
    assert _names(calls) == ["wake", "vad", "stt", "decide", "tts"]


@pytest.mark.parametrize("intent", KNOWN_INTENT_IDS)
def test_every_known_intent_has_its_own_fixed_local_reply(intent):
    stages, _calls = _stages(decision=(intent, 1.0))

    result = _run(stages)

    assert result.route == core.LOCAL_ROUTE
    assert result.reply == core.LOCAL_REPLIES[intent]
    assert set(core.LOCAL_REPLIES) == set(KNOWN_INTENT_IDS)
    assert len(set(core.LOCAL_REPLIES.values())) == len(core.LOCAL_REPLIES)


def test_the_local_reply_is_spoken_through_tts():
    spoken = []
    stages, _calls = _stages(decision=("play_music", 0.9))

    def tts(text):
        spoken.append(text)
        return [0.5]

    stages = core.Stages(
        wake=stages.wake,
        vad=stages.vad,
        stt=stages.stt,
        decide=stages.decide,
        server=stages.server,
        tts=tts,
    )

    result = _run(stages)

    assert spoken == [core.LOCAL_REPLIES["play_music"]]
    assert result.audio == [0.5]


def test_an_other_intent_goes_to_the_server_once_with_the_transcript():
    stages, calls = _stages(decision=(OTHER, 0.99), reply="resposta do servidor")

    result = _run(stages)

    assert result.route == core.SERVER_ROUTE
    assert result.reply == "resposta do servidor"
    assert calls.count(("server", OPEN_QUESTION)) == 1
    assert _names(calls) == ["wake", "vad", "stt", "decide", "server", "tts"]


@pytest.mark.parametrize("intent", KNOWN_INTENT_IDS)
def test_a_known_intent_below_the_threshold_goes_to_the_server(intent):
    stages, calls = _stages(decision=(intent, 0.5))

    result = core.run_turn([0.1] * 16, stages, 0.6, clock=FakeClock())

    assert result.route == core.SERVER_ROUTE
    assert _names(calls).count("server") == 1
    assert result.intent == intent


def test_a_known_intent_exactly_at_the_threshold_stays_on_the_phone():
    stages, _calls = _stages(decision=("order_status", 0.7))

    result = core.run_turn([0.1] * 16, stages, 0.7, clock=FakeClock())

    assert result.route == core.LOCAL_ROUTE


def test_a_threshold_above_one_sends_every_turn_to_the_server():
    stages, calls = _stages(decision=("play_music", 1.0))

    result = core.run_turn([0.1] * 16, stages, NO_THRESHOLD, clock=FakeClock())

    assert result.route == core.SERVER_ROUTE
    assert _names(calls).count("server") == 1


def test_stt_gets_the_speech_slice_and_not_the_whole_audio():
    speech = [0.2, 0.2, 0.2]
    stages, calls = _stages(speech=speech)
    audio = [0.1] * 16

    core.run_turn(audio, stages, 0.5, clock=FakeClock())

    assert ("vad", audio) in calls
    assert ("stt", speech) in calls


@pytest.mark.parametrize("probability", [float("nan"), float("inf"), -0.1, 1.1])
def test_a_probability_outside_the_unit_interval_is_rejected(probability):
    stages, calls = _stages(decision=("set_timer", probability))

    with pytest.raises(ValueError, match="probability"):
        _run(stages)

    assert "server" not in _names(calls)
    assert "tts" not in _names(calls)


def test_a_nan_probability_is_rejected_even_when_no_turn_is_kept():
    """``nan < tau`` is false for every ``tau``, so it cannot reach the routing rule."""
    stages, calls = _stages(decision=("set_timer", float("nan")))

    with pytest.raises(ValueError, match="probability"):
        core.run_turn([0.1] * 16, stages, NO_THRESHOLD, clock=FakeClock())

    assert _names(calls)[-1] == "decide"
    assert "server" not in _names(calls)


def test_the_probability_in_the_result_is_a_plain_float():
    """The head of T15 hands back a numpy scalar, which ``json`` cannot write."""
    stages, _calls = _stages(decision=("set_timer", np.float32(0.95)))

    result = _run(stages)

    assert isinstance(result.probability, float)
    assert not isinstance(result.probability, np.floating)
    assert json.loads(json.dumps({"probability": result.probability})) == {
        "probability": pytest.approx(0.95)
    }


def test_a_turn_without_the_wake_word_stops_before_stt_and_speaks_nothing():
    stages, calls = _stages(wake=False)

    result = _run(stages)

    assert result.route == core.STOPPED_ROUTE
    assert result.transcript is None
    assert result.intent is None
    assert result.probability is None
    assert result.reply is None
    assert result.audio is None
    assert _names(calls) == ["wake"]


@pytest.mark.parametrize("speech", [None, [], np.array([], dtype="float32")])
def test_no_speech_after_the_wake_word_stops_before_stt_and_speaks_nothing(speech):
    stages, calls = _stages(speech=speech)

    result = _run(stages)

    assert result.route == core.STOPPED_ROUTE
    assert result.audio is None
    assert _names(calls) == ["wake", "vad"]
    assert "stt" not in _names(calls)
    assert "server" not in _names(calls)
    assert "tts" not in _names(calls)


def test_a_server_error_gives_the_fallback_reply_and_is_logged(caplog):
    stages, _calls = _stages(decision=(OTHER, 0.9), reply=RuntimeError("boom"))

    with caplog.at_level(logging.ERROR, logger="hybrid_voice_kit.pipeline.core"):
        result = _run(stages)

    assert result.route == core.SERVER_ERROR_ROUTE
    assert result.reply == core.SERVER_FALLBACK_REPLY
    assert result.audio is not None
    errors = [record for record in caplog.records if record.levelno >= logging.ERROR]
    assert errors
    assert any("server stage failed" in record.getMessage() for record in errors)
    assert any(record.exc_info is not None for record in errors)


def test_the_fallback_reply_is_the_one_spoken_after_a_server_error():
    spoken = []
    stages, _calls = _stages(decision=(OTHER, 0.9), reply=RuntimeError("boom"))

    def tts(text):
        spoken.append(text)
        return [0.25]

    result = core.run_turn(
        [0.1] * 16,
        core.Stages(
            wake=stages.wake,
            vad=stages.vad,
            stt=stages.stt,
            decide=stages.decide,
            server=stages.server,
            tts=tts,
        ),
        0.5,
        clock=FakeClock(),
    )

    assert spoken == [core.SERVER_FALLBACK_REPLY]
    assert result.route == core.SERVER_ERROR_ROUTE


def test_every_stage_that_ran_has_its_timing_in_milliseconds():
    stages, _calls = _stages(decision=(OTHER, 0.9))

    result = _run(stages, clock=FakeClock())

    assert set(result.timings) == {"wake", "vad", "stt", "decide", "server", "tts"}
    assert all(isinstance(value, float) and value == 1000.0 for value in result.timings.values())


def test_a_stopped_turn_times_only_the_stages_that_ran():
    stages, _calls = _stages(wake=False)

    result = _run(stages, clock=FakeClock())

    assert set(result.timings) == {"wake"}


def test_the_log_has_one_stage_line_each_and_the_route_line(caplog):
    stages, _calls = _stages(decision=("set_timer", 0.95))

    with caplog.at_level(logging.INFO, logger="hybrid_voice_kit.pipeline.core"):
        _run(stages, clock=FakeClock())

    lines = [record.getMessage() for record in caplog.records]
    assert lines == [
        "stage=wake ms=1000.000",
        "stage=vad ms=1000.000",
        "stage=stt ms=1000.000",
        "stage=decide ms=1000.000",
        "stage=tts ms=1000.000",
        "route=local total_ms=5000.000",
    ]


def test_the_server_is_timed_even_when_it_raises(caplog):
    stages, _calls = _stages(decision=(OTHER, 0.9), reply=RuntimeError("boom"))

    with caplog.at_level(logging.INFO, logger="hybrid_voice_kit.pipeline.core"):
        result = _run(stages, clock=FakeClock())

    assert result.timings["server"] == 1000.0
    lines = [record.getMessage() for record in caplog.records]
    assert "stage=server ms=1000.000" in lines
    assert lines[-1] == "route=server_error total_ms=6000.000"


def test_a_decision_outside_the_closed_list_is_rejected():
    stages, _calls = _stages(decision=("no_such_intent", 0.99))

    with pytest.raises(ValueError, match="unknown intent"):
        _run(stages)


def test_a_negative_threshold_is_rejected():
    stages, _calls = _stages()

    with pytest.raises(ValueError, match="tau"):
        core.run_turn([0.1] * 16, stages, -0.1, clock=FakeClock())


def test_the_intent_list_is_the_one_of_the_decision_model():
    assert OTHER in INTENT_IDS
    assert OTHER not in KNOWN_INTENT_IDS
    assert set(core.LOCAL_REPLIES) == set(KNOWN_INTENT_IDS)


def test_a_wav_written_then_read_gives_the_same_samples(tmp_path):
    """The samples are 16-bit steps, so the PCM round trip is exact.

    ``+1.0`` is left out on purpose: 16-bit PCM holds ``-32768`` but only
    ``32767``, so full scale positive reads back one step below 1.0.
    """
    samples = np.array([0.0, 0.5, -0.5, 0.25, -1.0, 0.75], dtype="float32")

    path = audio_io.write_wav(tmp_path / "a.wav", samples)
    read, rate = audio_io.read_wav(path)

    assert rate == audio_io.SAMPLE_RATE == 16_000
    assert read.dtype == np.float32
    assert read.tolist() == samples.tolist()


def test_a_sample_above_full_scale_is_clipped_to_the_pcm_range(tmp_path):
    samples = np.array([1.5, -1.5], dtype="float32")

    read, _rate = audio_io.read_wav(audio_io.write_wav(tmp_path / "a.wav", samples))

    assert read[0] == pytest.approx(32767 / 32768)
    assert read[1] == pytest.approx(-1.0)


def test_a_written_wav_is_mono_16_khz_16_bit(tmp_path):
    path = audio_io.write_wav(tmp_path / "a.wav", np.zeros(16, dtype="float32"))

    with wave.open(str(path), "rb") as handle:
        assert handle.getnchannels() == 1
        assert handle.getframerate() == 16_000
        assert handle.getsampwidth() == 2
        assert handle.getnframes() == 16


def _write_raw_wav(path, frames, *, channels, sample_rate, width=2):
    with wave.open(str(path), "wb") as sink:
        sink.setnchannels(channels)
        sink.setsampwidth(width)
        sink.setframerate(sample_rate)
        sink.writeframes(frames)


def test_a_stereo_file_gives_a_clear_error(tmp_path):
    path = tmp_path / "stereo.wav"
    _write_raw_wav(path, b"\x00\x00\x00\x00" * 8, channels=2, sample_rate=16_000)

    with pytest.raises(ValueError, match="mono 16-bit PCM"):
        audio_io.read_wav(path)


def test_an_eight_khz_file_gives_a_clear_error(tmp_path):
    path = tmp_path / "narrow.wav"
    _write_raw_wav(path, b"\x00\x00" * 8, channels=1, sample_rate=8_000)

    with pytest.raises(ValueError, match="16000 Hz"):
        audio_io.read_wav(path)


def test_a_bad_header_is_rejected_before_any_frame_is_read(tmp_path, monkeypatch):
    """A wrong format fails on the header, so a huge file is never read for nothing."""
    path = tmp_path / "stereo.wav"
    _write_raw_wav(path, b"\x00\x00\x00\x00" * 8, channels=2, sample_rate=16_000)
    read_frames = []
    real_open = wave.open

    class Spy:
        def __init__(self, handle):
            self._handle = handle

        def __getattr__(self, name):
            return getattr(self._handle, name)

        def readframes(self, count):
            read_frames.append(count)
            return self._handle.readframes(count)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self._handle.close()
            return False

    monkeypatch.setattr(wave, "open", lambda *args, **kwargs: Spy(real_open(*args, **kwargs)))

    with pytest.raises(ValueError, match="mono 16-bit PCM"):
        audio_io.read_wav(path)

    assert read_frames == []


def test_a_file_that_is_not_a_wav_gives_a_clear_error(tmp_path):
    path = tmp_path / "not-a-wav.txt"
    path.write_text("nao e audio")

    with pytest.raises(ValueError, match="not a readable PCM wav"):
        audio_io.read_wav(path)


def test_a_missing_file_raises_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        audio_io.read_wav(tmp_path / "absent.wav")


@pytest.mark.parametrize("cut", [1, 2])
def test_a_truncated_wav_gives_a_clear_error(tmp_path, cut):
    path = audio_io.write_wav(tmp_path / "a.wav", np.zeros(16, dtype="float32"))

    path.write_bytes(path.read_bytes()[:-cut])

    with pytest.raises(ValueError, match="truncated"):
        audio_io.read_wav(path)


def test_a_huge_finite_sample_is_scaled_without_an_overflow_warning(tmp_path):
    samples = np.array([1e35, -1e35], dtype="float32")

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        read, _rate = audio_io.read_wav(audio_io.write_wav(tmp_path / "a.wav", samples))

    assert read.tolist() == [32767 / 32768, -1.0]


def test_writing_at_another_rate_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="16000 Hz"):
        audio_io.write_wav(tmp_path / "a.wav", [0.0], 8_000)


def test_writing_a_non_finite_sample_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="finite"):
        audio_io.write_wav(tmp_path / "a.wav", [0.0, float("nan")])


def test_writing_a_two_dimensional_array_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="1-D"):
        audio_io.write_wav(tmp_path / "a.wav", [[0.0], [0.0]])


def test_importing_the_pipeline_loads_no_heavy_library():
    code = (
        "import sys\n"
        "import hybrid_voice_kit.pipeline.core\n"
        "import hybrid_voice_kit.pipeline.audio_io\n"
        f"heavy = [name for name in {HEAVY_MODULES!r} if name in sys.modules]\n"
        "print(','.join(heavy))\n"
    )

    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )

    assert result.stdout.strip() == ""
