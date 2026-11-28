"""Tests of the real wake word and VAD stages, with stubs and no model (T21).

Nothing here loads a model: the wake rule and the VAD slice run over plain
callables, and the loaders are reached far enough to reject their arguments. The
audio is synthetic, a constant or a ramp, never a recording.
"""

import inspect
import subprocess
import sys

import numpy as np
import pytest

from hybrid_voice_kit.pipeline import audio_io, wake_vad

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
    "sherpa_onnx",
    "silero_vad",
    "soundfile",
    "torch",
    "transformers",
)


def _ramp(count):
    return np.linspace(0.0, 1.0, count, endpoint=False, dtype=np.float32)


def _scores(values):
    """A score callable that ignores the block and gives the next scripted value."""
    remaining = iter(values)

    def score(block):
        return next(remaining)

    return score


def test_blocks_are_1280_samples_each():
    chunks = list(wake_vad.blocks(_ramp(1280 * 3)))

    assert len(chunks) == 3
    assert [len(chunk) for chunk in chunks] == [1280, 1280, 1280]
    assert wake_vad.BLOCK_SAMPLES == 1280
    assert wake_vad.BLOCK_SAMPLES == audio_io.SAMPLE_RATE * 80 // 1000


def test_the_last_block_is_short_and_is_kept():
    chunks = list(wake_vad.blocks(_ramp(1280 * 2 + 7)))

    assert [len(chunk) for chunk in chunks] == [1280, 1280, 7]


def test_joining_the_blocks_gives_back_the_audio():
    audio = _ramp(1280 * 2 + 13)

    chunks = list(wake_vad.blocks(audio))

    assert np.array_equal(np.concatenate(chunks), audio)


def test_an_empty_audio_has_no_blocks():
    assert list(wake_vad.blocks(_ramp(0))) == []


@pytest.mark.parametrize("size", [0, -1, 1.5, True])
def test_a_block_size_that_is_not_a_positive_integer_is_rejected(size):
    with pytest.raises(ValueError, match="size"):
        list(wake_vad.blocks(_ramp(10), size=size))


def test_the_wake_word_fires_on_a_block_at_the_threshold():
    signal = wake_vad.WakeSignal()

    wake = wake_vad.wake_stage(lambda block: 0.5, threshold=0.5, signal=signal)

    assert wake(_ramp(1280)) is True
    assert signal.offset == 1280


def test_a_block_below_the_threshold_does_not_fire():
    wake = wake_vad.wake_stage(lambda block: 0.49, threshold=0.5)

    assert wake(_ramp(1280 * 4)) is False


def test_patience_needs_that_many_consecutive_blocks():
    scores = [0.9, 0.1, 0.9]

    wake = wake_vad.wake_stage(_scores(scores), threshold=0.5, patience=2)

    assert wake(_ramp(1280 * 3)) is False


def test_patience_fires_on_the_last_of_the_consecutive_blocks():
    scores = [0.9, 0.9]
    signal = wake_vad.WakeSignal()

    wake = wake_vad.wake_stage(
        _scores(scores), threshold=0.5, patience=2, signal=signal
    )

    assert wake(_ramp(1280 * 3)) is True
    assert signal.offset == 1280 * 2


def test_the_wake_offset_is_the_end_of_the_firing_block():
    signal = wake_vad.WakeSignal()
    scores = [0.0, 0.0, 0.9]

    wake = wake_vad.wake_stage(_scores(scores), threshold=0.5, signal=signal)

    assert wake(_ramp(1280 * 5)) is True
    assert signal.offset == 1280 * 3


def test_the_vad_reads_from_the_wake_offset():
    seen = []
    signal = wake_vad.WakeSignal(offset=1280 * 2)
    audio = _ramp(1280 * 4)

    vad = wake_vad.vad_stage(lambda samples: seen.append(samples) or None, signal=signal)
    vad(audio)

    assert len(seen) == 1
    assert len(seen[0]) == 1280 * 2
    assert np.array_equal(seen[0], audio[1280 * 2:])


def test_the_vad_reads_the_whole_audio_without_a_wake_offset():
    seen = []
    audio = _ramp(1280)

    vad = wake_vad.vad_stage(lambda samples: seen.append(samples) or None)
    vad(audio)

    assert np.array_equal(seen[0], audio)


def test_a_signal_with_a_negative_offset_never_slices_backwards():
    seen = []
    signal = wake_vad.WakeSignal(offset=-5)

    vad = wake_vad.vad_stage(lambda samples: seen.append(len(samples)) or None, signal=signal)
    vad(_ramp(1280))

    assert seen == [1280]


def test_the_vad_returns_the_first_segment_of_the_segmenter():
    segment = np.array([0.3, 0.4], dtype=np.float32)

    vad = wake_vad.vad_stage(lambda samples: segment)

    assert vad(_ramp(2560)) is segment


def test_the_vad_returns_none_when_the_segmenter_finds_no_speech():
    vad = wake_vad.vad_stage(lambda samples: None)

    assert vad(_ramp(2560)) is None


def test_the_wake_offset_flows_from_the_wake_stage_into_the_vad_stage():
    """The end-to-end contract: ``wake`` then ``vad`` share one offset."""
    sample_rate = audio_io.SAMPLE_RATE
    audio = np.zeros(sample_rate * 4, dtype=np.float32)
    audio[sample_rate:2 * sample_rate] = 0.5
    signal = wake_vad.WakeSignal()
    scores = [0.0, 0.9]
    received = []

    wake = wake_vad.wake_stage(_scores(scores), threshold=0.5, signal=signal)
    vad = wake_vad.vad_stage(
        lambda samples: received.append(samples) or samples[:100], signal=signal
    )

    assert wake(audio) is True
    assert signal.offset == 1280 * 2
    assert vad(audio) is not None
    assert len(received[0]) == audio.size - 1280 * 2


@pytest.mark.parametrize("threshold", [-0.1, 1.1, float("nan")])
def test_a_wake_threshold_outside_the_unit_interval_is_rejected(threshold):
    with pytest.raises(ValueError, match="threshold"):
        wake_vad.wake_stage(lambda block: 0.5, threshold=threshold)


@pytest.mark.parametrize("patience", [0, -1, 1.5, True])
def test_a_patience_that_is_not_a_positive_integer_is_rejected(patience):
    with pytest.raises(ValueError, match="patience"):
        wake_vad.wake_stage(lambda block: 0.5, patience=patience)


def test_each_turn_clears_the_offset_and_resets_the_scorer():
    """A reused stage must not carry the previous turn's offset or model buffers."""
    calls = []

    def score(block):
        return 0.0

    score.reset = lambda: calls.append("reset")
    signal = wake_vad.WakeSignal()
    wake = wake_vad.wake_stage(score, signal=signal)

    signal.offset = 2560
    assert wake(_ramp(1280 * 3)) is False
    assert signal.offset is None
    assert calls == ["reset"]

    signal.offset = 1280
    assert wake(_ramp(1280 * 3)) is False
    assert signal.offset is None
    assert calls == ["reset", "reset"]


def test_a_scorer_without_reset_is_still_callable():
    signal = wake_vad.WakeSignal(offset=1280)

    wake = wake_vad.wake_stage(lambda block: 0.0, signal=signal)

    assert wake(_ramp(1280 * 2)) is False
    assert signal.offset is None


def test_two_turns_through_one_stage_do_not_leak_the_wake_offset():
    """Turn one fires and sets an offset; turn two must not keep it on a miss."""
    values = iter([0.9, 0.0, 0.0, 0.0])
    signal = wake_vad.WakeSignal()
    wake = wake_vad.wake_stage(_scores(values), signal=signal)

    assert wake(_ramp(1280)) is True
    assert signal.offset == 1280

    assert wake(_ramp(1280 * 3)) is False
    assert signal.offset is None


@pytest.mark.parametrize(
    ("flag", "absent"),
    [
        (wake_vad.WAKE_HEAD_FLAG, "head"),
        (wake_vad.WAKE_MELSPEC_FLAG, "melspec_model"),
        (wake_vad.WAKE_EMBEDDING_FLAG, "embedding_model"),
    ],
)
def test_a_missing_wake_model_file_names_the_flag_to_set(tmp_path, flag, absent):
    paths = {name: tmp_path / f"{name}.onnx" for name in ("head", "melspec_model", "embedding_model")}
    for name, path in paths.items():
        if name != absent:
            path.write_bytes(b"")

    with pytest.raises(FileNotFoundError, match=flag):
        wake_vad.openwakeword_scorer(
            paths["head"], paths["melspec_model"], paths["embedding_model"]
        )


def test_every_wake_flag_is_named_in_the_module():
    assert wake_vad.WAKE_HEAD_FLAG == "--wake-head"
    assert wake_vad.WAKE_MELSPEC_FLAG == "--wake-melspec-model"
    assert wake_vad.WAKE_EMBEDDING_FLAG == "--wake-embedding-model"


def test_a_wake_thread_count_that_is_not_positive_is_rejected(tmp_path):
    head = tmp_path / "head.onnx"
    head.write_bytes(b"")

    with pytest.raises(ValueError, match="threads"):
        wake_vad.openwakeword_scorer(head, head, head, threads=0)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("threshold", -0.1),
        ("threshold", float("nan")),
        ("min_silence_ms", -1),
        ("min_silence_ms", float("nan")),
        ("speech_pad_ms", -1),
        ("speech_pad_ms", float("nan")),
    ],
)
def test_a_bad_vad_setting_is_rejected_before_any_model_is_loaded(name, value):
    with pytest.raises(ValueError, match=name):
        wake_vad.silero_segmenter(**{name: value})


@pytest.mark.parametrize(
    ("flag", "absent"),
    [
        (wake_vad.WAKE_HEAD_FLAG, "head"),
        (wake_vad.WAKE_MELSPEC_FLAG, "melspec_model"),
        (wake_vad.WAKE_EMBEDDING_FLAG, "embedding_model"),
    ],
)
def test_a_wake_model_flag_left_unset_names_itself(tmp_path, flag, absent):
    paths = {
        name: None if name == absent else tmp_path / f"{name}.onnx"
        for name in ("head", "melspec_model", "embedding_model")
    }
    for path in paths.values():
        if path is not None:
            path.write_bytes(b"")

    with pytest.raises(FileNotFoundError, match=flag):
        wake_vad.openwakeword_scorer(
            paths["head"], paths["melspec_model"], paths["embedding_model"]
        )


def test_the_vad_defaults_are_the_documented_ones():
    signature = inspect.signature(wake_vad.silero_segmenter)

    assert signature.parameters["threshold"].default == 0.5
    assert signature.parameters["min_silence_ms"].default == 100
    assert signature.parameters["speech_pad_ms"].default == 30


def test_the_wake_defaults_are_one_block_at_a_threshold_of_one_half():
    signature = inspect.signature(wake_vad.wake_stage)

    assert signature.parameters["threshold"].default == 0.5
    assert signature.parameters["patience"].default == 1


def test_importing_the_module_loads_no_heavy_library():
    code = (
        "import sys\n"
        "import hybrid_voice_kit.pipeline.wake_vad\n"
        f"heavy = [name for name in {HEAVY_MODULES!r} if name in sys.modules]\n"
        "print(','.join(heavy))\n"
    )

    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )

    assert result.stdout.strip() == ""
