"""Tests of the real wake word and VAD stages, with stubs and no model (T21).

Nothing here loads a model: the wake rule and the VAD slice run over plain
callables, and the two loaders are exercised against fake ``openwakeword``,
``torch`` and ``silero_vad`` modules placed in ``sys.modules``. The audio is
synthetic, a constant or a ramp, never a recording.
"""

import dataclasses
import hashlib
import inspect
import json
import subprocess
import sys
import types

import numpy as np
import pytest

from hybrid_voice_kit.pipeline import audio_io, real, wake_vad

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


@pytest.mark.parametrize("warmup", [-1, 1.5, True])
def test_a_warmup_that_is_not_a_non_negative_integer_is_rejected(warmup):
    with pytest.raises(ValueError, match="warmup_blocks"):
        wake_vad.wake_stage(lambda block: 0.5, warmup_blocks=warmup)


@pytest.mark.parametrize(
    ("warmup", "patience"),
    [(0, 1), (1, 2), (3, 2), (2, 4)],
)
def test_the_wake_stage_scores_but_does_not_count_the_warmup(warmup, patience):
    signal = wake_vad.WakeSignal()
    wake = wake_vad.wake_stage(
        lambda block: 1.0,
        threshold=0.5,
        patience=patience,
        warmup_blocks=warmup,
        signal=signal,
    )
    audio = _ramp(wake_vad.BLOCK_SAMPLES * (warmup + patience + 3))

    assert wake(audio) is True
    assert signal.offset == (warmup + patience) * wake_vad.BLOCK_SAMPLES


def test_the_wake_stage_records_every_block_up_to_the_firing_one():
    """Every block until the hit, the warm-up blocks included, reached the scorer."""
    seen = []

    def score(block):
        seen.append(block.copy())
        return 1.0

    warmup, patience = 3, 2
    signal = wake_vad.WakeSignal()
    wake = wake_vad.wake_stage(
        score,
        threshold=0.5,
        patience=patience,
        warmup_blocks=warmup,
        signal=signal,
    )
    audio = _ramp(wake_vad.BLOCK_SAMPLES * (warmup + patience) + 17)

    assert wake(audio) is True

    fired = warmup + patience - 1
    assert len(seen) == fired + 1
    for index, block in enumerate(seen):
        start = index * wake_vad.BLOCK_SAMPLES
        assert np.array_equal(block, audio[start:start + wake_vad.BLOCK_SAMPLES])


def test_the_wake_offset_is_capped_at_the_audio_length():
    warmup, patience = 2, 2
    signal = wake_vad.WakeSignal()
    wake = wake_vad.wake_stage(
        lambda block: 1.0,
        patience=patience,
        warmup_blocks=warmup,
        signal=signal,
    )
    audio = _ramp((warmup + patience) * wake_vad.BLOCK_SAMPLES - 100)

    assert wake(audio) is True
    assert signal.offset == audio.size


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


def test_the_wake_dir_flag_is_named_in_the_module():
    assert wake_vad.WAKE_DIR_FLAG == "--wake-dir"
    assert not hasattr(wake_vad, "WAKE_HEAD_FLAG")
    assert not hasattr(wake_vad, "WAKE_MELSPEC_FLAG")
    assert not hasattr(wake_vad, "WAKE_EMBEDDING_FLAG")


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


def _wake_document(tmp_path):
    """Write the three small files and return a valid ``wake.json`` document."""
    names = {
        "head": "head.onnx",
        "melspec": "melspectrogram.onnx",
        "embedding": "embedding_model.onnx",
    }
    digests = {}
    for key, name in names.items():
        path = tmp_path / name
        path.write_bytes(key.encode())
        digests[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return {
        "format": "openwakeword-onnx/1",
        "sample_rate": 16000,
        "block_samples": 1280,
        "head": names["head"],
        "melspec": names["melspec"],
        "embedding": names["embedding"],
        "threshold": 0.62,
        "patience": 2,
        "warmup_blocks": 3,
        "phrase": "acorda",
        "sha256": digests,
    }


def _write_wake(folder, document):
    (folder / wake_vad.WAKE_MANIFEST_FILE).write_text(
        json.dumps(document), encoding="utf-8"
    )


def test_a_valid_wake_folder_is_read(tmp_path):
    document = _wake_document(tmp_path)
    _write_wake(tmp_path, document)

    manifest = wake_vad.read_wake_manifest(tmp_path)

    assert manifest.head == tmp_path / "head.onnx"
    assert manifest.melspec == tmp_path / "melspectrogram.onnx"
    assert manifest.embedding == tmp_path / "embedding_model.onnx"
    assert manifest.threshold == pytest.approx(0.62)
    assert manifest.patience == 2
    assert manifest.warmup_blocks == 3
    assert manifest.phrase == "acorda"
    assert manifest.sha256 == {
        "head": document["sha256"]["head.onnx"],
        "melspec": document["sha256"]["melspectrogram.onnx"],
        "embedding": document["sha256"]["embedding_model.onnx"],
    }
    with pytest.raises(dataclasses.FrozenInstanceError):
        manifest.threshold = 0.5


def test_the_manifest_format_and_file_name_are_named_in_the_module():
    assert wake_vad.WAKE_FORMAT == "openwakeword-onnx/1"
    assert wake_vad.WAKE_MANIFEST_FILE == "wake.json"


def test_a_folder_without_a_manifest_names_the_flag_and_the_folder(tmp_path):
    with pytest.raises(FileNotFoundError) as error:
        wake_vad.read_wake_manifest(tmp_path)

    assert wake_vad.WAKE_DIR_FLAG in str(error.value)
    assert str(tmp_path) in str(error.value)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("format", "outro/1"),
        ("sample_rate", 8000),
        ("block_samples", 160),
    ],
)
def test_a_wrong_fixed_value_names_its_key(tmp_path, key, value):
    document = _wake_document(tmp_path)
    document[key] = value
    _write_wake(tmp_path, document)

    with pytest.raises(ValueError, match=key):
        wake_vad.read_wake_manifest(tmp_path)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("head", ""),
        ("head", "sub/head.onnx"),
        ("head", "../head.onnx"),
        ("head", "head..onnx"),
        ("head", "..head.onnx"),
        ("melspec", ""),
        ("embedding", ".."),
    ],
)
def test_a_file_name_that_escapes_the_folder_names_its_key(tmp_path, key, value):
    document = _wake_document(tmp_path)
    document[key] = value
    _write_wake(tmp_path, document)

    with pytest.raises(ValueError, match=key):
        wake_vad.read_wake_manifest(tmp_path)


def test_a_backslash_in_a_file_name_names_its_key(tmp_path):
    document = _wake_document(tmp_path)
    document["head"] = "sub" + chr(92) + "head.onnx"
    _write_wake(tmp_path, document)

    with pytest.raises(ValueError, match="head"):
        wake_vad.read_wake_manifest(tmp_path)


def test_a_double_dot_inside_a_name_is_refused_even_with_its_digest(tmp_path):
    document = _wake_document(tmp_path)
    stray = tmp_path / "head..onnx"
    stray.write_bytes(b"head")
    document["head"] = "head..onnx"
    document["sha256"]["head..onnx"] = hashlib.sha256(stray.read_bytes()).hexdigest()
    del document["sha256"]["head.onnx"]
    _write_wake(tmp_path, document)

    with pytest.raises(ValueError, match="head"):
        wake_vad.read_wake_manifest(tmp_path)


def test_a_symbolic_link_that_leaves_the_folder_names_its_key(
    tmp_path, tmp_path_factory
):
    outside = tmp_path_factory.mktemp("outside")
    document = _wake_document(tmp_path)
    target = outside / "head.onnx"
    target.write_bytes(b"head")
    link = tmp_path / "head.onnx"
    link.unlink()
    link.symlink_to(target)
    document["sha256"]["head.onnx"] = hashlib.sha256(target.read_bytes()).hexdigest()
    _write_wake(tmp_path, document)

    with pytest.raises(ValueError) as error:
        wake_vad.read_wake_manifest(tmp_path)

    assert "head" in str(error.value)
    assert "head.onnx" in str(error.value)


@pytest.mark.parametrize("key", ["head", "melspec", "embedding"])
def test_a_named_file_that_is_not_there_names_its_key_and_folder(tmp_path, key):
    document = _wake_document(tmp_path)
    document[key] = "missing.onnx"
    _write_wake(tmp_path, document)

    with pytest.raises(FileNotFoundError) as error:
        wake_vad.read_wake_manifest(tmp_path)

    assert key in str(error.value)
    assert str(tmp_path) in str(error.value)


@pytest.mark.parametrize("value", [True, False, float("nan"), -0.1, 1.1, "0.5"])
def test_a_bad_threshold_names_its_key(tmp_path, value):
    document = _wake_document(tmp_path)
    document["threshold"] = value
    _write_wake(tmp_path, document)

    with pytest.raises(ValueError, match="threshold"):
        wake_vad.read_wake_manifest(tmp_path)


@pytest.mark.parametrize("value", [True, 1.5, 0, -1, "2"])
def test_a_bad_patience_names_its_key(tmp_path, value):
    document = _wake_document(tmp_path)
    document["patience"] = value
    _write_wake(tmp_path, document)

    with pytest.raises(ValueError, match="patience"):
        wake_vad.read_wake_manifest(tmp_path)


@pytest.mark.parametrize("value", [True, 1.5, -1, "2"])
def test_a_bad_warmup_names_its_key(tmp_path, value):
    document = _wake_document(tmp_path)
    document["warmup_blocks"] = value
    _write_wake(tmp_path, document)

    with pytest.raises(ValueError, match="warmup_blocks"):
        wake_vad.read_wake_manifest(tmp_path)


@pytest.mark.parametrize("value", ["", 3, None])
def test_a_bad_phrase_names_its_key(tmp_path, value):
    document = _wake_document(tmp_path)
    document["phrase"] = value
    _write_wake(tmp_path, document)

    with pytest.raises(ValueError, match="phrase"):
        wake_vad.read_wake_manifest(tmp_path)


def test_a_missing_digest_names_its_file(tmp_path):
    document = _wake_document(tmp_path)
    del document["sha256"]["head.onnx"]
    _write_wake(tmp_path, document)

    with pytest.raises(ValueError, match="head.onnx"):
        wake_vad.read_wake_manifest(tmp_path)


def test_an_extra_digest_names_its_file(tmp_path):
    document = _wake_document(tmp_path)
    document["sha256"]["extra.onnx"] = "0" * 64
    _write_wake(tmp_path, document)

    with pytest.raises(ValueError, match="extra.onnx"):
        wake_vad.read_wake_manifest(tmp_path)


@pytest.mark.parametrize("digest", ["0" * 64, "not-a-digest"])
def test_a_wrong_digest_names_its_file(tmp_path, digest):
    document = _wake_document(tmp_path)
    document["sha256"]["head.onnx"] = digest
    _write_wake(tmp_path, document)

    with pytest.raises(ValueError, match="head.onnx"):
        wake_vad.read_wake_manifest(tmp_path)


@pytest.mark.parametrize(
    "raw",
    [
        b"",
        b"[1, 2]",
        b'{"format": ',
        b'{"format": "\xc3("}',
    ],
    ids=["empty", "array", "malformed", "not-utf8"],
)
def test_a_manifest_that_does_not_load_names_the_file(tmp_path, raw):
    (tmp_path / wake_vad.WAKE_MANIFEST_FILE).write_bytes(raw)

    with pytest.raises(ValueError) as error:
        wake_vad.read_wake_manifest(tmp_path)

    assert str(tmp_path / wake_vad.WAKE_MANIFEST_FILE) in str(error.value)


def test_a_manifest_that_cannot_be_read_names_the_file(tmp_path, monkeypatch):
    _write_wake(tmp_path, _wake_document(tmp_path))
    manifest_path = tmp_path / wake_vad.WAKE_MANIFEST_FILE

    def refuse(self, *args, **kwargs):
        raise OSError("permission denied")

    monkeypatch.setattr(type(manifest_path), "read_bytes", refuse)

    with pytest.raises(ValueError) as error:
        wake_vad.read_wake_manifest(tmp_path)

    assert str(manifest_path) in str(error.value)


def test_a_huge_integer_threshold_names_its_key(tmp_path):
    document = _wake_document(tmp_path)
    _write_wake(tmp_path, document)
    manifest_path = tmp_path / wake_vad.WAKE_MANIFEST_FILE
    text = manifest_path.read_text(encoding="utf-8")
    manifest_path.write_text(
        text.replace('"threshold": 0.62', '"threshold": ' + "9" * 400),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="threshold"):
        wake_vad.read_wake_manifest(tmp_path)


@pytest.mark.parametrize("case", ["upper", "mixed"])
def test_a_digest_in_either_case_is_accepted(tmp_path, case):
    document = _wake_document(tmp_path)
    digest = document["sha256"]["head.onnx"]
    if case == "upper":
        spelling = digest.upper()
    else:
        spelling = "".join(
            character.upper() if index % 2 else character
            for index, character in enumerate(digest.swapcase())
        )
    document["sha256"]["head.onnx"] = spelling
    _write_wake(tmp_path, document)

    manifest = wake_vad.read_wake_manifest(tmp_path)

    assert manifest.sha256["head"] == digest


@pytest.mark.parametrize(
    "key",
    [
        "format",
        "sample_rate",
        "block_samples",
        "head",
        "melspec",
        "embedding",
        "threshold",
        "patience",
        "warmup_blocks",
        "phrase",
        "sha256",
    ],
)
def test_a_missing_key_names_itself(tmp_path, key):
    document = _wake_document(tmp_path)
    del document[key]
    _write_wake(tmp_path, document)

    with pytest.raises(ValueError, match=key):
        wake_vad.read_wake_manifest(tmp_path)


def test_an_unknown_key_names_itself(tmp_path):
    document = _wake_document(tmp_path)
    document["extra"] = 1
    _write_wake(tmp_path, document)

    with pytest.raises(ValueError, match="extra"):
        wake_vad.read_wake_manifest(tmp_path)


def _install_fake_openwakeword(monkeypatch, *, scores=None):
    """Put fake ``openwakeword`` modules in ``sys.modules``; return what was used."""
    record = {"kwargs": None, "instances": [], "scores": scores or {"a": 0.2, "b": 0.8}}

    class FakeModel:
        def __init__(self, **kwargs):
            record["kwargs"] = kwargs
            self.resets = 0
            self.seen = []
            record["instances"].append(self)

        def reset(self):
            self.resets += 1

        def predict(self, pcm):
            self.seen.append(pcm)
            return record["scores"]

    package = types.ModuleType("openwakeword")
    model_module = types.ModuleType("openwakeword.model")
    model_module.Model = FakeModel
    package.model = model_module
    monkeypatch.setitem(sys.modules, "openwakeword", package)
    monkeypatch.setitem(sys.modules, "openwakeword.model", model_module)
    return record


def _wake_files(tmp_path):
    paths = {name: tmp_path / f"{name}.onnx" for name in ("head", "melspec", "embedding")}
    for path in paths.values():
        path.write_bytes(b"")
    return paths


def _scorer(tmp_path, monkeypatch, **fake):
    record = _install_fake_openwakeword(monkeypatch, **fake)
    paths = _wake_files(tmp_path)
    score = wake_vad.openwakeword_scorer(
        paths["head"], paths["melspec"], paths["embedding"]
    )
    return score, record


def test_the_scorer_builds_the_model_from_the_three_paths_and_the_threads(
    tmp_path, monkeypatch
):
    record = _install_fake_openwakeword(monkeypatch)
    paths = _wake_files(tmp_path)

    wake_vad.openwakeword_scorer(
        paths["head"], paths["melspec"], paths["embedding"], threads=3
    )

    kwargs = record["kwargs"]
    assert kwargs["wakeword_models"] == [str(paths["head"])]
    assert kwargs["inference_framework"] == "onnx"
    assert kwargs["melspec_model_path"] == str(paths["melspec"])
    assert kwargs["embedding_model_path"] == str(paths["embedding"])
    assert kwargs["ncpu"] == 3


@pytest.mark.parametrize("threads", [True, 1.5])
def test_a_wake_thread_count_that_is_not_an_integer_is_rejected(
    tmp_path, threads, monkeypatch
):
    _install_fake_openwakeword(monkeypatch)
    paths = _wake_files(tmp_path)

    with pytest.raises(ValueError, match="threads"):
        wake_vad.openwakeword_scorer(
            paths["head"], paths["melspec"], paths["embedding"], threads=threads
        )


def test_an_unset_wake_dir_names_itself_on_the_real_path():
    with pytest.raises(ValueError, match="--wake-dir"):
        real.wake_stages(wake=real.WAKE_REAL, wake_dir=None)


def test_the_scorer_takes_the_highest_score_and_converts_to_int16_pcm(
    tmp_path, monkeypatch
):
    score, record = _scorer(
        tmp_path, monkeypatch, scores={"a": 0.25, "b": 0.75}
    )

    assert score(np.ones(wake_vad.BLOCK_SAMPLES, dtype=np.float32)) == 0.75

    pcm = record["instances"][0].seen[-1]
    assert pcm.dtype == np.int16
    assert pcm[0] == 32767


def test_the_scorer_converts_float_samples_and_clips_them_to_the_pcm_range(
    tmp_path, monkeypatch
):
    score, record = _scorer(tmp_path, monkeypatch)

    score(np.array([2.0, -2.0, 0.5, -0.5], dtype=np.float32))

    pcm = record["instances"][0].seen[-1]
    assert pcm.dtype == np.int16
    assert pcm[0] == 32767
    assert pcm[1] == -32767
    assert pcm[2] == round(0.5 * 32767)
    assert pcm[3] == round(-0.5 * 32767)


def test_the_scorer_pads_a_short_block_with_silence(tmp_path, monkeypatch):
    score, record = _scorer(tmp_path, monkeypatch)

    score(np.ones(7, dtype=np.float32))

    pcm = record["instances"][0].seen[-1]
    assert pcm.size == wake_vad.BLOCK_SAMPLES
    assert np.all(pcm[7:] == 0)


def test_the_scorer_exposes_the_model_reset(tmp_path, monkeypatch):
    score, record = _scorer(tmp_path, monkeypatch)

    score.reset()
    assert record["instances"][0].resets == 0

    score(np.ones(wake_vad.BLOCK_SAMPLES, dtype=np.float32))
    score.reset()
    assert record["instances"][0].resets == 1

    score.reset()
    assert record["instances"][0].resets == 1


class _FakeTensor:
    def __init__(self, array):
        self.array = array


def _install_fake_silero(monkeypatch, *, stamps):
    calls = {"load": [], "timestamps": []}

    torch = types.ModuleType("torch")
    torch.from_numpy = lambda array: _FakeTensor(array)
    monkeypatch.setitem(sys.modules, "torch", torch)

    silero = types.ModuleType("silero_vad")
    silero.load_silero_vad = lambda **kwargs: calls["load"].append(kwargs) or object()

    def get_speech_timestamps(tensor, model, **kwargs):
        calls["timestamps"].append((tensor, model, kwargs))
        return stamps

    silero.get_speech_timestamps = get_speech_timestamps
    monkeypatch.setitem(sys.modules, "silero_vad", silero)
    return calls


def test_the_segmenter_loads_the_onnx_model(monkeypatch):
    calls = _install_fake_silero(monkeypatch, stamps=[])

    wake_vad.silero_segmenter()

    assert calls["load"] == [{"onnx": True}]


def test_the_segmenter_slices_the_first_segment_by_sample(monkeypatch):
    stamps = [{"start": 100, "end": 200}, {"start": 300, "end": 400}]
    calls = _install_fake_silero(monkeypatch, stamps=stamps)
    audio = _ramp(512)

    segment = wake_vad.silero_segmenter(
        threshold=0.6, min_silence_ms=250, speech_pad_ms=40
    )(audio)

    assert np.array_equal(segment, audio[100:200])
    tensor, _model, kwargs = calls["timestamps"][0]
    assert np.array_equal(tensor.array, audio)
    assert tensor.array.dtype == np.float32
    assert kwargs["threshold"] == 0.6
    assert kwargs["sampling_rate"] == audio_io.SAMPLE_RATE
    assert kwargs["min_silence_duration_ms"] == 250
    assert kwargs["speech_pad_ms"] == 40


def test_the_segmenter_returns_none_for_empty_audio_without_calling_the_model(
    monkeypatch,
):
    calls = _install_fake_silero(monkeypatch, stamps=[{"start": 0, "end": 10}])

    assert wake_vad.silero_segmenter()(_ramp(0)) is None
    assert calls["timestamps"] == []


def test_the_segmenter_returns_none_when_there_are_no_stamps(monkeypatch):
    _install_fake_silero(monkeypatch, stamps=[])

    assert wake_vad.silero_segmenter()(_ramp(512)) is None


def test_the_vad_defaults_are_the_documented_ones():
    signature = inspect.signature(wake_vad.silero_segmenter)

    assert signature.parameters["threshold"].default == 0.5
    assert signature.parameters["min_silence_ms"].default == 100
    assert signature.parameters["speech_pad_ms"].default == 30


def test_the_wake_stage_keeps_its_defaults_for_the_rule_tests():
    signature = inspect.signature(wake_vad.wake_stage)

    assert signature.parameters["threshold"].default == 0.5
    assert signature.parameters["patience"].default == 1
    assert signature.parameters["warmup_blocks"].default == 0


def test_the_real_path_never_uses_the_wake_stage_defaults(tmp_path, monkeypatch):
    document = _wake_document(tmp_path)
    document["threshold"] = 0.83
    document["patience"] = 3
    document["warmup_blocks"] = 4
    _write_wake(tmp_path, document)
    _install_fake_openwakeword(monkeypatch)
    monkeypatch.setattr(
        wake_vad, "silero_segmenter", lambda **kwargs: (lambda samples: None)
    )
    seen = {}
    original = wake_vad.wake_stage

    def recording(score, **kwargs):
        seen.update(kwargs)
        return original(score, **kwargs)

    monkeypatch.setattr(wake_vad, "wake_stage", recording)

    real.wake_stages(wake=real.WAKE_REAL, wake_dir=tmp_path)

    assert seen["threshold"] == pytest.approx(0.83)
    assert seen["patience"] == 3
    assert seen["warmup_blocks"] == 4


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


def test_the_microwakeword_manifest_format_and_default_window_are_named():
    assert wake_vad.MICROWAKEWORD_FORMAT == "microwakeword-tflite/1"
    assert wake_vad.WAKE_FORMATS == (wake_vad.WAKE_FORMAT, wake_vad.MICROWAKEWORD_FORMAT)
    assert wake_vad.DEFAULT_SLIDING_WINDOW_SIZE == 5


def _microwakeword_document(tmp_path):
    """Write a single ``wake.tflite`` file and return a ``microwakeword-tflite/1`` manifest."""
    path = tmp_path / "wake.tflite"
    path.write_bytes(b"tflite-model")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return {
        "format": "microwakeword-tflite/1",
        "sample_rate": 16000,
        "block_samples": 1280,
        "model": "wake.tflite",
        "threshold": 0.85,
        "sliding_window_size": 5,
        "patience": 2,
        "warmup_blocks": 3,
        "phrase": "acorda",
        "sha256": {"wake.tflite": digest},
    }


def test_a_valid_microwakeword_folder_is_read(tmp_path):
    document = _microwakeword_document(tmp_path)
    _write_wake(tmp_path, document)

    manifest = wake_vad.read_wake_manifest(tmp_path)

    assert manifest.format == wake_vad.MICROWAKEWORD_FORMAT
    assert manifest.model == tmp_path / "wake.tflite"
    assert manifest.head is None
    assert manifest.melspec is None
    assert manifest.embedding is None
    assert manifest.threshold == pytest.approx(0.85)
    assert manifest.sliding_window_size == 5
    assert manifest.patience == 2
    assert manifest.warmup_blocks == 3
    assert manifest.phrase == "acorda"
    assert manifest.sha256 == {"model": document["sha256"]["wake.tflite"]}
    with pytest.raises(dataclasses.FrozenInstanceError):
        manifest.threshold = 0.5


@pytest.mark.parametrize("bad_format", ["__missing__", [], 123])
def test_a_missing_or_non_string_format_names_format(tmp_path, bad_format):
    document = _microwakeword_document(tmp_path)
    if bad_format == "__missing__":
        del document["format"]
    else:
        document["format"] = bad_format
    _write_wake(tmp_path, document)

    with pytest.raises(ValueError, match="format"):
        wake_vad.read_wake_manifest(tmp_path)


@pytest.mark.parametrize(
    "key",
    [
        "format",
        "sample_rate",
        "block_samples",
        "model",
        "threshold",
        "sliding_window_size",
        "patience",
        "warmup_blocks",
        "phrase",
        "sha256",
    ],
)
def test_a_missing_microwakeword_key_names_itself(tmp_path, key):
    document = _microwakeword_document(tmp_path)
    del document[key]
    _write_wake(tmp_path, document)

    with pytest.raises(ValueError, match=key):
        wake_vad.read_wake_manifest(tmp_path)


@pytest.mark.parametrize("key", ["extra", "melspec"])
def test_an_unknown_microwakeword_key_names_itself(tmp_path, key):
    document = _microwakeword_document(tmp_path)
    document[key] = "unexpected"
    _write_wake(tmp_path, document)

    with pytest.raises(ValueError, match=key):
        wake_vad.read_wake_manifest(tmp_path)


@pytest.mark.parametrize(("key", "value"), [("sample_rate", 8000), ("block_samples", 160)])
def test_a_wrong_microwakeword_fixed_value_names_its_key(tmp_path, key, value):
    document = _microwakeword_document(tmp_path)
    document[key] = value
    _write_wake(tmp_path, document)

    with pytest.raises(ValueError, match=key):
        wake_vad.read_wake_manifest(tmp_path)


@pytest.mark.parametrize(
    "value",
    ["", "sub/wake.tflite", "../wake.tflite", "wake..tflite", "sub" + chr(92) + "wake.tflite"],
)
def test_a_bad_microwakeword_model_name_names_model(tmp_path, value):
    document = _microwakeword_document(tmp_path)
    document["model"] = value
    _write_wake(tmp_path, document)

    with pytest.raises(ValueError, match="model"):
        wake_vad.read_wake_manifest(tmp_path)


def test_a_missing_microwakeword_model_file_names_model_and_folder(tmp_path):
    document = _microwakeword_document(tmp_path)
    document["model"] = "missing.tflite"
    _write_wake(tmp_path, document)

    with pytest.raises(FileNotFoundError) as error:
        wake_vad.read_wake_manifest(tmp_path)

    assert "model" in str(error.value)
    assert str(tmp_path) in str(error.value)


def test_a_microwakeword_symbolic_link_leaving_the_folder_names_model(
    tmp_path, tmp_path_factory
):
    outside = tmp_path_factory.mktemp("outside")
    document = _microwakeword_document(tmp_path)
    target = outside / "wake.tflite"
    target.write_bytes(b"outside")
    link = tmp_path / "wake.tflite"
    link.unlink()
    link.symlink_to(target)
    document["sha256"]["wake.tflite"] = hashlib.sha256(target.read_bytes()).hexdigest()
    _write_wake(tmp_path, document)

    with pytest.raises(ValueError, match="model"):
        wake_vad.read_wake_manifest(tmp_path)


@pytest.mark.parametrize("value", [True, False, 0, -1, 1.5, "5"])
def test_a_bad_sliding_window_size_names_itself(tmp_path, value):
    document = _microwakeword_document(tmp_path)
    document["sliding_window_size"] = value
    _write_wake(tmp_path, document)

    with pytest.raises(ValueError, match="sliding_window_size"):
        wake_vad.read_wake_manifest(tmp_path)


def test_a_microwakeword_wrong_digest_names_its_file(tmp_path):
    document = _microwakeword_document(tmp_path)
    document["sha256"]["wake.tflite"] = "0" * 64
    _write_wake(tmp_path, document)

    with pytest.raises(ValueError, match="wake.tflite"):
        wake_vad.read_wake_manifest(tmp_path)


def test_a_microwakeword_uppercase_digest_is_accepted(tmp_path):
    document = _microwakeword_document(tmp_path)
    digest = document["sha256"]["wake.tflite"]
    document["sha256"]["wake.tflite"] = digest.upper()
    _write_wake(tmp_path, document)

    manifest = wake_vad.read_wake_manifest(tmp_path)

    assert manifest.sha256["model"] == digest


def _install_fake_pymicro_wakeword(monkeypatch, *, frame_probs=None, frames_per_block=2):
    """Install fake ``pymicro_wakeword`` modules in ``sys.modules`` and record calls."""
    record = {
        "configs": [],
        "config_paths": [],
        "detectors": [],
        "features": [],
        "frame_probs": list(frame_probs) if frame_probs is not None else [0.25, 0.8],
        "frames_per_block": frames_per_block,
    }

    class FakeMicroWakeWord:
        def __init__(self, config, config_path):
            self.config = config
            self.resets = 0
            self.seen_features = []
            record["configs"].append(config)
            record["config_paths"].append(config_path)
            record["detectors"].append(self)

        @staticmethod
        def from_config(config_path):
            from pathlib import Path

            path = Path(config_path)
            config = json.loads(path.read_text(encoding="utf-8"))
            return FakeMicroWakeWord(config, path)

        def process_streaming_prob(self, features):
            self.seen_features.append(features)
            if not record["frame_probs"]:
                return 0.0
            if len(record["frame_probs"]) > 1:
                return record["frame_probs"].pop(0)
            return record["frame_probs"][0]

        def reset(self):
            self.resets += 1

    class FakeMicroWakeWordFeatures:
        def __init__(self):
            self.resets = 0
            self.seen_bytes = []
            record["features"].append(self)

        def process_streaming(self, audio_bytes):
            assert isinstance(audio_bytes, (bytes, bytearray))
            self.seen_bytes.append(bytes(audio_bytes))
            for idx in range(record["frames_per_block"]):
                yield np.full((1, 1, 40), float(idx), dtype=np.float32)

        def reset(self):
            self.resets += 1

    module = types.ModuleType("pymicro_wakeword")
    module.MicroWakeWord = FakeMicroWakeWord
    module.MicroWakeWordFeatures = FakeMicroWakeWordFeatures
    monkeypatch.setitem(sys.modules, "pymicro_wakeword", module)
    return record


def test_microwakeword_scorer_validates_inputs_before_import(tmp_path):
    missing = tmp_path / "missing.tflite"
    with pytest.raises(FileNotFoundError, match="model"):
        wake_vad.microwakeword_scorer(missing)

    model = tmp_path / "wake.tflite"
    model.write_bytes(b"tflite")
    for kwargs, match in (
        ({"sliding_window_size": 0}, "sliding_window_size"),
        ({"sliding_window_size": True}, "sliding_window_size"),
        ({"threshold": -0.1}, "threshold"),
        ({"threshold": float("nan")}, "threshold"),
        ({"threshold": True}, "threshold"),
        ({"phrase": 123}, "phrase"),
        ({"threads": 0}, "threads"),
        ({"threads": True}, "threads"),
    ):
        with pytest.raises(ValueError, match=match):
            wake_vad.microwakeword_scorer(model, **kwargs)


def test_microwakeword_scorer_reads_temp_config_and_cleans_temp_dir(tmp_path, monkeypatch):
    record = _install_fake_pymicro_wakeword(monkeypatch)
    model = tmp_path / "wake.tflite"
    model.write_bytes(b"tflite")

    wake_vad.microwakeword_scorer(
        model,
        sliding_window_size=7,
        threshold=0.82,
        phrase="acorda",
        threads=2,
    )

    assert len(record["configs"]) == 1
    assert record["configs"][0] == {
        "model": str(model.resolve()),
        "wake_word": "acorda",
        "trained_languages": [],
        "micro": {"probability_cutoff": 0.82, "sliding_window_size": 7},
    }
    assert not record["config_paths"][0].parent.exists()


def test_microwakeword_scorer_clips_and_pads_little_endian_pcm(tmp_path, monkeypatch):
    record = _install_fake_pymicro_wakeword(monkeypatch)
    model = tmp_path / "wake.tflite"
    model.write_bytes(b"tflite")
    score = wake_vad.microwakeword_scorer(model)

    score(np.array([2.0, -2.0, 0.5, -0.5], dtype=np.float32))

    raw = record["features"][0].seen_bytes[-1]
    assert len(raw) == wake_vad.BLOCK_SAMPLES * 2
    pcm = np.frombuffer(raw, dtype="<i2")
    assert pcm[0] == 32767
    assert pcm[1] == -32767
    assert pcm[2] == round(0.5 * 32767)
    assert pcm[3] == round(-0.5 * 32767)
    assert np.all(pcm[4:] == 0)


@pytest.mark.parametrize(
    ("frame_probs", "frames_per_block", "expected"),
    [
        ([0.1, 0.72, 0.41], 3, 0.72),
        ([None, float("nan"), float("inf"), 0.35], 4, 0.35),
        ([None, float("nan")], 2, 0.0),
        ([0.9], 0, 0.0),
    ],
)
def test_microwakeword_scorer_returns_max_finite_prob_per_block(
    tmp_path, monkeypatch, frame_probs, frames_per_block, expected
):
    _install_fake_pymicro_wakeword(
        monkeypatch, frame_probs=frame_probs, frames_per_block=frames_per_block
    )
    model = tmp_path / "wake.tflite"
    model.write_bytes(b"tflite")
    score = wake_vad.microwakeword_scorer(model)

    assert score(np.zeros(wake_vad.BLOCK_SAMPLES, dtype=np.float32)) == pytest.approx(expected)


def test_microwakeword_scorer_resets_lazily(tmp_path, monkeypatch):
    record = _install_fake_pymicro_wakeword(monkeypatch)
    model = tmp_path / "wake.tflite"
    model.write_bytes(b"tflite")
    score = wake_vad.microwakeword_scorer(model)

    score.reset()
    assert record["features"][0].resets == 0
    assert record["detectors"][0].resets == 0

    score(np.ones(wake_vad.BLOCK_SAMPLES, dtype=np.float32))
    score.reset()
    assert record["features"][0].resets == 1
    assert record["detectors"][0].resets == 1

    score.reset()
    assert record["features"][0].resets == 1
    assert record["detectors"][0].resets == 1


def test_microwakeword_scorer_integrates_with_wake_and_vad_stages(tmp_path, monkeypatch):
    _install_fake_pymicro_wakeword(
        monkeypatch,
        frame_probs=[0.0, 0.0, 0.91, 0.91, 0.1, 0.1, 0.1, 0.1],
        frames_per_block=1,
    )
    model = tmp_path / "wake.tflite"
    model.write_bytes(b"tflite")
    score = wake_vad.microwakeword_scorer(model, sliding_window_size=3, threshold=0.8)
    signal = wake_vad.WakeSignal()
    wake = wake_vad.wake_stage(
        score, threshold=0.8, patience=2, warmup_blocks=1, signal=signal
    )
    vad = wake_vad.vad_stage(lambda samples: samples, signal=signal)

    audio = _ramp(wake_vad.BLOCK_SAMPLES * 5)
    assert wake(audio) is True
    assert signal.offset == wake_vad.BLOCK_SAMPLES * 4
    assert vad(audio).size == wake_vad.BLOCK_SAMPLES

    assert wake(_ramp(wake_vad.BLOCK_SAMPLES * 2)) is False
    assert signal.offset is None
