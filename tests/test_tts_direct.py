"""Tests for direct ONNX Kokoro and Piper TTS loaders without GPL (R2-B2a)."""

import json
import subprocess
import sys
import types

import numpy as np
import pytest

from hybrid_voice_kit.bench import tts as bench_tts
from hybrid_voice_kit.tts import (
    KOKORO_SAMPLE_RATE,
    MAX_PHONEME_LENGTH,
    PIPER_BOS,
    PIPER_EOS,
    PIPER_PAD,
    KokoroDirectSynthesizer,
    PiperDirectSynthesizer,
    load_kokoro_direct,
    load_piper_direct,
    map_kokoro_to_piper_phonemes,
    phonemes_to_piper_ids,
    split_phoneme_batches,
)

HEAVY_MODULES = (
    "ctranslate2",
    "datasets",
    "espeakng_loader",
    "faster_whisper",
    "kokoro_onnx",
    "librosa",
    "onnxruntime",
    "openwakeword",
    "pandas",
    "phonemizer",
    "piper",
    "pyarrow",
    "pymicro_wakeword",
    "sherpa_onnx",
    "silero_vad",
    "soundfile",
    "torch",
    "transformers",
)


class _FakeInput:
    def __init__(self, name, type_name):
        self.name = name
        self.type = type_name


class _FakeKokoroSession:
    def __init__(self, *, token_name="input_ids", speed_type="tensor(float)"):
        self.token_name = token_name
        self.speed_type = speed_type
        self.calls = []

    def get_inputs(self):
        return [
            _FakeInput(self.token_name, "tensor(int64)"),
            _FakeInput("style", "tensor(float)"),
            _FakeInput("speed", self.speed_type),
        ]

    def run(self, output_names, inputs):
        assert output_names is None
        self.calls.append(inputs)
        n_tokens = inputs[self.token_name].shape[1]
        return [np.full((1, n_tokens * 2), 0.25, dtype=np.float32)]


class _FakePiperSession:
    def __init__(self):
        self.calls = []

    def run(self, output_names, inputs):
        assert output_names is None
        self.calls.append(inputs)
        n_ids = inputs["input"].shape[1]
        return [np.full((1, 1, 1, n_ids), 0.1, dtype=np.float32)]


def _piper_config(*, num_speakers=1):
    return {
        "audio": {"sample_rate": 22050, "quality": "medium"},
        "num_speakers": num_speakers,
        "inference": {"noise_scale": 0.5, "length_scale": 1.0, "noise_w": 0.333},
        "phoneme_id_map": {
            PIPER_PAD: [0],
            PIPER_BOS: [1],
            PIPER_EOS: [2],
            " ": [3],
            "!": [4],
            ",": [8],
            ".": [10],
            '"': [150],
            "a": [14],
            "b": [15],
            "d": [17],
            "e": [18],
            "i": [21],
            "k": [23],
            "l": [24],
            "m": [25],
            "n": [26],
            "o": [27],
            "p": [28],
            "s": [31],
            "t": [32],
            "u": [33],
            "\u0250": [50],
            "\u0254": [54],
            "\u025b": [61],
            "\u0261": [66],
            "\u0272": [82],
            "\u027e": [92],
            "\u0281": [94],
            "\u0283": [96],
            "\u028e": [104],
            "\u0292": [108],
            "\u02c8": [120],
            "\u0303": [141],
        },
    }


def _install_fake_onnxruntime(monkeypatch, *, make_session):
    recorded = []

    class _FakeOptions:
        def __init__(self):
            self.intra_op_num_threads = 0
            self.inter_op_num_threads = 0

    def _create_session(path, *, sess_options, providers):
        session = make_session(path)
        recorded.append((path, sess_options, providers, session))
        return session

    module = types.ModuleType("onnxruntime")
    module.SessionOptions = _FakeOptions
    module.InferenceSession = _create_session
    monkeypatch.setitem(sys.modules, "onnxruntime", module)
    return recorded


def test_importing_direct_tts_modules_loads_no_heavy_libraries():
    script = (
        "import sys; "
        "import hybrid_voice_kit.tts; "
        "import hybrid_voice_kit.tts.kokoro_direct; "
        "import hybrid_voice_kit.tts.piper_direct; "
        f"loaded = sorted(m for m in {HEAVY_MODULES!r} if m in sys.modules); "
        "assert loaded == [], f'loaded heavy modules: {loaded}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_split_phoneme_batches_splits_long_strings_within_limit():
    assert split_phoneme_batches("   \n\t  ") == []
    short = "o\u02c8la, \u02c8mu\u0303du!"
    assert split_phoneme_batches(short) == [short]

    sentence = "o\u02c8la, \u02c8mu\u0303du! " * 60
    batches = split_phoneme_batches(sentence, max_length=120)
    assert len(batches) > 1
    assert all(0 < len(batch) <= 120 for batch in batches)
    assert " ".join(batches) == " ".join(sentence.split())

    unbroken = "a" * 65
    assert split_phoneme_batches(unbroken, max_length=20) == [
        "a" * 20,
        "a" * 20,
        "a" * 20,
        "a" * 5,
    ]


def _write_npz(path, **arrays):
    with path.open("wb") as handle:
        np.savez(handle, **arrays)


@pytest.mark.parametrize(
    ("token_name", "speed_type", "speed", "expected_speed_dtype"),
    [
        ("input_ids", "tensor(float)", 1.0, np.float32),
        ("tokens", "tensor(int64)", 1.6, np.int64),
    ],
)
def test_kokoro_direct_supports_both_graph_signatures(
    tmp_path, token_name, speed_type, speed, expected_speed_dtype
):
    voices_path = tmp_path / "voices-v1.0.bin"
    _write_npz(voices_path, pf_dora=np.arange(10 * 256, dtype=np.float32).reshape(10, 1, 256))
    session = _FakeKokoroSession(token_name=token_name, speed_type=speed_type)

    synth = KokoroDirectSynthesizer(session, voices_path, voice_name="pf_dora", speed=speed)
    samples, rate = synth.synthesize("Bom dia!")

    assert rate == KOKORO_SAMPLE_RATE
    assert samples.dtype == np.float32
    assert samples.ndim == 1
    assert len(session.calls) == 1
    call = session.calls[0]
    ids = call[token_name]
    assert ids.dtype == np.int64
    assert ids[0, 0] == 0 and ids[0, -1] == 0
    assert call["style"].shape == (1, 256)
    assert call["speed"].dtype == expected_speed_dtype
    if expected_speed_dtype is np.int64:
        assert call["speed"].tolist() == [2]


def test_kokoro_direct_chunks_long_texts_and_validates_inputs(tmp_path):
    voices_path = tmp_path / "voices.npz"
    np.savez(voices_path, pf_dora=np.ones((MAX_PHONEME_LENGTH, 256), dtype=np.float32))
    session = _FakeKokoroSession()
    synth = KokoroDirectSynthesizer(session, voices_path, voice_name="pf_dora")

    long_text = "Bom dia, tudo bem? " * 60
    samples, rate = synth.synthesize(long_text)
    assert rate == KOKORO_SAMPLE_RATE
    assert len(session.calls) >= 2
    assert samples.size > 0

    with pytest.raises(ValueError, match="speed"):
        KokoroDirectSynthesizer(session, voices_path, voice_name="pf_dora", speed=0.4)
    with pytest.raises(ValueError, match="unknown Kokoro voice"):
        KokoroDirectSynthesizer(session, voices_path, voice_name="missing")
    with pytest.raises(ValueError, match="produced no phonemes"):
        synth.synthesize("😀")


def test_kokoro_direct_rejects_missing_files_before_importing_ort(tmp_path):
    model = tmp_path / "kokoro-v1.0.onnx"
    voices = tmp_path / "voices-v1.0.bin"
    with pytest.raises(FileNotFoundError, match="voices file"):
        load_kokoro_direct(model, voices, voice_name="pf_dora")
    _write_npz(voices, pf_dora=np.ones((4, 1, 256), dtype=np.float32))
    with pytest.raises(FileNotFoundError, match="model file"):
        load_kokoro_direct(model, voices, voice_name="pf_dora")


def test_piper_direct_maps_kokoro_affricates_and_streams_sentences():
    mapped = map_kokoro_to_piper_phonemes("\u02c8\u02a7i\u0250 \u02c8\u02a4i\u0250\u2014\u2026\u201coi\u201d")
    assert mapped == '\u02c8t\u0283i\u0250 \u02c8d\u0292i\u0250,."oi"'

    cfg = _piper_config()
    ids = phonemes_to_piper_ids("\u02c8\u02a7i", cfg["phoneme_id_map"])
    assert ids == [1, 120, 0, 32, 0, 96, 0, 21, 0, 2]
    assert phonemes_to_piper_ids("   ", cfg["phoneme_id_map"]) == []

    session = _FakePiperSession()
    synth = PiperDirectSynthesizer(session, cfg)
    chunks = list(synth.stream("Bom dia! Tudo bem?"))
    assert len(chunks) == 2
    assert all(rate == 22050 and chunk.dtype == np.float32 for chunk, rate in chunks)

    call = session.calls[0]
    assert call["input"].dtype == np.int64
    assert call["input_lengths"].tolist() == [call["input"].shape[1]]
    assert np.allclose(call["scales"], np.array([0.5, 1.0, 0.333], dtype=np.float32))
    assert "sid" not in call

    whole, rate = synth.synthesize("Bom dia! Tudo bem?")
    assert rate == 22050
    assert whole.size == sum(chunk.size for chunk, _ in chunks)


def test_piper_direct_supports_multispeaker_and_rejects_bad_inputs(tmp_path):
    cfg = _piper_config(num_speakers=3)
    session = _FakePiperSession()
    synth = PiperDirectSynthesizer(session, cfg, speaker_id=2)
    synth.synthesize("Dia!")
    assert session.calls[0]["sid"].tolist() == [2]

    with pytest.raises(ValueError, match="speaker_id"):
        PiperDirectSynthesizer(session, cfg, speaker_id=5)
    with pytest.raises(ValueError, match="produced no phonemes"):
        synth.synthesize("😀")

    cfg_path = tmp_path / "pt_BR-cadu-medium.onnx.json"
    model_path = tmp_path / "pt_BR-cadu-medium.onnx"
    with pytest.raises(FileNotFoundError, match="config file"):
        load_piper_direct(model_path, cfg_path)
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="model file"):
        load_piper_direct(model_path, cfg_path)


@pytest.mark.parametrize(
    "voice_id",
    ["kokoro-pt-pf_dora-direct", "kokoro-pt-pm_alex-direct", "piper-pt-cadu-direct"],
)
def test_bench_tts_load_voice_uses_direct_cpu_onnx_without_gpl_wrappers(
    tmp_path, monkeypatch, voice_id
):
    _write_npz(
        tmp_path / "voices-v1.0.bin",
        pf_dora=np.ones((8, 1, 256), dtype=np.float32),
        pm_alex=np.ones((8, 1, 256), dtype=np.float32),
    )
    (tmp_path / "kokoro-v1.0.onnx").write_bytes(b"fake-kokoro")
    (tmp_path / "pt_BR-cadu-medium.onnx").write_bytes(b"fake-piper")
    (tmp_path / "pt_BR-cadu-medium.onnx.json").write_text(
        json.dumps(_piper_config()), encoding="utf-8"
    )

    def make_session(path):
        return _FakePiperSession() if "cadu" in path else _FakeKokoroSession()

    recorded = _install_fake_onnxruntime(monkeypatch, make_session=make_session)
    voice = bench_tts.load_voice(voice_id, threads=3, model_dir=tmp_path)
    samples, rate = voice.synthesize("Bom dia! Custa R$ 12,50.")

    assert len(recorded) == 1
    _path, options, providers, _session = recorded[0]
    assert providers == ["CPUExecutionProvider"]
    assert options.intra_op_num_threads == 3
    assert options.inter_op_num_threads == 1
    assert rate == (22050 if "piper" in voice_id else 24000)
    assert len(samples) > 0
    if "piper" in voice_id:
        assert voice.stream is not None
        assert len(list(voice.stream("Bom dia! Tudo bem?"))) == 2
    else:
        assert voice.stream is None
    for forbidden in ("kokoro_onnx", "piper", "phonemizer", "espeakng_loader"):
        assert forbidden not in sys.modules
