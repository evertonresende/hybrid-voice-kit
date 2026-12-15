"""Tests of ``--backends real``, with every loader replaced by a stub (T22).

Nothing here loads a model. The STT and TTS registries of the benchmark modules
are swapped for recorders, the decision path is driven by a temporary
``head.npz`` and ``config.json`` written by the test, and the two heavy pieces
the decision and wake stages import are fake modules in ``sys.modules`` (or
fake loaders): ``torch`` only records the thread count and the real wake word
and VAD loaders are replaced by plain callables. The audio is synthetic: a tone
and silence, never a recording of a person.
"""

import hashlib
import json
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from hybrid_voice_kit.bench import stt as bench_stt
from hybrid_voice_kit.bench import tts as bench_tts
from hybrid_voice_kit.decision import train as decision_train
from hybrid_voice_kit.decision.intents import INTENT_IDS, OTHER
from hybrid_voice_kit.decision.metrics import NO_THRESHOLD
from hybrid_voice_kit.pipeline import __main__ as cli
from hybrid_voice_kit.pipeline import audio_io, core, real, stubs, wake_vad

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

STT_ID = "whisper-small-ct2"
TTS_ID = "piper-pt-faber"
WAKE_FILES = ("head", "melspec", "embedding")
WAKE_NAMES = {
    "head": "head.onnx",
    "melspec": "melspectrogram.onnx",
    "embedding": "embedding_model.onnx",
}


def _record_loaders(monkeypatch):
    """Swap both benchmark registries for recorders; return the call record."""
    calls = {"stt": [], "tts": [], "wake": [], "vad": []}

    def stt_loader(model_dir, threads):
        calls["stt"].append({"model_dir": model_dir, "threads": threads})

        def transcribe(path):
            return "toca minha playlist"

        return transcribe

    def tts_loader(voice_id, model_dir, threads):
        calls["tts"].append(
            {"voice_id": voice_id, "model_dir": model_dir, "threads": threads}
        )
        return bench_tts.Voice(synthesize=lambda text: (np.zeros(24_000, np.float32), 24_000))

    for backend_id in bench_stt.BACKENDS:
        monkeypatch.setitem(bench_stt.BACKENDS, backend_id, stt_loader)
    for voice_id in bench_tts.VOICES:
        monkeypatch.setitem(bench_tts.VOICES, voice_id, tts_loader)
    return calls


def _record_wake(monkeypatch, calls):
    """Replace the two wake loaders with recorders, keeping the real stages."""

    def scorer(head, melspec, embedding, *, threads=1):
        calls["wake"].append(
            {"head": head, "melspec": melspec, "embedding": embedding, "threads": threads}
        )

        def score(block):
            return 1.0

        return score

    def segmenter():
        calls["vad"].append(True)

        def segment(samples):
            return samples

        return segment

    monkeypatch.setattr(wake_vad, "openwakeword_scorer", scorer)
    monkeypatch.setattr(wake_vad, "silero_segmenter", segmenter)


def _write_head(directory, *, temperature=2.0, tau=0.4, target="play_music", **overrides):
    """Write a small but real ``head.npz`` and ``config.json`` in ``directory``.

    The head puts its one non-zero weight on ``target``'s column, so a feature
    row with a positive first column makes ``target`` the top intent and a
    negative one makes the four zero columns tie. ``INTENT_IDS`` order is the
    label index, so the tie is broken by ``argmax`` to the first of them.
    """
    features = 3
    classes = len(INTENT_IDS)
    weights = np.zeros((features, classes), dtype=np.float64)
    weights[0, INTENT_IDS.index(target)] = 1.0
    bias = np.zeros(classes, dtype=np.float64)
    decision_train.save_head(directory / decision_train.HEAD_FILE, {"weights": weights, "bias": bias})
    config = {
        "labels": list(INTENT_IDS),
        "prompt": decision_train.PROMPT_TEMPLATE,
        "pooling": decision_train.POOLING,
        "model_id": "org/backbone",
        "revision": "0000000000000000000000000000000000000000",
        "temperature": temperature,
        "tau": tau,
    }
    config.update(overrides)
    (directory / decision_train.CONFIG_FILE).write_text(
        json.dumps(config), encoding="utf-8"
    )
    return directory


def _fake_backbone(monkeypatch, features=(1.0, 0.0, 0.0), calls=None):
    """Replace the backbone load and the embedding with pure numpy stand-ins.

    ``calls["backbone"]`` records the ``(model_id, revision, kwargs)`` of the
    load, so a test can check the device and the thread count the stage asked
    for, and ``calls["threads"]`` records what ``torch.set_num_threads`` got.
    """
    calls = {} if calls is None else calls
    calls.setdefault("backbone", [])
    calls.setdefault("threads", [])
    fake_torch = types.ModuleType("torch")
    fake_torch.set_num_threads = calls["threads"].append
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    def load_backbone(model_id, revision=None, **kwargs):
        calls["backbone"].append({"model_id": model_id, "revision": revision, **kwargs})
        return {"model_id": model_id, "revision": revision}

    def embed(texts, backbone, **kwargs):
        return np.tile(np.asarray(features, dtype=np.float64), (len(texts), 1))

    monkeypatch.setattr(decision_train, "load_backbone", load_backbone)
    monkeypatch.setattr(decision_train, "embed", embed)
    return calls


def _wake_folder(tmp_path, *, threshold=0.5, patience=1, warmup_blocks=0):
    """Write a synthetic wake folder with its three files and their digests."""
    digests = {}
    for key in WAKE_FILES:
        name = WAKE_NAMES[key]
        path = tmp_path / name
        path.write_bytes(key.encode())
        digests[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    document = {
        "format": "openwakeword-onnx/1",
        "sample_rate": 16000,
        "block_samples": 1280,
        "head": WAKE_NAMES["head"],
        "melspec": WAKE_NAMES["melspec"],
        "embedding": WAKE_NAMES["embedding"],
        "threshold": threshold,
        "patience": patience,
        "warmup_blocks": warmup_blocks,
        "phrase": "acorda",
        "sha256": digests,
    }
    (tmp_path / "wake.json").write_text(json.dumps(document), encoding="utf-8")
    return tmp_path


def _real_flags(tmp_path, *, extra=()):
    folder = _wake_folder(tmp_path)
    return [
        "--backends",
        "real",
        "--stt",
        STT_ID,
        "--tts",
        TTS_ID,
        "--decision-dir",
        str(_write_head(tmp_path / "head")),
        "--wake-dir",
        str(folder),
        *extra,
    ]


@pytest.fixture(autouse=True)
def _no_heavy_loader(monkeypatch):
    """Keep the two wake loaders light on every path, including ``--wake stub``.

    ``--wake stub`` keeps the real Silero VAD, so a path that builds the wake
    pair would import ``silero_vad``. The default here is the stub energy gate,
    which has the same ``segmenter(samples) -> samples | None`` shape, so a test
    that does not care about the VAD still gets a coherent pair and no heavy
    import. The real wake word raises: a test that means it records the loader
    with :func:`_record_wake`.
    """

    def refuse_scorer(*_args, **_kwargs):
        raise AssertionError("the openWakeWord scorer was loaded; record it in the test")

    def refuse_mww_scorer(*_args, **_kwargs):
        raise AssertionError("the microWakeWord scorer was loaded; record it in the test")

    monkeypatch.setattr(wake_vad, "silero_segmenter", stubs.energy_vad)
    monkeypatch.setattr(wake_vad, "openwakeword_scorer", refuse_scorer)
    monkeypatch.setattr(wake_vad, "microwakeword_scorer", refuse_mww_scorer)


def test_build_stages_maps_each_flag_to_the_loader_it_names(tmp_path, monkeypatch):
    calls = _record_loaders(monkeypatch)
    _fake_backbone(monkeypatch)
    stages = real.build_stages(
        server_url="http://127.0.0.1:1/v1",
        server_model="modelo-de-teste",
        stt=STT_ID,
        tts=TTS_ID,
        decision_dir=_write_head(tmp_path / "head"),
        wake=real.WAKE_STUB,
        threads=3,
    )

    assert isinstance(stages, core.Stages)
    assert calls["stt"] == [
        {"model_dir": bench_stt.DEFAULT_MODEL_ROOT / STT_ID, "threads": 3}
    ]
    assert calls["tts"] == [{"voice_id": TTS_ID, "model_dir": bench_tts.DEFAULT_MODEL_ROOT, "threads": 3}]


def test_the_stt_stage_of_a_flag_is_the_one_the_registry_loads(tmp_path, monkeypatch):
    calls = _record_loaders(monkeypatch)

    stt = real.stt_stage(STT_ID, threads=2)
    transcript = stt(np.ones(audio_io.SAMPLE_RATE, dtype=np.float32))

    assert transcript == "toca minha playlist"
    assert calls["stt"] == [
        {"model_dir": bench_stt.DEFAULT_MODEL_ROOT / STT_ID, "threads": 2}
    ]


def test_the_stt_stage_writes_a_16_khz_mono_wav_and_removes_it(tmp_path, monkeypatch):
    seen = {}

    def stt_loader(model_dir, threads):
        def transcribe(path):
            seen["path"] = path
            samples, rate = audio_io.read_wav(path)
            seen["rate"] = rate
            seen["samples"] = samples
            return "oi"

        return transcribe

    monkeypatch.setitem(bench_stt.BACKENDS, STT_ID, stt_loader)
    audio = np.linspace(-0.5, 0.5, 1600, dtype=np.float32)

    assert real.stt_stage(STT_ID)(audio) == "oi"

    assert seen["rate"] == audio_io.SAMPLE_RATE
    assert np.allclose(seen["samples"], audio, atol=1.0 / 32768.0 + 1e-7)
    assert not Path(seen["path"]).exists()


def test_the_tts_stage_resamples_the_voice_to_16_khz(tmp_path, monkeypatch):
    def tts_loader(voice_id, model_dir, threads):
        return bench_tts.Voice(
            synthesize=lambda text: (np.ones(24_000, dtype=np.float32), 24_000)
        )

    monkeypatch.setitem(bench_tts.VOICES, TTS_ID, tts_loader)

    samples = real.tts_stage(TTS_ID)("uma resposta")

    assert samples.dtype == np.float32
    assert samples.size == 16_000


def test_a_voice_already_at_16_khz_comes_back_unchanged(monkeypatch):
    kept = np.linspace(-1.0, 1.0, 1600, dtype=np.float32)

    monkeypatch.setitem(
        bench_tts.VOICES,
        TTS_ID,
        lambda voice_id, model_dir, threads: bench_tts.Voice(
            synthesize=lambda text: (kept, 16_000)
        ),
    )

    assert np.array_equal(real.tts_stage(TTS_ID)("oi"), kept)


def test_the_wake_stub_replaces_only_the_wake_word(monkeypatch):
    """``--wake stub`` keeps the real Silero VAD, which reads from sample zero."""
    calls = _record_loaders(monkeypatch)
    _record_wake(monkeypatch, calls)
    audio = np.linspace(-0.5, 0.5, audio_io.SAMPLE_RATE, dtype=np.float32)

    wake, vad = real.wake_stages(wake=real.WAKE_STUB)

    assert wake(audio) is True
    assert vad(audio) is not None
    assert calls["wake"] == []
    assert calls["vad"] == [True]


def test_the_real_wake_pair_shares_one_signal(tmp_path, monkeypatch):
    """The VAD sees the audio from the end of the block that fired the wake word."""
    block = wake_vad.BLOCK_SAMPLES
    spoken = np.zeros(block * 4, dtype=np.float32)
    spoken[block:] = 0.5

    def fake_scorer(head, melspec, embedding, *, threads=1):
        def score(one_block):
            return 1.0 if np.any(one_block) else 0.0

        return score

    seen = {}

    def fake_segmenter():
        def segment(samples):
            seen["start"] = float(samples[0])
            return samples[:10]

        return segment

    monkeypatch.setattr(wake_vad, "openwakeword_scorer", fake_scorer)
    monkeypatch.setattr(wake_vad, "silero_segmenter", fake_segmenter)
    folder = _wake_folder(tmp_path)

    wake, vad = real.wake_stages(wake=real.WAKE_REAL, wake_dir=folder)

    assert wake(spoken) is True
    speech = vad(spoken)
    assert speech is not None and speech.size == 10
    assert seen["start"] == pytest.approx(0.5)


def test_an_unknown_wake_backend_lists_the_known_ones():
    with pytest.raises(ValueError, match="real"):
        real.wake_stages(wake="talvez")


def test_an_unknown_stt_id_lists_the_valid_ones():
    """The third id, ``whisper-small-int8``, must be in the list too (T27)."""
    with pytest.raises(ValueError) as error:
        real.check_flags("nao-existe", TTS_ID)

    message = str(error.value)
    for stt_id in ("parakeet-v3-int8", "whisper-small-ct2", "whisper-small-int8"):
        assert stt_id in message


def test_an_unknown_tts_id_lists_the_valid_ones():
    with pytest.raises(ValueError, match="piper-pt-faber"):
        real.check_flags(STT_ID, "nao-existe")


@pytest.mark.parametrize(("stt", "tts", "flag"), [(None, TTS_ID, "--stt"), (STT_ID, None, "--tts")])
def test_a_flag_left_unset_names_itself(stt, tts, flag):
    with pytest.raises(ValueError, match=flag):
        real.check_flags(stt, tts)


def test_build_stages_checks_the_ids_before_any_model(tmp_path, monkeypatch):
    calls = _record_loaders(monkeypatch)

    with pytest.raises(ValueError, match="nao-existe"):
        real.build_stages(
            server_url="http://127.0.0.1:1/v1",
            server_model="modelo-de-teste",
            stt="nao-existe",
            tts=TTS_ID,
            decision_dir=_write_head(tmp_path / "head"),
            wake=real.WAKE_STUB,
        )

    assert calls["stt"] == [] and calls["tts"] == []


def test_a_decision_dir_without_a_head_names_the_missing_file(tmp_path):
    directory = tmp_path / "head"
    directory.mkdir()

    with pytest.raises(FileNotFoundError, match="head.npz"):
        real.read_config(directory)


def test_a_decision_dir_that_is_not_a_directory_names_the_flag(tmp_path):
    with pytest.raises(FileNotFoundError, match="--decision-dir"):
        real.read_config(tmp_path / "nao-existe")


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"labels": ["a", "b"]}, "labels"),
        ({"prompt": "outro prompt"}, "prompt"),
        ({"pooling": "cls"}, "pooling"),
        ({"temperature": 0.0}, "temperature"),
        ({"temperature": "2"}, "temperature"),
        ({"temperature": float("inf")}, "temperature"),
        ({"temperature": float("nan")}, "temperature"),
        ({"tau": -1.0}, "tau"),
        ({"tau": None}, "tau"),
        ({"tau": float("inf")}, "tau"),
        ({"tau": float("nan")}, "tau"),
        ({"model_id": ""}, "model_id"),
        ({"model_id": "   "}, "model_id"),
        ({"model_id": 3}, "model_id"),
    ],
)
def test_a_config_this_build_cannot_read_is_refused(tmp_path, overrides, message):
    directory = _write_head(tmp_path / "head", **overrides)

    with pytest.raises(ValueError, match=message):
        real.read_config(directory)


@pytest.mark.parametrize("document", [[], ["tau"], "config"])
def test_a_config_that_is_not_an_object_is_refused(tmp_path, document):
    directory = _write_head(tmp_path / "head")
    (directory / decision_train.CONFIG_FILE).write_text(json.dumps(document), encoding="utf-8")

    with pytest.raises(ValueError, match="JSON object"):
        real.read_config(directory)


def test_a_bool_temperature_is_refused(tmp_path):
    directory = _write_head(tmp_path / "head", temperature=True)

    with pytest.raises(ValueError, match="temperature"):
        real.read_config(directory)


def test_the_decision_backbone_is_loaded_on_the_cpu_with_the_threads_of_the_flag(
    tmp_path, monkeypatch
):
    """The loop is measured on the CPU, so the head must not take CUDA there."""
    calls = _fake_backbone(monkeypatch, features=(1.0, 0.0, 0.0))
    directory = _write_head(tmp_path / "head", revision="a-revision")

    real.decision_stage(directory, threads=3)("toca minha playlist")

    assert calls["backbone"] == [
        {"model_id": "org/backbone", "revision": "a-revision", "device": "cpu"}
    ]
    assert calls["threads"] == [3]


def test_the_decision_stage_defaults_to_one_cpu_thread(tmp_path, monkeypatch):
    calls = _fake_backbone(monkeypatch, features=(1.0, 0.0, 0.0))

    real.decision_stage(_write_head(tmp_path / "head"))("texto")

    assert calls["threads"] == [real.DEFAULT_THREADS]
    assert calls["backbone"][0]["device"] == "cpu"


@pytest.mark.parametrize("threads", [0, -1, 1.5, True])
def test_the_decision_stage_refuses_a_bad_thread_count(tmp_path, monkeypatch, threads):
    _fake_backbone(monkeypatch)

    with pytest.raises(ValueError, match="threads"):
        real.decision_stage(_write_head(tmp_path / "head"), threads=threads)


def test_a_head_with_one_column_per_wrong_label_count_is_refused(tmp_path, monkeypatch):
    _fake_backbone(monkeypatch)
    directory = _write_head(tmp_path / "head")
    weights = np.zeros((3, len(INTENT_IDS) + 1), dtype=np.float64)
    decision_train.save_head(
        directory / decision_train.HEAD_FILE,
        {"weights": weights, "bias": np.zeros(len(INTENT_IDS) + 1)},
    )

    with pytest.raises(ValueError, match="one column per intent"):
        real.decision_stage(directory)


def test_a_head_whose_feature_size_disagrees_with_the_config_is_refused(tmp_path, monkeypatch):
    _fake_backbone(monkeypatch)
    directory = _write_head(tmp_path / "head", feature_size=99)

    with pytest.raises(ValueError, match="feature_size|feature columns"):
        real.decision_stage(directory)


def test_the_decision_stage_divides_the_logits_by_the_temperature(tmp_path, monkeypatch):
    _fake_backbone(monkeypatch, features=(1.0, 0.0, 0.0))
    directory = _write_head(tmp_path / "head", temperature=2.0)

    intent, probability = real.decision_stage(directory)("toca minha playlist")

    logits = np.zeros(len(INTENT_IDS))
    logits[INTENT_IDS.index("play_music")] = 1.0
    scaled = np.exp(logits / 2.0) / np.exp(logits / 2.0).sum()
    assert intent == "play_music"
    assert probability == pytest.approx(float(scaled[INTENT_IDS.index("play_music")]))


def test_the_decision_stage_reports_the_temperature_of_its_own_config(tmp_path, monkeypatch):
    _fake_backbone(monkeypatch, features=(1.0, 0.0, 0.0))

    cold = real.decision_stage(_write_head(tmp_path / "zero", temperature=0.5))
    warm = real.decision_stage(_write_head(tmp_path / "um", temperature=8.0))

    assert cold("texto")[1] > warm("texto")[1]


def test_the_trained_tau_is_the_one_the_config_stored(tmp_path):
    config = real.read_config(_write_head(tmp_path / "head", tau=0.31))

    assert real.trained_tau(config) == pytest.approx(0.31)


def _record_run_tau(monkeypatch):
    """Record the tau ``run`` hands the loop, and still run the real loop."""
    seen = {}
    original = core.run_turn

    def recording(audio, stages, tau, **kwargs):
        seen["tau"] = tau
        return original(audio, stages, tau, **kwargs)

    monkeypatch.setattr(cli.core, "run_turn", recording)
    return seen


def _stub_models(monkeypatch, transcript="toca minha playlist"):
    """A transcript and a tone, so ``run`` needs no model on the real path."""
    _fake_backbone(monkeypatch, features=(1.0, 0.0, 0.0))
    monkeypatch.setitem(
        bench_stt.BACKENDS, STT_ID, lambda model_dir, threads: (lambda path: transcript)
    )
    monkeypatch.setitem(
        bench_tts.VOICES,
        TTS_ID,
        lambda voice_id, model_dir, threads: bench_tts.Voice(
            synthesize=lambda text: (np.full(1600, 0.1, np.float32), 16_000)
        ),
    )


def test_run_takes_the_trained_tau_when_the_flag_is_absent(tmp_path, monkeypatch):
    """``run`` passes the config's tau to the loop, not the stub default."""
    seen = _record_run_tau(monkeypatch)
    _stub_models(monkeypatch)
    in_path = audio_io.write_wav(tmp_path / "entrada.wav", np.zeros(4800, np.float32))

    cli.run(
        in_path,
        tmp_path / "saida.wav",
        server_url="http://127.0.0.1:1/v1",
        server_model="modelo-de-teste",
        backends=cli.REAL_BACKENDS,
        stt=STT_ID,
        tts=TTS_ID,
        decision_dir=_write_head(tmp_path / "head", tau=0.37),
        wake=real.WAKE_STUB,
    )

    assert seen["tau"] == pytest.approx(0.37)


def test_an_explicit_tau_still_wins_on_the_real_path(tmp_path, monkeypatch):
    seen = _record_run_tau(monkeypatch)
    _stub_models(monkeypatch)
    in_path = audio_io.write_wav(tmp_path / "entrada.wav", np.zeros(4800, np.float32))

    cli.run(
        in_path,
        tmp_path / "saida.wav",
        server_url="http://127.0.0.1:1/v1",
        server_model="modelo-de-teste",
        tau=0.9,
        backends=cli.REAL_BACKENDS,
        stt=STT_ID,
        tts=TTS_ID,
        decision_dir=_write_head(tmp_path / "head", tau=0.37),
        wake=real.WAKE_STUB,
    )

    assert seen["tau"] == pytest.approx(0.9)


def test_a_decision_stage_that_labels_other_sends_the_turn_to_the_server(tmp_path, monkeypatch):
    """The isolated stage labels ``other``, and the loop routes that to the server."""
    _stub_models(monkeypatch, transcript="uma pergunta aberta")
    monkeypatch.setattr(
        real, "decision_stage", lambda *args, **kwargs: (lambda text: (OTHER, 0.5))
    )
    server_calls = []

    def server(transcript):
        server_calls.append(transcript)
        return "resposta do servidor"

    stages = real.build_stages(
        server_url="http://127.0.0.1:1/v1",
        server_model="modelo-de-teste",
        stt=STT_ID,
        tts=TTS_ID,
        decision_dir=_write_head(tmp_path / "head"),
        wake=real.WAKE_STUB,
    )
    stages = core.Stages(
        wake=stages.wake,
        vad=stages.vad,
        stt=stages.stt,
        decide=stages.decide,
        server=server,
        tts=stages.tts,
    )

    result = core.run_turn(np.ones(4800, np.float32), stages, 0.3)

    assert result.intent == OTHER
    assert result.route == core.SERVER_ROUTE
    assert server_calls == ["uma pergunta aberta"]


def test_no_threshold_sends_a_known_intent_to_the_server(tmp_path, monkeypatch):
    """``NO_THRESHOLD`` is above every probability, so even a known intent leaves."""
    _stub_models(monkeypatch, transcript="toca minha playlist")
    server_calls = []

    def server(transcript):
        server_calls.append(transcript)
        return "resposta do servidor"

    stages = real.build_stages(
        server_url="http://127.0.0.1:1/v1",
        server_model="modelo-de-teste",
        stt=STT_ID,
        tts=TTS_ID,
        decision_dir=_write_head(tmp_path / "head"),
        wake=real.WAKE_STUB,
    )
    stages = core.Stages(
        wake=stages.wake,
        vad=stages.vad,
        stt=stages.stt,
        decide=stages.decide,
        server=server,
        tts=stages.tts,
    )

    result = core.run_turn(np.ones(4800, np.float32), stages, NO_THRESHOLD)

    assert result.intent == "play_music"
    assert result.route == core.SERVER_ROUTE
    assert server_calls == ["toca minha playlist"]


def _cli_run(tmp_path, monkeypatch, *, extra=()):
    """Run ``cli.main`` on the real path with the flags of ``_real_flags``.

    The input is a 16 kHz mono 16-bit wav the CLI reads before building the
    stages, and every loader is the stub of the caller's monkeypatch. Returns
    the exit status.
    """
    in_path = audio_io.write_wav(tmp_path / "entrada.wav", np.ones(4800, np.float32) * 0.2)
    argv = [
        "--in",
        str(in_path),
        "--out",
        str(tmp_path / "saida.wav"),
        "--server-url",
        "http://127.0.0.1:1/v1",
        "--server-model",
        "modelo-de-teste",
        *_real_flags(tmp_path, extra=extra),
    ]
    return cli.main(argv)


def test_the_cli_maps_every_real_flag_to_the_loader_it_names(tmp_path, monkeypatch):
    """Acceptance 1: ``--backends real`` maps each flag to the right loader."""
    calls = _record_loaders(monkeypatch)
    _record_wake(monkeypatch, calls)
    seen = _fake_backbone(monkeypatch, features=(1.0, 0.0, 0.0))
    seen["tau"] = None
    original = core.run_turn

    def recording(audio, stages, tau, **kwargs):
        seen["tau"] = tau
        return original(audio, stages, tau, **kwargs)

    monkeypatch.setattr(cli.core, "run_turn", recording)
    folder = _wake_folder(tmp_path)
    head = _write_head(tmp_path / "head", tau=0.42, revision="a-revision")

    status = cli.main(
        [
            "--in",
            str(audio_io.write_wav(tmp_path / "entrada.wav", np.ones(4800, np.float32) * 0.2)),
            "--out",
            str(tmp_path / "saida.wav"),
            "--server-url",
            "http://127.0.0.1:1/v1",
            "--server-model",
            "modelo-de-teste",
            "--backends",
            "real",
            "--stt",
            STT_ID,
            "--tts",
            TTS_ID,
            "--decision-dir",
            str(head),
            "--wake",
            real.WAKE_REAL,
            "--wake-dir",
            str(folder),
            "--threads",
            "3",
            "--tau",
            "0.77",
        ]
    )

    assert status == 0
    assert calls["stt"] == [
        {"model_dir": bench_stt.DEFAULT_MODEL_ROOT / STT_ID, "threads": 3}
    ]
    assert calls["tts"] == [
        {"voice_id": TTS_ID, "model_dir": bench_tts.DEFAULT_MODEL_ROOT, "threads": 3}
    ]
    assert calls["vad"] == [True]
    assert calls["wake"] == [
        {
            "head": folder / WAKE_NAMES["head"],
            "melspec": folder / WAKE_NAMES["melspec"],
            "embedding": folder / WAKE_NAMES["embedding"],
            "threads": 3,
        }
    ]
    assert seen["backbone"] == [
        {"model_id": "org/backbone", "revision": "a-revision", "device": "cpu"}
    ]
    assert seen["threads"] == [3]
    assert seen["tau"] == pytest.approx(0.77)


def test_the_cli_takes_the_trained_tau_when_no_tau_flag_is_given(tmp_path, monkeypatch):
    calls = _record_loaders(monkeypatch)
    _record_wake(monkeypatch, calls)
    _fake_backbone(monkeypatch, features=(1.0, 0.0, 0.0))
    seen = _record_run_tau(monkeypatch)

    status = _cli_run(tmp_path, monkeypatch)

    assert status == 0
    assert seen["tau"] == pytest.approx(0.4)


@pytest.mark.parametrize(("flag", "value", "expected"), [
    ("--stt", "nao-existe", ("parakeet-v3-int8", "whisper-small-ct2", "whisper-small-int8")),
    ("--tts", "nao-existe", ("piper-pt-faber",)),
])
def test_the_cli_exits_two_listing_the_valid_ids(
    tmp_path, monkeypatch, capsys, flag, value, expected
):
    """Acceptance 2 through the CLI: exit 2, and the valid ids on stderr.

    The ``--stt`` case names all three ids, not only the first one, so a
    message that lost ``whisper-small-int8`` fails here as it fails in
    ``test_an_unknown_stt_id_lists_the_valid_ones``.
    """
    calls = _record_loaders(monkeypatch)
    _record_wake(monkeypatch, calls)
    _fake_backbone(monkeypatch)
    extra = (flag, value)

    status = _cli_run(tmp_path, monkeypatch, extra=extra)

    assert status == 2
    err = capsys.readouterr().err
    for stt_id in expected:
        assert stt_id in err
    assert calls["stt"] == [] and calls["tts"] == []


def test_the_cli_refuses_a_missing_input_before_loading_a_model(tmp_path, monkeypatch):
    """A bad ``--in`` fails before gigabytes of models are loaded."""
    calls = _record_loaders(monkeypatch)
    _record_wake(monkeypatch, calls)
    _fake_backbone(monkeypatch)
    argv = [
        "--in",
        str(tmp_path / "nao-existe.wav"),
        "--out",
        str(tmp_path / "saida.wav"),
        "--server-url",
        "http://127.0.0.1:1/v1",
        "--server-model",
        "modelo-de-teste",
        *_real_flags(tmp_path),
    ]

    status = cli.main(argv)

    assert status == 2
    assert calls["stt"] == [] and calls["tts"] == []


@pytest.mark.parametrize("tau", ["nan", "inf", "-0.1"])
def test_the_cli_refuses_a_bad_tau(tmp_path, monkeypatch, capsys, tau):
    calls = _record_loaders(monkeypatch)
    _record_wake(monkeypatch, calls)
    _fake_backbone(monkeypatch)

    status = _cli_run(tmp_path, monkeypatch, extra=("--tau", tau))

    assert status == 2
    assert "--tau" in capsys.readouterr().err
    assert calls["stt"] == [] and calls["tts"] == []


def test_an_empty_decision_dir_is_the_default_one(tmp_path, monkeypatch):
    """``--decision-dir ""`` reads the same directory the other module does."""
    assert cli._resolve_decision_dir("") == real.DEFAULT_DECISION_DIR
    assert cli._resolve_decision_dir(None) == real.DEFAULT_DECISION_DIR
    assert cli._resolve_decision_dir(tmp_path) == tmp_path


def test_importing_the_module_loads_no_heavy_library():
    code = (
        "import sys\n"
        "import hybrid_voice_kit.pipeline.real\n"
        "import hybrid_voice_kit.pipeline.__main__\n"
        f"heavy = [name for name in {HEAVY_MODULES!r} if name in sys.modules]\n"
        "print(','.join(heavy))\n"
    )

    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )

    assert result.stdout.strip() == ""


def test_the_parser_defaults_the_wake_backend_to_real_and_the_threads_to_one():
    parser = cli.build_parser()
    args = parser.parse_args(
        ["--in", "a.wav", "--out", "b.wav", "--server-url", "http://127.0.0.1:1/v1",
         "--server-model", "m"]
    )

    assert args.wake_backend == real.WAKE_REAL
    assert args.threads == 1
    assert args.tau is None
    assert args.wake_dir is None
    assert args.stt is None and args.tts is None and args.decision_dir is None


def test_the_parser_has_one_wake_dir_and_no_three_file_flags():
    actions = cli.build_parser()._option_string_actions

    assert "--wake-dir" in actions
    for flag in ("--wake-head", "--wake-melspec-model", "--wake-embedding-model"):
        assert flag not in actions


def test_the_cli_fails_before_a_model_when_the_wake_dir_is_absent(
    tmp_path, monkeypatch, capsys
):
    calls = _record_loaders(monkeypatch)
    _record_wake(monkeypatch, calls)
    _fake_backbone(monkeypatch)
    in_path = audio_io.write_wav(tmp_path / "entrada.wav", np.ones(4800, np.float32) * 0.2)
    argv = [
        "--in",
        str(in_path),
        "--out",
        str(tmp_path / "saida.wav"),
        "--server-url",
        "http://127.0.0.1:1/v1",
        "--server-model",
        "modelo-de-teste",
        "--backends",
        "real",
        "--stt",
        STT_ID,
        "--tts",
        TTS_ID,
        "--decision-dir",
        str(_write_head(tmp_path / "head")),
        "--wake",
        real.WAKE_REAL,
    ]

    status = cli.main(argv)

    assert status == 2
    assert "--wake-dir" in capsys.readouterr().err
    assert calls["stt"] == [] and calls["tts"] == [] and calls["wake"] == []


def test_the_stub_path_still_defaults_its_tau(tmp_path, monkeypatch):
    seen = _record_run_tau(monkeypatch)
    in_path = audio_io.write_wav(tmp_path / "entrada.wav", np.ones(1600, np.float32) * 0.2)
    in_path.with_suffix(".txt").write_text("toca musica\n", encoding="utf-8")

    cli.run(
        in_path,
        tmp_path / "saida.wav",
        server_url="http://127.0.0.1:1/v1",
        server_model="modelo-de-teste",
    )

    assert seen["tau"] == pytest.approx(cli.DEFAULT_TAU)


def test_the_real_path_runs_the_whole_loop_and_routes_locally(tmp_path, monkeypatch):
    """One real-path turn over stub loaders: local route, a wav, and no server."""
    _stub_models(monkeypatch, transcript="toca minha playlist")
    in_path = audio_io.write_wav(tmp_path / "entrada.wav", np.ones(4800, np.float32) * 0.2)
    out_path = tmp_path / "saida.wav"

    result = cli.run(
        in_path,
        out_path,
        server_url="http://127.0.0.1:1/v1",
        server_model="modelo-de-teste",
        backends=cli.REAL_BACKENDS,
        stt=STT_ID,
        tts=TTS_ID,
        decision_dir=_write_head(tmp_path / "head", tau=0.2),
        wake=real.WAKE_STUB,
    )

    assert result.route == core.LOCAL_ROUTE
    assert result.intent == "play_music"
    assert result.timings.keys() == {"wake", "vad", "stt", "decide", "tts"}
    samples, rate = audio_io.read_wav(out_path)
    assert rate == audio_io.SAMPLE_RATE
    assert np.any(samples != 0.0)


@pytest.mark.parametrize("out_kind", ["directory", "missing-parent"])
def test_a_bad_out_is_refused_before_the_turn_runs(tmp_path, monkeypatch, out_kind):
    """The T20 note: no turn, and so no server call, before the write can fail."""
    called = []
    _stub_models(monkeypatch)
    monkeypatch.setattr(
        cli.core, "run_turn", lambda *args, **kwargs: called.append(True)
    )
    in_path = audio_io.write_wav(tmp_path / "entrada.wav", np.zeros(4800, np.float32))
    out_path = tmp_path / "saida.wav"
    if out_kind == "directory":
        out_path.mkdir()
    else:
        out_path = tmp_path / "nao-existe" / "saida.wav"

    with pytest.raises(ValueError, match="--out"):
        cli.run(
            in_path,
            out_path,
            server_url="http://127.0.0.1:1/v1",
            server_model="modelo-de-teste",
            backends=cli.REAL_BACKENDS,
            stt=STT_ID,
            tts=TTS_ID,
            decision_dir=_write_head(tmp_path / "head"),
            wake=real.WAKE_STUB,
        )

    assert called == []


def _microwakeword_folder(
    tmp_path,
    *,
    threshold=0.85,
    sliding_window_size=5,
    patience=2,
    warmup_blocks=3,
    phrase="acorda",
):
    model_path = tmp_path / "wake.tflite"
    model_path.write_bytes(b"tflite-bytes")
    digest = hashlib.sha256(model_path.read_bytes()).hexdigest()
    document = {
        "format": wake_vad.MICROWAKEWORD_FORMAT,
        "sample_rate": 16000,
        "block_samples": 1280,
        "model": "wake.tflite",
        "threshold": threshold,
        "sliding_window_size": sliding_window_size,
        "patience": patience,
        "warmup_blocks": warmup_blocks,
        "phrase": phrase,
        "sha256": {"wake.tflite": digest},
    }
    (tmp_path / "wake.json").write_text(json.dumps(document), encoding="utf-8")
    return tmp_path


def test_real_wake_stages_dispatches_microwakeword_manifest(tmp_path, monkeypatch):
    folder = _microwakeword_folder(tmp_path, threshold=0.85, sliding_window_size=5)
    scorer_calls = []
    stage_calls = {}

    def fake_mww_scorer(model, **kwargs):
        scorer_calls.append((model, kwargs))

        def score(_block):
            return 0.0

        return score

    original_wake_stage = wake_vad.wake_stage

    def recording_stage(score, **kwargs):
        stage_calls.update(kwargs)
        return original_wake_stage(score, **kwargs)

    monkeypatch.setattr(wake_vad, "microwakeword_scorer", fake_mww_scorer)
    monkeypatch.setattr(wake_vad, "wake_stage", recording_stage)

    real.wake_stages(wake=real.WAKE_REAL, wake_dir=folder, threads=2)

    assert scorer_calls == [
        (
            folder / "wake.tflite",
            {
                "sliding_window_size": 5,
                "threshold": pytest.approx(0.85),
                "phrase": "acorda",
                "threads": 2,
            },
        )
    ]
    assert stage_calls["threshold"] == pytest.approx(0.85)
    assert stage_calls["patience"] == 2
    assert stage_calls["warmup_blocks"] == 3


def test_real_wake_stages_pairs_microwakeword_and_vad_with_one_signal(tmp_path, monkeypatch):
    block = wake_vad.BLOCK_SAMPLES
    spoken = np.zeros(block * 4, dtype=np.float32)
    spoken[block:] = 0.5
    seen = {}

    def fake_mww_scorer(*_args, **_kwargs):
        def score(one_block):
            return 1.0 if np.any(one_block) else 0.0

        return score

    def fake_segmenter():
        def segment(samples):
            seen["start"] = float(samples[0])
            return samples[:10]

        return segment

    monkeypatch.setattr(wake_vad, "microwakeword_scorer", fake_mww_scorer)
    monkeypatch.setattr(wake_vad, "silero_segmenter", fake_segmenter)
    folder = _microwakeword_folder(
        tmp_path, threshold=0.5, sliding_window_size=4, patience=1, warmup_blocks=0
    )

    wake, vad = real.wake_stages(wake=real.WAKE_REAL, wake_dir=folder)

    assert wake(spoken) is True
    speech = vad(spoken)
    assert speech is not None and speech.size == 10
    assert seen["start"] == pytest.approx(0.5)


def test_real_wake_stages_rejects_unsupported_manifest_format(tmp_path, monkeypatch):
    monkeypatch.setattr(
        wake_vad,
        "read_wake_manifest",
        lambda _dir: wake_vad.WakeManifest(
            head=None,
            melspec=None,
            embedding=None,
            threshold=0.5,
            patience=1,
            warmup_blocks=0,
            phrase="acorda",
            sha256={"model": "a" * 64},
            format="other-format/1",
            model=tmp_path / "wake.tflite",
            sliding_window_size=5,
        ),
    )

    with pytest.raises(ValueError, match="other-format/1"):
        real.wake_stages(wake=real.WAKE_REAL, wake_dir=tmp_path)
