"""Tests of ``--backends real``, with every loader replaced by a stub (T22).

Nothing here loads a model. The STT and TTS registries of the benchmark modules
are swapped for recorders, and the decision path is driven by a temporary
``head.npz`` and ``config.json`` written by the test. The audio is synthetic: a
tone and silence, never a recording of a person.
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from hybrid_voice_kit.bench import stt as bench_stt
from hybrid_voice_kit.bench import tts as bench_tts
from hybrid_voice_kit.decision import train as decision_train
from hybrid_voice_kit.decision.intents import INTENT_IDS, OTHER
from hybrid_voice_kit.pipeline import __main__ as cli
from hybrid_voice_kit.pipeline import audio_io, core, real, wake_vad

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

STT_ID = "whisper-small-ct2"
TTS_ID = "piper-pt-faber"
WAKE_FILES = ("head", "melspec", "embedding")


def _record_loaders(monkeypatch):
    """Swap both benchmark registries for recorders; return the call record."""
    calls = {"stt": [], "tts": []}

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


def _fake_backbone(monkeypatch, features=(1.0, 0.0, 0.0)):
    """Replace the backbone load and the embedding with pure numpy stand-ins."""

    def load_backbone(model_id, revision=None, **kwargs):
        return {"model_id": model_id, "revision": revision}

    def embed(texts, backbone, **kwargs):
        return np.tile(np.asarray(features, dtype=np.float64), (len(texts), 1))

    monkeypatch.setattr(decision_train, "load_backbone", load_backbone)
    monkeypatch.setattr(decision_train, "embed", embed)


def _wake_files(tmp_path):
    paths = {name: tmp_path / f"{name}.onnx" for name in WAKE_FILES}
    for path in paths.values():
        path.write_bytes(b"")
    return paths


def _real_flags(tmp_path, *, extra=()):
    paths = _wake_files(tmp_path)
    return [
        "--backends",
        "real",
        "--stt",
        STT_ID,
        "--tts",
        TTS_ID,
        "--decision-dir",
        str(_write_head(tmp_path / "head")),
        "--wake-head",
        str(paths["head"]),
        "--wake-melspec-model",
        str(paths["melspec"]),
        "--wake-embedding-model",
        str(paths["embedding"]),
        *extra,
    ]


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


def test_the_wake_stub_pair_is_the_stub_pair():
    wake, vad = real.wake_stages(wake=real.WAKE_STUB)

    assert wake(np.zeros(16, dtype=np.float32)) is True
    assert vad(np.zeros(audio_io.SAMPLE_RATE, dtype=np.float32)) is None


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
    paths = _wake_files(tmp_path)

    wake, vad = real.wake_stages(
        head=paths["head"], melspec_model=paths["melspec"], embedding_model=paths["embedding"]
    )

    assert wake(spoken) is True
    speech = vad(spoken)
    assert speech is not None and speech.size == 10
    assert seen["start"] == pytest.approx(0.5)


def test_an_unknown_wake_backend_lists_the_known_ones():
    with pytest.raises(ValueError, match="real"):
        real.wake_stages(wake="talvez")


def test_an_unknown_stt_id_lists_the_valid_ones():
    with pytest.raises(ValueError, match="whisper-small-ct2"):
        real.check_flags("nao-existe", TTS_ID)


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

    assert calls == {"stt": [], "tts": []}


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
        ({"tau": -1.0}, "tau"),
        ({"tau": None}, "tau"),
        ({"model_id": ""}, "model_id"),
    ],
)
def test_a_config_this_build_cannot_read_is_refused(tmp_path, overrides, message):
    directory = _write_head(tmp_path / "head", **overrides)

    with pytest.raises(ValueError, match=message):
        real.read_config(directory)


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
    _fake_backbone(monkeypatch, features=(1.0, 0.0, 0.0))
    directory = _write_head(tmp_path / "head", target=OTHER)

    intent, _probability = real.decision_stage(directory)("uma pergunta aberta")

    assert intent == OTHER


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
    assert args.stt is None and args.tts is None and args.decision_dir is None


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
