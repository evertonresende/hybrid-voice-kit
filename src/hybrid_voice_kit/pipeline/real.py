"""The real STT, decision and TTS stages behind the one command line (T22).

``--backends real`` replaces the stand-ins of
:mod:`hybrid_voice_kit.pipeline.stubs` with the models the benchmarks score and
the head the decision run trained, so the loop of B4 is the same code with real
stages in it:

* the STT is a loader of :mod:`hybrid_voice_kit.bench.stt`, picked by
  ``--stt <id>``. Those loaders take a wav path, so the samples of one turn are
  written to a temporary 16 kHz mono 16-bit wav and the loader is called with
  it: the benchmark and the loop decode through one code path, not two;
* the TTS is a voice of :mod:`hybrid_voice_kit.bench.tts`, picked by
  ``--tts <id>``. A voice keeps its own sample rate (24 kHz for Kokoro,
  22.05 kHz for Piper) and the loop speaks 16 kHz, so the stage resamples with
  the helper the benchmark's score phase uses;
* the decision stage reads ``head.npz`` and ``config.json`` from
  ``--decision-dir`` (``artifacts/decision_v0`` by default), embeds the
  transcript with the pinned backbone and divides the logits by the
  temperature the training chose, so the probability it hands the router is the
  calibrated one of T14, the scale tau was picked on;
* the wake word and the VAD are the two stages of
  :mod:`hybrid_voice_kit.pipeline.wake_vad`; ``--wake stub`` replaces the wake
  word alone and keeps the real Silero VAD, which is the path of T23 if D-W1
  leaves only the wake word out of round 1.

Every heavy import stays inside the loaders of those three modules, so
importing this module loads none of them. Nothing is downloaded here: the STT
and TTS loaders read the pinned directories under ``models/``, and the wake
word reads the files of the ``--wake-dir`` folder after its ``wake.json``
validates them. The one thing that can come from the Hub is the decision
backbone, through
:func:`hybrid_voice_kit.decision.train.load_backbone`, when its pinned revision
is not cached yet.

Running this path needs the ``bench`` extra (STT and TTS), the ``train`` extra
(the backbone) and the ``pipeline`` extra (wake word and VAD).
"""

import json
import math
import tempfile
from pathlib import Path

from hybrid_voice_kit.bench import stt as bench_stt
from hybrid_voice_kit.bench import tts as bench_tts
from hybrid_voice_kit.decision import train as decision_train
from hybrid_voice_kit.decision.intents import INTENT_IDS
from hybrid_voice_kit.decision.metrics import softmax
from hybrid_voice_kit.pipeline import audio_io, core, stubs, wake_vad
from hybrid_voice_kit.pipeline.llm import server_stage

WAKE_REAL = "real"
WAKE_STUB = "stub"
WAKE_BACKENDS = (WAKE_REAL, WAKE_STUB)
"""The wake word choice: the real wake stage, or the stub of T20.

The VAD is the real Silero segmenter either way: D-W1 and T23 leave only the
wake word out of round 1, and the VAD stage already reads from sample zero
without a :class:`wake_vad.WakeSignal`.
"""

DEFAULT_THREADS = 1
"""The CPU thread count when ``--threads`` is not given (plan principle 4)."""

DEFAULT_DECISION_DIR = decision_train.DEFAULT_ARTIFACT_DIR
"""``artifacts/decision_v0``: where T15 wrote ``head.npz`` and ``config.json``."""


def _check_id(value, valid, what):
    """Raise naming the valid ids when ``value`` is not one of ``valid``."""
    if value not in valid:
        raise ValueError(
            f"unknown {what} {value!r}; valid ids: {', '.join(sorted(valid))}"
        )


def _positive_threads(threads):
    """Return ``threads`` as an ``int``, rejecting booleans, fractions and zero."""
    if isinstance(threads, bool) or int(threads) != threads or threads < 1:
        raise ValueError(f"--threads must be an integer of one or more, got {threads}")
    return int(threads)


def _check_decision_dir(path):
    """Return ``path`` as a :class:`Path` with both artifact files, or fail naming it."""
    path = Path(path)
    if not path.is_dir():
        raise FileNotFoundError(f"--decision-dir: {path} is not a directory")
    missing = [
        name
        for name in (decision_train.HEAD_FILE, decision_train.CONFIG_FILE)
        if not (path / name).is_file()
    ]
    if missing:
        raise FileNotFoundError(
            f"--decision-dir: {path} is missing {', '.join(missing)}; "
            "point it at the directory T16 wrote"
        )
    return path


def _check_config(config, path):
    """Fail when the config describes a head this build could not read correctly.

    The label order is the index the head was trained on, the prompt and the
    pooling decide the feature the head expects, and the temperature is the
    scale tau was picked on. A config that disagrees on any of them would still
    produce a probability, and it would be the probability of another model.

    The numbers have to be finite as well: ``json`` reads ``Infinity`` and
    ``NaN``, and an infinite temperature would divide every logit to zero
    instead of failing, while a NaN tau is false against every probability.
    """
    if not isinstance(config, dict):
        raise ValueError(  # noqa: TRY004 - a bad file, not a bad call: main() maps it to exit 2
            f"{path}: expected a JSON object, got {type(config).__name__}"
        )
    if config.get("labels") != list(INTENT_IDS):
        raise ValueError(
            f"{path}: labels are {config.get('labels')!r}, expected {list(INTENT_IDS)!r}"
        )
    if config.get("prompt") != decision_train.PROMPT_TEMPLATE:
        raise ValueError(f"{path}: the prompt is not the one this build embeds with")
    if config.get("pooling") != decision_train.POOLING:
        raise ValueError(f"{path}: the pooling is not the one this build embeds with")
    temperature = config.get("temperature")
    if (
        isinstance(temperature, bool)
        or not isinstance(temperature, (int, float))
        or not math.isfinite(temperature)
        or not temperature > 0.0
    ):
        raise ValueError(
            f"{path}: temperature must be a finite number more than zero, "
            f"got {temperature!r}"
        )
    tau = config.get("tau")
    if (
        isinstance(tau, bool)
        or not isinstance(tau, (int, float))
        or not math.isfinite(tau)
        or not tau >= 0.0
    ):
        raise ValueError(
            f"{path}: tau must be a finite number of zero or more, got {tau!r}"
        )
    model_id = config.get("model_id")
    if not isinstance(model_id, str) or not model_id.strip():
        raise ValueError(f"{path}: no backbone model_id to load")


def trained_tau(config):
    """Return the routing threshold the training picked on validation."""
    return float(config["tau"])


def read_config(decision_dir=DEFAULT_DECISION_DIR):
    """Return the validated config of a trained head, with its directory checked."""
    decision_dir = _check_decision_dir(decision_dir)
    config_path = decision_dir / decision_train.CONFIG_FILE
    config = json.loads(config_path.read_text(encoding="utf-8"))
    _check_config(config, config_path)
    return config


def check_flags(stt, tts):
    """Check the two ids the real path needs, before anything is loaded.

    Both checks are cheap and run before a model: an unknown id fails with the
    list of valid ones, and a flag left unset names itself. The same checks run
    again in :func:`build_stages`, so a caller that wires the stages directly
    gets them too, and a caller that reads the config first (for the trained
    tau) does not report a missing head before a missing flag.
    """
    missing = [flag for flag, value in (("--stt", stt), ("--tts", tts)) if value is None]
    if missing:
        raise ValueError(f"--backends real needs {', '.join(missing)}")
    _check_id(stt, bench_stt.BACKENDS, "STT backend")
    _check_id(tts, bench_tts.VOICES, "voice")


def _load_cpu_backbone(model_id, revision, threads):
    """Load the pinned backbone on the CPU with ``threads`` torch threads.

    The loop is measured with the CPU and a fixed thread count (plan principle
    4), so the decision stage must not take the CUDA device
    :func:`decision_train.load_backbone` would pick on a Colab runtime while
    the other stages run on the CPU. Torch is imported here, inside the call,
    because this module is imported without it.
    """
    import torch

    torch.set_num_threads(threads)
    return decision_train.load_backbone(model_id, revision, device="cpu")


def _check_head(head, config):
    """Fail when the head's shape disagrees with the label list or the feature size."""
    weights = head["weights"]
    if weights.ndim != 2 or weights.shape[1] != len(INTENT_IDS):
        raise ValueError(
            f"the head has {weights.shape} weights, expected one column per "
            f"intent ({len(INTENT_IDS)})"
        )
    feature_size = config.get("feature_size")
    if feature_size is not None and weights.shape[0] != feature_size:
        raise ValueError(
            f"the head has {weights.shape[0]} feature columns but the config says "
            f"{feature_size}"
        )


def decision_stage(decision_dir=DEFAULT_DECISION_DIR, *, config=None, threads=DEFAULT_THREADS):
    """Return ``decide(transcript) -> (intent_id, probability)`` from a trained head.

    The head and its config are read from ``decision_dir``, and the backbone the
    config pins is loaded once, here, so the stage itself does no I/O beyond the
    forward pass. The probability is ``softmax(logits / temperature)``, the same
    number :func:`hybrid_voice_kit.decision.metrics.route_stats` measured on the
    test set, so the routing rule of the loop sees the scale its tau came from.

    The backbone always runs on the CPU, with ``threads`` torch threads: the
    turn is measured on the CPU, so the same count as the STT, the voice and the
    wake word keeps the stages comparable and a machine with CUDA out of it.

    ``config`` is a document already read by :func:`read_config`, so the CLI
    that needs the trained tau does not read and validate the file twice.
    """
    if config is None:
        config = read_config(decision_dir)
    threads = _positive_threads(threads)
    decision_dir = Path(decision_dir)
    head = decision_train.load_head(decision_dir / decision_train.HEAD_FILE)
    _check_head(head, config)
    temperature = float(config["temperature"])
    backbone = _load_cpu_backbone(config["model_id"], config.get("revision"), threads)

    def decide(transcript):
        features = decision_train.embed([transcript], backbone)
        logits = decision_train.predict_logits(features, head)
        probabilities = softmax(logits / temperature)[0]
        index = int(probabilities.argmax())
        return INTENT_IDS[index], float(probabilities[index])

    return decide


def stt_stage(stt_id, *, threads=DEFAULT_THREADS, model_dir=None):
    """Return ``stt(samples) -> str`` over the loader of ``bench.stt``.

    A loader of ``bench.stt`` takes the path of a 16 kHz mono 16-bit wav, so one
    turn is written to a temporary file of that format and the loader reads it.
    The directory is removed with the call, and the path never reaches a log.
    """
    transcribe = bench_stt.load_backend(stt_id, threads=threads, model_dir=model_dir)

    def stt(samples):
        with tempfile.TemporaryDirectory(prefix="hvk-stt-") as directory:
            path = audio_io.write_wav(Path(directory) / "turn.wav", samples)
            return transcribe(path)

    return stt


def tts_stage(tts_id, *, threads=DEFAULT_THREADS, model_dir=None):
    """Return ``tts(text) -> samples`` at 16 kHz over the voice of ``bench.tts``.

    The voice writes at its own rate, so the samples are resampled to the
    16 kHz the loop speaks with ``bench.tts``'s own helper: the pipeline and the
    benchmark's score phase then resample identically, including the linear
    interpolation and its missing anti-alias filter.
    """
    voice = bench_tts.load_voice(tts_id, threads=threads, model_dir=model_dir)

    def tts(text):
        samples, sample_rate = voice.synthesize(text)
        return bench_tts.resample_to_16k(samples, sample_rate)

    return tts


def wake_stages(
    *,
    wake=WAKE_REAL,
    threads=DEFAULT_THREADS,
    wake_dir=None,
):
    """Return the ``(wake, vad)`` pair of the loop for the chosen wake backend.

    ``WAKE_REAL`` reads the manifest of ``wake_dir`` and builds the two stages
    of :mod:`hybrid_voice_kit.pipeline.wake_vad` from the model file(s) it
    names (either ``openwakeword-onnx/1`` or ``microwakeword-tflite/1``),
    handing the manifest's threshold, patience and warm-up to
    :func:`wake_vad.wake_stage` and sharing one :class:`wake_vad.WakeSignal`
    between the stages, so the VAD slices from the end of the block that fired.
    A real wake word with no folder names ``--wake-dir``.

    ``WAKE_STUB`` replaces the wake word alone, with the stub of T20: the VAD
    stays the real Silero segmenter, because D-W1 and T23 leave only the wake
    word out of round 1. Without a signal the VAD reads from sample zero,
    which is the plain ``vad(audio)`` contract, so the pair stays coherent.
    """
    if wake == WAKE_STUB:
        return stubs.wake_stage(), wake_vad.vad_stage(wake_vad.silero_segmenter())
    if wake != WAKE_REAL:
        raise ValueError(f"unknown wake backend {wake!r}; known: {list(WAKE_BACKENDS)}")
    if wake_dir is None:
        raise ValueError(
            f"{wake_vad.WAKE_DIR_FLAG} is not set; it takes a wake folder with "
            f"{wake_vad.WAKE_MANIFEST_FILE}"
        )

    manifest = wake_vad.read_wake_manifest(wake_dir)
    signal = wake_vad.WakeSignal()
    if manifest.format == wake_vad.WAKE_FORMAT:
        score = wake_vad.openwakeword_scorer(
            manifest.head, manifest.melspec, manifest.embedding, threads=threads
        )
    elif manifest.format == wake_vad.MICROWAKEWORD_FORMAT:
        score = wake_vad.microwakeword_scorer(
            manifest.model,
            sliding_window_size=manifest.sliding_window_size,
            threshold=manifest.threshold,
            phrase=manifest.phrase,
            threads=threads,
        )
    else:
        raise ValueError(f"unsupported wake manifest format {manifest.format!r}")
    return (
        wake_vad.wake_stage(
            score,
            threshold=manifest.threshold,
            patience=manifest.patience,
            warmup_blocks=manifest.warmup_blocks,
            signal=signal,
        ),
        wake_vad.vad_stage(wake_vad.silero_segmenter(), signal=signal),
    )


def build_stages(
    *,
    server_url,
    server_model,
    stt=None,
    tts=None,
    decision_dir=None,
    wake=None,
    threads=None,
    wake_dir=None,
    config=None,
):
    """Return the :class:`core.Stages` of ``--backends real``, or raise ``ValueError``.

    The cheap checks run before any model is loaded, so a bad URL, an unknown id
    or a missing head fails with one clear error instead of after a 600 MB
    model: the server URL, then the two ids, then the decision directory. The
    model files themselves are checked by the loaders that read them.

    ``config`` is a document already read by :func:`read_config`, passed through
    to :func:`decision_stage` so a caller that needed the trained tau does not
    read and validate ``config.json`` a second time.
    """
    server = server_stage(server_url, server_model)
    check_flags(stt, tts)

    threads = DEFAULT_THREADS if threads is None else _positive_threads(threads)
    decision_dir = DEFAULT_DECISION_DIR if decision_dir is None else decision_dir
    wake = WAKE_REAL if wake is None else wake
    if config is None:
        config = read_config(decision_dir)

    wake_stage, vad_stage = wake_stages(
        wake=wake,
        threads=threads,
        wake_dir=wake_dir,
    )
    return core.Stages(
        wake=wake_stage,
        vad=vad_stage,
        stt=stt_stage(stt, threads=threads),
        decide=decision_stage(decision_dir, config=config, threads=threads),
        server=server,
        tts=tts_stage(tts, threads=threads),
    )
