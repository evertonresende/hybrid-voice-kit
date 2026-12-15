"""The two real stages before speech to text: wake word and voice activity (B4).

The loop of :mod:`hybrid_voice_kit.pipeline.core` hands the whole ``audio`` to
both stages and expects ``wake(audio) -> bool`` and
``vad(audio) -> samples | None``. The VAD must return the speech *after* the
wake word, so the two stages need to agree on where the wake word ended. They
share that one number through a :class:`WakeSignal`: the wake stage writes the
sample offset of the block that fired, and the VAD stage slices from there. A
VAD used without a signal still works, starting at sample zero, which is the
plain ``vad(audio)`` reading of the contract.

The pieces that hold the rules are pure Python and tested locally with stubs:

* :func:`blocks` slices the audio into 80 ms blocks (1280 samples at 16 kHz);
* :func:`wake_stage` turns a per-block score into the wake decision, with a
  threshold and a patience (how many consecutive blocks must reach the
  threshold), and records where the wake word ended;
* :func:`vad_stage` slices from that offset and asks a segmenter for the first
  speech segment.

Only the loaders touch a model, and every heavy import sits inside them:
:func:`silero_segmenter` loads Silero VAD at the version pinned in
``THIRD_PARTY.md``, :func:`openwakeword_scorer` loads an openWakeWord-format
head plus its two shared feature models, and :func:`microwakeword_scorer` loads
one INT8 microWakeWord ``.tflite`` model through ``pymicro-wakeword``. No model
is downloaded here: the files come from one folder whose ``wake.json``
:func:`read_wake_manifest` validates. The model files themselves are the owner
decisions D-W1 and D-R2-1; this module makes no choice about them.

openWakeWord asks for TFLite by default, but ``tflite-runtime`` has no wheel
past CPython 3.11 while the Colab runtime is 3.13. ONNX Runtime is already a
pinned dependency, so :func:`openwakeword_scorer` loads the ONNX build of those
three files. Commercial Round 2 wake models use ``pymicro-wakeword``, whose
wheel bundles ``libtensorflowlite_c`` and ``pymicro-features`` for Python
3.9–3.13 without depending on ``tflite-runtime``.
"""

import hashlib
import json
import math
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from hybrid_voice_kit.pipeline.audio_io import SAMPLE_RATE

BLOCK_SAMPLES = 1280
"""80 ms at 16 kHz: the block size openWakeWord is trained and fed on."""

WAKE_DIR_FLAG = "--wake-dir"
"""The one flag of a wake folder; a missing file names its key and this folder."""

WAKE_MANIFEST_FILE = "wake.json"
"""The document that names the rest of a wake folder (T29)."""

WAKE_FORMAT = "openwakeword-onnx/1"
"""The round-1 ``format`` a wake folder may declare (T29)."""

MICROWAKEWORD_FORMAT = "microwakeword-tflite/1"
"""The Round 2 commercial ``format`` for a microWakeWord TFLite folder (R2-A1)."""

WAKE_FORMATS = (WAKE_FORMAT, MICROWAKEWORD_FORMAT)
"""Every ``format`` value accepted in ``wake.json``."""

DEFAULT_SLIDING_WINDOW_SIZE = 5
"""Default microWakeWord probability smoothing window (R2-A1)."""

_MANIFEST_KEYS = frozenset(
    {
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
    }
)
"""Every key an ``openwakeword-onnx/1`` ``wake.json`` must have."""

_MICROWAKEWORD_MANIFEST_KEYS = frozenset(
    {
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
    }
)
"""Every key a ``microwakeword-tflite/1`` ``wake.json`` must have."""

_SHA256_HEX = re.compile(r"[0-9a-fA-F]{64}\Z")
"""One 64-digit hex digest of a file, in either case (T29)."""


@dataclass
class WakeSignal:
    """Where the wake word ended, in samples, shared by the wake and VAD stages.

    ``offset`` stays ``None`` until a wake stage fires, so a VAD that runs
    without one reads the whole audio from the start.
    """

    offset: int | None = None


@dataclass(frozen=True)
class WakeManifest:
    """The validated contents of one wake folder (T29, R2-A1).

    For ``openwakeword-onnx/1``, ``sha256`` holds digests for ``head``,
    ``melspec``, and ``embedding``, and ``model``/``sliding_window_size`` are
    ``None``. For ``microwakeword-tflite/1``, ``model`` holds the ``.tflite``
    path, ``sha256`` holds ``{"model": digest}``, and ``head``/``melspec``/
    ``embedding`` are ``None``. The format is frozen so a stage that reads a
    manifest cannot drift from the operating point the producer chose for it.
    """

    head: Path | None
    melspec: Path | None
    embedding: Path | None
    threshold: float
    patience: int
    warmup_blocks: int
    phrase: str
    sha256: dict[str, str]
    format: str = WAKE_FORMAT
    model: Path | None = None
    sliding_window_size: int | None = None


def _positive_int(value, *, name):
    """Return ``value`` as an ``int``, rejecting booleans, fractions and zero."""
    if isinstance(value, bool) or int(value) != value or value < 1:
        raise ValueError(f"{name} must be an integer of one or more, got {value}")
    return int(value)


def _non_negative_int(value, *, name):
    """Return ``value`` as an ``int``, rejecting booleans, fractions and negatives."""
    if isinstance(value, bool) or int(value) != value or value < 0:
        raise ValueError(f"{name} must be an integer of zero or more, got {value}")
    return int(value)


def blocks(samples, size=BLOCK_SAMPLES):
    """Yield consecutive blocks of ``size`` samples; the last one may be shorter.

    The blocks are views of the input in order, so joining them gives back the
    whole audio. A short tail is kept rather than dropped: it is the end of the
    last word. :func:`openwakeword_scorer` pads such a tail to
    :data:`BLOCK_SAMPLES`, since the model keeps streaming state and a shorter
    frame would not start a fresh one.
    """
    size = _positive_int(size, name="size")
    array = np.asarray(samples)
    for start in range(0, array.size, size):
        yield array[start:start + size]


def wake_stage(score, *, threshold=0.5, patience=1, warmup_blocks=0, signal=None):
    """Return a ``wake(audio) -> bool`` over a per-block ``score`` callable.

    ``score(block) -> float`` rates one block in ``[0, 1]``; the stage is the
    rule on top of it. A block counts when its score is at least ``threshold``,
    and the wake word is heard when ``patience`` consecutive blocks count, so a
    single spike does not fire and a block below the threshold starts the count
    again. On a hit, ``signal.offset`` is set to the end of the firing block,
    the first sample the speech after the wake word can occupy.

    The first ``warmup_blocks`` blocks of a turn are scored but never counted:
    they fill the model's buffers, so a manifest can warm a head up without the
    warm-up firing the wake word. The offset and the patience count start after
    them, so a turn with warm-up ``w`` and patience ``p`` fires on block
    ``w + p - 1`` and sets the offset to ``(w + p) * BLOCK_SAMPLES``, capped at
    the audio length.

    Each ``wake(audio)`` is one turn: it clears ``signal.offset`` and, when the
    ``score`` exposes a ``reset`` callable, calls it before scoring any block.
    A scorer such as :func:`openwakeword_scorer` keeps streaming state in its
    model, so without the reset a turn would start from the previous turn's
    buffers and could fire on silence or slice from a stale offset.
    """
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"threshold must be in [0, 1], got {threshold}")
    patience = _positive_int(patience, name="patience")
    warmup_blocks = _non_negative_int(warmup_blocks, name="warmup_blocks")
    reset = getattr(score, "reset", None)

    def wake(audio):
        if signal is not None:
            signal.offset = None
        if reset is not None:
            reset()
        array = np.asarray(audio)
        above = 0
        for index, block in enumerate(blocks(array)):
            value = score(block)
            if index < warmup_blocks:
                continue
            if value >= threshold:
                above += 1
                if above >= patience:
                    if signal is not None:
                        signal.offset = min(array.size, (index + 1) * BLOCK_SAMPLES)
                    return True
            else:
                above = 0
        return False

    return wake


def vad_stage(segmenter, *, signal=None):
    """Return a ``vad(audio) -> samples | None`` over a ``segmenter`` callable.

    ``segmenter(samples)`` returns the first speech segment, or ``None``. The
    stage only decides where the speech may start: at ``signal.offset`` when a
    wake stage has filled it, at sample zero otherwise.
    """
    def vad(audio):
        array = np.asarray(audio)
        start = 0
        if signal is not None and signal.offset is not None:
            start = max(0, int(signal.offset))
        return segmenter(array[start:])

    return vad


def _require_file(path, *, key):
    """Return ``path`` as a :class:`Path`, or fail naming ``key`` and its folder."""
    if path is None:
        raise FileNotFoundError(
            f"{key}: no file given; set {WAKE_DIR_FLAG} to the wake folder"
        )
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"{key}: {path.name!r} is not a file in {path.parent}"
        )
    return path


def _manifest_name(value, *, key, manifest_path):
    """Return one file name of the manifest, or fail naming its key."""
    if not isinstance(value, str) or not value:
        raise ValueError(
            f"{manifest_path}: {key} must be a file name inside the folder, got {value!r}"
        )
    if "/" in value or "\\" in value or ".." in value:
        raise ValueError(
            f"{manifest_path}: {key} must be a file name inside the folder, got {value!r}"
        )
    return value


def _require_inside(path, *, folder, key):
    """Return ``path`` when it resolves inside ``folder``, or fail naming both."""
    root = Path(folder).resolve()
    resolved = path.resolve()
    if not resolved.is_relative_to(root):
        raise ValueError(
            f"{key}: {path.name!r} resolves outside {root}; "
            f"the wake folder holds its own files"
        )
    return path


def _check_threshold(value, *, context):
    """Return ``value`` as a float in ``[0, 1]``, rejecting bools and huge ints first."""
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not 0.0 <= value <= 1.0
    ):
        raise ValueError(f"{context}: threshold must be a number in [0, 1], got {value!r}")
    return float(value)


def _validate_operating_point(document, *, manifest_path):
    """Validate threshold, patience, warmup_blocks, and phrase from ``document``."""
    threshold = _check_threshold(document["threshold"], context=str(manifest_path))
    patience = document["patience"]
    if isinstance(patience, bool) or not isinstance(patience, int) or patience < 1:
        raise ValueError(
            f"{manifest_path}: patience must be an integer of one or more, got {patience!r}"
        )
    warmup_blocks = document["warmup_blocks"]
    if (
        isinstance(warmup_blocks, bool)
        or not isinstance(warmup_blocks, int)
        or warmup_blocks < 0
    ):
        raise ValueError(
            f"{manifest_path}: warmup_blocks must be an integer of zero or more, "
            f"got {warmup_blocks!r}"
        )
    phrase = document["phrase"]
    if not isinstance(phrase, str) or not phrase:
        raise ValueError(f"{manifest_path}: phrase must be a non-empty string, got {phrase!r}")
    return threshold, patience, warmup_blocks, phrase


def _validate_files_and_digests(folder, document, *, file_keys, manifest_path):
    """Validate named model files inside ``folder`` and their SHA-256 digests."""
    names = {
        key: _manifest_name(document[key], key=key, manifest_path=manifest_path)
        for key in file_keys
    }
    paths = {
        key: _require_inside(_require_file(folder / name, key=key), folder=folder, key=key)
        for key, name in names.items()
    }
    digests = document["sha256"]
    if not isinstance(digests, dict):
        raise ValueError(  # noqa: TRY004 - a bad file, not a bad call: main() maps it to exit 2
            f"{manifest_path}: sha256 must be an object with one digest per file name"
        )
    expected = set(names.values())
    for name in sorted(expected - digests.keys()):
        raise ValueError(f"{manifest_path}: sha256 has no digest for {name!r}")
    for name in sorted(digests.keys() - expected):
        raise ValueError(f"{manifest_path}: sha256 has a digest for the unknown file {name!r}")
    normalized = {}
    for key in file_keys:
        name = names[key]
        digest = digests[name]
        if not isinstance(digest, str) or not _SHA256_HEX.fullmatch(digest):
            raise ValueError(
                f"{manifest_path}: sha256 for {name!r} is not a 64-digit hex digest"
            )
        digest = digest.lower()
        actual = hashlib.sha256(paths[key].read_bytes()).hexdigest()
        if actual != digest:
            raise ValueError(f"{manifest_path}: sha256 for {name!r} does not match the file")
        normalized[key] = digest
    return paths, normalized


def read_wake_manifest(folder):
    """Read ``folder/wake.json`` and return the validated :class:`WakeManifest`.

    Accepts ``openwakeword-onnx/1`` (``head``, ``melspec``, ``embedding``) and
    ``microwakeword-tflite/1`` (``model``, ``sliding_window_size``). Every
    named file must stay inside ``folder`` and match its ``sha256`` digest,
    and every missing, unknown, or invalid field is refused by name.
    """
    folder = Path(folder)
    manifest_path = folder / WAKE_MANIFEST_FILE
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"{WAKE_DIR_FLAG}: {folder} has no {WAKE_MANIFEST_FILE}"
        )
    try:
        raw = manifest_path.read_bytes()
    except OSError as error:
        raise ValueError(f"{manifest_path}: cannot read the manifest: {error}") from error
    try:
        document = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as error:
        raise ValueError(
            f"{manifest_path}: the manifest is not valid UTF-8 JSON: {error}"
        ) from error
    if not isinstance(document, dict):
        raise ValueError(  # noqa: TRY004 - a bad file, not a bad call: main() maps it to exit 2
            f"{manifest_path}: expected a JSON object"
        )
    if "format" not in document:
        raise ValueError(f"{manifest_path}: missing key 'format'")
    fmt = document["format"]
    if not isinstance(fmt, str) or fmt not in WAKE_FORMATS:
        raise ValueError(
            f"{manifest_path}: format must be one of {', '.join(WAKE_FORMATS)}, got {fmt!r}"
        )
    expected_keys = _MANIFEST_KEYS if fmt == WAKE_FORMAT else _MICROWAKEWORD_MANIFEST_KEYS
    missing = sorted(expected_keys - document.keys())
    if missing:
        raise ValueError(f"{manifest_path}: missing key {missing[0]!r}")
    unknown = sorted(document.keys() - expected_keys)
    if unknown:
        raise ValueError(f"{manifest_path}: unknown key {unknown[0]!r}")

    if isinstance(document["sample_rate"], bool) or document["sample_rate"] != SAMPLE_RATE:
        raise ValueError(
            f"{manifest_path}: sample_rate must be {SAMPLE_RATE}, "
            f"got {document['sample_rate']!r}"
        )
    if isinstance(document["block_samples"], bool) or document["block_samples"] != BLOCK_SAMPLES:
        raise ValueError(
            f"{manifest_path}: block_samples must be {BLOCK_SAMPLES}, "
            f"got {document['block_samples']!r}"
        )

    threshold, patience, warmup_blocks, phrase = _validate_operating_point(
        document, manifest_path=manifest_path
    )
    if fmt == WAKE_FORMAT:
        paths, normalized = _validate_files_and_digests(
            folder, document, file_keys=("head", "melspec", "embedding"), manifest_path=manifest_path
        )
        return WakeManifest(
            head=paths["head"],
            melspec=paths["melspec"],
            embedding=paths["embedding"],
            threshold=threshold,
            patience=patience,
            warmup_blocks=warmup_blocks,
            phrase=phrase,
            sha256=normalized,
            format=WAKE_FORMAT,
        )

    sliding_window_size = document["sliding_window_size"]
    if (
        isinstance(sliding_window_size, bool)
        or not isinstance(sliding_window_size, int)
        or sliding_window_size < 1
    ):
        raise ValueError(
            f"{manifest_path}: sliding_window_size must be an integer of one or more, "
            f"got {sliding_window_size!r}"
        )
    paths, normalized = _validate_files_and_digests(
        folder, document, file_keys=("model",), manifest_path=manifest_path
    )
    return WakeManifest(
        head=None,
        melspec=None,
        embedding=None,
        threshold=threshold,
        patience=patience,
        warmup_blocks=warmup_blocks,
        phrase=phrase,
        sha256=normalized,
        format=MICROWAKEWORD_FORMAT,
        model=paths["model"],
        sliding_window_size=sliding_window_size,
    )


def _to_pcm_block(block):
    """Convert ``float32`` samples in ``[-1, 1]`` to 16-bit PCM padded to ``BLOCK_SAMPLES``."""
    samples = np.asarray(block, dtype=np.float32)
    pcm = np.rint(np.clip(samples, -1.0, 1.0) * 32767.0).astype(np.int16)
    if pcm.size < BLOCK_SAMPLES:
        pcm = np.pad(pcm, (0, BLOCK_SAMPLES - pcm.size))
    return pcm


def openwakeword_scorer(head, melspec_model, embedding_model, *, threads=1):
    """Return ``score(block) -> float`` from an openWakeWord head and its features.

    ``head`` is the trained head; ``melspec_model`` and ``embedding_model`` are
    the two shared feature models it sits on. All three are read from the paths
    given, and each missing one fails before any library is imported, naming its
    key and the folder it is expected in. The audio crosses as ``float32`` in
    ``[-1, 1]`` and is converted to the 16-bit PCM the models take here. A block
    shorter than 80 ms is padded with silence to :data:`BLOCK_SAMPLES`, so the
    model does not repeat its previous score on a shorter frame.

    The returned ``score`` carries a ``reset`` callable that calls
    ``model.reset`` only when ``score`` ran since the last reset: the model
    keeps streaming buffers across calls, and a reset with no new audio is
    wasted work. :func:`wake_stage` calls ``reset`` at the start of every turn,
    so the first reset of a new turn is free and the one after a scored turn
    clears the buffers once.

    The model files are the owner decision D-W1 and are never fetched: this
    function downloads nothing, so the caller has to place them.
    """
    head = _require_file(head, key="head")
    melspec_model = _require_file(melspec_model, key="melspec")
    embedding_model = _require_file(embedding_model, key="embedding")
    threads = _positive_int(threads, name="threads")

    from openwakeword.model import Model

    model = Model(
        wakeword_models=[str(head)],
        inference_framework="onnx",
        melspec_model_path=str(melspec_model),
        embedding_model_path=str(embedding_model),
        ncpu=threads,
    )

    dirty = False

    def score(block):
        nonlocal dirty
        dirty = True
        return float(max(model.predict(_to_pcm_block(block)).values()))

    def reset():
        nonlocal dirty
        if dirty:
            model.reset()
            dirty = False

    score.reset = reset
    return score


def microwakeword_scorer(
    model,
    *,
    sliding_window_size=DEFAULT_SLIDING_WINDOW_SIZE,
    threshold=0.5,
    phrase="",
    threads=1,
):
    """Return ``score(block) -> float`` from a ``microWakeWord`` ``.tflite`` model.

    Loads the INT8 ``.tflite`` model via ``pymicro_wakeword.MicroWakeWord.from_config``
    (which picks up the wheel's bundled ``libtensorflowlite_c``) and extracts
    10 ms spectral frames via ``pymicro_wakeword.MicroWakeWordFeatures``. Each
    ``block`` is converted to little-endian 16-bit PCM padded to
    :data:`BLOCK_SAMPLES` (eight 10 ms frames), and ``score(block)`` returns the
    maximum finite probability reported across the frames yielded in that block.

    ``threads`` is validated as a positive integer for parity with
    :func:`openwakeword_scorer`; ``pymicro-wakeword`` 2.5.0 creates a
    single-threaded ``TfLiteInterpreterCreate(model, None)`` and exposes no
    thread-count argument.
    """
    model = _require_file(model, key="model")
    sliding_window_size = _positive_int(sliding_window_size, name="sliding_window_size")
    threshold = _check_threshold(threshold, context="microwakeword_scorer")
    if not isinstance(phrase, str):
        raise ValueError(  # noqa: TRY004 - keeps CLI scorer validation uniform on ValueError
            f"phrase must be a string, got {phrase!r}"
        )
    _positive_int(threads, name="threads")

    from pymicro_wakeword import MicroWakeWord, MicroWakeWordFeatures

    config = {
        "model": str(model.resolve()),
        "wake_word": phrase,
        "trained_languages": [],
        "micro": {
            "probability_cutoff": threshold,
            "sliding_window_size": sliding_window_size,
        },
    }
    with tempfile.TemporaryDirectory(prefix="hvk-mww-") as directory:
        config_path = Path(directory) / "wake.json"
        config_path.write_text(json.dumps(config), encoding="utf-8")
        detector = MicroWakeWord.from_config(config_path)
    features_extractor = MicroWakeWordFeatures()

    dirty = False

    def score(block):
        nonlocal dirty
        dirty = True
        pcm_bytes = _to_pcm_block(block).astype("<i2", copy=False).tobytes()
        best = 0.0
        for features in features_extractor.process_streaming(pcm_bytes):
            prob = detector.process_streaming_prob(features)
            if prob is not None and math.isfinite(prob) and prob > best:
                best = float(prob)
        return best

    def reset():
        nonlocal dirty
        if dirty:
            features_extractor.reset()
            detector.reset()
            dirty = False

    score.reset = reset
    return score


def silero_segmenter(*, threshold=0.5, min_silence_ms=100, speech_pad_ms=30):
    """Return ``segmenter(samples) -> samples | None`` from Silero VAD.

    The model is the one pinned in ``THIRD_PARTY.md`` (Silero VAD 6.3) and comes
    inside its package, so there is no path to pass and nothing to download.
    ``threshold`` is the speech probability, ``min_silence_ms`` how long a pause
    must last to end a segment, and ``speech_pad_ms`` the silence kept on each
    side of it. The first segment is returned, or ``None`` when the audio holds
    no speech.
    """
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"threshold must be in [0, 1], got {threshold}")
    if not min_silence_ms >= 0:
        raise ValueError(f"min_silence_ms must be zero or more, got {min_silence_ms}")
    if not speech_pad_ms >= 0:
        raise ValueError(f"speech_pad_ms must be zero or more, got {speech_pad_ms}")

    import torch
    from silero_vad import get_speech_timestamps, load_silero_vad

    model = load_silero_vad(onnx=True)

    def segment(samples):
        audio = np.asarray(samples, dtype=np.float32)
        if audio.size == 0:
            return None
        stamps = get_speech_timestamps(
            torch.from_numpy(audio),
            model,
            threshold=threshold,
            sampling_rate=SAMPLE_RATE,
            min_silence_duration_ms=min_silence_ms,
            speech_pad_ms=speech_pad_ms,
        )
        if not stamps:
            return None
        first = stamps[0]
        return audio[int(first["start"]):int(first["end"])]

    return segment
