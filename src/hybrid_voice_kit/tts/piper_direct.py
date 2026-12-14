"""Direct ONNX Runtime Piper VITS synthesizer with Apache-2.0 pt-BR G2P."""

import json
import re
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from hybrid_voice_kit.tts._onnx import open_cpu_session
from hybrid_voice_kit.tts.g2p_ptbr import phonemize_ptbr

PIPER_BOS = "^"
PIPER_EOS = "$"
PIPER_PAD = "_"

_DEFAULT_NOISE_SCALE = 0.667
_DEFAULT_LENGTH_SCALE = 1.0
_DEFAULT_NOISE_W = 0.8

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?\u2026])\s+")

_KOKORO_TO_PIPER = (
    ("\u02a7", "t\u0283"),
    ("\u02a4", "d\u0292"),
    ("\u2014", ","),
    ("\u2026", "."),
    ("\u201c", '"'),
    ("\u201d", '"'),
)


def map_kokoro_to_piper_phonemes(phonemes: str) -> str:
    """Adapt Kokoro IPA affricates and typography to Piper's ``phoneme_id_map``."""
    if not isinstance(phonemes, str):
        raise TypeError(f"phonemes must be str, got {type(phonemes).__name__}")
    out = phonemes
    for source, target in _KOKORO_TO_PIPER:
        out = out.replace(source, target)
    return out


def phonemes_to_piper_ids(
    phonemes: str, id_map: Mapping[str, Sequence[int]]
) -> list[int]:
    """Convert an IPA phoneme string into Piper VITS token ids with BOS/PAD/EOS."""
    for marker in (PIPER_BOS, PIPER_EOS, PIPER_PAD):
        if marker not in id_map:
            raise ValueError(f"phoneme_id_map is missing required marker {marker!r}")
    mapped = map_kokoro_to_piper_phonemes(phonemes)
    if not mapped.strip():
        return []
    body: list[int] = []
    pad = list(id_map[PIPER_PAD])
    for char in mapped:
        ids = id_map.get(char)
        if ids:
            body.extend(ids)
            body.extend(pad)
    if not body:
        return []
    return [*id_map[PIPER_BOS], *body, *id_map[PIPER_EOS]]


def split_sentences_ptbr(text: str) -> list[str]:
    """Split text into non-empty sentences at terminal punctuation."""
    if not isinstance(text, str):
        raise TypeError(f"text must be str, got {type(text).__name__}")
    collapsed = " ".join(text.split())
    if not collapsed:
        return []
    return [part.strip() for part in _SENTENCE_SPLIT_RE.split(collapsed) if part.strip()]


def _parse_piper_config(
    config: Mapping[str, Any], speaker_id: int | None
) -> tuple[int, Mapping[str, Sequence[int]], np.ndarray, int | None]:
    if not isinstance(config, Mapping):
        raise TypeError(f"config must be a mapping, got {type(config).__name__}")
    audio_cfg = config.get("audio")
    if not isinstance(audio_cfg, Mapping) or "sample_rate" not in audio_cfg:
        raise ValueError("Piper config is missing audio.sample_rate")
    sample_rate = audio_cfg["sample_rate"]
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, int) or sample_rate <= 0:
        raise ValueError(f"Piper sample_rate must be positive int, got {sample_rate!r}")

    id_map = config.get("phoneme_id_map")
    if not isinstance(id_map, Mapping) or not id_map:
        raise ValueError("Piper config is missing phoneme_id_map")
    for marker in (PIPER_BOS, PIPER_EOS, PIPER_PAD):
        if marker not in id_map:
            raise ValueError(f"phoneme_id_map is missing required marker {marker!r}")

    num_speakers = config.get("num_speakers", 1)
    if isinstance(num_speakers, bool) or not isinstance(num_speakers, int) or num_speakers < 1:
        raise ValueError(f"num_speakers must be >= 1, got {num_speakers!r}")
    resolved_sid = (0 if speaker_id is None else int(speaker_id)) if num_speakers > 1 else None
    if resolved_sid is not None and not 0 <= resolved_sid < num_speakers:
        raise ValueError(f"speaker_id {resolved_sid} out of range for {num_speakers} speakers")

    inference = config.get("inference") or {}
    scales = np.array(
        [
            float(inference.get("noise_scale", _DEFAULT_NOISE_SCALE)),
            float(inference.get("length_scale", _DEFAULT_LENGTH_SCALE)),
            float(inference.get("noise_w", _DEFAULT_NOISE_W)),
        ],
        dtype=np.float32,
    )
    return sample_rate, id_map, scales, resolved_sid


class PiperDirectSynthesizer:
    """Run Piper VITS ONNX inference directly via ``onnxruntime`` without GPL."""

    def __init__(
        self,
        session: Any,
        config: Mapping[str, Any],
        *,
        speaker_id: int | None = None,
    ) -> None:
        self._session = session
        self.sample_rate, self._id_map, self._scales, self._speaker_id = (
            _parse_piper_config(config, speaker_id)
        )

    def _infer_ids(self, phoneme_ids: list[int]) -> np.ndarray:
        ids_array = np.array([phoneme_ids], dtype=np.int64)
        lengths = np.array([len(phoneme_ids)], dtype=np.int64)
        inputs: dict[str, np.ndarray] = {
            "input": ids_array,
            "input_lengths": lengths,
            "scales": self._scales,
        }
        if self._speaker_id is not None:
            inputs["sid"] = np.array([self._speaker_id], dtype=np.int64)
        outputs = self._session.run(None, inputs)
        return np.asarray(outputs[0], dtype=np.float32).reshape(-1)

    def stream(self, text: str) -> Iterator[tuple[np.ndarray, int]]:
        """Yield ``(float32_samples, sample_rate)`` per sentence in ``text``."""
        sentences = split_sentences_ptbr(text)
        if not sentences:
            raise ValueError(f"text produced no phonemes: {text!r}")
        yielded = 0
        for sentence in sentences:
            phonemes = phonemize_ptbr(sentence)
            if not phonemes:
                continue
            phoneme_ids = phonemes_to_piper_ids(phonemes, self._id_map)
            if not phoneme_ids:
                continue
            audio = self._infer_ids(phoneme_ids)
            yielded += 1
            yield audio, self.sample_rate
        if yielded == 0:
            raise ValueError(f"text produced no phonemes: {text!r}")

    def synthesize(self, text: str) -> tuple[np.ndarray, int]:
        """Synthesize full float32 audio for ``text`` by concatenating streamed chunks."""
        chunks = [chunk for chunk, _rate in self.stream(text)]
        audio = chunks[0] if len(chunks) == 1 else np.concatenate(chunks)
        return np.asarray(audio, dtype=np.float32), self.sample_rate


def load_piper_direct(
    model_path: str | Path,
    config_path: str | Path,
    *,
    threads: int = 1,
    speaker_id: int | None = None,
) -> PiperDirectSynthesizer:
    """Load a Piper VITS ``.onnx`` voice directly with CPU ``onnxruntime``."""
    config_file = Path(config_path)
    if not config_file.is_file():
        raise FileNotFoundError(f"config file not found: {config_file}")
    config = json.loads(config_file.read_text(encoding="utf-8"))
    _parse_piper_config(config, speaker_id)
    session = open_cpu_session(model_path, threads=threads)
    return PiperDirectSynthesizer(session, config, speaker_id=speaker_id)
