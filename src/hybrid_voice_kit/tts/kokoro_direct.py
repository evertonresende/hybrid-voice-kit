"""Direct ONNX Runtime Kokoro v1.0 synthesizer with Apache-2.0 pt-BR G2P."""

import re
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import numpy as np

from hybrid_voice_kit.tts._onnx import open_cpu_session
from hybrid_voice_kit.tts.g2p_ptbr import phonemize_ptbr
from hybrid_voice_kit.tts.kokoro_vocab import encode_phonemes

KOKORO_SAMPLE_RATE = 24_000
MAX_PHONEME_LENGTH = 510

_SENTENCE_MARKS = ".!?\u2026"
_CLAUSE_MARKS = ",;:"
_BOUNDARIES = (
    re.compile(rf"(?<=[{re.escape(_SENTENCE_MARKS)}])\s+"),
    re.compile(rf"(?<=[{re.escape(_CLAUSE_MARKS)}])\s+"),
    re.compile(r"\s+"),
)

_ONNX_DTYPES: dict[str, np.dtype[Any]] = {
    "tensor(float)": np.dtype(np.float32),
    "tensor(float16)": np.dtype(np.float16),
    "tensor(double)": np.dtype(np.float64),
    "tensor(int32)": np.dtype(np.int32),
    "tensor(int64)": np.dtype(np.int64),
}


def _iter_atoms(text: str, max_length: int, level: int = 0) -> Iterator[str]:
    if len(text) <= max_length:
        if text:
            yield text
        return
    for idx in range(level, len(_BOUNDARIES)):
        pieces = _BOUNDARIES[idx].split(text)
        if len(pieces) > 1:
            for piece in pieces:
                stripped = piece.strip()
                if stripped:
                    yield from _iter_atoms(stripped, max_length, idx + 1)
            return
    for start in range(0, len(text), max_length):
        yield text[start : start + max_length]


def split_phoneme_batches(
    phonemes: str, max_length: int = MAX_PHONEME_LENGTH
) -> list[str]:
    """Split an IPA string into batches of at most ``max_length`` characters."""
    if not isinstance(phonemes, str):
        raise TypeError(f"phonemes must be str, got {type(phonemes).__name__}")
    if isinstance(max_length, bool) or max_length < 1:
        raise ValueError(f"max_length must be a positive integer, got {max_length!r}")
    collapsed = " ".join(phonemes.split())
    if not collapsed:
        return []
    if len(collapsed) <= max_length:
        return [collapsed]
    batches: list[str] = []
    current = ""
    for atom in _iter_atoms(collapsed, max_length):
        candidate = f"{current} {atom}" if current else atom
        if len(candidate) <= max_length:
            current = candidate
        else:
            if current:
                batches.append(current)
            current = atom
    if current:
        batches.append(current)
    return batches


def _load_voice_table(voices: str | Path | Mapping[str, Any], voice_name: str) -> np.ndarray:
    if isinstance(voices, (str, Path)):
        path = Path(voices)
        if not path.is_file():
            raise FileNotFoundError(f"voices file not found: {path}")
        with np.load(str(path), allow_pickle=False) as archive:
            if not isinstance(archive, Mapping) or voice_name not in archive:
                raise ValueError(f"unknown Kokoro voice {voice_name!r}")
            table = np.asarray(archive[voice_name], dtype=np.float32)
    elif isinstance(voices, Mapping):
        if voice_name not in voices:
            raise ValueError(f"unknown Kokoro voice {voice_name!r}")
        table = np.asarray(voices[voice_name], dtype=np.float32)
    else:
        raise TypeError(f"voices must be a path or mapping, got {type(voices).__name__}")
    if table.ndim < 2 or len(table) == 0:
        raise ValueError(
            f"voice table for {voice_name!r} must have at least 2 dimensions and 1 row"
        )
    return table


def _inspect_session_inputs(session: Any) -> tuple[str, dict[str, np.dtype[Any]]]:
    raw_inputs = {inp.name: inp.type for inp in session.get_inputs()}
    if "input_ids" in raw_inputs:
        tokens_input = "input_ids"
    elif "tokens" in raw_inputs:
        tokens_input = "tokens"
    else:
        raise ValueError(
            f"Kokoro ONNX model must expose 'input_ids' or 'tokens', got {sorted(raw_inputs)}"
        )
    for required in ("style", "speed"):
        if required not in raw_inputs:
            raise ValueError(
                f"Kokoro ONNX model is missing input {required!r}: {sorted(raw_inputs)}"
            )
    dtypes = {
        tokens_input: _ONNX_DTYPES.get(raw_inputs[tokens_input], np.dtype(np.int64)),
        "style": _ONNX_DTYPES.get(raw_inputs["style"], np.dtype(np.float32)),
        "speed": _ONNX_DTYPES.get(raw_inputs["speed"], np.dtype(np.float32)),
    }
    return tokens_input, dtypes


class KokoroDirectSynthesizer:
    """Run Kokoro v1.0 ONNX inference directly via ``onnxruntime`` without GPL."""

    sample_rate = KOKORO_SAMPLE_RATE

    def __init__(
        self,
        session: Any,
        voices: str | Path | Mapping[str, Any],
        *,
        voice_name: str,
        speed: float = 1.0,
    ) -> None:
        if (
            isinstance(speed, bool)
            or not isinstance(speed, (int, float))
            or not np.isfinite(speed)
            or not 0.5 <= speed <= 2.0
        ):
            raise ValueError(f"speed must be in [0.5, 2.0], got {speed!r}")
        self._session = session
        self.voice_name = voice_name
        self.speed = float(speed)
        self._voice_table = _load_voice_table(voices, voice_name)
        self._tokens_input, self._dtypes = _inspect_session_inputs(session)

    def _style_for(self, length: int) -> np.ndarray:
        row = self._voice_table[min(length, len(self._voice_table)) - 1]
        style = np.asarray(row, dtype=self._dtypes["style"])
        if style.ndim == 1:
            style = style[np.newaxis, :]
        return style

    def _speed_array(self) -> np.ndarray:
        dtype = self._dtypes["speed"]
        value: float | int = self.speed
        if dtype.kind in "iu":
            value = max(1, round(self.speed))
        return np.array([value], dtype=dtype)

    def _infer_tokens(self, tokens: list[int]) -> np.ndarray:
        inputs = {
            self._tokens_input: np.array(
                [[0, *tokens, 0]], dtype=self._dtypes[self._tokens_input]
            ),
            "style": self._style_for(len(tokens)),
            "speed": self._speed_array(),
        }
        outputs = self._session.run(None, inputs)
        return np.asarray(outputs[0], dtype=np.float32).reshape(-1)

    def synthesize_phonemes(self, phonemes: str) -> tuple[np.ndarray, int]:
        """Synthesize float32 audio at 24 kHz from a Kokoro IPA string."""
        batches = split_phoneme_batches(phonemes)
        if not batches:
            raise ValueError("cannot synthesize empty phoneme sequence")
        chunks = [
            self._infer_tokens(encode_phonemes(batch, strict=True))
            for batch in batches
        ]
        audio = chunks[0] if len(chunks) == 1 else np.concatenate(chunks)
        return np.asarray(audio, dtype=np.float32), KOKORO_SAMPLE_RATE

    def synthesize(self, text: str) -> tuple[np.ndarray, int]:
        """Normalize and phonemize ``text`` in pt-BR and synthesize 24 kHz audio."""
        phonemes = phonemize_ptbr(text)
        if not phonemes:
            raise ValueError(f"text produced no phonemes: {text!r}")
        return self.synthesize_phonemes(phonemes)


def load_kokoro_direct(
    model_path: str | Path,
    voices_path: str | Path,
    *,
    voice_name: str,
    threads: int = 1,
    speed: float = 1.0,
) -> KokoroDirectSynthesizer:
    """Load ``kokoro-v1.0.onnx`` directly with CPU ``onnxruntime``."""
    voices_file = Path(voices_path)
    if not voices_file.is_file():
        raise FileNotFoundError(f"voices file not found: {voices_file}")
    session = open_cpu_session(model_path, threads=threads)
    return KokoroDirectSynthesizer(session, voices_file, voice_name=voice_name, speed=speed)
