"""16 kHz mono 16-bit wav in and out, with the stdlib ``wave`` (B4).

Every stage of the loop speaks one audio format, so a file in any other shape is
rejected with a message that names what was found and what was expected. The
samples cross the module as ``float32`` in ``[-1, 1]``, the same convention the
benchmark runners use, and the conversion happens only at the file boundary.
"""

import wave
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16_000
CHANNELS = 1
SAMPLE_WIDTH = 2
"""Bytes per sample of the 16-bit PCM the loop reads and writes."""


def read_wav(path):
    """Return the samples of a 16 kHz mono 16-bit wav as ``float32`` and its rate.

    A missing file raises :class:`FileNotFoundError`, so a caller can tell it
    from a file that is there but is not what the loop reads. Any other
    container, channel count, sample width or rate, and a data chunk shorter
    than the header announces, raise :class:`ValueError` naming what the file
    holds, so a wrong input fails at the edge of the loop instead of inside a
    model.
    """
    path = Path(path)
    try:
        with wave.open(str(path), "rb") as handle:
            channels = handle.getnchannels()
            width = handle.getsampwidth()
            rate = handle.getframerate()
            header_frames = handle.getnframes()
            if channels != CHANNELS or width != SAMPLE_WIDTH:
                raise ValueError(
                    f"{path}: expected mono 16-bit PCM, got {channels} channel(s) "
                    f"and {width * 8}-bit samples"
                )
            if rate != SAMPLE_RATE:
                raise ValueError(f"{path}: expected {SAMPLE_RATE} Hz, got {rate} Hz")
            frames = handle.readframes(header_frames)
    except FileNotFoundError:
        raise
    except (wave.Error, EOFError, OSError) as exc:
        raise ValueError(f"{path}: not a readable PCM wav ({exc})") from None
    expected = header_frames * channels * width
    if len(frames) != expected:
        raise ValueError(f"{path}: truncated PCM data, {len(frames)} of {expected} bytes")
    samples = np.frombuffer(frames, dtype="<i2").astype("float32") / 32768.0
    return samples, rate


def write_wav(path, samples, sample_rate=SAMPLE_RATE):
    """Write samples in ``[-1, 1]`` as a 16 kHz mono 16-bit PCM wav, and return the path.

    Values are clipped to the PCM range and rounded, so a caller that hands back
    the samples of :func:`read_wav` reads the same numbers again. The clip to
    ``[-1, 1]`` comes first, so a huge finite sample is scaled instead of
    overflowing to infinity.
    """
    if sample_rate != SAMPLE_RATE:
        raise ValueError(f"expected {SAMPLE_RATE} Hz, got {sample_rate} Hz")
    array = np.asarray(samples, dtype="float32")
    if array.ndim != 1:
        raise ValueError(f"samples must be a 1-D array, got {array.ndim} dimension(s)")
    if not np.all(np.isfinite(array)):
        raise ValueError("samples must be finite")
    scaled = np.rint(np.clip(array, -1.0, 1.0) * 32768.0)
    scaled = np.clip(scaled, -32768, 32767).astype("<i2")
    path = Path(path)
    with path.open("wb") as target, wave.open(target, "wb") as sink:
        sink.setnchannels(CHANNELS)
        sink.setsampwidth(SAMPLE_WIDTH)
        sink.setframerate(SAMPLE_RATE)
        sink.writeframes(scaled.tobytes())
    return path
