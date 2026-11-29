"""Speech-to-text benchmark runner (B2).

One command per backend scores the fixed FLEURS sample and writes one result
JSON with the corpus WER and CER, the real-time factor and the memory, plus the
run record of :mod:`hybrid_voice_kit.runinfo`.

The backend ids are the ones confirmed in ``THIRD_PARTY.md``. Each loader
imports its heavy library inside the function, so importing this module for the
tests loads neither CTranslate2 nor sherpa-onnx.

Measurements:

- one process per backend, because the peak RSS read from
  ``resource.getrusage`` belongs to the whole process;
- ``decode_s`` is measured around one ``transcribe`` call, and ``audio_s`` comes
  from the manifest ``duration_s``, so ``rtf = decode_s / audio_s``;
- the first scored utterance carries the lazy initialisation the later ones do
  not, so its latency is written on its own as ``first_latency_s`` and it is
  kept out of the RTF mean, p50 and p95 (those are ``None`` only when no warm
  utterance exists);
- WER and CER use every scored row, the first one included;
- an utterance that raises, including one whose ``duration_s`` is not positive,
  is written with its error and counted in ``failures``; the run goes on, and
  WER and CER use only the scored rows.
"""

import argparse
import json
import sys
import time
import wave
from functools import partial
from pathlib import Path

from hybrid_voice_kit.bench.fleurs import SAMPLE_RATE, read_manifest
from hybrid_voice_kit.metrics import cer, normalize_ptbr, percentile, wer
from hybrid_voice_kit.runinfo import run_record

DEFAULT_MODEL_ROOT = Path("models") / "stt"

BACKEND_PACKAGES = {
    "parakeet-v3-int8": ("sherpa-onnx", "onnxruntime"),
    "whisper-small-ct2": ("faster-whisper", "ctranslate2"),
    "whisper-small-int8": ("sherpa-onnx", "onnxruntime"),
}

BACKEND_FILES = {
    "parakeet-v3-int8": (
        "encoder.int8.onnx",
        "decoder.int8.onnx",
        "joiner.int8.onnx",
        "tokens.txt",
    ),
    "whisper-small-ct2": ("config.json", "model.bin", "tokenizer.json", "vocabulary.txt"),
    "whisper-small-int8": (
        "small-encoder.int8.onnx",
        "small-decoder.int8.onnx",
        "small-tokens.txt",
    ),
}


def _check_model_files(model_dir, names):
    """Fail clearly when the pinned model directory or one of its files is absent.

    Both runtimes fall back to a Hub download (or to a C++ error) when a file
    is missing, so the check runs before the model is instantiated and keeps the
    benchmark on the pinned files of ``THIRD_PARTY.md``.
    """
    model_dir = Path(model_dir)
    if not model_dir.is_dir():
        raise FileNotFoundError(f"model directory not found: {model_dir}")
    missing = [name for name in names if not (model_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"{model_dir}: missing model file(s): {', '.join(missing)}"
        )


def _load_whisper_small(model_dir, threads):
    """Load Whisper small through faster-whisper, from 16 kHz float32 samples.

    faster-whisper 1.2.1 decodes a path with
    ``av.open(..., metadata_errors="ignore")``, and PyAV 19 no longer takes that
    argument, so a path fails on every PyAV 19 release. An array skips
    ``decode_audio`` and the PyAV call with it, so the wav is read here the same
    way as for the sherpa-onnx loaders, and 16 kHz is the rate faster-whisper
    assumes for an array.
    """
    _check_model_files(model_dir, BACKEND_FILES["whisper-small-ct2"])

    from faster_whisper import WhisperModel

    model = WhisperModel(
        str(model_dir),
        device="cpu",
        compute_type="int8",
        cpu_threads=threads,
        local_files_only=True,
    )

    def transcribe(path):
        samples, _sample_rate = _read_wav_float32(path)
        segments, _info = model.transcribe(samples, language="pt")
        return " ".join(segment.text.strip() for segment in segments).strip()

    return transcribe


def _load_parakeet_v3(model_dir, threads):
    _check_model_files(model_dir, BACKEND_FILES["parakeet-v3-int8"])

    import sherpa_onnx

    recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
        encoder=str(model_dir / "encoder.int8.onnx"),
        decoder=str(model_dir / "decoder.int8.onnx"),
        joiner=str(model_dir / "joiner.int8.onnx"),
        tokens=str(model_dir / "tokens.txt"),
        num_threads=threads,
        model_type="nemo_transducer",
        provider="cpu",
    )

    def transcribe(path):
        samples, sample_rate = _read_wav_float32(path)
        stream = recognizer.create_stream()
        stream.accept_waveform(sample_rate, samples)
        recognizer.decode_stream(stream)
        return stream.result.text.strip()

    return transcribe


def _load_whisper_small_int8(model_dir, threads):
    """Load the sherpa-onnx int8 export of Whisper small, in Portuguese.

    ``from_whisper`` defaults to ``language="en"``, so the language is passed
    explicitly here. The runtime cuts any wav of 29.5 s or more to its first
    29.5 s (``max_num_frames`` 3000 in ``offline-recognizer-whisper-impl.h`` at
    ``v2.0.3``); the same cut applies to the Colab run and to the phone.
    """
    _check_model_files(model_dir, BACKEND_FILES["whisper-small-int8"])

    import sherpa_onnx

    recognizer = sherpa_onnx.OfflineRecognizer.from_whisper(
        encoder=str(model_dir / "small-encoder.int8.onnx"),
        decoder=str(model_dir / "small-decoder.int8.onnx"),
        tokens=str(model_dir / "small-tokens.txt"),
        language="pt",
        task="transcribe",
        num_threads=threads,
        provider="cpu",
    )

    def transcribe(path):
        samples, sample_rate = _read_wav_float32(path)
        stream = recognizer.create_stream()
        stream.accept_waveform(sample_rate, samples)
        recognizer.decode_stream(stream)
        return stream.result.text.strip()

    return transcribe


BACKENDS = {
    "parakeet-v3-int8": _load_parakeet_v3,
    "whisper-small-ct2": _load_whisper_small,
    "whisper-small-int8": _load_whisper_small_int8,
}


def load_backend(backend_id, threads=1, model_dir=None):
    """Return the ``transcribe(path) -> str`` callable of one backend."""
    try:
        loader = BACKENDS[backend_id]
    except KeyError:
        valid = ", ".join(sorted(BACKENDS))
        raise ValueError(f"unknown backend {backend_id!r}; valid ids: {valid}") from None
    model_dir = Path(model_dir) if model_dir is not None else DEFAULT_MODEL_ROOT / backend_id
    return loader(model_dir, threads)


def run(
    backend_id,
    rows,
    *,
    limit=None,
    threads=1,
    model_dir=None,
    load=None,
    clock=time.perf_counter,
):
    """Score ``rows`` with one backend and return the result document.

    ``load`` replaces the registry lookup, so the tests can measure a stub
    backend with a fake clock. ``clock`` is a monotonic seconds callable; the
    model load and every utterance take two ticks from it.
    """
    rows = list(rows)
    if threads < 1:
        raise ValueError("threads must be one or more")
    if limit is not None:
        if limit < 0:
            raise ValueError("limit must be zero or positive")
        rows = rows[:limit]

    loader = load if load is not None else partial(
        load_backend, backend_id, threads=threads, model_dir=model_dir
    )

    started = clock()
    transcribe = loader()
    load_s = clock() - started

    records = []
    for row in rows:
        audio_s = float(row["duration_s"])
        started = clock()
        try:
            if audio_s <= 0:
                raise ValueError(f"duration_s must be positive, got {audio_s}")
            hypothesis = transcribe(row["audio"])
            elapsed = clock() - started
        except Exception as exc:  # noqa: BLE001 - one bad utterance must not stop the run
            records.append(
                {
                    "id": row["id"],
                    "audio_s": audio_s,
                    "decode_s": _round(clock() - started),
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            continue
        records.append(
            {
                "id": row["id"],
                "audio_s": audio_s,
                "decode_s": _round(elapsed),
                "rtf": _round(elapsed / audio_s),
                "reference": row["text"],
                "hypothesis": hypothesis,
            }
        )

    return {
        "backend": backend_id,
        "summary": _summarize(
            records, load_s=load_s, threads=threads, peak_rss_mb=_peak_rss_mb()
        ),
        "utterances": records,
        "run": run_record(BACKEND_PACKAGES.get(backend_id, ())),
    }


def write_result(path, result):
    """Write the result document as indented JSON, creating its directory."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m hybrid_voice_kit.bench.stt",
        description="Run one speech-to-text backend over the FLEURS manifest.",
    )
    parser.add_argument("--backend", required=True, choices=sorted(BACKENDS))
    parser.add_argument("--manifest", required=True, help="manifest written by bench.fleurs")
    parser.add_argument("--out", required=True, help="result JSON path")
    parser.add_argument("--limit", type=int, default=None, help="first N utterances; smoke run")
    parser.add_argument("--threads", type=int, default=1, help="CPU threads for the backend")
    parser.add_argument("--model-dir", default=None, help="directory of the model files")
    args = parser.parse_args(argv)

    result = run(
        args.backend,
        read_manifest(args.manifest),
        limit=args.limit,
        threads=args.threads,
        model_dir=args.model_dir,
    )
    write_result(args.out, result)
    summary = result["summary"]
    print(
        f"wrote {args.out}: {summary['scored']}/{summary['n']} scored, "
        f"{summary['failures']} failure(s), WER {summary['wer']}, "
        f"RTF p50 {summary['rtf_p50']}"
    )
    return result


def _read_wav_float32(path):
    """Read a 16 kHz mono 16-bit wav as float32 samples in [-1, 1]."""
    import numpy

    with wave.open(str(path), "rb") as handle:
        if handle.getnchannels() != 1 or handle.getsampwidth() != 2:
            raise ValueError(f"{path}: expected mono 16-bit PCM")
        sample_rate = handle.getframerate()
        if sample_rate != SAMPLE_RATE:
            raise ValueError(f"{path}: expected {SAMPLE_RATE} Hz, got {sample_rate} Hz")
        frames = handle.readframes(handle.getnframes())
    samples = numpy.frombuffer(frames, dtype="<i2").astype("float32") / 32768.0
    return samples, sample_rate


def _summarize(records, *, load_s, threads, peak_rss_mb):
    scored = [record for record in records if "hypothesis" in record]
    if scored:
        refs = [normalize_ptbr(record["reference"]) for record in scored]
        hyps = [normalize_ptbr(record["hypothesis"]) for record in scored]
        word_error = wer(refs, hyps)
        char_error = cer(refs, hyps)
        first_latency_s = scored[0]["decode_s"]
        warm = scored[1:]
        rtf_values = [record["rtf"] for record in warm]
        if rtf_values:
            rtf_mean = _round(sum(rtf_values) / len(rtf_values))
            rtf_p50 = _round(percentile(rtf_values, 50))
            rtf_p95 = _round(percentile(rtf_values, 95))
        else:
            rtf_mean = rtf_p50 = rtf_p95 = None
    else:
        word_error = char_error = None
        rtf_mean = rtf_p50 = rtf_p95 = first_latency_s = None
    return {
        "n": len(records),
        "scored": len(scored),
        "failures": len(records) - len(scored),
        "wer": word_error,
        "cer": char_error,
        "rtf_mean": rtf_mean,
        "rtf_p50": rtf_p50,
        "rtf_p95": rtf_p95,
        "first_latency_s": first_latency_s,
        "load_s": _round(load_s),
        "peak_rss_mb": peak_rss_mb,
        "threads": threads,
    }


def _round(value, digits=6):
    return round(value, digits)


def _peak_rss_mb():
    """Peak RSS of this process in MB; Linux and macOS report different units."""
    import resource

    max_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    divisor = 1024 * 1024 if sys.platform == "darwin" else 1024
    return round(max_rss / divisor, 1)


if __name__ == "__main__":
    main()
