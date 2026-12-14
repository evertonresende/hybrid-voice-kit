"""Text-to-speech benchmark runner (B2).

One command per voice writes one result JSON with the speed, the memory and the
intelligibility of that voice, in two phases so the reference ASR never inflates
the memory measured for the voice:

- ``synth`` synthesizes the texts of the first 100 manifest rows into ``--out``
  (never in git) and measures the load seconds, the synthesis seconds, the audio
  seconds, the real-time factor (synthesis ÷ audio) mean, p50 and p95, the time
  to the first audio chunk when the backend streams, and the peak RSS;
- ``score`` transcribes the synthesized audio with the reference ASR of
  ``THIRD_PARTY.md`` and gives the round-trip WER and CER against the input text,
  plus the WER and CER of the same ASR on the original FLEURS audio of the same
  ids, which is the floor of the round trip.

Each phase runs in its own process, so ``peak_rss_mb`` belongs to that phase
alone, and each phase stamps its own run record (``run`` for ``synth``,
``score_run`` for ``score``); ``score_run`` is ``null`` until the score phase
runs. ``time_to_first_audio_s`` is the median of the per-utterance first-chunk
times, and it is ``null`` for a voice that does not stream, which the docs
render as ``not measured``.

The voice ids are the ones confirmed in ``THIRD_PARTY.md``. Each loader imports
its heavy library inside the function, so importing this module for the tests
loads neither kokoro-onnx nor Piper. Both loaders build the ONNX Runtime session
themselves, pinned to ``CPUExecutionProvider`` with ``--threads`` intra-op
threads, because a phone has no GPU like the Colab runtime (plan principle 4).

The score phase needs ``transformers`` and ``torch``, which the ``bench`` extra
pins, so ``pip install -e '.[bench]'`` runs both phases.

Measurements:

- ``audio_s`` comes from the written samples and the backend sample rate, so
  ``rtf = synth_s / audio_s``;
- a text that raises, or a voice that returns no audio, is written with its
  error and counted in ``failures``; the run goes on, and the summary uses only
  the synthesized rows;
- the synthesized audio is written at the voice's own rate (24 kHz for Kokoro,
  22.05 kHz for Piper) and resampled to 16 kHz with numpy before the reference
  ASR sees it, which ``transformers`` would otherwise need ``torchaudio`` for;
- a score record whose transcription fails is counted in ``failures`` too, and
  the round-trip and floor WER use the same rows, so the two numbers stay
  comparable;
- a clip whose 16 kHz array is longer than ``ASR_SHORT_FORM_SAMPLES`` (30 s,
  480,000 samples) is sent with ``return_timestamps=True``. The cut sits where
  the pipeline stops truncating: past it the input reaches ``generate``
  untruncated. A shorter clip, the floor included, keeps the plain call. That
  is the boundary of the call, not of the decoding: ``generate`` needs the
  flag only from 3,001 mel frames, which the pinned extractor reaches at
  480,160 samples, and raises without it there. A clip of 480,001 to 480,159
  samples still decodes in short form and carries the flag anyway. The flag
  is not neutral there: ``generate`` then leaves ``<|notimestamps|>`` out of
  the prompt and adds a timestamp logits processor, so whether that band
  transcribes as it would without the flag is `not run`.
"""

import argparse
import json
import sys
import time
import wave
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path

from hybrid_voice_kit.bench.fleurs import read_manifest
from hybrid_voice_kit.metrics import cer, normalize_ptbr, percentile, wer
from hybrid_voice_kit.runinfo import run_record

DEFAULT_MODEL_ROOT = Path("models") / "tts"
DEFAULT_ASR_MODEL_ROOT = Path("models") / "asr" / "whisper-large-v3"
DEFAULT_TEXTS = 100

KOKORO_FILES = ("kokoro-v1.0.onnx", "voices-v1.0.bin")
KOKORO_VOICES = {
    "kokoro-pt-pf_dora": "pf_dora",
    "kokoro-pt-pm_alex": "pm_alex",
}
KOKORO_DIRECT_VOICES = {
    "kokoro-pt-pf_dora-direct": "pf_dora",
    "kokoro-pt-pm_alex-direct": "pm_alex",
}
PIPER_VOICES = {
    "piper-pt-faber": "pt_BR-faber-medium",
    "piper-pt-cadu": "pt_BR-cadu-medium",
}
PIPER_DIRECT_VOICES = {
    "piper-pt-cadu-direct": "pt_BR-cadu-medium",
}
ASR_FILES = (
    "config.json",
    "generation_config.json",
    "model.safetensors",
    "preprocessor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
)
ASR_SAMPLE_RATE = 16_000
# The pinned preprocessor_config.json has n_samples 480000: past it the pipeline
# does not truncate, and the call adds return_timestamps=True. generate needs the
# flag only from 3001 mel frames, which is 480160 samples at hop_length 160.
ASR_SHORT_FORM_SAMPLES = 30 * ASR_SAMPLE_RATE


def _piper_files(model_name):
    """Return the two files of one Piper voice."""
    return (f"{model_name}.onnx", f"{model_name}.onnx.json")


BACKEND_FILES = {
    **{voice_id: KOKORO_FILES for voice_id in KOKORO_VOICES},
    **{voice_id: KOKORO_FILES for voice_id in KOKORO_DIRECT_VOICES},
    **{voice_id: _piper_files(name) for voice_id, name in PIPER_VOICES.items()},
    **{voice_id: _piper_files(name) for voice_id, name in PIPER_DIRECT_VOICES.items()},
}

BACKEND_PACKAGES = {
    "kokoro-pt-pf_dora": ("kokoro-onnx", "onnxruntime"),
    "kokoro-pt-pm_alex": ("kokoro-onnx", "onnxruntime"),
    "kokoro-pt-pf_dora-direct": ("onnxruntime",),
    "kokoro-pt-pm_alex-direct": ("onnxruntime",),
    "piper-pt-faber": ("piper-tts", "onnxruntime"),
    "piper-pt-cadu": ("piper-tts", "onnxruntime"),
    "piper-pt-cadu-direct": ("onnxruntime",),
}

ASR_PACKAGES = ("transformers", "torch")

# Written by ``score``, so a re-run must drop them before writing its own: an
# old ``hypothesis`` next to a new ``score_error`` would count the row as scored.
_SCORE_FIELDS_FROM_A_PREVIOUS_RUN = (
    "hypothesis",
    "floor_hypothesis",
    "asr_s",
    "score_error",
)


@dataclass(frozen=True)
class Voice:
    """A loaded voice: one call for the whole audio and an optional stream."""

    synthesize: Callable
    stream: Callable | None = None


def _check_model_files(model_dir, names):
    """Fail clearly when the pinned model directory or one of its files is absent.

    Both runtimes fall back to a download (or to a bare runtime error) when a
    file is missing, so the check runs before the engine is instantiated and
    keeps the benchmark on the pinned files of ``THIRD_PARTY.md``.
    """
    model_dir = Path(model_dir)
    if not model_dir.is_dir():
        raise FileNotFoundError(f"model directory not found: {model_dir}")
    missing = [name for name in names if not (model_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"{model_dir}: missing model file(s): {', '.join(missing)}"
        )


def _session_options(threads):
    """Return ONNX Runtime session options pinned to the CPU and to ``threads``.

    Plan principle 4: the on-device candidates run forced on the CPU with a
    fixed thread count, because a phone has no GPU like a Colab runtime. A bare
    ``SessionOptions()`` lets ONNX Runtime take every core, and a kokoro-onnx
    ``Kokoro(...)`` also picks up every accelerated provider it finds installed,
    so both loaders build the session themselves.
    """
    if threads < 1:
        raise ValueError("threads must be one or more")

    import onnxruntime

    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    return options


def _load_kokoro(voice_id, model_dir, threads):
    _check_model_files(model_dir, BACKEND_FILES[voice_id])

    import numpy
    import onnxruntime
    from kokoro_onnx import Kokoro

    session = onnxruntime.InferenceSession(
        str(model_dir / KOKORO_FILES[0]),
        sess_options=_session_options(threads),
        providers=["CPUExecutionProvider"],
    )
    engine = Kokoro.from_session(session, str(model_dir / KOKORO_FILES[1]))
    voice_name = KOKORO_VOICES[voice_id]

    def synthesize(text):
        samples, sample_rate = engine.create(
            text, voice=voice_name, speed=1.0, lang="pt-br"
        )
        return numpy.asarray(samples, dtype="float32"), int(sample_rate)

    return Voice(synthesize=synthesize)


def _load_piper(voice_id, model_dir, threads):
    model_file, config_file = BACKEND_FILES[voice_id]
    _check_model_files(model_dir, BACKEND_FILES[voice_id])

    import numpy
    import onnxruntime
    from piper import PiperConfig, PiperVoice

    session = onnxruntime.InferenceSession(
        str(model_dir / model_file),
        sess_options=_session_options(threads),
        providers=["CPUExecutionProvider"],
    )
    config = PiperConfig.from_dict(
        json.loads((model_dir / config_file).read_text(encoding="utf-8"))
    )
    engine = PiperVoice(config=config, session=session)

    def synthesize(text):
        chunks = list(engine.synthesize(text))
        if not chunks:
            raise ValueError("the voice returned no audio")
        sample_rate = int(chunks[0].sample_rate)
        return _concat(chunk.audio_float_array for chunk in chunks), sample_rate

    def stream(text):
        for chunk in engine.synthesize(text):
            yield numpy.asarray(chunk.audio_float_array, dtype="float32"), int(
                chunk.sample_rate
            )

    return Voice(synthesize=synthesize, stream=stream)


def _load_kokoro_direct(voice_id, model_dir, threads):
    _check_model_files(model_dir, BACKEND_FILES[voice_id])

    from hybrid_voice_kit.tts.kokoro_direct import load_kokoro_direct

    engine = load_kokoro_direct(
        model_dir / KOKORO_FILES[0],
        model_dir / KOKORO_FILES[1],
        voice_name=KOKORO_DIRECT_VOICES[voice_id],
        threads=threads,
    )
    return Voice(synthesize=engine.synthesize)


def _load_piper_direct(voice_id, model_dir, threads):
    model_file, config_file = BACKEND_FILES[voice_id]
    _check_model_files(model_dir, BACKEND_FILES[voice_id])

    from hybrid_voice_kit.tts.piper_direct import load_piper_direct

    engine = load_piper_direct(
        model_dir / model_file,
        model_dir / config_file,
        threads=threads,
    )
    return Voice(synthesize=engine.synthesize, stream=engine.stream)


VOICES = {
    "kokoro-pt-pf_dora": _load_kokoro,
    "kokoro-pt-pm_alex": _load_kokoro,
    "kokoro-pt-pf_dora-direct": _load_kokoro_direct,
    "kokoro-pt-pm_alex-direct": _load_kokoro_direct,
    "piper-pt-faber": _load_piper,
    "piper-pt-cadu": _load_piper,
    "piper-pt-cadu-direct": _load_piper_direct,
}


def load_voice(voice_id, threads=1, model_dir=None):
    """Return the :class:`Voice` of one backend id, forced on the CPU."""
    try:
        loader = VOICES[voice_id]
    except KeyError:
        valid = ", ".join(sorted(VOICES))
        raise ValueError(f"unknown voice {voice_id!r}; valid ids: {valid}") from None
    model_dir = Path(model_dir) if model_dir is not None else DEFAULT_MODEL_ROOT
    return loader(voice_id, model_dir, threads)


def load_asr(model_dir=None, *, device=-1):
    """Return the ``transcribe(path) -> str`` callable of the reference ASR.

    ``device`` is the torch device index: ``-1`` is the CPU and ``0`` the first
    GPU. Only the score phase uses the GPU (plan principle 4).

    The model and the processor are loaded here with ``local_files_only``, and
    the pipeline receives the loaded objects, so the pinned files are the only
    ones it can use. Passing a path and the flag to ``pipeline`` instead would
    fail: ``transformers`` always forwards its own ``local_files_only`` to
    ``AutoConfig.from_pretrained`` next to ``model_kwargs``, which duplicates
    the argument, and a top-level flag leaks into the ``generate`` kwargs.

    A clip whose 16 kHz array is longer than 30 s (480,000 samples) is sent
    with ``return_timestamps=True``; a shorter one keeps the plain call. That is
    the boundary of the call, not of the decoding: ``generate`` needs the flag
    only from 3,001 mel frames, which the pinned extractor reaches at 480,160
    samples, so a clip of 480,001 to 480,159 samples carries the flag without
    needing it. There the flag still changes the generation: ``<|notimestamps|>``
    is left out of the prompt and ``WhisperTimeStampLogitsProcessor`` is added,
    so the transcript of that band is `not run`, not assumed equal to the plain
    call.
    """
    model_dir = Path(model_dir) if model_dir is not None else DEFAULT_ASR_MODEL_ROOT
    _check_model_files(model_dir, ASR_FILES)

    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline

    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        str(model_dir), local_files_only=True
    )
    processor = AutoProcessor.from_pretrained(str(model_dir), local_files_only=True)
    recognizer = pipeline(
        "automatic-speech-recognition",
        model=model,
        tokenizer=processor.tokenizer,
        feature_extractor=processor.feature_extractor,
        device=device,
    )

    def transcribe(path):
        samples, sample_rate = _read_wav(path)
        audio = resample_to_16k(samples, sample_rate)
        return_timestamps = audio.size > ASR_SHORT_FORM_SAMPLES
        result = recognizer(
            {"array": audio, "sampling_rate": ASR_SAMPLE_RATE},
            generate_kwargs={"language": "portuguese", "task": "transcribe"},
            **({"return_timestamps": True} if return_timestamps else {}),
        )
        return result["text"].strip()

    return transcribe


def synth(
    voice_id,
    rows,
    out_dir,
    *,
    limit=DEFAULT_TEXTS,
    threads=1,
    model_dir=None,
    load=None,
    clock=time.perf_counter,
):
    """Synthesize the first ``limit`` rows and return the result document.

    ``load`` replaces the registry lookup, so the tests can measure a stub voice
    with a fake clock. ``clock`` is a monotonic seconds callable.
    """
    rows = list(rows)
    if threads < 1:
        raise ValueError("threads must be one or more")
    if limit is not None:
        if limit < 0:
            raise ValueError("limit must be zero or positive")
        rows = rows[:limit]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    loader = load if load is not None else partial(
        load_voice, voice_id, threads=threads, model_dir=model_dir
    )

    started = clock()
    voice = loader()
    load_s = clock() - started

    records = []
    for row in rows:
        try:
            samples, sample_rate, time_to_first_audio, elapsed = _synthesize(
                voice, row["text"], clock
            )
            audio_s = _audio_seconds(samples, sample_rate)
            _write_wav(out_dir / f"{row['id']}.wav", samples, sample_rate)
        except Exception as exc:  # noqa: BLE001 - one bad text must not stop the run
            records.append(
                {
                    "id": row["id"],
                    "reference": row["text"],
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            continue
        records.append(
            {
                "id": row["id"],
                "reference": row["text"],
                "audio_s": audio_s,
                "sample_rate": sample_rate,
                "synth_s": _round(elapsed),
                "rtf": _round(elapsed / audio_s),
                "time_to_first_audio_s": (
                    None if time_to_first_audio is None else _round(time_to_first_audio)
                ),
            }
        )

    return {
        "voice": voice_id,
        "synth": _summarize_synth(
            records, load_s=load_s, threads=threads, peak_rss_mb=_peak_rss_mb()
        ),
        "score": None,
        "utterances": records,
        "run": run_record(BACKEND_PACKAGES.get(voice_id, ())),
        "score_run": None,
    }


def score(
    document,
    rows,
    audio_dir,
    *,
    limit=None,
    asr_model_dir=None,
    asr_device=-1,
    load=None,
    clock=time.perf_counter,
):
    """Add the score phase to a ``synth`` document and return the new document.

    The synthesized audio is read from ``audio_dir``, one ``<id>.wav`` per
    successful ``synth`` record, and the original FLEURS audio comes from the
    manifest ``audio`` field, so the result JSON holds no machine path. ``load``
    replaces the reference ASR loader, so the tests can score with a stub.

    Every record is copied with the score fields of an earlier run dropped, so
    a row that failed this time carries ``score_error`` and nothing that could
    still count it as scored. ``limit`` bounds only the rows attempted and
    summarized in this run: the remaining ``synth`` rows stay in the document,
    and ``score["n"]`` counts the rows this run attempted.
    """
    if limit is not None and limit < 0:
        raise ValueError("limit must be zero or positive")

    utterances = [
        {
            key: value
            for key, value in record.items()
            if key not in _SCORE_FIELDS_FROM_A_PREVIOUS_RUN
        }
        for record in document["utterances"]
    ]
    attempted = utterances if limit is None else utterances[:limit]
    by_id = {row["id"]: row for row in rows}

    loader = load if load is not None else partial(
        load_asr, asr_model_dir, device=asr_device
    )

    started = clock()
    transcribe = loader()
    load_s = clock() - started

    for record in attempted:
        if "audio_s" not in record:
            continue
        started = clock()
        try:
            row = by_id[record["id"]]
            hypothesis = transcribe(Path(audio_dir) / f"{record['id']}.wav")
            floor_hypothesis = transcribe(row["audio"])
        except Exception as exc:  # noqa: BLE001 - one bad row must not stop the run
            record["score_error"] = f"{type(exc).__name__}: {exc}"
            continue
        record["asr_s"] = _round(clock() - started)
        record["hypothesis"] = hypothesis
        record["floor_hypothesis"] = floor_hypothesis

    return {
        **document,
        "score": _summarize_score(
            attempted, load_s=load_s, peak_rss_mb=_peak_rss_mb()
        ),
        "utterances": utterances,
        "score_run": run_record(ASR_PACKAGES),
    }


def write_result(path, result):
    """Write the result document as indented JSON, creating its directory."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m hybrid_voice_kit.bench.tts",
        description="Run the text-to-speech benchmark for one voice, in two phases.",
    )
    phases = parser.add_subparsers(dest="phase", required=True)

    synth_parser = phases.add_parser(
        "synth", help="synthesize the texts and measure the voice"
    )
    synth_parser.add_argument("--voice", required=True, choices=sorted(VOICES))
    synth_parser.add_argument(
        "--manifest", required=True, help="manifest written by bench.fleurs"
    )
    synth_parser.add_argument("--out", required=True, help="directory for the wav files")
    synth_parser.add_argument("--result", required=True, help="result JSON path")
    synth_parser.add_argument(
        "--limit", type=int, default=DEFAULT_TEXTS, help="first N texts"
    )
    synth_parser.add_argument("--model-dir", default=None, help="directory of the voice files")
    synth_parser.add_argument("--threads", type=int, default=1, help="CPU threads for the voice")

    score_parser = phases.add_parser(
        "score", help="transcribe the synthesized audio with the reference ASR"
    )
    score_parser.add_argument(
        "--manifest", required=True, help="manifest written by bench.fleurs"
    )
    score_parser.add_argument(
        "--audio-dir", required=True, help="directory written by the synth phase"
    )
    score_parser.add_argument(
        "--result", required=True, help="result JSON written by the synth phase"
    )
    score_parser.add_argument("--limit", type=int, default=None, help="first N rows")
    score_parser.add_argument(
        "--asr-model-dir", default=None, help="directory of the reference ASR files"
    )
    score_parser.add_argument(
        "--asr-device", type=int, default=-1, help="-1 for the CPU, 0 for the first GPU"
    )

    args = parser.parse_args(argv)

    if args.phase == "synth":
        result = synth(
            args.voice,
            read_manifest(args.manifest),
            args.out,
            limit=args.limit,
            threads=args.threads,
            model_dir=args.model_dir,
        )
        write_result(args.result, result)
        summary = result["synth"]
        print(
            f"wrote {args.result}: {summary['synthesized']}/{summary['n']} synthesized, "
            f"{summary['failures']} failure(s), RTF p50 {summary['rtf_p50']}"
        )
        return result

    document = json.loads(Path(args.result).read_text(encoding="utf-8"))
    result = score(
        document,
        read_manifest(args.manifest),
        args.audio_dir,
        limit=args.limit,
        asr_model_dir=args.asr_model_dir,
        asr_device=args.asr_device,
    )
    write_result(args.result, result)
    summary = result["score"]
    print(
        f"wrote {args.result}: {summary['scored']}/{summary['n']} scored, "
        f"{summary['failures']} failure(s), WER {summary['wer']}, "
        f"floor WER {summary['floor_wer']}"
    )
    return result


def _synthesize(voice, text, clock):
    """Return samples, sample rate, time to first audio and synthesis seconds.

    A streaming backend gives its first chunk, which is the time to first
    audio, and then the rest; a non-streaming one gives everything at once and
    no first-audio time.
    """
    started = clock()
    if voice.stream is None:
        samples, sample_rate = voice.synthesize(text)
        return samples, sample_rate, None, clock() - started
    chunks = voice.stream(text)
    try:
        first_samples, sample_rate = next(chunks)
    except StopIteration:
        raise ValueError("the voice returned no audio") from None
    time_to_first_audio = clock() - started
    samples = _concat([first_samples, *(chunk for chunk, _rate in chunks)])
    return samples, sample_rate, time_to_first_audio, clock() - started


def _concat(pieces):
    import numpy

    return numpy.concatenate([numpy.asarray(piece, dtype="float32") for piece in pieces])


def _audio_seconds(samples, sample_rate):
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate}")
    audio_s = len(samples) / sample_rate
    if audio_s <= 0:
        raise ValueError("the voice returned no audio")
    return audio_s


def _write_wav(path, samples, sample_rate):
    """Write mono 16-bit PCM wav at the backend's own sample rate."""
    import numpy

    scaled = numpy.rint(numpy.asarray(samples, dtype="float32") * 32768.0)
    scaled = numpy.clip(scaled, -32768, 32767)
    with wave.open(str(path), "wb") as sink:
        sink.setnchannels(1)
        sink.setsampwidth(2)
        sink.setframerate(int(sample_rate))
        sink.writeframes(scaled.astype("<i2").tobytes())


def _read_wav(path):
    """Read a mono 16-bit wav as float32 samples in [-1, 1] and its rate."""
    import numpy

    with wave.open(str(path), "rb") as handle:
        if handle.getnchannels() != 1 or handle.getsampwidth() != 2:
            raise ValueError(f"{path}: expected mono 16-bit PCM")
        sample_rate = handle.getframerate()
        frames = handle.readframes(handle.getnframes())
    samples = numpy.frombuffer(frames, dtype="<i2").astype("float32") / 32768.0
    return samples, sample_rate


def resample_to_16k(samples, sample_rate):
    """Resample ``samples`` to :data:`ASR_SAMPLE_RATE` with numpy alone.

    Kokoro writes 24 kHz and the pinned Piper voices write 22.05 kHz, while the
    reference ASR expects 16 kHz. ``transformers`` would resample for us, but
    only when ``torchaudio`` is importable, so a resample that runs here keeps
    the score phase working from the pinned dependencies alone.

    This is linear interpolation, a known simplification: it has no anti-alias
    low-pass before the decimation, so content above the new Nyquist folds back
    into the band instead of being filtered out. The effect on the scores is not
    measured here, and it avoids a dependency whose ABI breaks when a pinned
    ``torch`` replaces the one of a Colab runtime.
    """
    import numpy

    samples = numpy.asarray(samples, dtype="float32")
    if sample_rate == ASR_SAMPLE_RATE:
        return samples
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate}")
    if samples.size == 0:
        return samples

    target = round(samples.size * ASR_SAMPLE_RATE / sample_rate)
    if target <= 0:
        raise ValueError("the audio is too short to resample")
    positions = numpy.arange(target, dtype="float64") * (
        sample_rate / ASR_SAMPLE_RATE
    )
    return numpy.interp(
        positions, numpy.arange(samples.size, dtype="float64"), samples
    ).astype("float32")


def _summarize_synth(records, *, load_s, threads, peak_rss_mb):
    done = [record for record in records if "audio_s" in record]
    if done:
        rtf_values = [record["rtf"] for record in done]
        first_audio = [
            record["time_to_first_audio_s"]
            for record in done
            if record["time_to_first_audio_s"] is not None
        ]
        rtf_mean = _round(sum(rtf_values) / len(rtf_values))
        rtf_p50 = _round(percentile(rtf_values, 50))
        rtf_p95 = _round(percentile(rtf_values, 95))
        time_to_first_audio = (
            _round(percentile(first_audio, 50)) if first_audio else None
        )
        audio_s = _round(sum(record["audio_s"] for record in done))
        synth_s = _round(sum(record["synth_s"] for record in done))
    else:
        rtf_mean = rtf_p50 = rtf_p95 = time_to_first_audio = audio_s = synth_s = None
    return {
        "n": len(records),
        "synthesized": len(done),
        "failures": len(records) - len(done),
        "audio_s": audio_s,
        "synth_s": synth_s,
        "rtf_mean": rtf_mean,
        "rtf_p50": rtf_p50,
        "rtf_p95": rtf_p95,
        "time_to_first_audio_s": time_to_first_audio,
        "load_s": _round(load_s),
        "peak_rss_mb": peak_rss_mb,
        "threads": threads,
    }


def _summarize_score(records, *, load_s, peak_rss_mb):
    attempted = [record for record in records if "audio_s" in record]
    scored = [record for record in attempted if "hypothesis" in record]
    if scored:
        refs = [normalize_ptbr(record["reference"]) for record in scored]
        round_trip = [normalize_ptbr(record["hypothesis"]) for record in scored]
        floor = [normalize_ptbr(record["floor_hypothesis"]) for record in scored]
        word_error = _round(wer(refs, round_trip))
        char_error = _round(cer(refs, round_trip))
        floor_word_error = _round(wer(refs, floor))
        floor_char_error = _round(cer(refs, floor))
    else:
        word_error = char_error = floor_word_error = floor_char_error = None
    return {
        "n": len(attempted),
        "scored": len(scored),
        "failures": len(attempted) - len(scored),
        "wer": word_error,
        "cer": char_error,
        "floor_wer": floor_word_error,
        "floor_cer": floor_char_error,
        "load_s": _round(load_s),
        "peak_rss_mb": peak_rss_mb,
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
