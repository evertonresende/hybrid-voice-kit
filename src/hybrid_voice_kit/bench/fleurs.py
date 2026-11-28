"""FLEURS ``pt_br`` test sample and manifest (B2).

Every benchmark scores the same fixed sample, so the numbers stay comparable.
The sample comes from the ``pt_br`` test split of FLEURS at a pinned revision:
``pick_sample`` sorts the utterance ids and draws with
``random.Random(seed).sample``, and the download keeps the raw transcription,
the audio as 16 kHz mono 16-bit wav, the duration and the dataset revision.

The download runs on Colab only, because the split is hundreds of megabytes.
Importing this module loads no heavy library: the archive is streamed with the
stdlib and numpy is imported inside the conversion function.

Output written under ``--out``:

    audio/<id>.wav    16 kHz mono 16-bit PCM
    manifest.jsonl    id, audio, text, duration_s, sample_rate
    ids.txt           one id per line, in manifest order
    source.json       dataset, config, split, pinned revision and URLs
"""

import argparse
import json
import random
import struct
import sys
import tarfile
import urllib.request
import wave
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath

DATASET_REPO = "google/fleurs"
DATASET_CONFIG = "pt_br"
DATASET_SPLIT = "test"
DATASET_REVISION = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"
SAMPLE_RATE = 16_000
MANIFEST_FIELDS = ("id", "audio", "text", "duration_s", "sample_rate")
_TIMEOUT_S = 120
_TSV_PATH = f"data/{DATASET_CONFIG}/{DATASET_SPLIT}.tsv"
_AUDIO_PATH = f"data/{DATASET_CONFIG}/audio/{DATASET_SPLIT}.tar.gz"


def pick_sample(ids, n, seed):
    """Return ``n`` ids of ``ids`` drawn with ``random.Random(seed).sample``.

    The input is sorted first, so the same seed gives the same sample whatever
    the order of the caller's list. A sample already fixed this way must not
    change between runs, hence the explicit seed and no global ``random``.
    """
    ordered = sorted(ids)
    if n < 0:
        raise ValueError("n must be zero or positive")
    if n > len(ordered):
        raise ValueError(f"cannot pick {n} ids from a list of {len(ordered)}")
    return random.Random(seed).sample(ordered, n)


def write_manifest(path, rows):
    """Write ``rows`` as JSONL with exactly the five manifest fields."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            missing = [field for field in MANIFEST_FIELDS if field not in row]
            if missing:
                raise ValueError(f"manifest row is missing {missing}")
            record = {field: row[field] for field in MANIFEST_FIELDS}
            handle.write(json.dumps(record, ensure_ascii=False))
            handle.write("\n")


def read_manifest(path):
    """Read the JSONL manifest written by :func:`write_manifest`."""
    rows = []
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def read_transcripts(tsv_text):
    """Parse the FLEURS TSV into ``{id: {filename, text, num_samples}}``.

    The id is the wav file name without its extension, because the first TSV
    column is the sentence id and it repeats across speakers. The text is the
    raw transcription, not the normalised one, so a benchmark scores the
    original words.
    """
    entries = {}
    for number, line in enumerate(tsv_text.splitlines(), start=1):
        if not line.strip():
            continue
        record = line.split("\t")
        if len(record) != 7:
            raise ValueError(f"line {number}: expected 7 columns, got {len(record)}")
        _sentence_id, filename, raw, _normalized, _phonetic, num_samples, _gender = record
        utterance_id = PurePosixPath(filename).stem
        if not utterance_id:
            raise ValueError(f"line {number}: empty file name {filename!r}")
        if utterance_id in entries:
            raise ValueError(f"line {number}: duplicate id {utterance_id!r}")
        entries[utterance_id] = {
            "filename": filename,
            "text": raw,
            "num_samples": int(num_samples),
        }
    return entries


def decode_wav_to_pcm16(data):
    """Return 16 kHz mono 16-bit PCM frames decoded from a WAV payload.

    FLEURS ships 32-bit float wav files, which the stdlib ``wave`` module
    cannot open, so the RIFF chunks are read here. A payload that is already
    16-bit PCM is passed through unchanged; anything else is an error instead
    of a silent resample.
    """
    format_tag, channels, rate, bits, samples = _read_riff(data)
    if channels != 1 or rate != SAMPLE_RATE:
        raise ValueError(
            f"expected mono {SAMPLE_RATE} Hz audio, got {channels} channel(s) at {rate} Hz"
        )
    if format_tag == 1 and bits == 16:
        return samples
    if format_tag == 3 and bits == 32:
        import numpy

        floats = numpy.frombuffer(samples, dtype="<f4")
        scaled = numpy.rint(floats * 32768.0)
        clipped = numpy.clip(scaled, -32768, 32767)
        return clipped.astype("<i2").tobytes()
    raise ValueError(f"unsupported WAV format: tag {format_tag}, {bits} bits")


def write_pcm16_wav(path, pcm):
    """Write 16 kHz mono 16-bit PCM frames as a WAV file."""
    with wave.open(str(path), "wb") as sink:
        sink.setnchannels(1)
        sink.setsampwidth(2)
        sink.setframerate(SAMPLE_RATE)
        sink.writeframes(pcm)


def download(out, n=200, seed=0, revision=DATASET_REVISION):
    """Build the fixed sample under ``out`` and return its manifest rows.

    This is the Colab path: it downloads the pinned TSV, streams the pinned
    audio archive and keeps only the sampled utterances. The ``audio`` field
    is an absolute path, because the sample lives under ``data/`` and is
    never committed, so a reader of the manifest can open the wav as it is.
    """
    out = Path(out)
    audio_dir = out / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    entries = read_transcripts(_fetch_text(_dataset_url(_TSV_PATH, revision)))
    ids = pick_sample(list(entries), n, seed)
    print(f"sample of {len(ids)} from {len(entries)} utterances", file=sys.stderr)

    _extract_audio(ids, entries, audio_dir, revision)

    rows = []
    for utterance_id in ids:
        entry = entries[utterance_id]
        rows.append(
            {
                "id": utterance_id,
                "audio": str((audio_dir / f"{utterance_id}.wav").resolve()),
                "text": entry["text"],
                "duration_s": round(entry["num_samples"] / SAMPLE_RATE, 3),
                "sample_rate": SAMPLE_RATE,
            }
        )
    write_manifest(out / "manifest.jsonl", rows)
    _write_ids(out / "ids.txt", ids)
    _write_source(out / "source.json", revision, n, seed)
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m hybrid_voice_kit.bench.fleurs",
        description="Download the FLEURS pt_br test sample and write its manifest.",
    )
    parser.add_argument(
        "--out", required=True, help="output directory, for example data/fleurs_pt_br"
    )
    parser.add_argument("--n", type=int, default=200, help="utterances in the sample")
    parser.add_argument("--seed", type=int, default=0, help="sample seed")
    parser.add_argument("--revision", default=DATASET_REVISION, help="dataset revision to pin")
    args = parser.parse_args(argv)
    rows = download(args.out, n=args.n, seed=args.seed, revision=args.revision)
    print(f"wrote {len(rows)} rows to {Path(args.out) / 'manifest.jsonl'}")


def _dataset_url(path, revision):
    return f"https://huggingface.co/datasets/{DATASET_REPO}/resolve/{revision}/{path}"


def _fetch_text(url):
    with urllib.request.urlopen(url, timeout=_TIMEOUT_S) as response:
        return response.read().decode("utf-8")


def _extract_audio(ids, entries, audio_dir, revision):
    wanted = {entries[utterance_id]["filename"]: utterance_id for utterance_id in ids}
    missing = set(ids)
    if not missing:
        return
    url = _dataset_url(_AUDIO_PATH, revision)
    print(f"streaming {url}", file=sys.stderr)
    with (
        urllib.request.urlopen(url, timeout=_TIMEOUT_S) as response,
        tarfile.open(fileobj=response, mode="r|gz") as archive,
    ):
        for member in archive:
            if not member.isfile():
                continue
            utterance_id = wanted.get(PurePosixPath(member.name).name)
            if utterance_id is None or utterance_id not in missing:
                continue
            handle = archive.extractfile(member)
            if handle is None:
                continue
            pcm = decode_wav_to_pcm16(handle.read())
            write_pcm16_wav(audio_dir / f"{utterance_id}.wav", pcm)
            missing.discard(utterance_id)
            if not missing:
                break
    if missing:
        raise RuntimeError(
            f"{len(missing)} sampled utterances are not in {DATASET_SPLIT}.tar.gz: "
            f"{sorted(missing)[:5]}"
        )


def _write_ids(path, ids):
    with Path(path).open("w", encoding="utf-8", newline="\n") as handle:
        handle.writelines(f"{utterance_id}\n" for utterance_id in ids)


def _write_source(path, revision, n, seed):
    source = {
        "dataset": DATASET_REPO,
        "config": DATASET_CONFIG,
        "split": DATASET_SPLIT,
        "revision": revision,
        "text_url": _dataset_url(_TSV_PATH, revision),
        "audio_url": _dataset_url(_AUDIO_PATH, revision),
        "utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "n": n,
        "seed": seed,
        "sample_rate": SAMPLE_RATE,
    }
    Path(path).write_text(json.dumps(source, indent=2) + "\n", encoding="utf-8")


def _read_riff(data):
    if len(data) < 12 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError("not a RIFF/WAVE file")
    fmt = None
    samples = None
    position = 12
    while position + 8 <= len(data):
        chunk_id = data[position : position + 4]
        size = struct.unpack("<I", data[position + 4 : position + 8])[0]
        body = data[position + 8 : position + 8 + size]
        if len(body) != size:
            raise ValueError(f"truncated WAV chunk {chunk_id!r}")
        if chunk_id == b"fmt ":
            if size < 16:
                raise ValueError("WAV fmt chunk is too short")
            format_tag, channels, rate, _byte_rate, _block_align, bits = struct.unpack(
                "<HHIIHH", body[:16]
            )
            fmt = (format_tag, channels, rate, bits)
        elif chunk_id == b"data":
            samples = body
        position += 8 + size + (size % 2)
    if fmt is None or samples is None:
        raise ValueError("WAV file without a fmt or data chunk")
    return (*fmt, samples)


if __name__ == "__main__":
    main()
