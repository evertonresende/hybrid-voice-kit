import io
import json
import struct
import subprocess
import sys
import tarfile
import wave
from pathlib import Path

import pytest

from hybrid_voice_kit.bench import fleurs
from hybrid_voice_kit.bench.fleurs import (
    SAMPLE_RATE,
    decode_wav_to_pcm16,
    pick_sample,
    read_manifest,
    read_transcripts,
    write_manifest,
    write_pcm16_wav,
)

HEAVY_MODULES = (
    "ctranslate2",
    "datasets",
    "faster_whisper",
    "kokoro_onnx",
    "librosa",
    "onnxruntime",
    "pandas",
    "piper",
    "pyarrow",
    "sherpa_onnx",
    "soundfile",
    "torch",
    "transformers",
)


def _wav(format_tag, channels, rate, bits, payload):
    block_align = channels * bits // 8
    fmt = struct.pack(
        "<HHIIHH", format_tag, channels, rate, rate * block_align, block_align, bits
    )
    body = b"fmt " + struct.pack("<I", len(fmt)) + fmt
    body += b"data" + struct.pack("<I", len(payload)) + payload
    return b"RIFF" + struct.pack("<I", 4 + len(body)) + b"WAVE" + body


def test_pick_sample_is_deterministic_and_ignores_the_input_order():
    ids = [f"utt-{number:03d}" for number in range(50)]

    sample = pick_sample(ids, 10, 0)

    assert sample == pick_sample(ids, 10, 0)
    assert sample == pick_sample(list(reversed(ids)), 10, 0)
    assert len(sample) == 10
    assert set(sample) <= set(ids)


def test_pick_sample_changes_with_the_seed():
    ids = [str(number) for number in range(100)]

    assert pick_sample(ids, 10, 0) != pick_sample(ids, 10, 1)


def test_pick_sample_takes_the_whole_list_when_n_matches():
    assert sorted(pick_sample(["b", "a", "c"], 3, 0)) == ["a", "b", "c"]


def test_pick_sample_rejects_n_bigger_than_the_list():
    with pytest.raises(ValueError, match="cannot pick"):
        pick_sample(["a", "b"], 3, 0)


def test_pick_sample_rejects_a_negative_n():
    with pytest.raises(ValueError):
        pick_sample(["a"], -1, 0)


def test_manifest_write_then_read_gives_the_same_rows(tmp_path):
    rows = [
        {
            "id": "1",
            "audio": "/data/audio/1.wav",
            "text": "bom dia, tudo bem?",
            "duration_s": 1.234,
            "sample_rate": 16000,
        },
        {
            "id": "2",
            "audio": "/data/audio/2.wav",
            "text": "ação e reação",
            "duration_s": 2.5,
            "sample_rate": 16000,
        },
    ]
    path = tmp_path / "nested" / "manifest.jsonl"

    write_manifest(path, rows)

    assert read_manifest(path) == rows
    text = path.read_text(encoding="utf-8")
    assert len(text.splitlines()) == 2
    assert "ação e reação" in text


def test_manifest_of_an_empty_sample_is_empty(tmp_path):
    path = tmp_path / "manifest.jsonl"

    write_manifest(path, [])

    assert read_manifest(path) == []


def test_manifest_rejects_a_row_without_all_fields(tmp_path):
    with pytest.raises(ValueError, match="missing"):
        write_manifest(tmp_path / "manifest.jsonl", [{"id": "1"}])


def test_manifest_writes_exactly_the_five_fields(tmp_path):
    row = {
        "id": "1",
        "audio": "/data/audio/1.wav",
        "text": "oi",
        "duration_s": 1.0,
        "sample_rate": 16000,
        "extra": "dropped",
    }
    path = tmp_path / "manifest.jsonl"

    write_manifest(path, [row])

    assert list(read_manifest(path)[0]) == ["id", "audio", "text", "duration_s", "sample_rate"]
    assert json.loads(path.read_text(encoding="utf-8")) == {
        "id": "1",
        "audio": "/data/audio/1.wav",
        "text": "oi",
        "duration_s": 1.0,
        "sample_rate": 16000,
    }


def test_read_transcripts_keeps_the_raw_transcription():
    tsv = "1860\t3120.wav\tOlá, mundo!\tolá mundo\to | l a\t16000\tMALE\n"

    assert read_transcripts(tsv) == {
        "3120": {"filename": "3120.wav", "text": "Olá, mundo!", "num_samples": 16000}
    }


def test_read_transcripts_keeps_a_quoted_transcription_whole():
    quoted = '"Ele disse que chegou cedo."'
    tsv = f'1898\t4775.wav\t{quoted}\t{quoted.lower()}\te | l e\t16000\tMALE\n'

    assert read_transcripts(tsv)["4775"]["text"] == quoted


def test_read_transcripts_rejects_a_short_row():
    with pytest.raises(ValueError, match="7 columns"):
        read_transcripts("1860\t3120.wav\ttexto\n")


def test_read_transcripts_rejects_a_duplicate_id():
    row = "1860\t3120.wav\ttexto\ttranscricao\tfonetica\t16000\tMALE\n"

    with pytest.raises(ValueError, match="duplicate"):
        read_transcripts(row + row)


def test_decode_converts_float32_to_pcm16():
    data = _wav(
        3, 1, SAMPLE_RATE, 32, struct.pack("<5f", 0.5, -0.5, 1.0, -1.0, 0.0)
    )

    pcm = decode_wav_to_pcm16(data)

    assert struct.unpack("<5h", pcm) == (16384, -16384, 32767, -32768, 0)


def test_decode_passes_pcm16_frames_through():
    frames = struct.pack("<2h", 5, -5)

    assert decode_wav_to_pcm16(_wav(1, 1, SAMPLE_RATE, 16, frames)) == frames


@pytest.mark.parametrize(
    "data",
    [
        _wav(3, 2, SAMPLE_RATE, 32, struct.pack("<2f", 0.1, 0.2)),
        _wav(1, 1, 8000, 16, struct.pack("<1h", 0)),
        _wav(1, 1, SAMPLE_RATE, 8, b"\x00\x80"),
        b"not a wav file",
    ],
)
def test_decode_rejects_audio_outside_the_contract(data):
    with pytest.raises(ValueError):
        decode_wav_to_pcm16(data)


def test_write_pcm16_wav_is_16k_mono_16bit(tmp_path):
    frames = struct.pack("<3h", 0, 1000, -1000)
    path = tmp_path / "audio" / "1.wav"
    path.parent.mkdir()

    write_pcm16_wav(path, frames)

    with wave.open(str(path), "rb") as handle:
        assert handle.getnchannels() == 1
        assert handle.getsampwidth() == 2
        assert handle.getframerate() == SAMPLE_RATE
        assert handle.readframes(handle.getnframes()) == frames


class _FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()


def _fake_urlopen(monkeypatch, payloads):
    """Patch ``urlopen`` with an in-memory URL → bytes map, logging every URL."""
    opened = []

    def urlopen(url, timeout=None):
        opened.append(url)
        try:
            return _FakeResponse(payloads[url])
        except KeyError:
            raise AssertionError(f"unexpected URL opened: {url}") from None

    monkeypatch.setattr(fleurs.urllib.request, "urlopen", urlopen)
    return opened


def _tar_gz(members):
    """Build a small gzipped tar with ``{archive name: float32 wav bytes}``."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for name, payload in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))
    return buffer.getvalue()


def _transcripts(entries):
    """Render ``{id: (text, num_samples)}`` as a FLEURS-shaped TSV."""
    return "".join(
        f"{index}\t{utterance_id}.wav\t{text}\t{text.lower()}\tfonetica\t"
        f"{num_samples}\tMALE\n"
        for index, (utterance_id, (text, num_samples)) in enumerate(entries.items(), start=1)
    )


def _audio_members(ids):
    """Build the archive members, each a float32 wav with three samples."""
    return {
        f"audio/test/{utterance_id}.wav": _wav(
            3, 1, SAMPLE_RATE, 32, struct.pack("<3f", 0.5, -0.5, 0.25)
        )
        for utterance_id in ids
    }


SAMPLE_ENTRIES = {
    "1000": ("Olá, mundo!", 16_000),
    "1001": ("Bom dia.", 8_000),
    "1002": ("Tudo bem?", 12_000),
}


def _sample_payloads(revision=fleurs.DATASET_REVISION, entries=None, members=None):
    entries = SAMPLE_ENTRIES if entries is None else entries
    members = _audio_members(entries) if members is None else members
    return {
        fleurs._dataset_url(fleurs._TSV_PATH, revision): _transcripts(entries).encode("utf-8"),
        fleurs._dataset_url(fleurs._AUDIO_PATH, revision): _tar_gz(members),
    }


def test_download_writes_the_audio_manifest_ids_and_source(monkeypatch, tmp_path):
    payloads = _sample_payloads()
    _fake_urlopen(monkeypatch, payloads)
    out = tmp_path / "sample"

    rows = fleurs.download(out, n=2, seed=0)

    expected_ids = pick_sample(list(SAMPLE_ENTRIES), 2, 0)
    assert [row["id"] for row in rows] == expected_ids
    assert read_manifest(out / "manifest.jsonl") == rows
    assert (out / "ids.txt").read_text(encoding="utf-8").splitlines() == expected_ids
    for row in rows:
        text, num_samples = SAMPLE_ENTRIES[row["id"]]
        assert row["text"] == text
        assert row["duration_s"] == round(num_samples / SAMPLE_RATE, 3)
        assert row["sample_rate"] == SAMPLE_RATE
        audio = Path(row["audio"])
        assert audio == (out / "audio" / f"{row['id']}.wav").resolve()
        with wave.open(str(audio), "rb") as handle:
            assert handle.getnchannels() == 1
            assert handle.getsampwidth() == 2
            assert handle.getframerate() == SAMPLE_RATE
            assert struct.unpack("<3h", handle.readframes(handle.getnframes())) == (
                16384,
                -16384,
                8192,
            )
    source = json.loads((out / "source.json").read_text(encoding="utf-8"))
    assert source["revision"] == fleurs.DATASET_REVISION
    assert source["n"] == 2
    assert source["seed"] == 0
    assert source["text_url"] == fleurs._dataset_url(fleurs._TSV_PATH, fleurs.DATASET_REVISION)
    assert source["audio_url"] == fleurs._dataset_url(
        fleurs._AUDIO_PATH, fleurs.DATASET_REVISION
    )


def test_download_pins_the_revision_asked_for(monkeypatch, tmp_path):
    revision = "0123456789abcdef0123456789abcdef01234567"
    opened = _fake_urlopen(monkeypatch, _sample_payloads(revision=revision))

    fleurs.download(tmp_path / "sample", n=1, seed=0, revision=revision)

    assert all(revision in url for url in opened)
    source = json.loads((tmp_path / "sample" / "source.json").read_text(encoding="utf-8"))
    assert source["revision"] == revision


def test_download_with_zero_samples_never_opens_the_archive(monkeypatch, tmp_path):
    revision = fleurs.DATASET_REVISION
    only_tsv = {
        fleurs._dataset_url(fleurs._TSV_PATH, revision): _transcripts(SAMPLE_ENTRIES).encode(
            "utf-8"
        )
    }
    opened = _fake_urlopen(monkeypatch, only_tsv)
    out = tmp_path / "sample"

    assert fleurs.download(out, n=0, seed=0) == []

    assert opened == [fleurs._dataset_url(fleurs._TSV_PATH, revision)]
    assert read_manifest(out / "manifest.jsonl") == []
    assert (out / "ids.txt").read_text(encoding="utf-8") == ""
    source = json.loads((out / "source.json").read_text(encoding="utf-8"))
    assert source["n"] == 0


def test_main_writes_the_sample_through_the_cli(monkeypatch, tmp_path, capsys):
    payloads = _sample_payloads(entries={"1000": ("Olá.", 16_000)})
    _fake_urlopen(monkeypatch, payloads)
    out = tmp_path / "sample"

    fleurs.main(["--out", str(out), "--n", "1", "--seed", "0"])

    assert len(read_manifest(out / "manifest.jsonl")) == 1
    assert "wrote 1 rows" in capsys.readouterr().out


def test_extract_audio_raises_when_a_sampled_member_is_missing(monkeypatch, tmp_path):
    entries = {"1000": ("Olá.", 16_000), "1001": ("Bom dia.", 16_000)}
    payloads = {
        fleurs._dataset_url(fleurs._AUDIO_PATH, fleurs.DATASET_REVISION): _tar_gz(
            _audio_members(["1000"])
        )
    }
    _fake_urlopen(monkeypatch, payloads)

    with pytest.raises(RuntimeError, match="not in"):
        fleurs._extract_audio(
            ["1000", "1001"],
            read_transcripts(_transcripts(entries)),
            tmp_path,
            fleurs.DATASET_REVISION,
        )


def test_extract_audio_with_no_ids_never_opens_the_archive(monkeypatch, tmp_path):
    opened = _fake_urlopen(monkeypatch, {})

    fleurs._extract_audio(
        [],
        read_transcripts(_transcripts({"1000": ("Olá.", 16_000)})),
        tmp_path,
        fleurs.DATASET_REVISION,
    )

    assert opened == []
    assert list(tmp_path.iterdir()) == []


def test_importing_fleurs_loads_no_heavy_library():
    code = (
        "import sys\n"
        "import hybrid_voice_kit.bench.fleurs\n"
        f"heavy = [name for name in {HEAVY_MODULES!r} if name in sys.modules]\n"
        "print(','.join(heavy))\n"
    )

    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )

    assert result.stdout.strip() == ""
