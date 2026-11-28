# Benchmarks (M2)

Status: skeleton created in T03. No benchmark has run yet, so every result cell
is `not run`. The numbers are filled only from committed result JSON files in
`benchmarks/results/` (T10).

The confirmed candidates and their licences are in [THIRD_PARTY.md](../THIRD_PARTY.md).

## Speech to text

| Id | Exact files | Size on disk | Runtime |
|---|---|---|---|
| `whisper-small-ct2` | `Systran/faster-whisper-small` at `536b066` (`536b0662742c02347bc0e980a01041f333bce120`): `config.json`, `model.bin`, `tokenizer.json`, `vocabulary.txt` | 486,212,372 B (463.7 MiB) | faster-whisper 1.2.1, CTranslate2 4.9.1 |
| `parakeet-v3-int8` | `csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8` at `ed5d745` (`ed5d745623472f97cfc2e6c2916ee248798fc5a8`): `encoder.int8.onnx`, `decoder.int8.onnx`, `joiner.int8.onnx`, `tokens.txt` | 670,576,784 B (639.5 MiB) | sherpa-onnx 2.0.3, ONNX Runtime 1.28.2 |
| `whisper-small-int8` | `csukuangfj/sherpa-onnx-whisper-small` at `8f3c18b` (`8f3c18b358db4d1f2fc1eae49d75cd20989e4309`): `small-encoder.int8.onnx`, `small-decoder.int8.onnx`, `small-tokens.txt` | 375,485,327 B (358.1 MiB) | sherpa-onnx 2.0.3, ONNX Runtime 1.28.2 |

The ONNX Runtime of the two sherpa-onnx rows is `1.28.2`, not the `1.32.0` of
the `bench` extra. `1.32.0` is the pin of the `onnxruntime` Python package
(`pyproject.toml`), which `kokoro-onnx`, `piper-tts` and Silero VAD use. The
sherpa-onnx side carries its own build: the `sherpa-onnx-core` wheel ships
`sherpa_onnx/lib/libonnxruntime.so`, the extension requires its `VERS_1.28.2`,
and `cmake/onnxruntime-linux-x86_64.cmake` downloads the same `1.28.2` at
`v2.0.3`. The `1.28.2` here was read on 2026-11-28 on the local machine (Linux
x86_64) from the `sherpa-onnx==2.0.3` cp313 Linux wheels: `readelf -V` on the
extension `_sherpa_onnx.cpython-313-x86_64-linux-gnu.so` (wheel
`sherpa_onnx-2.0.3`) lists `libonnxruntime.so` at `VERS_1.28.2`, and `strings`
on the `libonnxruntime.so` of `sherpa_onnx_core-2.0.3` (the only wheel that
ships it) shows `1.28.2`. The wheels were downloaded with `pip download
--no-deps` and were not installed or imported. The version a run actually used
is read from `sherpa_onnx.onnxruntime_version` in T08b, so a wheel built
differently cannot pass unnoticed.

### Results

| Backend | WER | CER | RTF p50 | RTF p95 | First-utterance latency | Load s | Peak RSS |
|---|---|---|---|---|---|---|---|
| `whisper-small-ct2` | not run | not run | not run | not run | not run | not run | not run |
| `parakeet-v3-int8` | not run | not run | not run | not run | not run | not run | not run |
| `whisper-small-int8` | not run | not run | not run | not run | not run | not run | not run |

## Text to speech

| Id | Engine | Exact files | Size on disk | Runtime |
|---|---|---|---|---|
| `kokoro-pt-pf_dora` | Kokoro, voice `pf_dora` | `kokoro-v1.0.onnx` + `voices-v1.0.bin` | 353,719,767 B (337.3 MiB) | kokoro-onnx 0.6.1, ONNX Runtime 1.32.0 |
| `kokoro-pt-pm_alex` | Kokoro, voice `pm_alex` | `kokoro-v1.0.onnx` + `voices-v1.0.bin` | 353,719,767 B (337.3 MiB) | kokoro-onnx 0.6.1, ONNX Runtime 1.32.0 |
| `piper-pt-faber` | Piper, voice `pt_BR-faber-medium` | `pt_BR-faber-medium.onnx` + `.onnx.json` | 63,228,241 B (60.3 MiB) | piper-tts 1.8.0, ONNX Runtime 1.32.0 |
| `piper-pt-cadu` | Piper, voice `pt_BR-cadu-medium` | `pt_BR-cadu-medium.onnx` + `.onnx.json` | 63,228,240 B (60.3 MiB) | piper-tts 1.8.0, ONNX Runtime 1.32.0 |

### Results

| Voice | Round-trip WER | CER | Reference ASR floor | RTF p50 | RTF p95 | Time to first audio | Load s | Peak RSS |
|---|---|---|---|---|---|---|---|---|
| `kokoro-pt-pf_dora` | not run | not run | not run | not run | not run | not run | not run | not run |
| `kokoro-pt-pm_alex` | not run | not run | not run | not run | not run | not run | not run | not run |
| `piper-pt-faber` | not run | not run | not run | not run | not run | not run | not run | not run |
| `piper-pt-cadu` | not run | not run | not run | not run | not run | not run | not run | not run |

The reference ASR for the score phase is `whisper-large-v3` (Apache-2.0,
revision `06f233fe06e710322aca913c1bc4249a0d71fce1`), on the GPU. It is not a
phone candidate.

## Other stages

| Id | Stage | Exact file | Size on disk | Runtime |
|---|---|---|---|---|
| `silero-vad` | VAD | Silero VAD 6.3 package weights | not measured | ONNX Runtime 1.32.0 |
| `qwen2.5-0.5b-instruct` | Decision backbone | `Qwen/Qwen2.5-0.5B-Instruct` at `7ae5576` | not measured | transformers 5.24.1, PyTorch 2.15.0 |

## Phones

not run. The measurement protocol is in [PHONE_PROTOCOL.md](./PHONE_PROTOCOL.md).

## Pipeline (M4)

not run. The reference pipeline is built in T18 to T23.

## Limits

- The M2 numbers come from the Colab runs in T08 and T09, on a Colab CPU. A
  Colab CPU is not a phone CPU.
- FLEURS is read speech, not app utterances.
- No phone measurement exists yet.
- `whisper-small-int8` decodes at most 29.5 s of a wav: the sherpa-onnx build
  cuts a longer wav to its first 2950 frames of 10 ms (`max_num_frames` 3000 in
  `offline-recognizer-whisper-impl.h` at `v2.0.3`). The cut applies to the
  **input of the recognizer**, not to the scoring, and the three scored
  quantities come from three different places. `decode_s` is the wall time that
  `bench/stt.py` measures around the `transcribe` call, which reads the whole
  wav on disk. `audio_s` is the manifest `duration_s`, from the `num_samples`
  column of the pinned FLEURS `test.tsv`, and it is the denominator of
  `rtf = decode_s / audio_s`. WER and CER come from the alignment of the
  hypothesis with the whole reference text of the utterance
  (`row["text"]`). None of the three is trimmed to 29.5 s. So an utterance that
  long has its tail cut from the audio the model heard while the reference keeps
  it, and the alignment still scores the hypothesis against that full
  reference. On the phone the cut is the same, and `audio_s`, `decode_s` and
  `rtf` also use the whole file (§7). A 29.5 s cap on the recognizer input is
  thus not a 29.5 s cap on the measurement.
- A failed backend is reported as it is; results are not tuned away.
