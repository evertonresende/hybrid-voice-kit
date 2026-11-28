# Benchmarks (M2)

Status: skeleton created in T03. No benchmark has run yet, so every result cell
is `not run`. The numbers are filled only from committed result JSON files in
`benchmarks/results/` (T10).

The confirmed candidates and their licences are in [THIRD_PARTY.md](../THIRD_PARTY.md).

## Speech to text

| Id | Exact files | Size on disk | Runtime |
|---|---|---|---|
| `whisper-small-ct2` | `Systran/faster-whisper-small` at `536b066`: `config.json`, `model.bin`, `tokenizer.json`, `vocabulary.txt` | 486,212,372 B (463.7 MiB) | faster-whisper 1.2.1, CTranslate2 4.9.1 |
| `parakeet-v3-int8` | `csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8` at `ed5d745`: `encoder.int8.onnx`, `decoder.int8.onnx`, `joiner.int8.onnx`, `tokens.txt` | 670,576,784 B (639.5 MiB) | sherpa-onnx 2.0.3, ONNX Runtime 1.32.0 |
| `whisper-small-int8` | `csukuangfj/sherpa-onnx-whisper-small` at `8f3c18b`: `small-encoder.int8.onnx`, `small-decoder.int8.onnx`, `small-tokens.txt` | 375,485,327 B (358.1 MiB) | sherpa-onnx 2.0.3, ONNX Runtime 1.32.0 |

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
  `offline-recognizer-whisper-impl.h` at `v2.0.3`). Any utterance that long is
  scored on its first 29.5 s, on Colab and on the phone alike.
- A failed backend is reported as it is; results are not tuned away.
