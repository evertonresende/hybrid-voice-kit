# Benchmarks (M2)

Status: **B2 and the M4 pipeline (§6), measured on 2026-11-29.** Two Colab
sessions exist, and every measured number below comes from the committed result
JSON files in `benchmarks/results/`: the M2 session, written by the runs T08b
(speech to text) and T09b (text to speech) and copied unchanged by T08c and
T09c, and the M4 session, written by T23b and copied unchanged by T23c.
The blocks of §1, §2, §3, §6
and §7 are rendered, in that page order, by `src/hybrid_voice_kit/bench/report.py`
from those files; `tests/test_bench_report.py` fails when a block in this page
and the output of that module disagree.

The sizes on disk are not a measurement of those runs. The speech-to-text sizes
and the Piper sizes were read on 2026-11-28 on the local machine, at `fc90d9f`,
from the Hugging Face tree API
(`https://huggingface.co/api/models/<repo>/tree/<revision>`) at the pinned
revisions of [THIRD_PARTY.md](../THIRD_PARTY.md), which `docs/PLAN.md` records
under *Measured inputs*. The total of each Kokoro voice is the two files of the
`model-files-v1.1` release of `kokoro-onnx`, read on 2026-11-29 on the local
machine (Linux x86_64) from the release API, without downloading either file
(§3). Every other measured number below comes from the Colab runs; what did not
run is written `not run`.

Rule from the plan (principle 3): a number goes in the docs only with the run
that produced it. Anything not executed is written as `not run`.

The confirmed candidates and their licences are in
[THIRD_PARTY.md](../THIRD_PARTY.md).

## 1. The run

One Colab runtime session on 2026-11-29, at the SHA `8e0b223` whose CI run
`46208320898` of `tests.yml` is `success`: the STT phase of T08b, then the TTS
phase of T09b in the same session. A Tesla T4 hosted it, and the on-device
candidates were forced on its CPU with a fixed thread count, because a phone has
no GPU like that (plan principle 4); only the reference ASR of the `score`
phase used the GPU. The commands in the table are the ones each record stores,
from the `stt` and `tts` branches of `colab/m2_bench.sh` with `THREADS=2`.

Every M2 result file stamps its own run record, and the machine below is the one
every record carries; a test checks that they agree. The two phases stamp
separate records in the TTS files (`run` for `synth`, `score_run` for `score`),
because each phase runs in its own process, so the peak RSS of the reference ASR
never inflates the memory of the voice.

<!-- run:begin -->

### Machine

| Field | Value |
|---|---|
| Git SHA | `8e0b223ec21f737060bec8551f48d1fd8843096b` |
| Working tree | clean (`git_dirty` false) |
| GPU | `Tesla T4` |
| CPU | `Intel(R) Xeon(R) CPU @ 2.00GHz` |
| Cores | 2 |
| RAM (MB) | 12975 |
| Python | 3.13.16 |
| Platform | `Linux-6.6.159+-x86_64-with-glibc2.39` |

### Result files

| File | Phase | UTC | SHA | Command | Packages |
|---|---|---|---|---|---|
| `stt-parakeet-v3-int8.json` | `stt` | 2026-11-29T11:28:14Z | `8e0b223ec21f737060bec8551f48d1fd8843096b` | `-m hybrid_voice_kit.bench.stt --backend parakeet-v3-int8 --manifest data/fleurs_pt_br/manifest.jsonl --out out/results/stt-parakeet-v3-int8.json --threads 2` | onnxruntime 1.32.0, sherpa-onnx 2.0.3 |
| `stt-whisper-small-ct2.json` | `stt` | 2026-11-29T11:50:08Z | `8e0b223ec21f737060bec8551f48d1fd8843096b` | `-m hybrid_voice_kit.bench.stt --backend whisper-small-ct2 --manifest data/fleurs_pt_br/manifest.jsonl --out out/results/stt-whisper-small-ct2.json --threads 2` | ctranslate2 4.9.1, faster-whisper 1.2.1 |
| `stt-whisper-small-int8.json` | `stt` | 2026-11-29T12:25:13Z | `8e0b223ec21f737060bec8551f48d1fd8843096b` | `-m hybrid_voice_kit.bench.stt --backend whisper-small-int8 --manifest data/fleurs_pt_br/manifest.jsonl --out out/results/stt-whisper-small-int8.json --threads 2` | onnxruntime 1.32.0, sherpa-onnx 2.0.3 |
| `tts-kokoro-pt-pf_dora.json` | `synth` | 2026-11-29T12:37:41Z | `8e0b223ec21f737060bec8551f48d1fd8843096b` | `-m hybrid_voice_kit.bench.tts synth --voice kokoro-pt-pf_dora --manifest data/fleurs_pt_br/manifest.jsonl --out out/tts/kokoro-pt-pf_dora --result out/results/tts-kokoro-pt-pf_dora.json --threads 2` | kokoro-onnx 0.6.1, onnxruntime 1.32.0 |
| `tts-kokoro-pt-pf_dora.json` | `score` | 2026-11-29T12:46:36Z | `8e0b223ec21f737060bec8551f48d1fd8843096b` | `-m hybrid_voice_kit.bench.tts score --manifest data/fleurs_pt_br/manifest.jsonl --audio-dir out/tts/kokoro-pt-pf_dora --result out/results/tts-kokoro-pt-pf_dora.json --asr-device 0` | torch 2.15.0, transformers 5.24.1 |
| `tts-kokoro-pt-pm_alex.json` | `synth` | 2026-11-29T12:59:17Z | `8e0b223ec21f737060bec8551f48d1fd8843096b` | `-m hybrid_voice_kit.bench.tts synth --voice kokoro-pt-pm_alex --manifest data/fleurs_pt_br/manifest.jsonl --out out/tts/kokoro-pt-pm_alex --result out/results/tts-kokoro-pt-pm_alex.json --threads 2` | kokoro-onnx 0.6.1, onnxruntime 1.32.0 |
| `tts-kokoro-pt-pm_alex.json` | `score` | 2026-11-29T13:08:08Z | `8e0b223ec21f737060bec8551f48d1fd8843096b` | `-m hybrid_voice_kit.bench.tts score --manifest data/fleurs_pt_br/manifest.jsonl --audio-dir out/tts/kokoro-pt-pm_alex --result out/results/tts-kokoro-pt-pm_alex.json --asr-device 0` | torch 2.15.0, transformers 5.24.1 |
| `tts-piper-pt-cadu.json` | `synth` | 2026-11-29T13:20:01Z | `8e0b223ec21f737060bec8551f48d1fd8843096b` | `-m hybrid_voice_kit.bench.tts synth --voice piper-pt-cadu --manifest data/fleurs_pt_br/manifest.jsonl --out out/tts/piper-pt-cadu --result out/results/tts-piper-pt-cadu.json --threads 2` | onnxruntime 1.32.0, piper-tts 1.8.0 |
| `tts-piper-pt-cadu.json` | `score` | 2026-11-29T13:28:56Z | `8e0b223ec21f737060bec8551f48d1fd8843096b` | `-m hybrid_voice_kit.bench.tts score --manifest data/fleurs_pt_br/manifest.jsonl --audio-dir out/tts/piper-pt-cadu --result out/results/tts-piper-pt-cadu.json --asr-device 0` | torch 2.15.0, transformers 5.24.1 |
| `tts-piper-pt-faber.json` | `synth` | 2026-11-29T13:09:40Z | `8e0b223ec21f737060bec8551f48d1fd8843096b` | `-m hybrid_voice_kit.bench.tts synth --voice piper-pt-faber --manifest data/fleurs_pt_br/manifest.jsonl --out out/tts/piper-pt-faber --result out/results/tts-piper-pt-faber.json --threads 2` | onnxruntime 1.32.0, piper-tts 1.8.0 |
| `tts-piper-pt-faber.json` | `score` | 2026-11-29T13:18:26Z | `8e0b223ec21f737060bec8551f48d1fd8843096b` | `-m hybrid_voice_kit.bench.tts score --manifest data/fleurs_pt_br/manifest.jsonl --audio-dir out/tts/piper-pt-faber --result out/results/tts-piper-pt-faber.json --asr-device 0` | torch 2.15.0, transformers 5.24.1 |

<!-- run:end -->

## 2. Speech to text

The three candidates are pinned by T03 and T27, with their exact files, byte
sizes and runtime versions. On this CPU, with `--threads 2`, they score the 200
utterances of the fixed FLEURS sample. The results table below repeats the file
names and the sizes so each row reads alone; the pinned revisions are in
[THIRD_PARTY.md](../THIRD_PARTY.md).

The sizes of this table are the ones of *Measured inputs*: the Hugging Face tree
API (`https://huggingface.co/api/models/<repo>/tree/<revision>`) at the pinned
revisions, read on 2026-11-28 on the local machine, at `fc90d9f`. They are not
from the Colab runs; the runtime versions are the ones those runs recorded.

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
differently cannot pass unnoticed; the T08b cell log printed `onnxruntime:
1.28.2`.

### Results

<!-- stt:begin -->

| Backend | Files | Size on disk | WER | CER | RTF p50 | RTF p95 | First-utterance latency s | Load s | Peak RSS MB |
|---|---|---|---|---|---|---|---|---|---|
| `parakeet-v3-int8` | `encoder.int8.onnx`, `decoder.int8.onnx`, `joiner.int8.onnx`, `tokens.txt` | 670,576,784 B (639.5 MiB) | 0.049753 | 0.021871 | 0.207338 | 0.320718 | 2.922988 | 3.43986 | 1343.5 |
| `whisper-small-ct2` | `config.json`, `model.bin`, `tokenizer.json`, `vocabulary.txt` | 486,212,372 B (463.7 MiB) | 0.059404 | 0.022605 | 0.527047 | 0.750304 | 6.695335 | 3.724174 | 859.6 |
| `whisper-small-int8` | `small-encoder.int8.onnx`, `small-decoder.int8.onnx`, `small-tokens.txt` | 375,485,327 B (358.1 MiB) | 0.066695 | 0.025027 | 0.835756 | 1.011523 | 13.575262 | 2.539259 | 1374 |

Rows scored: `parakeet-v3-int8`: 200 of 200, 0 failures; `whisper-small-ct2`: 200 of 200, 0 failures; `whisper-small-int8`: 200 of 200, 0 failures. `n` is the manifest rows the run attempted.

<!-- stt:end -->

## 3. Text to speech

The four voices are pinned by T03. Each one synthesizes the first 100 texts of
the manifest on the CPU with `--threads 2`, and the reference ASR of §3.1
transcribes the synthesized clips and the original FLEURS clips of the same ids,
which is the floor of the round trip.

The Piper sizes of this table are the ones of *Measured inputs*: the Hugging
Face tree API (`https://huggingface.co/api/models/<repo>/tree/<revision>`) at
the pinned revision, read on 2026-11-28 on the local machine, at `fc90d9f`. The
Kokoro total is not a tree API size: it is the sum of the two files the script
downloads from the `model-files-v1.1` release of `kokoro-onnx`,
`kokoro-v1.0.onnx` (325,505,369 B) and `voices-v1.0.bin` (28,214,398 B), which
is the 353,719,767 B of the two rows. Their names and sizes were read on
2026-11-29 on the local machine (Linux x86_64) from the release API
(`gh api repos/thewh1teagle/kokoro-onnx/releases/tags/model-files-v1.1`), so
neither file was downloaded. None of these sizes is from the Colab runs; the
runtime versions are the ones those runs recorded.

| Id | Engine | Exact files | Size on disk | Runtime |
|---|---|---|---|---|
| `kokoro-pt-pf_dora` | Kokoro, voice `pf_dora` | `kokoro-v1.0.onnx` + `voices-v1.0.bin` | 353,719,767 B (337.3 MiB) | kokoro-onnx 0.6.1, ONNX Runtime 1.32.0 |
| `kokoro-pt-pm_alex` | Kokoro, voice `pm_alex` | `kokoro-v1.0.onnx` + `voices-v1.0.bin` | 353,719,767 B (337.3 MiB) | kokoro-onnx 0.6.1, ONNX Runtime 1.32.0 |
| `piper-pt-faber` | Piper, voice `pt_BR-faber-medium` | `pt_BR-faber-medium.onnx` + `.onnx.json` | 63,228,241 B (60.3 MiB) | piper-tts 1.8.0, ONNX Runtime 1.32.0 |
| `piper-pt-cadu` | Piper, voice `pt_BR-cadu-medium` | `pt_BR-cadu-medium.onnx` + `.onnx.json` | 63,228,240 B (60.3 MiB) | piper-tts 1.8.0, ONNX Runtime 1.32.0 |

The RTF is the synthesis time over the written audio, so a lower value is
faster. The time to first audio is measured only for a voice that streams: the
two Piper voices stream, and the two Kokoro voices return the whole clip at once,
so their cell is `not measured`.

### Results

<!-- tts:begin -->

| Voice | Round-trip WER | CER | Floor WER | Floor CER | RTF p50 | RTF p95 | Time to first audio s | Load s | Peak RSS MB |
|---|---|---|---|---|---|---|---|---|---|
| `kokoro-pt-pf_dora` | 0.019658 | 0.00474 | 0.033761 | 0.017357 | 0.857807 | 0.985586 | not measured | 1.572214 | 927.7 |
| `kokoro-pt-pf_dora-direct` | not run | not run | not run | not run | not run | not run | not run | not run | not run |
| `kokoro-pt-pm_alex` | 0.02094 | 0.005032 | 0.033761 | 0.017357 | 0.855661 | 0.989438 | not measured | 1.326524 | 927.1 |
| `kokoro-pt-pm_alex-direct` | not run | not run | not run | not run | not run | not run | not run | not run | not run |
| `piper-pt-cadu` | 0.033761 | 0.009627 | 0.033761 | 0.017357 | 0.096311 | 0.178026 | 0.745421 | 0.854465 | 665.4 |
| `piper-pt-cadu-direct` | not run | not run | not run | not run | not run | not run | not run | not run | not run |
| `piper-pt-faber` | 0.034615 | 0.009262 | 0.033761 | 0.017357 | 0.098532 | 0.180717 | 0.721165 | 0.864183 | 564.8 |

Rows: `kokoro-pt-pf_dora`: synthesized 100 of 100, 0 failures, scored 100 of 100, 0 failures; `kokoro-pt-pf_dora-direct`: not run; `kokoro-pt-pm_alex`: synthesized 100 of 100, 0 failures, scored 100 of 100, 0 failures; `kokoro-pt-pm_alex-direct`: not run; `piper-pt-cadu`: synthesized 100 of 100, 0 failures, scored 100 of 100, 0 failures; `piper-pt-cadu-direct`: not run; `piper-pt-faber`: synthesized 100 of 100, 0 failures, scored 100 of 100, 0 failures. The floor is the same reference ASR on the original FLEURS audio of the same ids.

<!-- tts:end -->

### 3.1 The reference ASR

The reference ASR for the score phase is `whisper-large-v3` (Apache-2.0,
revision `06f233fe06e710322aca913c1bc4249a0d71fce1`), on the GPU. It is not a
phone candidate. Its load time and its peak RSS are the `load_s` and the
`peak_rss_mb` of the `score` summary in each TTS file, not in the results table
above, because that table describes the voice. `score_run` is only the
provenance record of that phase: the UTC time, the SHA, the command and the
packages of the `score` process, so the two phases are not confused.

## 4. Other stages

| Id | Stage | Exact file | Size on disk | Runtime |
|---|---|---|---|---|
| `silero-vad` | VAD | Silero VAD 6.3 package weights | not measured | ONNX Runtime 1.32.0 |
| `qwen2.5-0.5b-instruct` | Decision backbone | `Qwen/Qwen2.5-0.5B-Instruct` at `7ae5576` | not measured | transformers 5.24.1, PyTorch 2.15.0 |

## 5. Phones

not run. No phone measured any of these models. The protocol the owner follows
to measure them on 2 phones is in
[PHONE_PROTOCOL.md](./PHONE_PROTOCOL.md).

## 6. Pipeline (M4)

The reference loop — wake word → VAD → STT → decision → local action or text
server → TTS — runs one turn per process with `--backends real`. The input turns
are synthesized with a benchmark voice (`kokoro-pt-pf_dora`), because no
recording of a person may be used, and the loop runs the real wake word stage
(`--wake real`, `artifacts/wake_v2/head.onnx`, D-W1, measuring only, not
shipped). Because `kokoro-pt-pf_dora` is a training voice of this head
(confirmed in T32a, D-W5), the M4 run gives latency and integration evidence
only, not recall. The three fixed texts and their expected routes are in
`hybrid_voice_kit.pipeline.measure`. This section is rendered by
`bench/report.py` from the committed `m4-run.json`.

<!-- pipeline:begin -->

| Stage | p50 ms | p95 ms | Repetitions |
|---|---|---|---|
| `wake` | 235.247 | 448.461 | 15 |
| `vad` | 69.139 | 124.775 | 15 |
| `stt` | 592.875 | 918.398 | 15 |
| `decide` | 802.042 | 2268.518 | 15 |
| `server` | 35.693 | 66.347 | 10 |
| `tts` | 1802.169 | 2927.722 | 15 |

| Turn | Text | Expected route | Routes seen | Repetitions |
|---|---|---|---|---|
| 1 | coloca um timer de cinco minutos | `local` | `local`, `local`, `local`, `local`, `local` | 5 |
| 2 | qual é a previsão do tempo | `server` | `server`, `server`, `server`, `server`, `server` | 5 |
| 3 | o timer de cinco minutos não funcionou | `server` | `server`, `server`, `server`, `server`, `server` | 5 |

- The M4 numbers come from the run of `m4-run.json`, stamped `e16c698038eb89b7d7820522e04d0a2ff1bb0c94` at `2026-12-14T14:41:58Z`, on `Intel(R) Xeon(R) CPU @ 2.00GHz` with `Tesla T4`. The wake word is real (`real`, D-W1): its head is `e8f861735369`, at threshold 0.99, patience 3 and warm-up 26 blocks. The run is latency and integration evidence, not accuracy. Each stage is the CLI's own `stage=<name> ms=<float>` line, pooled over every repetition of every turn; the route is the CLI's `route=` line, reported as it came out. For this run, the turn voice is a training voice of this head, so this run gives no recall.

<!-- pipeline:end -->

### Wake word head

The committed head (`artifacts/wake_v2/head.onnx`, SHA-256
`e8f8617353694b9b00bcf00a04b4d44ba53c45e7d0e3013c033cc4a078e3809d`, phrase
`Jabuti`) comes from the M1 wake word v2 final evaluation run (all numbers use
the upstream openWakeWord `v0.5.1` feature models, measuring only under D-W1;
real-people and phone runs remain `not run`):

- **Run:** commit `bbaf5831235ac845d320854521fbfee7401d7aa4` (head trained at
  baseline commit `af6037396b8dd8f549bdf42f32d08573274effbf` on 2026-12-04 UTC
  and reused unchanged as the final checkpoint), command
  `WW_CV=1 WW_CACHE=... WW_HEAD=... WW_TEST_CACHE=... WW_SAVE=... bash colab/run_all.sh`,
  date `2026-12-14T10:26:24Z` (`10:25:59` → `12:24:24` UTC), machine
  Colab Tesla T4 GPU, `Intel(R) Xeon(R) CPU @ 2.00GHz` (`nproc: 2`, `avx: yes`),
  `12.7 GiB` RAM, Python `3.13.18`, followed on the same runtime by the TFLite
  export check and second `ww.py bench`.

| Metric (M1 v2 final run) | Value | Frozen target tier |
|---|---|---|
| Recall on 5 unseen synthetic test voices (`600` positives, `thr=0.99`, `patience=3`) | **84.3%** `[81.2%, 87.0%]` (`506 / 600`) | **Fail** (Pass ≥ 85%, Goal ≥ 90%) |
| False alarms per listening hour on test base stream (`27.42` listening h; `28.09` h stream; FLEURS, Multilingual LibriSpeech, noise slices and TTS) | **1.386 FA/h** `[0.981, 1.902]` (`38` alarms: `35` real speech, `3` TTS sentences) | **Fail** (Pass point ≤ 1.0 and upper ≤ 1.5; Goal ≤ 0.5 / ≤ 1.0) |
| Worst of the 5 unseen test voices | **`piper:jeff`: 38.3%** `[30.1%, 47.3%]` (`46 / 120`; the four Kokoro test voices reached 94.2%–97.5%) | Reported (below Goal ≥ 70%) |
| Hard negatives that fire (`600` clips) | **1.0%** | **Goal** (Pass ≤ 5%, Goal ≤ 2%) |
| Supplementary Common Voice pt-BR test stream (`78` speakers, `2.809` h, streaming) | **2.136 FA/h** `[0.784, 4.649]` (`6` alarms) | Reported apart from base targets |
| Size | **213,889 parameters**, **`856,923 B`** ONNX (`861,880 B` TFLite; feature models apart: `melspectrogram.onnx` `1,087,958 B`, `embedding_model.onnx` `1,326,578 B`) | **Pass** (≤ 250k parameters and ≤ 1.0 MB ONNX) |
| CPU latency, 1 thread, whole chain per 80 ms block (`7,474` blocks) | **p50 4.12 ms**, **p95 6.31 ms**, **mean 4.65 ms**, **RTF 0.0582** | **Goal** on both marks (RTF ≤ 0.1 and p95 ≤ 8 ms) |
| Real voice (`ww.py real`) and phone run | **`not run`** | **`not run`** |

## 7. Limits

The block below is rendered from the result files. It names the sample size,
the one cut of the sherpa-onnx recognizer, and, per voice, the three modes of the
reference ASR call of F-03.

<!-- limits:begin -->

- The sample is fixed by T05: `pick_sample(ids, 200, 0)` over the FLEURS `pt_br` test split, with the ids committed in [`fleurs_pt_br_ids.txt`](../benchmarks/results/fleurs_pt_br_ids.txt). The speech-to-text runs score 200 utterances; the text-to-speech runs synthesize 100 texts.

- `whisper-small-int8` decodes at most 29.5 s of a wav: the sherpa-onnx build cuts a longer wav to its first 2950 frames of 10 ms (`max_num_frames` 3000 in `offline-recognizer-whisper-impl.h` at `v2.0.3`). The cut applies to the **input of the recognizer**, not to the scoring: `decode_s` is measured around a `transcribe` call that reads the whole wav, `audio_s` is the manifest `duration_s` and is the denominator of `rtf`, and WER and CER align the hypothesis with the whole reference text. A 29.5 s cap on the recognizer input is thus not a 29.5 s cap on the measurement. The cut applies to 1 of the 200 rows (the longest is `12126840954183360354` at 29.64 s).

- The reference ASR call of `score` is chosen from the 16 kHz count `c = round(round(audio_s * sample_rate) * 16000 / sample_rate)`, never from a decimal cut on `audio_s`: the plain call when `c <= 480,000`, the flagged short form when `480,000 < c < 480,160`, and the long form, decoded in sequential 30 s windows, when `c >= 480,160`. A mode is the call and the decoding the count predicts, not a decoding that finished. Only the rows `score` attempted are counted, which are the rows with a `hypothesis` or a `score_error`; a `synth` row keeps its `audio_s` and `sample_rate` whether or not `score` reached it, and a `score --limit` keeps the rows past the limit in the document with the fields `synth` wrote and with no scoring field. The table gives, per voice, the attempted rows of each mode and, of those, the rows with a `hypothesis` and the rows with a `score_error`; a mode with no row is `not run`. A floor call carries no flag when it runs, because every FLEURS clip of the sample is at most 29.64 s, and for a row with a `score_error` the JSON does not say whether its floor call ran.

| Voice | Rows | Plain call `c <= 480,000` | Flagged short form `480,000 < c < 480,160` | Long form `c >= 480,160` | Largest `c` | Longest `audio_s` |
|---|---|---|---|---|---|---|
| `kokoro-pt-pf_dora` | 100 | 100 rows: 100 / 0 | not run | not run | 316,501 | 19.781333 |
| `kokoro-pt-pf_dora-direct` | not run | not run | not run | not run | not run | not run |
| `kokoro-pt-pm_alex` | 100 | 100 rows: 100 / 0 | not run | not run | 317,323 | 19.832667 |
| `kokoro-pt-pm_alex-direct` | not run | not run | not run | not run | not run | not run |
| `piper-pt-cadu` | 100 | 100 rows: 100 / 0 | not run | not run | 337,154 | 21.072109 |
| `piper-pt-cadu-direct` | not run | not run | not run | not run | not run | not run |
| `piper-pt-faber` | 100 | 100 rows: 100 / 0 | not run | not run | 305,203 | 19.075193 |

- The M2 numbers come from the Colab runs in T08 and T09, on the CPU of a GPU runtime. A Colab CPU is not a phone CPU.

- FLEURS is read speech, not app utterances.

- No phone measurement exists yet; the protocol is in [PHONE_PROTOCOL.md](./PHONE_PROTOCOL.md).

- A failed backend is reported as it is; results are not tuned away.

<!-- limits:end -->
