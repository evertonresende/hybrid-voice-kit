# hybrid-voice-kit

[![tests](../../actions/workflows/tests.yml/badge.svg?branch=main)](../../actions/workflows/tests.yml)

**Voice on the phone, brain on the server.** An open source kit for apps that want to talk with people by voice without paying a realtime speech API for every second of audio. The phone listens and speaks, and the server only gets text.

Try it: `bash scripts/demo.sh` (about 1 s, no model; two turns, one local and one sent to a loopback fake server), after the [quick start](#quick-start) install.

- **A reference loop in Python.** One command line takes a wav in and gives a wav out: wake word, voice activity, speech to text, decision model, text server, text to speech. It has an end-to-end test against a fake server, and `bash scripts/demo.sh` runs it with no model. The committed measured run uses the real wake word stage (`--wake real`, measuring only under D-W1).
- **A decision model that keeps turns off the server.** A linear head on a frozen 0.5B backbone picks one option from a closed list. On 179 test rows it is 0.8101 accurate and routes 102 (57.0%) locally, with 0.9216 precision on those turns. The other 77 (43.0%) go to the server by the decision rule: a turn stays local only if its top intent is not `other` and its top probability is at least τ, and τ is the smallest threshold that met the 95.0% precision target on validation. On the test rows the kept turns are below that target ([DECISION_MODEL.md §5](docs/DECISION_MODEL.md#5-results)).
- **pt-BR numbers with their run.** Three speech to text models and four voices measured on FLEURS `pt_br`, on a Colab T4. The speech to text WER goes from 0.049753 to 0.066695. Each number has its script, date and machine ([Measured so far](#measured-so-far)).

| At a glance (committed runs) | Value | Evidence |
|---|---|---|
| On-device routing (`decision_v0`, 179 test rows) | **57.0% local** (102/179) · **92.2% precision** (0.9216) · 0.8101 acc | [decision_v0.json](benchmarks/results/decision_v0.json) |
| Real wake word stage in M4 loop (`--wake real`, 15 reps) | **235.247 ms p50** · **448.461 ms p95** (`--threads 2` CPU; measuring only, D-W1) | [m4-run.json](benchmarks/results/m4-run.json) |
| Best pt-BR STT (`parakeet-v3-int8`, 200 FLEURS `pt_br`) | **0.049753 WER** · 592.875 ms p50 in M4 loop (`--threads 2` CPU) | [stt-parakeet-v3-int8.json](benchmarks/results/stt-parakeet-v3-int8.json) |
| Best pt-BR TTS round-trip (`kokoro-pt-pf_dora`) / fastest time to first audio (`piper-pt-cadu`) | **0.019658 WER** / **0.745 s** | [BENCHMARKS.md §3](docs/BENCHMARKS.md#3-text-to-speech) |
| Automated test suite (CI) | **1,170 pytest cases** + `ruff` (phone runs and wake word on real people still `not run`) | [tests.yml](.github/workflows/tests.yml) |

No phone has run it yet. The phone rows, the wake word on real people and the mobile app are `not run` ([Not run](#not-run-in-round-1)).

## The problem

A hosted realtime voice API that bills audio in both directions charges for every second people talk. For an assistant that is always one word away, inside a normal app, that cost grows with every minute of use.

A cheaper pattern keeps the audio on the device:
- a small wake word model listens on the device;
- the phone records only after the word;
- the server gets the words, not a live audio stream.

M1, a separate pt-BR wake word trainer published in its own repository, trained a wake word on synthetic voices and checked its export for mobile runtimes on a Colab CPU; it records no phone run ([M1 record](docs/MILESTONES.md#m1-record)). This project extends the idea to the whole conversation loop.

## The idea

```mermaid
flowchart LR
  subgraph Phone
    W[Wake word] --> V[Voice activity detection]
    V --> S[Speech to text]
    S --> R{Decision model}
    R -- "known intent, high confidence" --> A[Local action in the app]
    T[Text to speech] --> P[Speaker]
  end
  subgraph Server
    L[Any text LLM]
  end
  R -- "anything else" --> L
  L -- text --> T
  A -- text --> T
```

1. **Wake word**: always listening for one word, fully on the phone, small and cheap.
2. **Voice activity detection**: finds where the person starts and stops talking.
3. **Speech to text on the phone**: audio never leaves the device by default.
4. **Decision model on the phone** (the "front-end brain"): it does NOT write answers. It picks one option from a closed list the app defines, like `set_timer`, `play_music`, `order_status`, `talk_to_support` or `other`. It returns a probability for each option. If it is confident about a known intent, the app runs that action locally. If not, the text goes to the server.
5. **Text LLM on the server** (the "back-end brain"): any model behind a chat-completions API. It only sees text, so it is much cheaper than audio.
6. **Text to speech on the phone**: the answer is spoken on the device.

The decision model is a small model with a decision head that returns calibrated probabilities over typed options instead of free text. Round 1 trains a linear head on a frozen 0.5B open backbone ([DECISION_MODEL.md](docs/DECISION_MODEL.md)); a version small enough to run on a phone, for app intents, is the goal.

## What makes it different

- **Mobile first.** The voice side is meant to run on the phone. Round 1 measured it on a Colab CPU, and every phone run is `not run`.
- **Python first.** Training, the reference pipeline, its text-server client and every benchmark are Python. A phone layer is meant to stay thin: run exported models and match the Python reference in tests. Round 1 has no phone layer.
- **Portuguese first.** Speech to text and the voices are measured in Brazilian Portuguese, on FLEURS `pt_br`; the decision dataset and the M1 wake word trainer are Brazilian Portuguese too.
- **Cost by design.** The design keeps the audio on the device and sends only text to the server. A turn the decision model keeps never reaches the server: in the M4 run, the known-intent turn took the `local` route in 5 of 5 repetitions ([BENCHMARKS.md §6](docs/BENCHMARKS.md#6-pipeline-m4)).
- **Honest numbers.** Every measured number comes from the committed result JSON of its run, with its command, date and machine, and each results page states its limits ([BENCHMARKS.md §7](docs/BENCHMARKS.md#7-limits), [DECISION_MODEL.md §7](docs/DECISION_MODEL.md#7-limits)).

## Building blocks

The choices confirmed in the licence check. The exact names, versions and
licences are in [THIRD_PARTY.md](THIRD_PARTY.md).

| Part | Round-1 choice | Notes |
|---|---|---|
| Wake word | an Apache-2.0 runtime plus a head trained for this project (M1) | the two shared feature models are measuring only, not shipped (D-W1); the six upstream pre-trained heads stay unused |
| Voice activity | an MIT model | runs on an MIT inference runtime |
| Speech to text | three candidates: two int8 exports, and one FP16 build that runs with int8 compute | two runtimes; the exact ids and their WER are in [BENCHMARKS.md](docs/BENCHMARKS.md) |
| Decision model | a frozen 0.5B open backbone with a linear decision head | Apache-2.0 backbone; [DECISION_MODEL.md](docs/DECISION_MODEL.md) |
| Text to speech | four voices of two engines: two Apache-2.0 voices, and two MIT voices, one of them fine-tuned from a CC BY 4.0 voice | both engines phonemize through GPL code, and one engine's runtime is GPL: measurement runs only, never shipped |
| Reference ASR | a large open model, GPU only | score phase only |
| Benchmark data | a fixed sample of a CC BY 4.0 pt-BR test split | attribution required |
| Mobile runtime | the Apache-2.0 runtime that runs `parakeet-v3-int8` and `whisper-small-int8` | the phone protocol builds it; no phone run in round 1 |
| Text server | a chat-completions text API | the repo holds the client and a loopback fake for the tests |

Ids of the result files in [benchmarks/results/](benchmarks/results/), by part: speech to text is `parakeet-v3-int8`, `whisper-small-ct2` and `whisper-small-int8`; text to speech is `kokoro-pt-pf_dora`, `kokoro-pt-pm_alex`, `piper-pt-cadu` and `piper-pt-faber`; the decision model is `decision_v0`; the wake word in the M4 loop is the real head of `artifacts/wake_v2/` (D-W1, measuring only).

## Milestones

| Milestone | State | Evidence |
|---|---|---|
| **M0** The idea and the round-1 plan | done | [round-1 plan](docs/PLAN.md#definition-of-done), in the engineering log |
| **M1** Publish the pt-BR wake word trainer, in its own repository | done, outside this repository: published under Apache-2.0; trained v1 and v2 heads on synthetic voices and records no real-people or phone run | [M1 record](docs/MILESTONES.md#m1-record), [BENCHMARKS.md §6](docs/BENCHMARKS.md#wake-word-head) |
| **M2** Speech-to-text and text-to-speech benchmark in pt-BR | partial: measured on Colab on 2026-11-29; the phones are `not run` | [BENCHMARKS.md](docs/BENCHMARKS.md), [PHONE_PROTOCOL.md](docs/PHONE_PROTOCOL.md) |
| **M3** Decision model v0 | done: measured on Colab on 2026-11-28 | [DECISION_MODEL.md](docs/DECISION_MODEL.md), [decision_v0.json](benchmarks/results/decision_v0.json) |
| **M4** Python reference pipeline, then a thin mobile demo app | partial: the Python loop ran on Colab on 2026-12-14 with the real wake word stage (D-W1, measuring only); the mobile app is out of round 1 | [BENCHMARKS.md §6](docs/BENCHMARKS.md#6-pipeline-m4), [m4-run.json](benchmarks/results/m4-run.json) |
| **M5** An event API shaped like a realtime speech API | not started, out of round 1 | [M5 scope](docs/MILESTONES.md#m5-scope) |

## Measured so far

Every number below comes from the committed result JSON of its run, and the
linked page is the one that explains that run. Anything not measured is written
`not run`.

| Result | Value | Run: script, date, machine | Record |
|---|---|---|---|
| Speech to text, `parakeet-v3-int8`, WER over 200 FLEURS `pt_br` utterances | 0.049753 | `colab/m2_bench.sh stt`, 2026-11-29, Colab T4, model on CPU `--threads 2` | [stt-parakeet-v3-int8.json](benchmarks/results/stt-parakeet-v3-int8.json), [BENCHMARKS.md §2](docs/BENCHMARKS.md#2-speech-to-text) |
| Speech to text, `whisper-small-ct2`, WER over the same 200 utterances | 0.059404 | `colab/m2_bench.sh stt`, 2026-11-29, Colab T4, model on CPU `--threads 2` | [stt-whisper-small-ct2.json](benchmarks/results/stt-whisper-small-ct2.json), [BENCHMARKS.md §2](docs/BENCHMARKS.md#2-speech-to-text) |
| Speech to text, `whisper-small-int8`, WER over the same 200 utterances | 0.066695 | `colab/m2_bench.sh stt`, 2026-11-29, Colab T4, model on CPU `--threads 2` | [stt-whisper-small-int8.json](benchmarks/results/stt-whisper-small-int8.json), [BENCHMARKS.md §2](docs/BENCHMARKS.md#2-speech-to-text) |
| Text to speech, `kokoro-pt-pf_dora`, round-trip WER over 100 texts | 0.019658 | `colab/m2_bench.sh tts`, 2026-11-29, Colab T4, voice on CPU `--threads 2`; the round trip is read back by a reference ASR on the T4 GPU | [tts-kokoro-pt-pf_dora.json](benchmarks/results/tts-kokoro-pt-pf_dora.json), [BENCHMARKS.md §3](docs/BENCHMARKS.md#3-text-to-speech) |
| Text to speech, `piper-pt-cadu`, time to first audio | 0.745421 s | `colab/m2_bench.sh tts`, 2026-11-29, Colab T4, voice on CPU `--threads 2` | [tts-piper-pt-cadu.json](benchmarks/results/tts-piper-pt-cadu.json), [BENCHMARKS.md §3](docs/BENCHMARKS.md#3-text-to-speech) |
| Decision model, accuracy over 179 test rows | 0.8101 | `colab/m3_train.sh full`, 2026-11-28, Colab T4 | [decision_v0.json](benchmarks/results/decision_v0.json), [DECISION_MODEL.md §5](docs/DECISION_MODEL.md#5-results) |
| Decision model, test rows routed locally by the decision rule | 57.0% (102 of 179) | `colab/m3_train.sh full`, 2026-11-28, Colab T4 | [decision_v0.json](benchmarks/results/decision_v0.json), [DECISION_MODEL.md §5](docs/DECISION_MODEL.md#5-results) |
| Decision model, precision of the kept turns | 0.9216 | `colab/m3_train.sh full`, 2026-11-28, Colab T4 | [decision_v0.json](benchmarks/results/decision_v0.json), [DECISION_MODEL.md §5](docs/DECISION_MODEL.md#5-results) |
| M4 loop, `wake` p50 / p95 | 235.247 / 448.461 ms | `colab/m4_run.sh full --wake real`, 2026-12-14, Colab T4, models on CPU `--threads 2`, real wake word (D-W1) | [m4-run.json](benchmarks/results/m4-run.json), [BENCHMARKS.md §6](docs/BENCHMARKS.md#6-pipeline-m4) |
| M4 loop, `stt` p50 / p95 | 592.875 / 918.398 ms | `colab/m4_run.sh full --wake real`, 2026-12-14, Colab T4, models on CPU `--threads 2`, real wake word | [m4-run.json](benchmarks/results/m4-run.json), [BENCHMARKS.md §6](docs/BENCHMARKS.md#6-pipeline-m4) |
| M4 loop, `tts` p50 / p95 | 1802.169 / 2927.722 ms | `colab/m4_run.sh full --wake real`, 2026-12-14, Colab T4, models on CPU `--threads 2`, real wake word | [m4-run.json](benchmarks/results/m4-run.json), [BENCHMARKS.md §6](docs/BENCHMARKS.md#6-pipeline-m4) |

The date and the machine are in the run record inside each JSON. The JSON
stores the Python command of the run, and the script that drove it is named in
the record of that run: [BENCHMARKS.md §1](docs/BENCHMARKS.md#1-the-run) for
M2, [DECISION_MODEL.md §4](docs/DECISION_MODEL.md#4-the-run) for M3 and
[T32b](docs/PLAN.md#t32b-real-wake-m4-run-on-colab) in the engineering log for M4.

The M2 runs shared one Colab Tesla T4 runtime, and the M4 run used a fresh one
of the same kind. The models that would run on a phone were forced to its CPU
with `--threads 2`, because a Colab CPU is not a phone CPU. In M2, only the
reference ASR that reads back the voices used the GPU. The M4 loop ran with the
real wake word stage (`--wake real`, `artifacts/wake_v2/head.onnx`, D-W1): the
two shared feature models are for measuring only and are not shipped, and this
run is latency and integration evidence only, not recall.

## Quick start

Python 3.11 or newer, as [pyproject.toml](pyproject.toml) requires. The default
install is light: `numpy`, plus `pytest` and `ruff` for development, and the
packages that `pytest` requires ([THIRD_PARTY.md](THIRD_PARTY.md)).

```bash
python3 -m venv .venv
.venv/bin/pip install -e '.[dev]'
.venv/bin/python -m pytest -q
.venv/bin/ruff check .
```

To see the whole loop run, with no model, no download and no audio of a person:

```bash
bash scripts/demo.sh
```

[scripts/demo.sh](scripts/demo.sh) writes a 1 s synthetic tone as the input wav
and runs the reference loop twice with `--backends stub`: a known intent
(`route=local`, no request to the server) and an open question (`route=server`).
A loopback fake answers the text server, and the script stops it on every exit.

Each turn prints one `stage=<name> ms=<float>` line per stage that ran and a
final `route=<route> total_ms=<float>`. The real backends need the `bench`, `train` and
`pipeline` extras and the pinned models; `colab/m2_bench.sh`, `colab/m3_train.sh`
and `colab/m4_run.sh` are the scripts that install and drive them on Colab.

## Not run in round 1

- **The phones.** No phone measured any speech to text model or voice, so every
  phone row is `not run`. [PHONE_PROTOCOL.md](docs/PHONE_PROTOCOL.md) is the
  procedure the owner follows; it gives `parakeet-v3-int8` and
  `whisper-small-int8` a path on one of the two mobile systems, and
  `whisper-small-ct2` and the four voices none in round 1 (§3.3 there).
- **The wake word on real people.** The M4 loop now runs the real wake word
  stage (`--wake real`) on synthetic turns as latency and integration evidence
  (D-W1, measuring only, not shipped), and M1 measured its head on synthetic
  voices and real-speech negatives; measuring the wake word on real people is
  still `not run`.
- **The mobile demo app.** `not run`; out of round 1, the Python loop is the reference.
- **M5, the event API.** Not started, out of round 1.

## Open questions

- The minimum phone we support.
- The audio session rules of each mobile system (always-on listening, sharing the mic with the app's own recorder).
- Whether one small model can do both the decision and simple short answers.
- The licences of future models and datasets. Round 1 is closed in
  [THIRD_PARTY.md](THIRD_PARTY.md); the six upstream pre-trained wake word
  heads stay non-commercial and unused, and the two shared feature models stay
  measuring only under D-W1.

## License

[Apache 2.0](LICENSE).
