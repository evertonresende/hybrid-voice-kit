# hybrid-voice-kit

> **Status: round 1, in progress.** M2 was measured on Colab and is `partial`,
> because the phones are `not run`; M3 v0 is `done`; M4 is `partial`, because
> the Python loop ran on Colab and the mobile app is out of round 1; M5 is
> `not started`. The states, the numbers and their sources are under
> [Milestones](#milestones) and [Measured so far](#measured-so-far).

**Voice on the phone, brain on the server.** An open source kit for apps that want to talk with people by voice without paying a realtime speech API for every second of audio.

The design: the phone does the listening and the speaking, and the server only gets text. A small decision model on the phone picks what it can answer alone and what needs the big model on the server. Round 1 builds and measures that loop in Python, on a Colab machine; no phone has run it yet.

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
| Wake word | an Apache-2.0 runtime; the M4 loop uses the stub | the pre-trained weights are non-commercial, so the real stage is `not run` (owner decision D2) |
| Voice activity | an MIT model | runs on an MIT inference runtime |
| Speech to text | three candidates: two int8 exports, and one FP16 build that runs with int8 compute | two runtimes; the exact ids and their WER are in [BENCHMARKS.md](docs/BENCHMARKS.md) |
| Decision model | a frozen 0.5B open backbone with a linear decision head | Apache-2.0 backbone; [DECISION_MODEL.md](docs/DECISION_MODEL.md) |
| Text to speech | four voices of two engines: two Apache-2.0 voices, and two MIT voices, one of them fine-tuned from a CC BY 4.0 voice | both engines phonemize through GPL code, and one engine's runtime is GPL: measurement runs only, never shipped |
| Reference ASR | a large open model, GPU only | score phase only |
| Benchmark data | a fixed sample of a CC BY 4.0 pt-BR test split | attribution required |
| Mobile runtime | the Apache-2.0 runtime that runs `parakeet-v3-int8` and `whisper-small-int8` | the phone protocol builds it; no phone run in round 1 |
| Text server | a chat-completions text API | the repo holds the client and a loopback fake for the tests |

## Milestones

| Milestone | State | Evidence |
|---|---|---|
| **M0** The idea and the round-1 plan | done | [round-1 plan](docs/PLAN.md#definition-of-done), in the engineering log |
| **M1** Publish the pt-BR wake word trainer, in its own repository | done, outside this repository: published under Apache-2.0; it trained on synthetic voices and records no phone run | [M1 record](docs/MILESTONES.md#m1-record) |
| **M2** Speech-to-text and text-to-speech benchmark in pt-BR | partial: measured on Colab on 2026-11-29; the phones are `not run` | [BENCHMARKS.md](docs/BENCHMARKS.md), [PHONE_PROTOCOL.md](docs/PHONE_PROTOCOL.md) |
| **M3** Decision model v0 | done: measured on Colab on 2026-11-28 | [DECISION_MODEL.md](docs/DECISION_MODEL.md), [decision_v0.json](benchmarks/results/decision_v0.json) |
| **M4** Python reference pipeline, then a thin mobile demo app | partial: the Python loop ran on Colab on 2026-11-29 with the stub wake word; the mobile app is out of round 1 | [BENCHMARKS.md §6](docs/BENCHMARKS.md#6-pipeline-m4), [m4-run.json](benchmarks/results/m4-run.json) |
| **M5** An event API shaped like a realtime speech API | not started, out of round 1 | [M5 scope](docs/MILESTONES.md#m5-scope) |

## Measured so far

Every number below comes from the committed result JSON of its run, and the
linked page is the one that explains that run. Anything not measured is written
`not run`.

| Result | Value | Run and source |
|---|---|---|
| Speech to text, `parakeet-v3-int8`, WER over 200 FLEURS `pt_br` utterances | 0.049753 | Colab, 2026-11-29, [BENCHMARKS.md §2](docs/BENCHMARKS.md#2-speech-to-text) |
| Speech to text, `whisper-small-ct2`, WER over the same 200 utterances | 0.059404 | [BENCHMARKS.md §2](docs/BENCHMARKS.md#2-speech-to-text) |
| Speech to text, `whisper-small-int8`, WER over the same 200 utterances | 0.066695 | [BENCHMARKS.md §2](docs/BENCHMARKS.md#2-speech-to-text) |
| Text to speech, `kokoro-pt-pf_dora`, round-trip WER over 100 texts | 0.019658 | Colab, 2026-11-29, [BENCHMARKS.md §3](docs/BENCHMARKS.md#3-text-to-speech) |
| Text to speech, `piper-pt-cadu`, time to first audio | 0.745421 s | [BENCHMARKS.md §3](docs/BENCHMARKS.md#3-text-to-speech) |
| Decision model, accuracy over 179 test rows | 0.8101 | Colab, 2026-11-28, [DECISION_MODEL.md §5](docs/DECISION_MODEL.md#5-results) |
| Decision model, test rows routed locally by the decision rule | 57.0% (102 of 179) | Colab, 2026-11-28, [DECISION_MODEL.md §5](docs/DECISION_MODEL.md#5-results) |
| Decision model, precision of the kept turns | 0.9216 | [DECISION_MODEL.md §5](docs/DECISION_MODEL.md#5-results) |
| M4 loop, `stt` p50 / p95 | 485.678 / 961.707 ms | Colab, 2026-11-29, [BENCHMARKS.md §6](docs/BENCHMARKS.md#6-pipeline-m4) |
| M4 loop, `tts` p50 / p95 | 1619.183 / 2409.827 ms | [BENCHMARKS.md §6](docs/BENCHMARKS.md#6-pipeline-m4) |

The M2 and M4 runs used a Colab Tesla T4, and the on-device candidates were
forced to its CPU with `--threads 2` (plan principle 4): a Colab CPU is not a
phone CPU. The M4 loop ran with the stub wake word; the real wake word stage is
`not run`.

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

The reference loop runs end to end with `--backends stub`: no model, no
download and no audio of a person. The block writes a 1 s synthetic tone as the
input wav, because the stub voice activity gate stops a silent turn, and beside
it the `.txt` transcript that the stub speech to text reads. The loopback fake
answers the text server. The block runs in a subshell, so its exit status is
the CLI's, and its trap stops the fake on every exit:

```bash
(
  mkdir -p out/quickstart
  rm -f out/quickstart/server-url out/quickstart/reply.wav
  .venv/bin/python -c '
import math, struct, wave
with wave.open("out/quickstart/in.wav", "wb") as w:
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(16000)
    w.writeframes(b"".join(
        struct.pack("<h", int(8000 * math.sin(2 * math.pi * 440 * n / 16000)))
        for n in range(16000)))
'
  echo "coloca um timer de cinco minutos" > out/quickstart/in.txt
  .venv/bin/python tests/fake_llm.py --seconds 120 --ready-file out/quickstart/server-url &
  fake_pid=$!
  trap 'kill "$fake_pid" 2>/dev/null; wait "$fake_pid" 2>/dev/null' EXIT
  tries=0
  while [ ! -s out/quickstart/server-url ]; do
    tries=$((tries + 1))
    if [ "$tries" -gt 300 ]; then
      echo "the fake text server did not start" >&2
      exit 1
    fi
    sleep 0.1
  done
  .venv/bin/python -m hybrid_voice_kit.pipeline \
    --in out/quickstart/in.wav --out out/quickstart/reply.wav \
    --server-url "$(cat out/quickstart/server-url)" --server-model modelo-de-teste \
    --backends stub
)
```

The run prints one `stage=<name> ms=<float>` line per stage and a final
`route=<route> total_ms=<float>`. The real backends need the `bench`, `train` and
`pipeline` extras and the pinned models; `colab/m2_bench.sh`, `colab/m3_train.sh`
and `colab/m4_run.sh` are the scripts that install and drive them on Colab.

## Not run in round 1

- **The phones.** No phone measured any speech to text model or voice, so every
  phone row is `not run`. [PHONE_PROTOCOL.md](docs/PHONE_PROTOCOL.md) is the
  procedure the owner follows; it gives `parakeet-v3-int8` and
  `whisper-small-int8` a path on one of the two mobile systems, and
  `whisper-small-ct2` and the four voices none in round 1 (§3.3 there).
- **The real wake word stage.** The M4 loop runs the stub wake word (D2),
  because the pre-trained wake word weights are non-commercial. The real
  stage is `not run`.
- **The mobile demo app.** `not run`; out of round 1, the Python loop is the reference.
- **M5, the event API.** Not started, out of round 1.

## Open questions

- The minimum phone we support.
- The audio session rules of each mobile system (always-on listening, sharing the mic with the app's own recorder).
- Whether one small model can do both the decision and simple short answers.
- The licences of future models and datasets. Round 1 is closed in
  [THIRD_PARTY.md](THIRD_PARTY.md); the pre-trained wake word weights stay
  non-commercial and are not used.

## License

[Apache 2.0](LICENSE).
