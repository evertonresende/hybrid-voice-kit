# hybrid-voice-kit

> **Status: round 1, in progress.** M2 was measured on Colab and is `partial` on
> the phones; M3 v0 is `done`; M4 is `partial`, because the Python loop runs and
> the mobile app is out of round 1; M5 is `not started`. The states, the numbers
> and their sources are under [Milestones](#milestones) and
> [Measured so far](#measured-so-far).

**Voice on the phone, brain on the server.** An open source kit for apps that want to talk with people by voice without paying a realtime speech API for every second of audio.

The phone does the listening and the speaking. The server only gets text. A small decision model on the phone picks what it can answer alone and what needs the big model on the server.

## The problem

Realtime voice APIs (OpenAI Realtime, ElevenLabs Conversational AI and similar) feel great, but they bill audio in both directions. For an assistant that is always one word away, inside a normal app, that cost grows with every minute people talk.

A cheaper pattern is what Alexa-style assistants do:
- a small wake word model listens on the device;
- the phone records only after the word;
- the server gets the words, not a live audio stream.

A separate pt-BR wake word trainer of ours, run outside this repository, trained on synthetic voices and showed that this part runs fine on a phone. This project extends the idea to the whole conversation loop.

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
5. **Text LLM on the server** (the "back-end brain"): any OpenAI-compatible model. It only sees text, so it is much cheaper than audio.
6. **Text to speech on the phone**: the answer is spoken on the device.

The decision model follows the "System One" idea: a small model with a decision head that returns calibrated probabilities over typed options instead of free text. People have already built such models on top of small open backbones (see Prior art). We want a version small enough to run on a phone, for app intents.

## What makes it different

- **Mobile first.** Most open voice stacks run on a server, a desktop or a Raspberry Pi. This kit runs the voice side on Android and iOS.
- **Python first.** Training, the server, the reference pipeline and all benchmarks are Python. The phone layer stays as thin as possible: it runs exported models (TFLite / ONNX) and follows the Python reference, checked against it by tests.
- **Portuguese first.** Wake word, speech to text and voices are tested in Brazilian Portuguese before anything else.
- **Cost by design.** Audio stays on the phone, and only text reaches the server. Some turns never reach the server at all.
- **Honest numbers.** Every model ships with what it was measured on, including where it fails.

## Building blocks

The choices confirmed in the licence check. The exact names, versions and
licences are in [THIRD_PARTY.md](THIRD_PARTY.md).

| Part | Round-1 choice | Notes |
|---|---|---|
| Wake word | an Apache-2.0 runtime; the M4 loop uses the stub | the pre-trained weights are non-commercial, so the real stage is `not run` (owner decision D2) |
| Voice activity | an MIT model | runs on the same inference runtime as speech to text |
| Speech to text | three int8 builds | two runtimes; the exact ids and their WER are in [BENCHMARKS.md](docs/BENCHMARKS.md) |
| Decision model | a frozen 0.5B open backbone with a linear decision head | Apache-2.0 backbone; [DECISION_MODEL.md](docs/DECISION_MODEL.md) |
| Text to speech | two Apache-2.0 voices and two GPL voices | the GPL runtime is measurement-only and never ships |
| Reference ASR | a large open model, GPU only | score phase only |
| Benchmark data | a fixed sample of a CC BY 4.0 pt-BR test split | attribution required |
| Mobile runtime | the same inference runtime as speech to text | no phone run in round 1 |
| Text server | a chat-completions text API | the repo holds the client and a loopback fake for the tests |

## Milestones

| Milestone | State | Evidence |
|---|---|---|
| **M0** The idea and the round-1 plan | done | [docs/PLAN.md](docs/PLAN.md) |
| **M1** The pt-BR wake word trainer, in its own repository | done, outside this repository | [docs/PLAN.md](docs/PLAN.md) M1 scope; trained on synthetic voices |
| **M2** Speech-to-text and text-to-speech benchmark in pt-BR | partial: measured on Colab on 2026-11-29; the phones are `not run` | [BENCHMARKS.md](docs/BENCHMARKS.md), [PHONE_PROTOCOL.md](docs/PHONE_PROTOCOL.md) |
| **M3** Decision model v0 | done: measured on Colab on 2026-11-28 | [DECISION_MODEL.md](docs/DECISION_MODEL.md), [decision_v0.json](benchmarks/results/decision_v0.json) |
| **M4** Python reference pipeline, then a thin mobile demo app | partial: the Python loop ran on Colab on 2026-11-29 with the stub wake word; the mobile app is out of round 1 | [BENCHMARKS.md §6](docs/BENCHMARKS.md#6-pipeline-m4), [m4-run.json](benchmarks/results/m4-run.json) |
| **M5** An event API shaped like a realtime speech API | not started, out of round 1 | [docs/PLAN.md](docs/PLAN.md) (M5 scope) |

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
install is light: `numpy`, plus `pytest` and `ruff` for development.

```bash
python3 -m venv .venv
.venv/bin/pip install -e '.[dev]'
.venv/bin/python -m pytest -q
.venv/bin/ruff check .
```

The reference loop runs end to end with `--backends stub`: no model, no
download and no audio of a person. The stub speech to text reads the transcript
from a `.txt` file beside the input wav, and the loopback fake answers the text
server:

```bash
mkdir -p out
rm -f out/server-url
.venv/bin/python tests/fake_llm.py --seconds 120 --ready-file out/server-url &
fake_pid=$!
tries=0
while [ ! -s out/server-url ]; do
  tries=$((tries + 1))
  if [ "$tries" -gt 300 ]; then
    echo "the fake text server did not start" >&2
    exit 1
  fi
  sleep 0.1
done
# in.wav: 16 kHz mono 16-bit; in.txt: what the person "said"
.venv/bin/python -m hybrid_voice_kit.pipeline \
  --in in.wav --out out/reply.wav \
  --server-url "$(cat out/server-url)" --server-model modelo-de-teste \
  --backends stub
kill "$fake_pid"
```

The run prints one `stage=<name> ms=<float>` line per stage and a final
`route=<route> total_ms=<float>`. The real backends need the `bench`, `train` and
`pipeline` extras and the pinned models; `colab/m2_bench.sh`, `colab/m3_train.sh`
and `colab/m4_run.sh` are the scripts that install and drive them on Colab.

## Not run in round 1

- **The phones.** No phone measured any speech to text model or voice. The
  protocol the owner follows is in
  [PHONE_PROTOCOL.md](docs/PHONE_PROTOCOL.md); the phone runs of
  `whisper-small-ct2`, Kokoro and Piper are `not run`.
- **The real wake word stage.** The M4 loop runs the stub wake word (D2),
  because the pre-trained wake word weights are non-commercial. The real
  stage is `not run`.
- **The mobile demo app.** `not run`; out of round 1, the Python loop is the reference.
- **M5, the event API.** Not started, out of round 1.

## Open questions

- The minimum phone we support.
- iOS audio session rules (always-on listening, sharing the mic with the app's own recorder).
- Whether one small model can do both the decision and simple short answers.
- The licences of future models and datasets. Round 1 is closed in
  [THIRD_PARTY.md](THIRD_PARTY.md); the pre-trained wake word weights stay
  non-commercial and are not used.

## Prior art

- Server-side open voice pipelines. Several open projects put speech-to-speech
  behind a realtime server and keep the audio stream there, the opposite of
  this kit.
- Local and cloud models working together. Hybrid voice agents already route a
  turn to a cloud model when the local one is unsure, some of them as
  commercial products.
- Small models with decision heads. People have already built models that
  return calibrated probabilities over typed options instead of free text;
  this kit wants one small enough to run on a phone.
- On-device speech. Open runtimes already expose on-device speech to mobile
  wrappers.

## License

[Apache 2.0](LICENSE).
