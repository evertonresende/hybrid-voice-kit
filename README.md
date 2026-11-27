# hybrid-voice-kit

> **Status: idea.** No code yet. This file says what the project is, why it exists, and how we will know it works.

**Voice on the phone, brain on the server.** An open source kit for apps that want to talk with people by voice without paying a realtime speech API for every second of audio.

The phone does the listening and the speaking. The server only gets text. A small decision model on the phone picks what it can answer alone and what needs the big model on the server.

## The problem

Realtime voice APIs (OpenAI Realtime, ElevenLabs Conversational AI and similar) feel great, but they bill audio in both directions. For an assistant that is always one word away, inside a normal app, that cost grows with every minute people talk.

A cheaper pattern is what Alexa-style assistants do:
- a small wake word model listens on the device;
- the phone records only after the word;
- the server gets the words, not a live audio stream.

Our own pt-BR wake word trainer ([ptbr-wakeword-trainer](https://github.com/evertonresende/ptbr-wakeword-trainer)) showed that this part runs fine on a phone. This project extends the idea to the whole conversation loop.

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

The decision model follows the "System One" idea from [Jev](https://vercel.com/i/what-is-jev): a small model with a decision head that returns calibrated probabilities over typed options instead of free text. People have already built Jev-like models on top of Qwen (see Prior art). We want a version small enough to run on a phone, for app intents.

## What makes it different

- **Mobile first.** Most open voice stacks run on a server, a desktop or a Raspberry Pi. This kit runs the voice side on Android and iOS.
- **Python first.** Training, the server, the reference pipeline and all benchmarks are Python. The phone layer stays as thin as possible: it runs exported models (TFLite / ONNX) and follows the Python reference, checked against it by tests.
- **Portuguese first.** Wake word, speech to text and voices are tested in Brazilian Portuguese before anything else.
- **Cost by design.** Audio stays on the phone, and only text reaches the server. Some turns never reach the server at all.
- **Honest numbers.** Every model ships with what it was measured on, including where it fails.

## Building blocks (to evaluate)

| Part | First candidates | Notes |
|---|---|---|
| Wake word | [ptbr-wakeword-trainer](https://github.com/evertonresende/ptbr-wakeword-trainer) (openWakeWord, Python) | trained on synthetic voices; needs real recordings |
| Voice activity | Silero VAD | small and well known |
| Speech to text | sherpa-onnx streaming models, Whisper variants | pt-BR quality on phone CPUs is the big unknown |
| Decision model | Qwen 0.5B–1.5B with a decision head, distilled from a large LLM | the core research piece |
| Text to speech | Kokoro, Piper-style voices, sherpa-onnx TTS | pt-BR voice quality and licence |
| Mobile runtime | TFLite / ONNX Runtime / sherpa-onnx (native or React Native wrappers) | one runtime if possible; logic mirrors the Python reference |
| Server | Python (FastAPI) in front of any OpenAI-compatible text API | no audio |

## Milestones

- **M0** This document.
- **M1** Publish the pt-BR wake word trainer (its own repo, Apache 2.0, Python).
- **M2** Benchmark speech to text and text to speech in pt-BR on two real phones (one recent, one 4–5 years old): accuracy, latency, battery, heat.
- **M3** Decision model v0: dataset of app utterances (synthetic + real), distillation from a large LLM, calibration, and a "send to server" threshold.
- **M4** Python reference pipeline running the full loop on a laptop (same models as the phone), then a thin mobile demo app that matches it.
- **M5** An event API shaped like the OpenAI Realtime API (session, input audio, response deltas), so apps can switch with small changes.

## How we will know it works

- Cost per minute of conversation, compared with a realtime speech API.
- End-to-end latency (end of speech → first sound of the answer), p50 and p95.
- Share of turns solved on the phone without the server.
- Decision model accuracy and calibration (when it says 90%, is it right about 90% of the time?).
- Battery use per hour with the wake word on.

## Open questions

- Licences of base models and datasets (some speech datasets are non-commercial).
- The minimum phone we support.
- iOS audio session rules (always-on listening, sharing the mic with the app's own recorder).
- Whether one small model can do both the decision and simple short answers.

## Prior art

- Server-side open voice pipelines:
  - [Hugging Face speech-to-speech](https://raw.githubusercontent.com/huggingface/speech-to-speech/main/README.md) (OpenAI-Realtime-compatible server);
  - [Pipecat](https://docs.pipecat.ai/api-reference/server/services/s2s/sophon-realtime.md);
  - [LiveKit Agents](https://docs.livekit.io/agents/v1/integrations/openai).
- Local + cloud models working together:
  - [Minions (Stanford Hazy Research)](https://hazyresearch.stanford.edu/blog/2025-02-24-minions);
  - [Picovoice "escalation" hybrid mode](https://picovoice.ai/guide/voice-agents/on-device-voice-agents/) (commercial).
- Jev and Jev-like decision models on Qwen:
  - [what is Jev](https://vercel.com/i/what-is-jev);
  - [kev](https://github.com/jaredpalmer/kev), [PostHog/jeeves](https://github.com/PostHog/jeeves), [litjev](https://github.com/zhengxuyu/litjev), [mini-jev](https://github.com/abirshhishirroy/mini-jev).
- On-device speech: [sherpa-onnx for React Native](https://github.com/XDcobra/react-native-sherpa-onnx).

## License

[Apache 2.0](LICENSE).
