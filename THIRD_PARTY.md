# Third-party licences (round 1)

Checked on 2026-11-28 against the source links below. No model, voice or dataset
was downloaded for this check: the sizes come from the repository file metadata.

The T24 audit of 2026-11-29 moved the openWakeWord and TFLite Runtime rows to
*Runtimes and phonemizers*, named every ONNX Runtime user, made the GPL rows say
they serve only the measurement runs, and added the rows dated that day. No
model, voice or dataset was downloaded for it either.

Rule: non-commercial, research-only or unclear is not used. Copyleft is marked
⚠️, with a note on whether it would ship on the phone.

Legend: ✅ commercial use allowed, with attribution where the licence requires
it · ⚠️ copyleft, with a note on whether it would ship on the phone · ❌ not
used.

## Backend ids

These are the short ids that T06, T07 and T22 use in their registries.

| Id | Kind | What |
|---|---|---|
| `whisper-small-ct2` | STT | Whisper small, CTranslate2 build |
| `parakeet-v3-int8` | STT | Parakeet TDT 0.6B v3, sherpa-onnx int8 build |
| `whisper-small-int8` | STT | Whisper small, sherpa-onnx int8 build (the phone path of a Whisper model) |
| `kokoro-pt-pf_dora` | TTS | Kokoro voice `pf_dora` (pt-BR, female) |
| `kokoro-pt-pm_alex` | TTS | Kokoro voice `pm_alex` (pt-BR, male) |
| `piper-pt-faber` | TTS | Piper voice `pt_BR-faber-medium` (male) |
| `piper-pt-cadu` | TTS | Piper voice `pt_BR-cadu-medium` (male) |
| `whisper-large-v3` | Reference ASR | Score phase of the TTS benchmark only, on the GPU |
| `silero-vad` | VAD | Voice activity detection |
| `qwen2.5-0.5b-instruct` | Decision backbone | Frozen backbone for the decision head |

## Models, voices and datasets

| What | Used for | Licence | Commercial use | Source link | Exact version or revision | Date checked |
|---|---|---|---|---|---|---|
| Whisper small weights | STT `whisper-small-ct2` | MIT | ✅ | https://huggingface.co/Systran/faster-whisper-small | `536b0662742c02347bc0e980a01041f333bce120` | 2026-11-28 |
| Whisper upstream code and weights | Provenance of the CTranslate2 build | MIT | ✅ | https://github.com/openai/whisper | tag `v20250625` (`31243bad24cc746f07d4c8bfdd2d974872cb1803`), MIT `LICENSE` | 2026-11-28 |
| Parakeet TDT 0.6B v3, sherpa-onnx int8 export | STT `parakeet-v3-int8` | CC BY 4.0 | ✅ attribution required | https://huggingface.co/csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8 | `ed5d745623472f97cfc2e6c2916ee248798fc5a8` | 2026-11-28 |
| Parakeet TDT 0.6B v3 upstream | Provenance of the int8 export | CC BY 4.0 | ✅ attribution required | https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3 | `541d1f99c6b0c3cd0b11a95167540bb8edefd82b` | 2026-11-28 |
| Whisper small, sherpa-onnx int8 export | STT `whisper-small-int8` | MIT, from the upstream Whisper small weights; the export repo has no licence file of its own (no `license` in its `cardData`, `README.md` 404 at that revision) | ✅ (owner, 2026-11-28: `whisper ok`) | https://huggingface.co/csukuangfj/sherpa-onnx-whisper-small | `8f3c18b358db4d1f2fc1eae49d75cd20989e4309` | 2026-11-28 |
| Kokoro-82M v1.0 weights | TTS `kokoro-pt-pf_dora`, `kokoro-pt-pm_alex` | Apache-2.0 | ✅ | https://huggingface.co/hexgrad/Kokoro-82M | `f3ff3571791e39611d31c381e3a41a3af07b4987` | 2026-11-28 |
| Kokoro v1.0 ONNX bundle | TTS runtime files: `kokoro-v1.0.onnx` + `voices-v1.0.bin` | Apache-2.0 (conversion of the Kokoro-82M weights) | ✅ | https://github.com/thewh1teagle/kokoro-onnx/releases/tag/model-files-v1.1 | tag `model-files-v1.1` | 2026-11-28 |
| Kokoro voice `pf_dora` | TTS `kokoro-pt-pf_dora` | Apache-2.0 | ✅ | https://huggingface.co/hexgrad/Kokoro-82M/blob/main/voices/pf_dora.pt | `f3ff3571791e39611d31c381e3a41a3af07b4987` | 2026-11-28 |
| Kokoro voice `pm_alex` | TTS `kokoro-pt-pm_alex` | Apache-2.0 | ✅ | https://huggingface.co/hexgrad/Kokoro-82M/blob/main/voices/pm_alex.pt | `f3ff3571791e39611d31c381e3a41a3af07b4987` | 2026-11-28 |
| Piper voice `pt_BR-faber-medium` | TTS `piper-pt-faber` | Piper voice repo MIT; dataset CC0; base voice from Hi-Fi TTS (CC BY 4.0) | ✅ attribution required for the Hi-Fi TTS base | https://huggingface.co/rhasspy/piper-voices/blob/main/pt/pt_BR/faber/medium/MODEL_CARD | `5ec43b186ef915a195d3ddbcfd9916e76c503c3f` | 2026-11-28 |
| Piper voice `pt_BR-cadu-medium` | TTS `piper-pt-cadu` | Piper voice repo MIT; dataset CC0; base voice `rdh` (CC0) | ✅ | https://huggingface.co/rhasspy/piper-voices/blob/main/pt/pt_BR/cadu/medium/MODEL_CARD | `5ec43b186ef915a195d3ddbcfd9916e76c503c3f` | 2026-11-28 |
| Whisper large-v3 weights | Reference ASR `whisper-large-v3` (GPU, score phase only) | Apache-2.0 on the model card; upstream repository MIT | ✅ | https://huggingface.co/openai/whisper-large-v3 | `06f233fe06e710322aca913c1bc4249a0d71fce1` | 2026-11-28 |
| Qwen2.5-0.5B-Instruct weights | Decision backbone `qwen2.5-0.5b-instruct` | Apache-2.0 | ✅ | https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct | `7ae557604adf67be50417f59c2c2f167def9a775` | 2026-11-28 |
| Silero VAD | VAD `silero-vad` | MIT | ✅ | https://github.com/snakers4/silero-vad | 6.3 (PyPI) | 2026-11-28 |
| FLEURS `pt_br` | Benchmark dataset | CC BY 4.0 | ✅ attribution required | https://huggingface.co/datasets/google/fleurs | `70bb2e84b976b7e960aa89f1c648e09c59f894dd` | 2026-11-28 |

Training data, where the source states it:

- Kokoro v1.0 is trained only on permissive or non-copyrighted audio (public
  domain, Apache/MIT, or synthetic audio from closed providers). The card lists
  the CC BY audio it used: Koniwa `tnc` (CC BY 3.0) and SIWIS (CC BY 4.0).
- The Piper `faber` voice is fine-tuned from a Hi-Fi TTS voice (CC BY 4.0). The
  `cadu` voice is fine-tuned from the `rdh` voice, whose dataset is CC0.
- Parakeet v3 is trained on NVIDIA Granary and `nemo/asr-set-3.0`; the card says
  its Portuguese training audio is European Portuguese, and the released weights
  are marked CC BY 4.0.
- Whisper and Qwen publish the weights under permissive licences; the exact
  training-data licences are not restated on those cards.

## Runtimes and phonemizers

| What | Used for | Licence | Commercial use | Source link | Exact version or revision | Date checked |
|---|---|---|---|---|---|---|
| sherpa-onnx | STT `parakeet-v3-int8`, STT `whisper-small-int8`; on-device runtime | Apache-2.0 | ✅ | https://github.com/k2-fsa/sherpa-onnx | 2.0.3 (PyPI) | 2026-11-28 |
| ONNX Runtime | sherpa-onnx (`parakeet-v3-int8`, `whisper-small-int8`), kokoro-onnx, Piper, Silero VAD, and the openWakeWord ONNX path of the `wake` extra | MIT | ✅ | https://pypi.org/project/onnxruntime/1.32.0/ and https://pypi.org/project/sherpa-onnx-core/2.0.3/ | 1.32.0 (PyPI `onnxruntime`); 1.28.2 in `sherpa_onnx/lib/libonnxruntime.so` of the Linux x86_64 `sherpa-onnx-core` 2.0.3 wheel (`sherpa_onnx_core-2.0.3-py3-none-manylinux2014_x86_64.whl`), which the CPython 3.13 extension of the Linux x86_64 `sherpa-onnx` 2.0.3 wheel (`sherpa_onnx-2.0.3-cp313-cp313-manylinux2014_x86_64.manylinux_2_17_x86_64.whl`) requires as `VERS_1.28.2`; 1.28.2 for `onnxruntime-android`, which `build-android-arm64-v8a.sh` downloads for an own phone build | 2026-11-28 |
| openWakeWord | Wake word runtime of T21 (`pipeline/wake_vad.py`); its ONNX path runs through ONNX Runtime | Apache-2.0 | ✅ for the code; its pre-trained weights are ❌, see the note below | https://github.com/dscripka/openWakeWord | 0.6.0 (PyPI) | 2026-11-28 |
| TFLite Runtime | Not used: openWakeWord's default runtime | Apache-2.0 | ✅ (not used: no wheel past CPython 3.11 while Colab is 3.13, so T21 feeds the ONNX build through ONNX Runtime) | https://pypi.org/project/tflite-runtime/ | 2.14.0 (PyPI; the newest wheel is `cp311`) | 2026-11-28 |
| huggingface_hub | Decision backbone download (`snapshot_download`) in `colab/m4_run.sh`; installed with `transformers` and the benchmark extras | Apache-2.0 | ✅ | https://pypi.org/project/huggingface-hub/1.33.0/ | 1.33.0 (PyPI; the version the T23b run recorded) | 2026-11-29 |
| CTranslate2 | STT `whisper-small-ct2` | MIT | ✅ | https://github.com/OpenNMT/CTranslate2 | 4.9.1 (PyPI) | 2026-11-28 |
| faster-whisper | STT `whisper-small-ct2` | MIT | ✅ | https://github.com/SYSTRAN/faster-whisper | 1.2.1 (PyPI) | 2026-11-28 |
| PyAV | Audio decoding inside faster-whisper; installed and imported by STT `whisper-small-ct2`, not called after F-04 (Colab only) | BSD-3-Clause wrapper, bundling FFmpeg (LGPL-3.0-or-later build) and x264 and x265 (GPL-2.0-or-later upstream; the wheel states none) | ⚠️ copyleft via the bundled x264 and x265 | https://github.com/PyAV-Org/PyAV | 19.0.2 (PyPI) | 2026-11-29 |
| transformers | Decision backbone, reference ASR | Apache-2.0 | ✅ | https://github.com/huggingface/transformers | 5.24.1 (PyPI) | 2026-11-28 |
| tokenizers | Tokenization inside `transformers`, for the decision backbone and the reference ASR | Apache-2.0 | ✅ | https://github.com/huggingface/tokenizers | 0.23.3 (observed in the first T08b attempt, 2026-11-28; not pinned by `pyproject.toml`) | 2026-11-29 |
| safetensors | Weight loading inside `transformers` | Apache-2.0 | ✅ | https://github.com/huggingface/safetensors | 0.8.0 (observed in the first T08b attempt, 2026-11-28; not pinned by `pyproject.toml`) | 2026-11-29 |
| protobuf | Serialization inside `onnxruntime`; a `transformers` optional extra | BSD-3-Clause | ✅ | https://github.com/protocolbuffers/protobuf | 6.33.6 (in the Colab image of the first T08b attempt, 2026-11-28; not pinned by `pyproject.toml`) | 2026-11-29 |
| PyTorch | Decision backbone, reference ASR | BSD-3-Clause | ✅ | https://github.com/pytorch/pytorch | 2.15.0 (PyPI) | 2026-11-28 |
| kokoro-onnx | TTS `kokoro-pt-pf_dora`, `kokoro-pt-pm_alex` | MIT | ✅ | https://github.com/thewh1teagle/kokoro-onnx | 0.6.1 (PyPI) | 2026-11-28 |
| misaki | Not used: Kokoro G2P alternative | Apache-2.0 | ✅ (not used: requires Python < 3.13) | https://github.com/hexgrad/misaki | 0.9.4 (PyPI) | 2026-11-28 |
| kokoro | Kokoro PyTorch runtime | Apache-2.0 | ✅ (not used: requires Python < 3.13) | https://github.com/hexgrad/kokoro | 0.9.4 (PyPI) | 2026-11-28 |
| piper-tts | TTS `piper-pt-faber`, `piper-pt-cadu` | GPL-3.0-or-later | ⚠️ copyleft; measurement runs only (the T09 benchmark and the T23 measurement), never shipped | https://github.com/OHF-Voice/piper1-gpl | 1.8.0 (PyPI) | 2026-11-28 |
| pathvalidate | Filename validation inside `piper-tts` (Colab only) | MIT | ✅ | https://github.com/thombashi/pathvalidate | 3.3.1 (pip, first T08b attempt; not pinned by `pyproject.toml`) | 2026-11-29 |
| espeak-ng | Phonemizer for Kokoro and Piper | GPL-3.0-or-later | ⚠️ copyleft; measurement runs only (the T09 benchmark and the T23 measurement), never shipped | https://github.com/espeak-ng/espeak-ng | 1.52.0 | 2026-11-28 |
| phonemizer | Kokoro G2P inside `kokoro-onnx` (Colab only) | GPL-3.0-or-later | ⚠️ copyleft; measurement runs only (the T09 benchmark and the T23 measurement), never shipped | https://github.com/bootphon/phonemizer | 3.6.0 (PyPI) | 2026-11-28 |
| dlinfo | Shared-library loading inside `phonemizer` (Colab only) | MIT | ✅ | https://github.com/fphammerle/python-dlinfo | 2.0.0 (pip, first T08b attempt; not pinned by `pyproject.toml`) | 2026-11-29 |
| espeakng-loader | espeak-ng 1.52.0 library and data used by `phonemizer` (Colab only) | MIT wrapper, bundling espeak-ng 1.52.0 (GPL-3.0-or-later) | ⚠️ copyleft via the bundled espeak-ng; measurement runs only (the T09 benchmark and the T23 measurement), never shipped | https://github.com/thewh1teagle/espeakng-loader | 0.2.4 (PyPI) | 2026-11-28 |
| numpy | Package dependency | BSD-3-Clause | ✅ | https://github.com/numpy/numpy | 2.5.5 (local `.venv`) | 2026-11-28 |
| pytest | Tests | MIT | ✅ | https://github.com/pytest-dev/pytest | 9.2.0 (local `.venv`) | 2026-11-28 |
| ruff | Lint | MIT | ✅ | https://github.com/astral-sh/ruff | 0.17.6 (local `.venv`) | 2026-11-28 |
| setuptools | Build backend of `pyproject.toml` (`[build-system].requires`); not imported at runtime | MIT | ✅ | https://github.com/pypa/setuptools | `>= 77` (build requirement of `pyproject.toml`; no version observed) | 2026-11-29 |
| CPython | Interpreter | PSF-2.0 | ✅ | https://github.com/python/cpython | 3.11 to 3.13 | 2026-11-28 |

## Host tools for the phone measurement

These are used on the owner's machine and phone to run
[`docs/PHONE_PROTOCOL.md`](./docs/PHONE_PROTOCOL.md). They are not dependencies
of the package and are not shipped in this repository.

| What | Used for | Licence | Commercial use | Source link | Exact version or revision | Date checked |
|---|---|---|---|---|---|---|
| adb (Android Debug Bridge) | Pushing `sherpa-onnx-offline`, `lib*.so`, the model and the wav sample to the Android phone, and running the binary from `adb shell` | Apache-2.0 (AOSP `NOTICE`) | ✅ | https://android.googlesource.com/platform/packages/modules/adb/+/refs/heads/main/NOTICE | source at `main`; released as part of Platform-Tools 37.0.3 | 2026-11-28 |
| Android SDK Platform-Tools | The downloadable package that carries `adb` | The `adb` source is Apache-2.0; the downloadable package is offered under the Android SDK License Agreement | ✅ (local tool; not redistributed) | https://developer.android.com/tools/releases/platform-tools | 37.0.3 (November 2026) | 2026-11-28 |
| Android NDK | Cross-compiling `sherpa-onnx-offline` for `arm64-v8a`; `build-android-arm64-v8a.sh` exits 1 unless `ANDROID_NDK` points at an installed NDK | Android NDK License Agreement (the bundled toolchain components keep their own licences) | ✅ for building apps under the NDK terms; not redistributed as a whole | https://developer.android.com/ndk/downloads | not pinned; the script's fallbacks name r22.1.7171670 and r27.0.11718014 | 2026-11-28 |
| CMake | Build system for that compile; the runtime's top-level `CMakeLists.txt` at `2.0.3` requires CMake ≥ 3.15 | BSD-3-Clause (Kitware) | ✅ | https://github.com/Kitware/CMake | ≥ 3.15 required; no version pinned for the run | 2026-11-28 |
| Xcode and the Apple SDKs | Building the future minimal offline runner for the iOS phone (a Swift Package app); **not run**, the runner does not exist yet | Apple-proprietary (`Xcode and Apple SDKs Agreement`, `Apple Developer Program License Agreement`) | ✅ for building and distributing apps under Apple's terms; not redistributable | https://www.apple.com/legal/sla/docs/xcode.pdf | not pinned; the Swift Package at `2.0.3` declares `swift-tools-version: 5.9`, so Xcode 15 or newer with Swift 5.9, and its platforms are iOS 15.0 / macOS 10.15 | 2026-11-28 |

## Notes

- **Phone shipping and copyleft.** `piper-tts`, `phonemizer` and `espeak-ng` are
  GPL; `espeakng-loader` is MIT but bundles the espeak-ng library and data, so it
  carries the same condition. They are used to produce benchmark audio and to
  phonemize on the Colab machine; they are not linked into the phone app. A
  proprietary app must not bundle them. On the phone, prefer sherpa-onnx
  (Apache-2.0) and a permissive pt-BR G2P, or accept the GPL terms for the whole
  app.
- **Kokoro on the phone.** The sherpa-onnx Kokoro v1.0 page says that build only
  wires English and Chinese, so pt-BR phonemization there is not supported out
  of the box. The Python benchmark uses `kokoro-onnx` and its
  `Tokenizer.phonemize(text, lang="pt-br")`, which calls `phonemizer.phonemize`
  over the espeak-ng library bundled by `espeakng-loader`; `misaki` is not
  involved. The ONNX graph itself is a normal ONNX Runtime model, so the same
  file can run on a phone CPU with an existing mobile runtime; only the weights,
  ONNX Runtime and a permissive G2P would ship there.
- **`kokoro` vs `kokoro-onnx`.** Both `kokoro` 0.9.4 and `misaki` 0.9.4 declare
  `requires-python < 3.13`; the Colab runtime uses 3.13, so neither is used.
  `kokoro-onnx` supports 3.10–3.13 and is the pinned benchmark runtime. Its
  mandatory dependencies are `phonemizer` and `espeakng-loader`, so the GPL
  condition above applies to the benchmark machine.
- **Parakeet scope.** v3 is multilingual and lists `pt`. The card's Portuguese
  benchmark is FLEURS `pt_br` (4.76% WER), and its Note 2 says the training data
  uses European Portuguese while most benchmarks use Brazilian Portuguese. The
  published number is therefore Brazilian audio scored by a model trained on
  European Portuguese, and int8 pt-BR quality on our sample is not established;
  T08 measures it and the result stands as measured.
- **ONNX Runtime source link.** The GitHub repository returned HTTP 404 on
  2026-11-28, so the row links to the PyPI 1.32.0 page, which states the MIT
  licence.
- **Whisper small int8 export.** `csukuangfj/sherpa-onnx-whisper-small` is an
  ONNX int8 export of the Whisper small weights, so the licence of the weights
  is the upstream MIT one. The export repo itself declares nothing: its
  `cardData` has no `license` key and its `README.md` is absent at the pinned
  revision, which is why the owner had to make the call. The owner accepted it
  on 2026-11-28 (`whisper ok`). The fp32 files of the same repo are not used.
- **Whisper large-v3 licence wording.** The plan said MIT; the Hugging Face
  model card says Apache-2.0, while the upstream repository is MIT. Both are
  permissive, so this does not change the decision.
- **Wake word.** The runtime is covered, the weights are not. `openwakeword`
  0.6.0 is Apache-2.0 and is what T21 feeds blocks through. Its README states
  that every pre-trained model it ships is CC BY-NC-SA 4.0, because the
  training data includes datasets with unknown or restrictive terms; that holds
  for the six pre-trained heads and for both shared feature models. So the
  module of T21 takes the three files by path and downloads none, and no weight
  is confirmed here. Which files T23 uses is the owner decision D2: option 1
  means a private, measuring-only file set, and T24 then adds its ⚠️ row; option
  2 means the stub wake word and a `not run` stage. T21 itself adds nothing to
  the repo beyond the Apache-2.0 runtime.
- **Not used.** The Piper `pt_BR-edresson-low` voice is an available alternate
  (dataset CC BY 4.0) but is not in the registry: the four voices above already
  cover two engines.
