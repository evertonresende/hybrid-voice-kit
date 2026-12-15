# Third-party licences (round 1)

Checked on 2026-11-28 against the source links below. No model, voice or dataset
was downloaded for this check: the sizes come from the repository file metadata.

The T24 audit of 2026-11-29 moved the openWakeWord and TFLite Runtime rows to
*Runtimes and phonemizers*, named every ONNX Runtime user, made the GPL rows say
they serve only the measurement runs, and added the rows dated that day. No
model, voice or dataset was downloaded for it either.

Round 3 of T24 fixed the boundary of this file, from metadata read on
2026-11-29. Every distribution of the committed manifest
[`benchmarks/results/installed.json`](benchmarks/results/installed.json) has a
row, with each version a record observed and the licence its wheel metadata
declares, quoted as declared. Every pinned download has a row in *Models,
voices and datasets*, and every CI action has one in *CI actions*.
`tests/test_third_party.py` checks all three. The boundary is written in
"Round 3 of T24" of [`docs/PLAN.md`](docs/PLAN.md). No model, voice or dataset
was downloaded for it.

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
| `kokoro-pt-pf_dora-direct` | TTS | Kokoro voice `pf_dora` (pt-BR, female) via direct ONNX Runtime and own Apache-2.0 pt-BR G2P |
| `kokoro-pt-pm_alex-direct` | TTS | Kokoro voice `pm_alex` (pt-BR, male) via direct ONNX Runtime and own Apache-2.0 pt-BR G2P |
| `piper-pt-faber` | TTS | Piper voice `pt_BR-faber-medium` (male) |
| `piper-pt-cadu` | TTS | Piper voice `pt_BR-cadu-medium` (male) |
| `piper-pt-cadu-direct` | TTS | Piper voice `pt_BR-cadu-medium` (male) via direct ONNX Runtime and own Apache-2.0 pt-BR G2P |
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
| Silero VAD | VAD `silero-vad` | MIT (`MIT License` in the wheel metadata) | ✅ | https://github.com/snakers4/silero-vad | 6.3 (PyPI) | 2026-11-28 |
| FLEURS `pt_br` | Benchmark dataset | CC BY 4.0 | ✅ attribution required | https://huggingface.co/datasets/google/fleurs | `70bb2e84b976b7e960aa89f1c648e09c59f894dd` | 2026-11-28 |
| openWakeWord feature model (melspec) | Wake word v2 `melspec`: `melspectrogram.onnx`; SHA-256 `ba2b0e0f8b7b875369a2c89cb13360ff53bac436f2895cced9f479fa65eb176f` | No licence file of its own; the upstream README states every pre-trained model it ships, this shared feature model included, is CC BY-NC-SA 4.0 | ⚠️ measuring only, not shipped (owner, 2026-12-01, D-W1) | https://github.com/dscripka/openWakeWord | tag `v0.5.1` | 2026-12-14 |
| openWakeWord feature model (embedding) | Wake word v2 `embedding`: `embedding_model.onnx`; SHA-256 `70d164290c1d095d1d4ee149bc5e00543250a7316b59f31d056cff7bd3075c1f` | No licence file of its own; the upstream README states every pre-trained model it ships, this shared feature model included, is CC BY-NC-SA 4.0 | ⚠️ measuring only, not shipped (owner, 2026-12-01, D-W1) | https://github.com/dscripka/openWakeWord | tag `v0.5.1` | 2026-12-14 |
| Wake word v2 head (`artifacts/wake_v2/head.onnx`) | Real wake word stage (`--wake real`) for phrase `Jabuti`; 213,889-parameter MLP head trained for M1 | Trained on commercial-use sources: Kokoro-82M voices (Apache-2.0), Piper `pt_BR-faber-medium` (dataset CC0, Hi-Fi TTS base CC BY 4.0) and `pt_BR-cadu-medium` (dataset CC0, `rdh` base CC0) synthesized via Piper/`espeak-ng` (GPL-3.0, build tool only, not shipped), FLEURS `pt_br` (CC BY 4.0), Multilingual LibriSpeech Portuguese (CC BY 4.0), and LibriSpeech `dev-clean` (CC BY 4.0); input features computed with the two openWakeWord `v0.5.1` feature models above (upstream README: CC BY-NC-SA 4.0; owner decision D-W1) | ⚠️ measuring only, not shipped (D-W1) | — (committed in `artifacts/wake_v2/head.onnx`) | SHA-256 `e8f8617353694b9b00bcf00a04b4d44ba53c45e7d0e3013c033cc4a078e3809d` (856,923 B) | 2026-12-14 |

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
| sherpa-onnx | STT `parakeet-v3-int8`, STT `whisper-small-int8`; on-device runtime | Apache-2.0 (`Apache licensed, as found in the LICENSE file` in the wheel metadata) | ✅ | https://github.com/k2-fsa/sherpa-onnx | 2.0.3 (PyPI) | 2026-11-28 |
| ONNX Runtime | sherpa-onnx (`parakeet-v3-int8`, `whisper-small-int8`), kokoro-onnx, Piper, Silero VAD, the openWakeWord ONNX path of the `wake` extra, and the direct ONNX TTS voices of the `tts-commercial` extra | MIT (`MIT License` in the wheel metadata) | ✅ | https://pypi.org/project/onnxruntime/1.32.0/ and https://pypi.org/project/sherpa-onnx-core/2.0.3/ | 1.32.0 (PyPI `onnxruntime`); 1.28.2 in `sherpa_onnx/lib/libonnxruntime.so` of the Linux x86_64 `sherpa-onnx-core` 2.0.3 wheel (`sherpa_onnx_core-2.0.3-py3-none-manylinux2014_x86_64.whl`), which the CPython 3.13 extension of the Linux x86_64 `sherpa-onnx` 2.0.3 wheel (`sherpa_onnx-2.0.3-cp313-cp313-manylinux2014_x86_64.manylinux_2_17_x86_64.whl`) requires as `VERS_1.28.2`; 1.28.2 for `onnxruntime-android`, which `build-android-arm64-v8a.sh` downloads for an own phone build | 2026-11-28 |
| openWakeWord | Wake word runtime of T21 (`pipeline/wake_vad.py`) and of the wake word v2 (D-W1); its ONNX path runs through ONNX Runtime, with `scipy` and `scikit-learn` installed for it | Apache-2.0 (`Apache Software License` in the wheel metadata) | ✅ for the code; its six pre-trained heads are ❌; the two shared feature models are ⚠️ measuring only, not shipped (owner, 2026-12-01, D-W1) | https://github.com/dscripka/openWakeWord | 0.6.0 (PyPI); 0.6.0 (T32b) | 2026-12-14 |
| TFLite Runtime | Not used: openWakeWord's default runtime | Apache-2.0 | ✅ (not used: no wheel past CPython 3.11 while Colab is 3.13, so T21 feeds the ONNX build through ONNX Runtime) | https://pypi.org/project/tflite-runtime/ | 2.14.0 (PyPI; the newest wheel is `cp311`) | 2026-11-28 |
| pymicro-wakeword | Commercial wake word runtime of R2-A1 (`pipeline/wake_vad.py`, `wake-commercial` extra); loads INT8 `.tflite` models via bundled `libtensorflowlite_c` (TensorFlow `v2.17.1`) | Apache-2.0 (`Apache-2.0` in PyPI metadata and upstream `LICENSE`; bundled `libtensorflowlite_c` Apache-2.0) | ✅ | https://github.com/OHF-Voice/pymicro-wakeword | 2.5.0 (PyPI); `main@84d474726fff` | 2026-12-14 |
| pymicro-features | Audio frontend (TFLite Micro `MicroFrontend`) required by `pymicro-wakeword` (`wake-commercial` extra) | Apache-2.0 (TFLite Micro `frontend.cc`, `Apache` in PyPI metadata) and BSD-3-Clause (`kissfft` `kiss_fft.cc`) | ✅ | https://github.com/rhasspy/pymicro-features | 2.0.2 (PyPI); `main@96bd69cfad79` | 2026-12-14 |
| huggingface_hub | Decision backbone download (`snapshot_download`) in `colab/m4_run.sh`; installed with `transformers` and the benchmark extras | Apache-2.0 | ✅ | https://pypi.org/project/huggingface-hub/1.33.0/ | 1.33.0 (PyPI; the version the T23b run recorded) | 2026-11-29 |
| CTranslate2 | STT `whisper-small-ct2` | MIT | ✅ | https://github.com/OpenNMT/CTranslate2 | 4.9.1 (PyPI) | 2026-11-28 |
| faster-whisper | STT `whisper-small-ct2` | MIT | ✅ | https://github.com/SYSTRAN/faster-whisper | 1.2.1 (PyPI) | 2026-11-28 |
| PyAV | Audio decoding inside faster-whisper; installed and imported by STT `whisper-small-ct2`, not called after F-04 (Colab only) | BSD-3-Clause wrapper (`BSD-3-Clause` in the wheel metadata), bundling FFmpeg (LGPL-3.0-or-later build) and x264 and x265 (GPL-2.0-or-later upstream; the wheel states none) | ⚠️ copyleft via the bundled x264 and x265 | https://github.com/PyAV-Org/PyAV | 19.0.2 (PyPI); 19.1.0 (T32b) | 2026-12-14 |
| transformers | Decision backbone, reference ASR | Apache-2.0 (`Apache 2.0 License` in the wheel metadata) | ✅ | https://github.com/huggingface/transformers | 5.24.1 (PyPI) | 2026-11-28 |
| tokenizers | Tokenization inside `transformers`, for the decision backbone and the reference ASR | Apache-2.0 (`Apache Software License` in the wheel metadata) | ✅ | https://github.com/huggingface/tokenizers | 0.23.3 (observed in the first T08b attempt, 2026-11-28; not pinned by `pyproject.toml`) | 2026-11-29 |
| safetensors | Weight loading inside `transformers` | Apache-2.0 (`Apache Software License` in the wheel metadata) | ✅ | https://github.com/huggingface/safetensors | 0.8.0 (observed in the first T08b attempt, 2026-11-28; not pinned by `pyproject.toml`) | 2026-11-29 |
| protobuf | Serialization inside `onnxruntime`; a `transformers` optional extra | BSD-3-Clause (`3-Clause BSD License` in the wheel metadata) | ✅ | https://github.com/protocolbuffers/protobuf | 6.33.6 (in the Colab image of the first T08b attempt, 2026-11-28; not pinned by `pyproject.toml`) | 2026-11-29 |
| PyTorch | Decision backbone, reference ASR | BSD-3-Clause, the project `LICENSE`; the Linux x86_64 CPython 3.13 wheel declares `Apache-2.0 AND Apache-2.0 WITH LLVM-exception AND BSD-2-Clause AND BSD-3-Clause AND BSL-1.0 AND ISC AND MIT AND Zlib` | ✅ | https://github.com/pytorch/pytorch | 2.15.0 (PyPI) | 2026-11-28 |
| kokoro-onnx | TTS `kokoro-pt-pf_dora`, `kokoro-pt-pm_alex` | MIT (the wheel's `LICENSE` file; its metadata declares none) | ✅ | https://github.com/thewh1teagle/kokoro-onnx | 0.6.1 (PyPI) | 2026-11-28 |
| misaki | Not used: Kokoro G2P alternative | Apache-2.0 | ✅ (not used: requires Python < 3.13) | https://github.com/hexgrad/misaki | 0.9.4 (PyPI) | 2026-11-28 |
| kokoro | Kokoro PyTorch runtime | Apache-2.0 | ✅ (not used: requires Python < 3.13) | https://github.com/hexgrad/kokoro | 0.9.4 (PyPI) | 2026-11-28 |
| piper-tts | TTS `piper-pt-faber`, `piper-pt-cadu` | GPL-3.0-or-later | ⚠️ copyleft; measurement runs only (the T09 benchmark and the T23 measurement), never shipped | https://github.com/OHF-Voice/piper1-gpl | 1.8.0 (PyPI) | 2026-11-28 |
| pathvalidate | Filename validation inside `piper-tts` (Colab only) | MIT (`MIT License` in the wheel metadata) | ✅ | https://github.com/thombashi/pathvalidate | 3.3.1 (pip, first T08b attempt; not pinned by `pyproject.toml`) | 2026-11-29 |
| espeak-ng | Phonemizer for Kokoro and Piper | GPL-3.0-or-later | ⚠️ copyleft; measurement runs only (the T09 benchmark and the T23 measurement), never shipped | https://github.com/espeak-ng/espeak-ng | 1.52.0 | 2026-11-28 |
| phonemizer | Kokoro G2P inside `kokoro-onnx` (Colab only) | GPL-3.0-or-later (`GNU General Public License v3 or later (GPLv3+)` in the wheel metadata) | ⚠️ copyleft; measurement runs only (the T09 benchmark and the T23 measurement), never shipped | https://github.com/bootphon/phonemizer | 3.6.0 (PyPI) | 2026-11-28 |
| dlinfo | Shared-library loading inside `phonemizer` (Colab only) | MIT | ✅ | https://github.com/fphammerle/python-dlinfo | 2.0.0 (pip, first T08b attempt; not pinned by `pyproject.toml`) | 2026-11-29 |
| espeakng-loader | espeak-ng 1.52.0 library and data used by `phonemizer` (Colab only) | MIT wrapper (the repository licence, read with `gh api` on 2026-11-29; the wheel has no licence file and its metadata declares none), bundling espeak-ng 1.52.0 (GPL-3.0-or-later) | ⚠️ copyleft via the bundled espeak-ng; measurement runs only (the T09 benchmark and the T23 measurement), never shipped | https://github.com/thewh1teagle/espeakng-loader | 0.2.4 (PyPI) | 2026-11-28 |
| numpy | Package dependency | `BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0`, as the wheel metadata declares it | ✅ | https://github.com/numpy/numpy | 2.4.6 (T23b); 2.5.5 (local `.venv`) | 2026-11-28 |
| pytest | Tests | MIT | ✅ | https://github.com/pytest-dev/pytest | 9.2.0 (local `.venv`) | 2026-11-28 |
| ruff | Lint | MIT | ✅ | https://github.com/astral-sh/ruff | 0.17.6 (local `.venv`) | 2026-11-28 |
| setuptools | Build backend of `pyproject.toml` (`[build-system].requires`); not imported at runtime | MIT | ✅ | https://github.com/pypa/setuptools | 80.10.2 (T23b, required by `torch`); the build requirement of `pyproject.toml` is `>= 77` | 2026-11-29 |
| CPython | Interpreter | PSF-2.0 | ✅ | https://github.com/python/cpython | 3.11 to 3.13 | 2026-11-28 |

## Installed dependencies

Every distribution of `benchmarks/results/installed.json` that has no row above:
the rest of what `pip install -e '.[bench,train,pipeline]'` installed on Colab in
T23b, what `colab/m4_run.sh setup --wake real` installed on Colab in T32b, and
what `pip install -e '.[dev]'` installed in the local `.venv`. The Licence cell
quotes, in backticks, what the wheel metadata declares; when that is a
proprietary reference or nothing, it also names the licence file the wheel
carries.

| What | Used for | Licence | Commercial use | Source link | Exact version or revision | Date checked |
|---|---|---|---|---|---|---|
| `annotated-doc` | Required by `typer` (Colab only) | `MIT` | ✅ | https://pypi.org/project/annotated-doc/ | 0.0.5 (T23b); 0.0.7 (T32b) | 2026-12-14 |
| `annotated-types` | Required by `pydantic` (Colab only) | `MIT` | ✅ | https://pypi.org/project/annotated-types/ | 0.8.0 (T32b) | 2026-12-14 |
| `anyio` | Required by `httpx` (Colab only) | `MIT` | ✅ | https://pypi.org/project/anyio/ | 4.16.0 (T23b) | 2026-11-29 |
| `attrs` | Required by `phonemizer` (Colab only) | `MIT` | ✅ | https://pypi.org/project/attrs/ | 26.1.0 (T23b) | 2026-11-29 |
| `certifi` | Required by `httpx` and `requests` (Colab only) | `MPL-2.0` | ⚠️ weak copyleft (MPL-2.0, file by file); used unmodified on Colab only, never shipped | https://pypi.org/project/certifi/ | 2026.10.23 (T23b); 2026.11.20 (T32b) | 2026-12-14 |
| `charset-normalizer` | Required by `requests` (Colab only) | `MIT` | ✅ | https://pypi.org/project/charset-normalizer/ | 3.4.9 (T32b) | 2026-12-14 |
| `click` | Required by `huggingface-hub` (Colab only) | `BSD-3-Clause` | ✅ | https://pypi.org/project/click/ | 8.5.0 (T23b); 8.5.1 (T32b) | 2026-12-14 |
| `cloudpickle` | Required by `joblib` (Colab only) | `BSD-3-Clause` | ✅ | https://pypi.org/project/cloudpickle/ | 3.1.2 (T23b); 3.1.3 (T32b) | 2026-12-14 |
| `cuda-bindings` | Required by `torch` (Colab only) | `LicenseRef-NVIDIA-SOFTWARE-LICENSE`; the wheel's `LICENSE` is the NVIDIA Software License of CUDA Python | ✅ the wheel's licence file grants install and use; Colab GPU runtime only, never redistributed or shipped | https://pypi.org/project/cuda-bindings/ | 13.0.3 (T23b) | 2026-11-29 |
| `cuda-pathfinder` | Required by `cuda-bindings` (Colab only) | `Apache-2.0` | ✅ | https://pypi.org/project/cuda-pathfinder/ | 1.8.5 (T23b); 1.9.1 (T32b) | 2026-12-14 |
| `cuda-toolkit` | Required by `torch` (Colab only) | none declared; the wheel holds only `METADATA`, `WHEEL` and `RECORD` | ✅ no code of its own: it only requires the NVIDIA libraries of the rows below | https://pypi.org/project/cuda-toolkit/ | 13.2.2 (T23b) | 2026-11-29 |
| `filelock` | Required by `torch` (Colab only) | `MIT` | ✅ | https://pypi.org/project/filelock/ | 4.2.7 (T23b); 4.3.2 (T32b) | 2026-12-14 |
| `flatbuffers` | Required by `onnxruntime` (Colab only) | `Apache 2.0` | ✅ | https://pypi.org/project/flatbuffers/ | 25.12.19 (T23b) | 2026-11-29 |
| `fsspec` | Required by `torch` (Colab only) | `BSD-3-Clause` | ✅ | https://pypi.org/project/fsspec/ | 2025.12.0 (T23b); 2026.6.0 (T32b) | 2026-12-14 |
| `h11` | Required by `httpcore` (Colab only) | `MIT` | ✅ | https://pypi.org/project/h11/ | 0.16.0 (T23b) | 2026-11-29 |
| `hf-xet` | Required by `huggingface-hub` (Colab only) | `Apache-2.0` | ✅ | https://pypi.org/project/hf-xet/ | 1.8.0 (T23b) | 2026-11-29 |
| `httpcore` | Required by `httpx` (Colab only) | `BSD-3-Clause` | ✅ | https://pypi.org/project/httpcore/ | 1.0.9 (T23b) | 2026-11-29 |
| `httpx` | Required by `huggingface-hub` (Colab only) | `BSD-3-Clause` | ✅ | https://pypi.org/project/httpx/ | 0.28.1 (T23b); 0.29.0 (T32b) | 2026-12-14 |
| `idna` | Required by `httpx` and `requests` (Colab only) | `BSD-3-Clause` | ✅ | https://pypi.org/project/idna/ | 3.20 (T23b) | 2026-11-29 |
| `iniconfig` | Required by `pytest` (tests) | `MIT` | ✅ | https://pypi.org/project/iniconfig/ | 2.3.1 (local `.venv`) | 2026-11-29 |
| `jinja2` | Required by `torch` (Colab only) | `BSD License` | ✅ | https://pypi.org/project/jinja2/ | 3.1.6 (T23b) | 2026-11-29 |
| `joblib` | Required by `phonemizer` and `scikit-learn` (Colab only) | `BSD-3-Clause` | ✅ | https://pypi.org/project/joblib/ | 1.6.0 (T23b) | 2026-11-29 |
| `markdown-it-py` | Required by `rich` (Colab only) | `MIT License` | ✅ | https://pypi.org/project/markdown-it-py/ | 4.2.0 (T23b); 4.3.0 (T32b) | 2026-12-14 |
| `markupsafe` | Required by `jinja2` (Colab only) | `BSD-3-Clause` | ✅ | https://pypi.org/project/markupsafe/ | 3.0.4 (T23b) | 2026-11-29 |
| `mdurl` | Required by `markdown-it-py` (Colab only) | `MIT License` | ✅ | https://pypi.org/project/mdurl/ | 0.1.2 (T23b) | 2026-11-29 |
| `mpmath` | Required by `sympy` (Colab only) | `BSD` | ✅ | https://pypi.org/project/mpmath/ | 1.3.0 (T23b) | 2026-11-29 |
| `networkx` | Required by `torch` (Colab only) | `BSD-3-Clause` | ✅ | https://pypi.org/project/networkx/ | 3.7 (T23b) | 2026-11-29 |
| `nvidia-cublas` | Required by `cuda-toolkit` (Colab only) | `LicenseRef-NVIDIA-Proprietary`; the wheel's `License.txt` is NVIDIA's End User License Agreement, with the CUDA Toolkit supplement | ✅ the wheel's licence file grants install and use; Colab GPU runtime only, never redistributed or shipped | https://pypi.org/project/nvidia-cublas/ | 13.4.1.3 (T23b) | 2026-11-29 |
| `nvidia-cuda-cccl` | Required by `nvidia-nvshmem-cu13` (Colab only) | `LicenseRef-NVIDIA-Proprietary`; the wheel's `License.txt` is NVIDIA's End User License Agreement, with the CUDA Toolkit supplement | ✅ the wheel's licence file grants install and use; Colab GPU runtime only, never redistributed or shipped | https://pypi.org/project/nvidia-cuda-cccl/ | 13.0.85 (T23b) | 2026-11-29 |
| `nvidia-cuda-cupti` | Required by `cuda-toolkit` (Colab only) | `LicenseRef-NVIDIA-Proprietary`; the wheel's `License.txt` is NVIDIA's End User License Agreement, with the CUDA Toolkit supplement | ✅ the wheel's licence file grants install and use; Colab GPU runtime only, never redistributed or shipped | https://pypi.org/project/nvidia-cuda-cupti/ | 13.2.86 (T23b) | 2026-11-29 |
| `nvidia-cuda-nvrtc` | Required by `cuda-toolkit` (Colab only) | `LicenseRef-NVIDIA-Proprietary`; the wheel's `License.txt` is NVIDIA's End User License Agreement, with the CUDA Toolkit supplement | ✅ the wheel's licence file grants install and use; Colab GPU runtime only, never redistributed or shipped | https://pypi.org/project/nvidia-cuda-nvrtc/ | 13.2.86 (T23b) | 2026-11-29 |
| `nvidia-cuda-runtime` | Required by `cuda-toolkit` (Colab only) | `LicenseRef-NVIDIA-Proprietary`; the wheel's `License.txt` is NVIDIA's End User License Agreement, with the CUDA Toolkit supplement | ✅ the wheel's licence file grants install and use; Colab GPU runtime only, never redistributed or shipped | https://pypi.org/project/nvidia-cuda-runtime/ | 13.2.86 (T23b) | 2026-11-29 |
| `nvidia-cudnn-cu13` | Required by `torch` (Colab only) | `LicenseRef-NVIDIA-Proprietary`; the wheel's `License.txt` is the License Agreement for NVIDIA Software Development Kits | ✅ the wheel's licence file grants install and use; Colab GPU runtime only, never redistributed or shipped | https://pypi.org/project/nvidia-cudnn-cu13/ | 9.26.0.51 (T23b) | 2026-11-29 |
| `nvidia-cufft` | Required by `cuda-toolkit` (Colab only) | `LicenseRef-NVIDIA-Proprietary`; the wheel's `License.txt` is NVIDIA's End User License Agreement, with the CUDA Toolkit supplement | ✅ the wheel's licence file grants install and use; Colab GPU runtime only, never redistributed or shipped | https://pypi.org/project/nvidia-cufft/ | 12.2.0.57 (T23b) | 2026-11-29 |
| `nvidia-cufile` | Required by `cuda-toolkit` (Colab only) | `LicenseRef-NVIDIA-Proprietary`; the wheel's `License.txt` is NVIDIA's End User License Agreement, with the CUDA Toolkit supplement | ✅ the wheel's licence file grants install and use; Colab GPU runtime only, never redistributed or shipped | https://pypi.org/project/nvidia-cufile/ | 1.17.1.22 (T23b) | 2026-11-29 |
| `nvidia-cusolver` | Required by `cuda-toolkit` (Colab only) | `LicenseRef-NVIDIA-Proprietary`; the wheel's `License.txt` is NVIDIA's End User License Agreement, with the CUDA Toolkit supplement | ✅ the wheel's licence file grants install and use; Colab GPU runtime only, never redistributed or shipped | https://pypi.org/project/nvidia-cusolver/ | 12.2.0.11 (T23b) | 2026-11-29 |
| `nvidia-cusparse` | Required by `cuda-toolkit` (Colab only) | `LicenseRef-NVIDIA-Proprietary`; the wheel's `License.txt` is NVIDIA's End User License Agreement, with the CUDA Toolkit supplement | ✅ the wheel's licence file grants install and use; Colab GPU runtime only, never redistributed or shipped | https://pypi.org/project/nvidia-cusparse/ | 12.7.10.12 (T23b) | 2026-11-29 |
| `nvidia-cusparselt-cu13` | Required by `torch` (Colab only) | `NVIDIA Proprietary Software`; the wheel's `nvidia/cusparselt/LICENSE.txt` is the License Agreement for NVIDIA Software Development Kits | ✅ the wheel's licence file grants install and use; Colab GPU runtime only, never redistributed or shipped | https://pypi.org/project/nvidia-cusparselt-cu13/ | 0.8.1 (T23b) | 2026-11-29 |
| `nvidia-nccl-cu13` | Required by `torch` (Colab only) | `LicenseRef-NVIDIA-Proprietary`; the wheel's `License.txt` is the BSD-3-Clause text | ✅ the wheel's licence file grants install and use; Colab GPU runtime only, never redistributed or shipped | https://pypi.org/project/nvidia-nccl-cu13/ | 2.30.7 (T23b) | 2026-11-29 |
| `nvidia-nvjitlink` | Required by `cuda-toolkit` (Colab only) | `LicenseRef-NVIDIA-Proprietary`; the wheel's `License.txt` is NVIDIA's End User License Agreement, with the CUDA Toolkit supplement | ✅ the wheel's licence file grants install and use; Colab GPU runtime only, never redistributed or shipped | https://pypi.org/project/nvidia-nvjitlink/ | 13.4.92 (T23b); 13.5.37 (T32b) | 2026-12-14 |
| `nvidia-nvshmem-cu13` | Required by `torch` (Colab only) | `LicenseRef-NVIDIA-Proprietary`; the wheel's `License.txt` is NVIDIA's End User License Agreement, with the CUDA Toolkit supplement | ✅ the wheel's licence file grants install and use; Colab GPU runtime only, never redistributed or shipped | https://pypi.org/project/nvidia-nvshmem-cu13/ | 3.7.2 (T23b) | 2026-11-29 |
| `nvidia-nvtx` | Required by `cuda-toolkit` (Colab only) | `LicenseRef-NVIDIA-Proprietary`; the wheel's `License.txt` is the Apache-2.0 text | ✅ the wheel's licence file grants install and use; Colab GPU runtime only, never redistributed or shipped | https://pypi.org/project/nvidia-nvtx/ | 13.2.86 (T23b) | 2026-11-29 |
| `packaging` | Required by `onnxruntime` (Colab) and by `pytest` (tests) | `Apache-2.0 OR BSD-2-Clause` | ✅ | https://pypi.org/project/packaging/ | 26.3 (T23b); 26.4 (T32b); 26.4 (local `.venv`) | 2026-12-14 |
| `pip` | Installer that the Quick start, CI and the Colab scripts call | `MIT` | ✅ | https://pypi.org/project/pip/ | 26.2.2 (T23b); 24.0 (local `.venv`) | 2026-11-29 |
| `pluggy` | Required by `pytest` (tests) | `MIT` | ✅ | https://pypi.org/project/pluggy/ | 1.7.0 (local `.venv`) | 2026-11-29 |
| `pydantic` | Required by `typer` (Colab only) | `MIT` | ✅ | https://pypi.org/project/pydantic/ | 2.14.4 (T32b) | 2026-12-14 |
| `pydantic-core` | Required by `pydantic` (Colab only) | `MIT` | ✅ | https://pypi.org/project/pydantic-core/ | 2.50.5 (T32b) | 2026-12-14 |
| `pygments` | Required by `rich` (Colab) and by `pytest` (tests) | `BSD-2-Clause` | ✅ | https://pypi.org/project/pygments/ | 2.21.0 (T23b); 2.21.0 (local `.venv`) | 2026-11-29 |
| `pyyaml` | Required by `ctranslate2` (Colab only) | `MIT` | ✅ | https://pypi.org/project/pyyaml/ | 6.0.3 (T23b); 6.0.4 (T32b) | 2026-12-14 |
| `regex` | Required by `transformers` (Colab only) | `Apache-2.0 AND CNRI-Python` | ✅ | https://pypi.org/project/regex/ | 2025.11.3 (T23b) | 2026-11-29 |
| `requests` | Required by the `openwakeword` ONNX path (Colab only) | `Apache-2.0` | ✅ | https://pypi.org/project/requests/ | 2.34.2 (T32b) | 2026-12-14 |
| `rich` | Required by `typer` (Colab only) | `MIT` | ✅ | https://pypi.org/project/rich/ | 13.9.4 (T23b) | 2026-11-29 |
| `scikit-learn` | Required by the `openwakeword` ONNX path (Colab only) | `BSD License` | ✅ | https://pypi.org/project/scikit-learn/ | 1.6.1 (T32b) | 2026-12-14 |
| `scipy` | Required by the `openwakeword` ONNX path (Colab only) | `BSD License` | ✅ | https://pypi.org/project/scipy/ | 1.16.3 (T32b) | 2026-12-14 |
| `shellingham` | Required by `typer` (Colab only) | `ISC License` | ✅ | https://pypi.org/project/shellingham/ | 1.5.4 (T23b) | 2026-11-29 |
| `sherpa-onnx-core` | Required by `sherpa-onnx` (Colab only) | `Apache-2.0` | ✅ | https://pypi.org/project/sherpa-onnx-core/ | 2.0.3 (T23b) | 2026-11-29 |
| `sympy` | Required by `torch` (Colab only) | `BSD` | ✅ | https://pypi.org/project/sympy/ | 1.14.0 (T23b) | 2026-11-29 |
| `threadpoolctl` | Required by `scikit-learn` (Colab only) | `BSD-3-Clause` | ✅ | https://pypi.org/project/threadpoolctl/ | 3.8.0 (T32b) | 2026-12-14 |
| `tqdm` | Required by `faster-whisper` and the `openwakeword` ONNX path (Colab only) | `MPL-2.0 AND MIT` | ⚠️ weak copyleft (MPL-2.0, file by file); used unmodified on Colab only, never shipped | https://pypi.org/project/tqdm/ | 4.67.3 (T23b) | 2026-11-29 |
| `triton` | Required by `torch` (Colab only) | `MIT` | ✅ | https://pypi.org/project/triton/ | 3.9.0 (T23b) | 2026-11-29 |
| `typer` | Required by `transformers` (Colab only) | `MIT` | ✅ | https://pypi.org/project/typer/ | 0.27.3 (T23b); 0.29.3 (T32b) | 2026-12-14 |
| `typing-extensions` | Required by `torch` (Colab only) | `PSF-2.0` | ✅ | https://pypi.org/project/typing-extensions/ | 4.16.0 (T23b) | 2026-11-29 |
| `typing-inspection` | Required by `pydantic` (Colab only) | `MIT` | ✅ | https://pypi.org/project/typing-inspection/ | 0.4.5 (T32b) | 2026-12-14 |
| `urllib3` | Required by `requests` (Colab only) | `MIT` | ✅ | https://pypi.org/project/urllib3/ | 2.8.0 (T32b) | 2026-12-14 |

## Packages the code and the setup must name

Two places in the tree must state a distribution name exactly, because the name is
an argument of a command or a key of a dictionary:

- The `setup` step of `colab/m2_bench.sh`, `colab/m3_train.sh` and
  `colab/m4_run.sh` names three in a `pip uninstall -y` line, right after the extra
  replaces the image's `torch` (F-01). The comment above the line explains why: each
  is built against the image's own `torch`, `transformers` imports it when it is
  present, and no extra requires it (T24 R11-0, and this sweep). They are not
  dependencies and are not in the manifest, since `setup` removes them before any
  import.
- The import guard of `tests/test_bench_stt.py`, `tests/test_bench_tts.py`,
  `tests/test_fleurs.py`, `tests/test_pipeline_core.py`, `tests/test_pipeline_real.py`,
  `tests/test_train.py` and `tests/test_wake_vad.py` checks that importing the module
  loads none of a fixed tuple of module names. The last five rows below are the
  members of that tuple that have no other row; the guard must spell them as the
  import system does, so no generic description can replace them. None of the eight
  is a dependency of this package, and none is installed by any extra.

| What | Used for | Licence | Commercial use | Source link | Exact version or revision | Date checked |
|---|---|---|---|---|---|---|
| `torchaudio` | Not used: the image's build is compiled against the image's own `torch`, and `setup` uninstalls it after the extra replaces that `torch` (F-01) | `BSD-2-Clause`: the `LICENSE` file inside the wheel is the BSD 2-Clause License, the same file in the PyPI wheel and in the `+cu130` build; the wheel metadata names only the `License :: OSI Approved :: BSD License` classifier | ✅ (not used, and removed before any import) | https://pypi.org/project/torchaudio/2.11.0/ | `2.11.0+cu130` (the second T08b attempt, 2026-11-29, whose `setup` uninstalled it (the T08b Status of `docs/PLAN.md`)); not pinned by `pyproject.toml` | 2026-12-01 |
| `torchvision` | Not used: the image's build is compiled against the image's own `torch`, and `setup` uninstalls it after the extra replaces that `torch` (F-01) | `BSD-3-Clause`: the `LICENSE` file inside the wheel is the BSD 3-Clause License, the same file in the PyPI wheel and in the `+cu130` build; the wheel metadata declares `BSD` | ✅ (not used, and removed before any import) | https://pypi.org/project/torchvision/0.29.1/ | `0.29.1+cu130` (the second T08b attempt, 2026-11-29, whose `setup` uninstalled it (the T08b Status of `docs/PLAN.md`)); not pinned by `pyproject.toml` | 2026-12-01 |
| `torchao` | Not used: the image's build is compiled against the image's own `torch`, and `setup` uninstalls it after the extra replaces that `torch` (F-01) | `BSD-3-Clause`: the `LICENSE` file inside the wheel holds the three BSD clauses; the wheel metadata declares no licence | ✅ (not used, and removed before any import) | https://pypi.org/project/torchao/0.10.0/ | `0.10.0` (the second T08b attempt, 2026-11-29, whose `setup` uninstalled it (the T08b Status of `docs/PLAN.md`)); not pinned by `pyproject.toml` | 2026-12-01 |
| `datasets` | Import guard only: a name the tuple of the seven test files asserts is not imported; no extra installs it | `Apache-2.0`: the `LICENSE` file inside the wheel is the Apache License 2.0, and the wheel metadata declares `Apache 2.0` | ✅ (not used) | https://pypi.org/project/datasets/ | 5.2.0 (the newest release on PyPI on 2026-12-01); not pinned by `pyproject.toml` | 2026-12-01 |
| `librosa` | Import guard only: a name the tuple of the seven test files asserts is not imported; no extra installs it | `ISC`: the `LICENSE.md` file inside the wheel is the ISC License, and the wheel metadata declares `ISC` | ✅ (not used) | https://pypi.org/project/librosa/ | 1.0.1 (the newest release on PyPI on 2026-12-01); not pinned by `pyproject.toml` | 2026-12-01 |
| `pandas` | Import guard only: a name the tuple of the seven test files asserts is not imported; no extra installs it | `BSD-3-Clause`: the `LICENSE` file inside the wheel is the BSD 3-Clause License, next to the licences of the code the wheel bundles, and the wheel metadata's `License-Expression` declares `BSD-3-Clause` | ✅ (not used) | https://pypi.org/project/pandas/ | 3.1.2 (the newest release on PyPI on 2026-12-01); not pinned by `pyproject.toml` | 2026-12-01 |
| `pyarrow` | Import guard only: a name the tuple of the seven test files asserts is not imported; no extra installs it | `Apache-2.0`: the `LICENSE.txt` file inside the wheel is the Apache License 2.0, followed by the licences of the code the wheel bundles, and the wheel metadata's `License-Expression` declares `Apache-2.0` | ✅ (not used) | https://pypi.org/project/pyarrow/ | 26.0.1 (the newest release on PyPI on 2026-12-01); not pinned by `pyproject.toml` | 2026-12-01 |
| `soundfile` | Import guard only: a name the tuple of the seven test files asserts is not imported; no extra installs it | `BSD-3-Clause`: the `LICENSE` file inside the wheel holds the three BSD clauses, and the wheel metadata declares `BSD 3-Clause License` | ✅ (not used) | https://pypi.org/project/soundfile/ | 0.14.0 (the newest release on PyPI on 2026-12-01); not pinned by `pyproject.toml` | 2026-12-01 |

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

## CI actions

These run on the CI host for `.github/workflows/tests.yml`. They are not
dependencies of the package and are not shipped in this repository.

| What | Used for | Licence | Commercial use | Source link | Exact version or revision | Date checked |
|---|---|---|---|---|---|---|
| `actions/checkout` | Checks out the repository in `.github/workflows/tests.yml` | MIT | ✅ | https://github.com/actions/checkout | `v7`, the moving tag the workflow names; not pinned to a commit | 2026-11-29 |
| `actions/setup-python` | Installs CPython 3.11 and 3.13 in `.github/workflows/tests.yml` | MIT | ✅ | https://github.com/actions/setup-python | `v7`, the moving tag the workflow names; not pinned to a commit | 2026-11-29 |

## Round 2 commercial licensing discovery (not installed)

All Round 2 candidates below were verified directly from upstream repositories, `LICENSE` files, `Cargo.toml`/`pyproject.toml` manifests, model cards, and PyPI metadata on 2026-12-14 without downloading models or installing packages.

| What | Front | Licence | Verdict | Source link | Exact version or revision | Date checked |
|---|---|---|---|---|---|---|
| `microWakeWord` | Front A (wake word) | Apache-2.0 (`LICENSE`) | APTA (recommended; approved 2026-12-14) | https://github.com/OHF-Voice/micro-wake-word | `main@4665173cd35f` | 2026-12-14 |
| `pymicro-wakeword` | Front A (wake word runtime) | Apache-2.0 (`LICENSE`); bundles `libtensorflowlite_c` built from TensorFlow `v2.17.1` (Apache-2.0) | APTA (recommended; approved 2026-12-14) | https://github.com/OHF-Voice/pymicro-wakeword | `2.5.0` (PyPI) / `main@84d474726fff` | 2026-12-14 |
| `pymicro-features` | Front A (wake word frontend) | Apache-2.0 (TFLite Micro `frontend.cc`) and BSD-3-Clause (`kissfft` `kiss_fft.cc`) | APTA (recommended; approved 2026-12-14) | https://github.com/rhasspy/pymicro-features | `2.0.2` (PyPI) / `main@96bd69cfad79` | 2026-12-14 |
| `kws_streaming` (custom PyTorch to ONNX fallback) | Front A (wake word) | Apache-2.0 (`LICENSE`) | APTA (ONNX-only fallback; not selected) | https://github.com/google-research/google-research | `master` (`LICENSE` checked) | 2026-12-14 |
| `Rustpotter` | Front A (wake word) | Apache-2.0 (`Cargo.toml`, `LICENSE`); crates `MIT OR Apache-2.0` and `Apache-2.0` | APTA (licence only; no Python or mobile SDK) | https://github.com/GiviMAD/rustpotter | `3.0.2` / `main@46bbc73223af` | 2026-12-14 |
| `sherpa-onnx` KWS pre-trained models | Front A (wake word) | Apache-2.0 runtime; official `kws-models` release ships EN/ZH GigaSpeech and WenetSpeech weights only | BLOQUEADA (no commercial pt-BR weights) | https://github.com/k2-fsa/sherpa-onnx/releases/tag/kws-models | release `kws-models` | 2026-12-14 |
| `onnx-wakeword` | Front A (wake word) | MIT runtime wrapper (`LICENSE`); custom training is closed commercial SaaS without pt-BR | BLOQUEADA | https://github.com/voicute/onnx-wakeword | `0.1.0` (PyPI) / `main@45eb4f64d90d` | 2026-12-14 |
| `orthography2ipa` (without `lexicons` extra) | Front B (pt-BR G2P) | Apache-2.0 (`LICENSE`); `silabificador` and `langcodes` MIT, `linguatag` Apache-2.0 | APTA (reference only; no number expansion, alpha dependency) | https://github.com/TigreGotico/orthography2ipa | `7.123.9` (PyPI) / `dev@22d7f35afc39` | 2026-12-14 |
| `tugaphone` | Front B (pt-BR G2P) | Apache-2.0 code; mandatory `o2i-lexicons` `0.7.16` ships CC BY-SA 4.0 datasets | BLOQUEADA (CC BY-SA 4.0 lexicon) | https://github.com/TigreGotico/tugaphone | `1.7.1` (PyPI) / `dev@6d595d0f8bb9` | 2026-12-14 |
| `gruut` and `gruut-lang-pt` | Front B (pt-BR G2P) | MIT code; mandatory `num2words` `0.5.14` is LGPL; lexicon from `pron_dictionaries` | BLOQUEADA (LGPL transitive dependency) | https://github.com/rhasspy/gruut | `2.4.0` (PyPI) / `master@a2187f9dfe47` | 2026-12-14 |
| `epitran` | Front B (pt-BR G2P) | MIT-Modern-Variant (`LICENSE`); `marisa-trie` `MIT AND (BSD-2-Clause OR LGPL-2.1-or-later)`; `panphon` MIT pulls `pandas` | APTA (licence only; `por-Latn` lacks stress and pt-BR rules) | https://github.com/dmort27/epitran | `1.36.0` (PyPI) / `master@d917be7eebbc` | 2026-12-14 |
| `Supertonic 2` and `3` | Front B (TTS) | MIT code (repo archived); weights BigScience Open RAIL-M (non-OSI use restrictions) | APTA (discarded 2026-12-14: Open RAIL-M restrictions and archived repo) | https://huggingface.co/Supertone/supertonic-2 | `75e6727618a0` (v2), `3cadd1ee6394` (v3), `supertonic` `1.3.1` | 2026-12-14 |
| `Pocket-TTS` | Front B (TTS) | MIT code; CC BY 4.0 gated weights | APTA (licence only; 641 MiB PyTorch safetensors, no ONNX) | https://huggingface.co/kyutai/pocket-tts | `64d365c78d35` / `pocket-tts` `4.0.1` | 2026-12-14 |
| `Chatterbox` | Front B (TTS) | MIT | APTA (licence only; ~3 GiB PyTorch, no ONNX) | https://huggingface.co/ResembleAI/chatterbox | `5bb1f6ee58e5` | 2026-12-14 |
| `MMS-TTS Portuguese` | Front B (TTS) | CC BY-NC 4.0 | BLOQUEADA (non-commercial) | https://huggingface.co/facebook/mms-tts-por | `7908d3953d28` | 2026-12-14 |
| `XTTS-v2` | Front B (TTS) | Coqui Public Model License (non-commercial) | BLOQUEADA (non-commercial) | https://huggingface.co/coqui/XTTS-v2 | `6c2b0d75eae4` | 2026-12-14 |

## Notes

- **Phone shipping and copyleft.** `piper-tts`, `phonemizer` and `espeak-ng` are
  GPL; `espeakng-loader` is MIT but bundles the espeak-ng library and data, so it
  carries the same condition. They are used to produce benchmark audio and to
  phonemize on the Colab machine; they are not linked into the phone app. A
  proprietary app must not bundle them. On the phone, prefer sherpa-onnx
  (Apache-2.0) and a permissive pt-BR G2P, or accept the GPL terms for the whole
  app.
- **Colab-only licences.** The NVIDIA rows of *Installed dependencies* are
  proprietary: each wheel's licence file grants install and use, and the PyPI
  `torch` wheel installs them only on the Colab GPU runtime. Nothing here
  redistributes them, and a phone app would not carry them. `certifi` is
  MPL-2.0 and `tqdm` is MPL-2.0 and MIT, both used unmodified on Colab.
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
- **Wake word.** The runtime is covered. `openwakeword` 0.6.0 is Apache-2.0
  and is what T21 feeds blocks through. Its README states that every
  pre-trained model it ships is CC BY-NC-SA 4.0, because the training data
  includes datasets with unknown or restrictive terms. The owner decided D-W1
  on 2026-12-01 (`Sim, só medição`): the two shared feature models,
  `melspectrogram.onnx` and `embedding_model.onnx`, are for measuring only, are
  downloaded inside a Colab run, never go to git, and their rows say
  "⚠️ measuring only, not shipped". The six pre-trained heads stay not
  accepted and are not used. The head of the real-wake run is the trainer
  head of `artifacts/wake_v2/` (D-W2), and nothing that ships bundles it or
  the two feature models. T21 itself adds nothing to the repo beyond the
  Apache-2.0 runtime.
- **Not used.** The Piper `pt_BR-edresson-low` voice is an available alternate
  (dataset CC BY 4.0) but is not in the registry: the four voices above already
  cover two engines.
- **Round 2 commercial direction (2026-12-14).** Front A selects `microWakeWord`
  (Apache-2.0; `kissfft` BSD-3-Clause) over `pymicro-wakeword` and LiteRT on
  device, replacing the CC BY-NC-SA 4.0 openWakeWord feature models for shipping.
  Front B replaces `kokoro-onnx`, `piper-tts`, `phonemizer`, and
  `espeakng-loader` in the commercial phone path with direct ONNX Runtime (MIT)
  inference of Kokoro v1.0 (Apache-2.0) and Piper `pt_BR-cadu-medium` (CC0/MIT)
  driven by an own rule-based Apache-2.0 pt-BR G2P (`hybrid_voice_kit.tts`).
  `Supertonic 2` and `3` were discarded (Open RAIL-M restrictions and archived
  upstream repository).
