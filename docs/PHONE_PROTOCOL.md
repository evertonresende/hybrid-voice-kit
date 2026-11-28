# Phone measurement protocol (M2)

Status: **not run.** No phone measurement exists. This page is the procedure the
owner follows to measure the confirmed M2 models on two real phones, so the
numbers can sit next to the Colab numbers in
[BENCHMARKS.md](./BENCHMARKS.md). Nothing here is a result: every value in this
document is a protocol constant or a placeholder.

Rule from the plan: a number goes in the docs only with the run that produced
it. Anything not executed is written as `not run`.

## 1. What this measures, and what it does not

Measured, per model and per phone:

- speed: real time factor (RTF), and, only when the audio is fed in real time,
  the latency from the end of the audio to the final text;
- resources: peak memory when the tool shows it, battery per hour while the
  STT tool loops, and the surface temperature at the start and the end of each
  repetition.

Not measured here:

- accuracy. The transcripts are not scored on the phone; WER and CER come from
  the Colab runs (T08, T09) on the same fixed sample. The phone run is about
  speed and cost on a phone CPU.
- the pipeline. Wake word, VAD, decision and the server are M4, not this
  protocol.

## 2. The phones

One recent phone and one 4–5 years old. Record the four facts below **before**
the first run; a run without them cannot be compared with anything.

| Role | Model | Chip | RAM | OS version | Date |
|---|---|---|---|---|---|
| `phone-1` (recent) | `<model>` | `<chip>` | `<n> GB` | `<version>` | `<date>` |
| `phone-2` (4–5 years old) | `<model>` | `<chip>` | `<n> GB` | `<version>` | `<date>` |

Use the same two phones for every model, so the comparison is between models
and not between devices. If a phone is replaced, the old rows stay and the new
phone gets a new role label in the CSV; do not overwrite them.

Also record the architecture the tool runs on (`arm64-v8a` is the common case
on Android; iOS is arm64). A model measured on a different ABI is not a
repeat of the same measurement.

## 3. The tools

The runtime chosen in T03 is **sherpa-onnx**. Its licence and version are in
[THIRD_PARTY.md](../THIRD_PARTY.md). The two phones do not use the same kind of
tool, and the difference matters for what can be measured:

| | Android | iOS |
|---|---|---|
| what runs | the `sherpa-onnx-offline` command-line binary, once per wav | a minimal offline runner the owner builds; **it does not exist yet** |
| how it gets there | `adb push` | Xcode, from the runtime's Swift Package |
| input | the 30 wav files, one argument per process | the 30 wavs bundled as app resources |
| prints RTF | yes, per file | only what the runner prints |
| status | the path below is ready to follow | `not run` until the runner exists |

### 3.1 Android: the `sherpa-onnx-offline` binary

Do **not** use the `SherpaOnnxSimulateStreamingAsr` demo app from the
`android/` directory of the runtime. At `2.0.3` that app records **only from
the microphone** (`AudioRecord` with `MediaRecorder.AudioSource.MIC`; its UI has
`Start`, `Stop`, `Copy` and `Clear` and nothing else). It does not read wavs
from `/sdcard/Download/`, does not loop over a directory, and prints no
`decode_s`, no `rtf` and no end-of-audio timestamp. It cannot run §§6–7. If the
owner uses it at all, it is only as an interactive microphone check, and it
produces no CSV row.

The measurement tool is the command-line binary `sherpa-onnx-offline`, at the
same `2.0.3` as the pins, for `arm64-v8a`. Its source
(`sherpa-onnx/csrc/sherpa-onnx-offline.cc`, tag `v2.0.3`) writes to stderr:

- `recognizer created in <x> s` — the load time, used as `load_s`;
- `Elapsed seconds: <x> s` — the time of the wavs passed to that one call,
  used as `decode_s`;
- `Real time factor (RTF): <elapsed> / <duration> = <rtf>` — used as `rtf`;
- `num threads: <n>` — must equal the thread count recorded in `threads`.

The transcript does **not** go to stderr: it goes to stdout, as one JSON line
per wav that starts with `{` and has a `"text"` key
(`OfflineRecognitionResult::AsJsonString` in
`sherpa-onnx/csrc/offline-stream.cc`). The `### <file>` line is written by the
shell loop, on stdout, not by the binary.

Three consequences, and all three are protocol rules:

1. **One invocation, one wav.** The binary does not loop over its arguments: it
   reads every wav named on the command line and calls
   `recognizer.DecodeStreams(ss_pointers.data(), ss_pointers.size())` once. For
   the NeMo transducer, `DecodeStreams` in
   `sherpa-onnx/csrc/offline-recognizer-transducer-nemo-impl.h` pads the `n`
   feature matrices to the longest one (`PadSequence`) and runs the encoder on a
   single tensor of `(batch_size=n, feat_dim, T_max)`. So
   `sherpa-onnx-offline wav/*.wav` is a **batch of 30 with padding**, not 30
   decodes of one file: the 0.6B Conformer of `parakeet-v3-int8` allocates for
   all 30 padded utterances at once, which is a memory blow-up on a 4–5 year
   old phone, and the `rtf` it prints is a batch throughput that is not
   comparable to the Colab run of `src/hybrid_voice_kit/bench/stt.py`, which
   decodes one stream at a time (`recognizer.decode_stream`, batch=1). The
   protocol therefore calls the binary **once per wav, in a shell loop**, which
   pins `batch_size=1` and gives one `Elapsed seconds` and one RTF per file.
2. **`Elapsed seconds` includes reading the wav and excludes the model load.**
   The timer starts before the `ReadWave` of the arguments, and the load time is
   printed and measured before that timer exists. With one call per wav, each
   file pays a cold process and its own model load; `load_s` stays out of
   `decode_s` and is recorded on every row.
3. **The binary prints no end-of-audio timestamp**, and an offline model has
   the whole file before it starts. So `latency_end_of_audio_s` is `not run`
   for it, by the rule in §7.

Getting it onto the phone:

- Build it from the pinned tag with the binary enabled:
  `SHERPA_ONNX_ENABLE_BINARY=ON ./build-android-arm64-v8a.sh`. The binary
  target lives under `if(SHERPA_ONNX_ENABLE_BINARY)`
  (`sherpa-onnx/csrc/CMakeLists.txt`), while the C API is a separate
  `add_subdirectory(c-api)` behind an opt-in switch of its own
  (`sherpa-onnx/CMakeLists.txt`), so no C API switch is needed to get the
  binary; the script defaults both to `OFF`. The script needs two host
  tools that are not part of the runtime: `ANDROID_NDK` exported to an
  installed NDK, and `cmake` (`CMakeLists.txt` at `2.0.3` requires CMake ≥
  3.15). With no valid `$ANDROID_NDK` directory the script prints `Please set
  the environment variable ANDROID_NDK before you run this script` and exits 1.
  It builds inside `build-android-arm64-v8a/` and installs to its own
  `install/`, so the two artefacts are
  `build-android-arm64-v8a/install/bin/sherpa-onnx-offline` and
  `build-android-arm64-v8a/install/lib/lib*.so`. The push example printed at
  the end of that script names `./sherpa-onnx`, the generic binary; the
  `sherpa-onnx-offline` target installs into the same `install/bin/`
  (`sherpa-onnx/csrc/CMakeLists.txt`), and that is the one to push. Run it from
  `adb shell`.
- For an own build, the ONNX Runtime it links is not chosen by this protocol:
  the script sets
  `onnxruntime_version=${SHERPA_ONNX_ONNXRUNTIME_VERSION:-1.28.2}` and, with
  its default `BUILD_SHARED_LIBS=ON`, downloads
  `onnxruntime-android-${onnxruntime_version}.zip`. Record that version in
  `tool_version` too.
- The release also ships
  `sherpa-onnx-v2.0.3-android-aarch64-termux-shared.tar.bz2`, which carries
  `bin/` and `lib/`; it was built under Termux, so whether it starts in a plain
  `adb shell` must be checked on the phone before it is used. Either way,
  record which one ran in `tool_version`.
- `sherpa-onnx-version` is built and packaged next to it: run it and put the
  output in `tool_version`.
- `tool_version` carries the sherpa-onnx version and, next to it, the ONNX
  Runtime version: for an own build, the script's (its default is `1.28.2`);
  for the release's Termux tarball, the version its files show, else `unknown`.
- The `parakeet-v3-int8` package is three model files plus the vocabulary:
  `encoder.int8.onnx`, `decoder.int8.onnx`, `joiner.int8.onnx` and
  `tokens.txt`. The model is an offline transducer, so it needs
  `--model-type=nemo_transducer`; without that flag the runtime loads the model
  twice to discover its type, and the extra load goes into `load_s`.
- The `whisper-small-int8` package is also three files:
  `small-encoder.int8.onnx`, `small-decoder.int8.onnx` and `small-tokens.txt`.
  It is an offline Whisper model, so the flags are `--whisper-encoder`,
  `--whisper-decoder`, `--tokens`, `--whisper-language=pt` and
  `--whisper-task=transcribe`; there is no `--model-type` for it. `--tokens` is
  shared with the Parakeet row and stays. Without `--whisper-language`, the
  Android CLI passes an empty language and the runtime **detects the language
  from the audio** for a multilingual model; the `en` default is the Python
  wrapper's (`OfflineRecognizer.from_whisper`), not the C++ CLI's. So the
  protocol keeps `--whisper-language=pt` explicit, and a row that drops it
  records that in `notes`. The flag names and the language text come from
  `sherpa-onnx/csrc/offline-whisper-model-config.cc` at `v2.0.3`.

`<workdir>` is one directory on the phone, under `/data/local/tmp/`, with
`/data/local/tmp/phone-bench` as the example value, and it is defined once here
for every use of the name in this section. The build script's own push example
uses the same place (`adb push ./lib*.so /data/local/tmp`). Do not run the
binary from `/sdcard/`: Android mounts shared storage `noexec`, so a binary
there cannot be executed. That is an Android platform rule, not a fact about
this runtime.

The run, with the model and the wavs in `<workdir>`: one process per wav, in a
shell loop, over the sorted glob. The whole loop sends **both** of its streams
to one file on the phone, and `adb pull`s that file afterwards. The redirect
belongs inside the quoted `adb shell` command, not on the host: the phone, not
the way `adb` forwards two streams, must decide where each `###` line falls.

```
adb shell 'cd <workdir> && mkdir -p log && for w in wav/*.wav; do
  echo "### $w"
  LD_LIBRARY_PATH=<workdir>/lib <workdir>/bin/sherpa-onnx-offline \
    --model-type=nemo_transducer \
    --encoder=<workdir>/parakeet-v3-int8/encoder.int8.onnx \
    --decoder=<workdir>/parakeet-v3-int8/decoder.int8.onnx \
    --joiner=<workdir>/parakeet-v3-int8/joiner.int8.onnx \
    --tokens=<workdir>/parakeet-v3-int8/tokens.txt \
    --num-threads=<K> \
    "$w"
done > log/<run_id>.log 2>&1'

adb pull <workdir>/log/<run_id>.log
```

For `whisper-small-int8`, the same loop runs with these flags in place of the
Parakeet ones, and nothing else changes (`--num-threads` and the wav argument
stay):

| Parakeet flag | Whisper flag |
|---|---|
| `--model-type=nemo_transducer` | dropped: there is no `--model-type` for Whisper |
| `--encoder=<...>/encoder.int8.onnx` | `--whisper-encoder=<...>/small-encoder.int8.onnx` |
| `--decoder=<...>/decoder.int8.onnx` | `--whisper-decoder=<...>/small-decoder.int8.onnx` |
| `--joiner=<...>/joiner.int8.onnx` | dropped: Whisper has no joiner |
| `--tokens=<...>/tokens.txt` | kept, pointed at `small-tokens.txt` |
| — | `--whisper-language=pt` added, kept explicit (see §3.1) |
| — | `--whisper-task=transcribe` added |

The `log/` directory is created inside that same `adb shell` command, before
the loop starts. One repetition is that whole loop, that is 30 processes and 30
model loads. The `###` line names the file whose output follows, which is what
fills the appendix CSV of §8. Capture stdout and stderr together, in that one
file, so the numbers and the transcripts survive the scroll and stay matched to
their file.

The file is parsed **by block**: a block is everything from one `###` line up
to, not including, the next `###` line, and the last block runs to the end of
the file. The block holds the `###` line (from the shell, on stdout), the
stderr lines of the process and its stdout JSON line, and this protocol does
not state an order of the lines inside a block, because the two streams are
merged by the phone. A wav that fails to load prints `Failed to read '<file>'`
and returns `-1` before `Elapsed seconds`, so its block has no timing and no
transcript.

`<K>` is fixed before the first run and never changed between phones or models,
because principle 4 of the plan compares CPU numbers at a fixed thread count.
The shell sorts the glob, so the file order is fixed; an iOS runner must sort
its `Bundle` listing the same way, so both phones decode the same sequence.

`adb`, from the Android SDK Platform-Tools, moves the binary, the libraries,
the model and the wavs. Record the `adb` version too.

### 3.2 iOS: a runner that does not exist yet

The `ios-swift/` and `ios-swiftui/` trees at `2.0.3` were both checked, so that
no directory is skipped. They hold seven sample directories, and this is all
this protocol claims about them:

| Directory | What it builds | Audio input | Prints a decode time |
|---|---|---|---|
| `ios-swift/SherpaOnnxAsr` | `SherpaOnnxOnlineModelConfig` (streaming), in `SherpaOnnxAsr/Model.swift` | microphone, `AVAudioEngine` | no |
| `ios-swiftui/SherpaOnnxAsr` | `sherpaOnnxOnlineRecognizerConfig` (streaming), in `SherpaOnnxAsr/SherpaOnnxViewModel.swift` | microphone, `AVAudioEngine` | no |
| `ios-swiftui/SherpaOnnx2Pass` | an online first pass plus a `SherpaOnnxOfflineRecognizer` second pass (`SherpaOnnx2Pass/SherpaOnnxViewModel.swift`); `Model.swift` has `paraformer`, `whisper` and `zipformer` offline configs and no `nemo_transducer` | microphone, `AVAudioEngine` | no |
| `ios-swiftui/SherpaOnnxSubtitle` | `SherpaOnnxOfflineRecognizer` with `whisper` or `paraformer`, plus a Silero VAD (`SherpaOnnxSubtitle/SubtitleViewModel.swift`) | `PhotosPicker` or `fileImporter` (`ContentView.swift`) | no |
| `ios-swiftui/SherpaOnnxLangID` | spoken language identification (`SherpaOnnxSpokenLanguageIdentificationWrapper`), not speech to text | microphone, `AVAudioEngine` | — |
| `ios-swiftui/SherpaOnnxTtsLexicon`, `ios-swiftui/SherpaOnnxTtsPhonemize` | text to speech (`SherpaOnnxOfflineTtsWrapper`), not speech to text | — | — |

None of these seven is a measurement path for `parakeet-v3-int8`. This protocol
makes no claim about directories outside `ios-swift/` and `ios-swiftui/`. iOS is
`not run` because no runner was built and run, not because none can exist.

So today **iOS is `not run`**, and the row says why. The path to a measurement,
when it is worth building:

1. A small Xcode app with the `sherpa-onnx` Swift Package pinned at `2.0.3`,
   which publishes an iOS `xcframework` for that tag.
2. Build `SherpaOnnxOfflineRecognizer` from `sherpaOnnxOfflineModelConfig` with
   `transducer: sherpaOnnxOfflineTransducerModelConfig(...)`, `tokens` and
   `modelType: "nemo_transducer"`, over the same four files.
3. Bundle the 30 wavs as app resources and read each one by its `Bundle` path,
   in the same sorted order as the Android run — not through a file-picker and
   not from `Documents/`.
4. Print, per wav, the elapsed decode time, and once the total; compute
   `rtf` as total decode ÷ total audio. That is enough for `decode_s`, `rtf`,
   and, like the Android CLI loop, per-file times for `rtf_p50` and `rtf_p95`.

This runner is not in this repo and was not built. Until one exists, nothing on
iOS is measured and the CSV has no iOS row with a number in it.

### 3.3 Rules for the tool, whichever phone

1. **Same version as the benchmark.** Use the sherpa-onnx version pinned in
   `THIRD_PARTY.md` (`2.0.3`). A build from another tag is a different
   measurement, so record the tag in `tool_version`, with which build ran (an
   own build from the tag, or the release's Termux tarball, as in §3.1), and
   keep the row.
2. **Write down what the tool was.** Name and version of the binary or the
   app, the ABI, the thread count, and the `input` value of §7.
3. **One model per run.** Do not swap model files underneath a tool between
   runs of the same row; start a new `run_id` instead.

Which confirmed candidates this covers, as of the T03 check:

| Candidate | Kind | Phone path at the time of writing |
|---|---|---|
| `parakeet-v3-int8` | STT | **Android:** the `sherpa-onnx-offline` CLI, one process per wav over the 30 wavs, `nemo_transducer`, `arm64-v8a` (§3.1). **iOS:** `not run`; none of the `ios-swift/` and `ios-swiftui/` samples is a measurement path (§3.2), and the offline runner of §3.2 does not exist yet |
| `whisper-small-int8` | STT | **Android:** the `sherpa-onnx-offline` CLI, one process per wav as in §3.1, with `--whisper-encoder`, `--whisper-decoder`, `--tokens`, `--whisper-language=pt`, `--whisper-task=transcribe` and `--num-threads`, `arm64-v8a`. **iOS:** `not run`, for the same reason as `parakeet-v3-int8` |
| `whisper-small-ct2` | STT | `not run`: the pinned file is a CTranslate2 build, and CTranslate2 publishes no Android or iOS runtime package; its documented targets are x86-64 and ARM64 desktop and server CPUs, so there is no confirmed phone artefact for that exact file. A sherpa-onnx ONNX export of the same weights is a different file and has its own row above (`whisper-small-int8`) |
| `kokoro-pt-pf_dora`, `kokoro-pt-pm_alex` | TTS | `not run`: the sherpa-onnx Kokoro build wires English and Chinese, so pt-BR phonemization is not supported there yet (see the note in `THIRD_PARTY.md`) |
| `piper-pt-faber`, `piper-pt-cadu` | TTS | `not run`: two separate blockers, explained in §4 |

The point of the table is that a candidate with no phone path stays `not run`
with the reason, instead of being measured with a different model and reported
under the Colab id.

## 4. The material

The same fixed sample as the Colab runs:

1. Take the first 30 ids of `benchmarks/results/fleurs_pt_br_ids.txt`, the
   sample written by T08. Before T08 has run, take the first 30 lines of
   `data/fleurs_pt_br/ids.txt` from the local T05 download, and say in the
   results which file the ids came from.
2. The audio is the 16 kHz mono 16-bit wav of those ids, under
   `data/fleurs_pt_br/audio/`. Do not convert, resample or trim: the file the
   Colab run scored is the file the phone gets.
3. Copy the 30 wavs to the Android phone's work directory:

   ```
   adb push <wav dir> <workdir>/wav
   ```

   On iOS the wavs go into the runner's app bundle (§3.2); iOS has no `adb` and
   no shared `/sdcard/Download/` path to read from.

The wavs are **never** committed. `data/` is in `.gitignore`, and the sample
ids are already the only part that goes into git.

The 29.5 s cut applies to `whisper-small-int8` and to every wav of this sample
on it: the sherpa-onnx runtime cuts a wav with `num_frames >= 2950` frames of
10 ms to its first 2950 frames, and logs "Only waves less than 30 seconds are
supported" (`max_num_frames` 3000 in `offline-recognizer-whisper-impl.h` at
`v2.0.3`). How many utterances of the sample reach that threshold, and the
longest of them, are counted in the "Measured inputs" and T27 of
[docs/PLAN.md](./PLAN.md), with the run that produced them; this page does not
restate them. That count covers the 200-utterance sample; among the first 30
ids, the phone material, none reaches the threshold. So no phone row of this
sample loses audio to the cut. The cut is on the **input of
the recognizer**, and it changes no column of this protocol: `audio_s` is the sum
of the wav headers, `decode_s` is the tool's own timing for the whole file and
`rtf` is `decode_s` ÷ `audio_s`, so all three use the whole wav even when the
recognizer heard only its first 29.5 s (§7). This protocol scores no transcript,
so nothing here is trimmed to 29.5 s either. The other two STT ids have no such
cut.

### Why the Piper voices are `not run` on the phone

Two independent blockers, and both have to be fixed before there is a file to
measure:

1. **The T03 file is not a sherpa-onnx VITS file.** The Piper voice ships as
   `<voice>.onnx` + `<voice>.onnx.json`, and the sherpa-onnx VITS path wants its
   own directory (`tokens.txt`, a lexicon, the model). The upstream conversion
   script `scripts/piper/add_meta_data.py` rewrites the `.onnx` in place to
   inject the ONNX metadata sherpa-onnx reads (`comment="piper"`,
   `model_type="vits"`, `sample_rate`, `has_espeak` and the rest) and writes
   `tokens.txt`. `is_piper` is not one of those keys: it is the boolean the C++
   side sets on the model when `comment` contains `piper`. The converted `.onnx` is
   therefore a different binary from the one pinned in T03, and the version we
   would run was never pinned or checked in `THIRD_PARTY.md`.
2. **The phonemizer is gone from the core.** From `2.0.0`, sherpa-onnx removed
   `espeak-ng` and `piper-phonemize` from the core (upstream PR #4055, also
   reflected in the deprecation note on `--vits-data-dir` at `2.0.3`): a VITS
   model now text-frontends either from a built-in `lexicon.txt`, which does
   not exist for pt-BR in the core, or from phonemes produced outside the
   runtime and passed in. The Piper Android APKs that the project publishes
   (including `pt_BR-faber` and `pt_BR-cadu`, for `arm64-v8a`) work because
   they bundle the external `piper-phonemize`, which pulls `espeak-ng` and its
   **GPL-3.0** condition into the app. That is exactly the condition
   `THIRD_PARTY.md` marks ⚠️ for shipping, and those APKs also carry their own
   repackaged `.onnx` that T03 did not check.

So the phone TTS path is a licence decision plus a repin, not a file copy. Until
both happen, the Piper rows are `not run` and no `vits-piper-pt_BR-*` artefact
from the upstream release is downloaded.

## 5. Conditions

Hold these for every run and write the deviations down:

- [ ] battery at 80% or above at the start of every repetition;
- [ ] airplane mode on (and Wi-Fi off), so no transfer competes with the CPU;
- [ ] brightness fixed at one level for all runs, by hand, and the level noted;
- [ ] room at ambient temperature, out of the sun, not on a soft surface;
- [ ] the phone not charging during the run (charging changes the thermal
      behaviour and the battery reading);
- [ ] 10 minutes of cool-down between two models, with the screen off;
- [ ] 3 repetitions per model per phone, run back to back for that model;
- [ ] no other app in the foreground, and a fresh process for each
      repetition.

## 6. Procedure

For one model on one phone:

1. Install or start the tool for the model, and check that it transcribes one
   wav correctly before timing anything. That check is not a measurement and
   contributes no CSV row (see §8); it has no `audio_s` and no timing worth
   recording.
2. Note which sensor the temperature comes from (see §7) and write it in
   `temp_source`; the same source is used for every reading in this model.
3. Four runs over the same 30 wavs, in this order: `repetition=cold` and then
   `repetition=1`, `2`, `3`. `cold` is a **label only**: it is the first of the
   four passes of that model on that phone, reported apart from `1`–`3`, and
   this protocol claims no cause for a difference. Every process of the §3.1
   loop starts fresh, so the label says which pass came first and nothing more;
   whether it differs from `1`–`3` is a result of the run, which is `not run`
   today. Each run is the §3.1 loop: one process per wav, 30 processes, in
   sorted order. For each of the four runs separately:
   1. read the battery percentage and the surface temperature and write them in
      that row's `battery_start_pct` and `start_temp_c`, before the first
      process starts;
   2. run the 30 wavs and capture stdout and stderr together, in that run's one
      log file (see §3.1);
   3. read the battery percentage and the surface temperature again and write
      them in the same row's `battery_end_pct` and `end_temp_c`, after the last
      process exits.

   So each of `cold`, `1`, `2`, `3` carries its own start/end pair, which is the
   pair §1 asks for and the pair §8 tells the writer to fill. A reading taken
   once before `cold` and once after `3` covers the whole block of four runs, not
   any single row, and must not be written into all four.
4. Battery-per-hour run: leave the STT tool looping over the same 30 wavs for a
   fixed wall-clock window (60 minutes is the default; use the same window on
   both phones) and read the battery before and after. On Android the CLI loops
   from the shell without a pause, because the goal is CPU time, not audio
   throughput; put the number of completed passes in `notes`. If the tool
   cannot loop over files and only records from the microphone, this metric is
   `not run`, with that reason written in the CSV. This row is
   `repetition=battery_loop` and is not one of the 3 repetitions; its
   `battery_start_pct`/`battery_end_pct` are the window's readings, not a
   repetition's.
5. Let the phone cool down for 10 minutes before the next model.

A note specific to the Android CLI: each wav is its own process, so one
repetition is 30 processes and 30 model loads. There is no warm-model row, and
`load_s` is recorded on every row as the sum of the 30 `recognizer created in`
lines of that run, with `notes` saying so; do not subtract it from `decode_s`.

Do the same for the second phone, then move to the next model.

## 7. Metrics

Read the number from the tool where it prints one, and say so in `mem_source`
or `notes`. Do not compute a metric from a different one.

Every metric below is **per run**, that is, per row of the CSV. With the Android
CLI a run is one pass of the §3.1 loop, that is, 30 calls of one wav each, so
`audio_s` is the total audio of the 30 files, `decode_s` is the sum of the 30
`Elapsed seconds` values and `rtf` is `decode_s` ÷ `audio_s`. Because each call
decodes a single file, the loop also prints a `Real time factor` per wav, which
is what `rtf_p50` and `rtf_p95` are taken from.

The `input` column names how the audio reached the tool, and it takes one of
two values, `wav_single` or `realtime_1x`:

- `wav_single`: one file per call, so `batch_size=1`. This is the §3.1 loop and
  the only mode used on Android.
- `realtime_1x`: the audio is fed at 1×, which is the only mode where
  `latency_end_of_audio_s` can mean anything. No phone row uses it today; it
  exists for a future streaming tool.

`wav_batch` (one call over many wavs) is named here only to be rejected: §8
does not allow it in a row. It pads the batch, which is neither the Colab shape
nor safe on the older phone.

| Metric | Column | How to get it | If the tool has no number |
|---|---|---|---|
| RTF | `rtf` | the real time factor of the run: with the Android CLI, total decode seconds ÷ total audio seconds over the 30 calls, noted in `notes` as summed; a tool that prints a run-level RTF is used as printed | `not run` |
| RTF spread | `rtf_p50`, `rtf_p95` | the percentiles over the 30 per-file RTFs of the run, from the appendix CSV of §8 | `not run` when the tool prints no per-file timing |
| Latency from the end of the audio to the final text, **offline file decode** | `latency_end_of_audio_s` | not a separate number: the whole file is on disk before the decoder starts, so the post-audio cost is exactly `decode_s`. Leave this column `not run` and read `decode_s` | `not run` |
| Latency from the end of the audio to the final text, **real-time (1×) input** | `latency_end_of_audio_s` | the tool's own end-of-audio timestamp, or total time for the file minus `audio_s`, which is only valid when the audio was fed at 1×; write which of the two it was in `notes` | `not run` |
| Audio duration | `audio_s` | the sum of the wav headers of the run | never unknown |
| Decode seconds | `decode_s` | the tool's timing for the run (Android: the sum of the 30 `Elapsed seconds` lines) | `not run` |
| Model load seconds | `load_s` | the tool's load time (Android: the sum of the 30 `recognizer created in` lines, since each wav is a cold process) | `not run` |
| Threads | `threads` | the number the tool ran with (Android: `--num-threads`, echoed as `num threads`); fixed before the first run | never unknown |
| Peak memory | `peak_mem_mb` | the peak the tool reports | else the largest `VmHWM` read from `/proc/<pid>/status` while one of the run's processes is alive, marked `mem_source=proc_status_sampled_<n>` where `<n>` says how many of the 30 processes were sampled; else `not run`. The Android CLI reports no memory itself. `dumpsys meminfo` is not a fallback here: it takes a package name and a live process, and this is a native binary invoked from `adb shell` that has already exited when the call returns. It stays a fallback only for a future APK, as `mem_source=dumpsys_pss_after`, which no row uses today |
| Battery while the tool loops | `battery_pct_per_hour` | battery level before and after the fixed window, divided by the window in hours | `not run` |
| Battery level | `battery_start_pct`, `battery_end_pct` | `adb shell dumpsys battery \| grep level`, or the iOS settings screen | `not run` |
| Surface temperature at start and end | `start_temp_c`, `end_temp_c` | a contact or IR thermometer on the back of the phone, next to the SoC, taken at the same spot both times. `temp_source` says which sensor it was | `not run` if the owner has no thermal probe |

The whole file is used by `audio_s`, `decode_s` and `rtf`, for every backend;
no other column above is derived from the wav. `audio_s` is the sum of the wav
headers. `decode_s` is the CLI's own `Elapsed seconds`: the timer starts before
the `ReadWave` of the file and stops when `DecodeStreams` returns, so it spans
reading the wav and the processing up to the return of the recognition. `rtf`
is `decode_s` ÷ `audio_s`. For `whisper-small-int8` the runtime cuts the
recognizer's **input** to its first 2950 frames of 10 ms of features (§4), so
the encoder receives at most 2950 frames of features, while `Elapsed seconds`
still spans the whole call and the wav header gives the whole `audio_s`; so
`decode_s` and `rtf` cover the whole file even when the model heard only its
first 29.5 s. No cell is trimmed to the cut.

On temperature and the battery sensor:

- The primary method is the external probe, on both phones, and
  `temp_source=surface_probe`. T11 asks for the *surface* temperature, and a
  battery sensor is not that.
- The Android fallback is `adb shell dumpsys battery | grep temperature`,
  which reads the **battery** sensor in tenths of a degree: divide by 10 to get
  °C and write `temp_source=battery_sensor`. It is a proxy, it lags the SoC, and
  it must never be mixed into the same column as a probe reading with a
  different source silently assumed.
- iOS shows the battery percentage in the system UI but shows **no numeric
  temperature** anywhere, from the battery or the surface. On iOS the battery
  comes from the settings screen and the temperature needs the external probe;
  without one, both temperature cells are `not run` with
  `temp_source=not run`.

`temp_source` covers `start_temp_c` and `end_temp_c` together; if the owner
switches method between the two readings, the row is `not run` for both and
`notes` says why.

Other columns:

- `wake_word`: `off`, or `on` when a wake word tool exists and was used. The
  Android CLI has none;
- `mem_source`: where `peak_mem_mb` came from, as named in the metric table;
- `failures`: files that produced no text, and which ones. A block is a failure
  when it has no line that starts with `{` and contains `"text"`, or when that
  `"text"` is empty; a `Failed to read '<file>'` block is one case of it.
  When `failures` is not empty, `n_wavs`, `audio_s`, `decode_s`, `load_s`,
  `rtf` and the appendix rows count only the blocks that have an
  `Elapsed seconds` line. §8 gives `n_wavs=30` only for a run where nothing
  failed;
- `notes`: anything that differs from this protocol, including a deviation in
  the conditions and the pass count of the battery loop.

## 8. CSV template

One row per run: per phone, per model, per repetition. Keep the file outside
git until the numbers are written up; the write-up copies the numbers only
from the rows that were actually filled.

```
role,device_model,chip,ram_gb,os,date,run_id,backend_id,tool,tool_version,abi,input,threads,repetition,n_wavs,audio_s,decode_s,rtf,rtf_p50,rtf_p95,load_s,latency_end_of_audio_s,peak_mem_mb,mem_source,battery_start_pct,battery_end_pct,loop_minutes,battery_pct_per_hour,wake_word,start_temp_c,end_temp_c,temp_source,failures,notes
```

Read it by type of row, not by filling every cell:

- `repetition` takes exactly one of `cold`, `1`, `2`, `3`, `battery_loop`.
  Nothing else is allowed, so a row type is always identifiable.
- `input` takes one of the modes defined in §7, and no other value:
  `wav_single` (one file per call, which is how the Android CLI of §3.1 runs)
  or `realtime_1x` (audio fed at 1×, the only mode where
  `latency_end_of_audio_s` can be filled). `wav_batch` is defined in §7 but not
  allowed in a row: a padded batch is not comparable to the Colab batch=1 run
  and is unsafe on the older phone. `microphone` is **not** a CSV value either:
  §3.1 forbids the microphone check from producing a row, and a microphone row
  has no `audio_s` and cannot be scored.
- `cold`, `1`, `2`, `3`: `n_wavs=30` only for a run where nothing failed; when
  a block failed (see `failures` in §7), `n_wavs` counts only the blocks that
  have an `Elapsed seconds` line, and so do `audio_s`, `decode_s`, `load_s`,
  `rtf` and the appendix rows. `audio_s`, `decode_s`, `rtf`, `rtf_p50`,
  `rtf_p95`, `load_s`, `threads` and the battery/temperature fields are filled
  when the tool gives them; the battery/temperature pair is that row's own
  start and end reading, per §6 step 3. `loop_minutes` and
  `battery_pct_per_hour` are `not run`.
- `battery_loop`: `loop_minutes`, `battery_start_pct`, `battery_end_pct` and
  `battery_pct_per_hour` are filled. `n_wavs` is the total decoded in the
  window and `audio_s` the total audio of those wavs; `decode_s`, `rtf`,
  `rtf_p50`, `rtf_p95`, `load_s` and `latency_end_of_audio_s` are `not run`,
  because the value of the row is the battery, not the speed.
- `rtf_p50` and `rtf_p95` are filled from the appendix only when the run has a
  per-file timing, which the §3.1 loop always provides; a run with only a batch
  total leaves both `not run`. They are never derived from the run-level `rtf`.
- No row comes from the one-wav sanity check of §6 step 1 or from the
  microphone: those exist to prove the tool works, not to measure it.

Appendix CSV, filled for every measured run: a second CSV with
`run_id,utterance_id,audio_s,decode_s,rtf`, one row per wav, taken from the 30
`### <file>` blocks of the §3.1 loop output, parsed by block as §3.1 says. Only
blocks that have an `Elapsed seconds` line get an appendix row; a failed block
is listed in `failures` instead. The `rtf_p50` and `rtf_p95` of the run row are
the percentiles of those `rtf` values. A tool that prints only a batch total has
no appendix and leaves both cells `not run`.

The field names match the Colab result JSONs where the metric is the same
(`rtf`, `audio_s`), so a table can put the two side by side.

Two rules for the CSV:

1. A cell with no measurement says `not run`, never `0`, never an empty cell.
2. `device_model` is the generic model name written in §2, not a serial number,
   an IMEI, an owner name or a full file path.

## 9. Where the results go

The numbers go into the **Phones** section of
[BENCHMARKS.md](./BENCHMARKS.md), one table per phone, each row carrying the
device and the date, and each row traceable to its CSV row through `run_id`.
The Colab numbers stay in the sections above it; the Phones section does not
replace them, because a Colab CPU is not a phone CPU.

Until that section is filled, it stays `not run`.

## 10. Limits, stated up front

- A Colab CPU and a phone CPU are different machines with different memory
  bandwidth and throttling. The phone numbers are expected to be worse; that
  is the measurement, not a bug.
- FLEURS is read speech, recorded in a quiet room. It is easier than an app
  utterance in a real environment, on every device.
- 30 utterances per model per phone is a small sample. Report the spread over
  the 3 repetitions, not a single best run.
- The offline CLI decodes a finished file after the audio is already on disk,
  so its numbers say nothing about a live microphone session. `decode_s` is the
  cost of transcribing a finished file, and no `latency_end_of_audio_s` exists
  for it.
- The Android CLI does not loop: one call decodes every wav it is given as one
  padded batch, so the protocol calls it once per file. That keeps
  `batch_size=1`, the same shape as the Colab run, and it is also what makes
  `rtf_p50` and `rtf_p95` possible. The cost is a cold process and a model load
  per wav, which is why `load_s` is recorded and kept out of `decode_s`.
- The battery-per-hour number depends on the screen, the radio state and the
  loop's duty cycle. It is comparable only between runs of this protocol, not
  to a vendor's published figure.
- iOS has no measurement tool yet (§3.2), so an iOS column would today be
  `not run` in every cell.
- Three candidate groups have no confirmed phone file today (§3, §4). `not run`
  there is a finding, not an omission.
- The phone's ONNX Runtime version is recorded on each row, next to the
  sherpa-onnx version, and this document does not claim it equals the Colab
  one: an own phone build takes the version its build script downloads, while
  the Colab runs use the PyPI package pinned in `THIRD_PARTY.md`.
