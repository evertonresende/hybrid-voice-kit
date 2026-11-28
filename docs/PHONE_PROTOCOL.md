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
  demo loops, and the surface temperature at the start and the end of a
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
| what runs | the `sherpa-onnx-offline` command-line binary, over the 30 wavs | a minimal offline runner the owner builds; **it does not exist yet** |
| how it gets there | `adb push` | Xcode, from the runtime's Swift Package |
| input | the 30 wav files, as arguments | the 30 wavs bundled as app resources |
| prints RTF | yes | only what the runner prints |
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
(`sherpa-onnx/csrc/sherpa-onnx-offline.cc`, tag `v2.0.3`) prints, to stderr:

- `recognizer created in <x> s` — the load time, used as `load_s`;
- `Elapsed seconds: <x> s` — the decode time of **all** the wavs in one call,
  used as `decode_s`;
- `Real time factor (RTF): <elapsed> / <duration> = <rtf>` — used as `rtf`;
- `num threads: <n>` — must equal the thread count recorded in `threads`.

Two consequences, and both are protocol rules:

1. **The binary times the batch, not each file.** One call with 30 wavs gives
   one `decode_s` and one `rtf` for the run. Neither shipped CLI prints a time
   per file: `sherpa-onnx-offline-parallel` spreads the work over threads but
   still prints a single `Elapsed seconds` and a single RTF for the whole
   set. So with the pinned tools `rtf_p50` and `rtf_p95` stay `not run`, and
   only the run-level `rtf` is filled; a per-file time needs a runner that
   times each wav, which the pinned release does not contain.
2. **The binary prints no end-of-audio timestamp**, and an offline model has
   the whole file before it starts. So `latency_end_of_audio_s` is `not run`
   for it, by the rule in §7.

Getting it onto the phone:

- Build it from the pinned tag with the binary enabled:
  `SHERPA_ONNX_ENABLE_BINARY=ON SHERPA_ONNX_ENABLE_C_API=ON
  ./build-android-arm64-v8a.sh`. That script's own notes say to push
  `install/bin/sherpa-onnx-offline` together with `install/lib/lib*.so` and to
  run it from `adb shell`. The release also ships
  `sherpa-onnx-v2.0.3-android-aarch64-termux-shared.tar.bz2`, which carries
  `bin/` and `lib/`; it was built under Termux, so whether it starts in a plain
  `adb shell` must be checked on the phone before it is used. Either way,
  record which one ran in `tool_version`.
- `sherpa-onnx-version` is built and packaged next to it: run it and put the
  output in `tool_version`.
- The `parakeet-v3-int8` package is three model files plus the vocabulary:
  `encoder.int8.onnx`, `decoder.int8.onnx`, `joiner.int8.onnx` and
  `tokens.txt`. The model is an offline transducer, so it needs
  `--model-type=nemo_transducer`; without that flag the runtime loads the model
  twice to discover its type, and the extra load goes into `load_s`.

The call, with the model and the wavs in the phone's work directory:

```
LD_LIBRARY_PATH=<workdir>/lib <workdir>/bin/sherpa-onnx-offline \
  --model-type=nemo_transducer \
  --encoder=<workdir>/parakeet-v3-int8/encoder.int8.onnx \
  --decoder=<workdir>/parakeet-v3-int8/decoder.int8.onnx \
  --joiner=<workdir>/parakeet-v3-int8/joiner.int8.onnx \
  --tokens=<workdir>/parakeet-v3-int8/tokens.txt \
  --num-threads=<K> \
  <workdir>/wav/*.wav
```

`<K>` is fixed before the first run and never changed between phones or models,
because principle 4 of the plan compares CPU numbers at a fixed thread count.
The shell sorts the glob, so the file order is fixed; an iOS runner must sort
its `Bundle` listing the same way, so both phones decode the same sequence.

`adb`, from the Android SDK Platform-Tools, moves the binary, the libraries,
the model and the wavs. Record the `adb` version too.

### 3.2 iOS: a runner that does not exist yet

The `ios-swift/` directory at `2.0.3` contains only `SherpaOnnxAsr`, whose
`Model.swift` and `ViewController.swift` build **only**
`SherpaOnnxOnlineModelConfig` (streaming models) and read **only** the
microphone through `AVAudioEngine`. It cannot load `parakeet-v3-int8`, which is
an offline transducer (a `SherpaOnnxOfflineRecognizer` with
`sherpaOnnxOfflineTransducerModelConfig`), it has no documented import path for
wav files, and it prints no timings. There is no iOS equivalent of the
`android/` simulated-streaming demo to fall back on.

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
   and, unlike the Android CLI, per-file times for `rtf_p50` and `rtf_p95`.

This runner is not in this repo and was not built. Until one exists, nothing on
iOS is measured and the CSV has no iOS row with a number in it.

### 3.3 Rules for the tool, whichever phone

1. **Same version as the benchmark.** Use the sherpa-onnx version pinned in
   `THIRD_PARTY.md` (`2.0.3`). A build from another tag is a different
   measurement, so record the tag or the APK version in `tool_version` and keep
   the row.
2. **Write down what the tool was.** Name and version of the binary or the
   app, the ABI, the thread count, and whether the input was a wav file or the
   microphone.
3. **One model per run.** Do not swap model files underneath a tool between
   runs of the same row; start a new `run_id` instead.

Which confirmed candidates this covers, as of the T03 check:

| Candidate | Kind | Phone path at the time of writing |
|---|---|---|
| `parakeet-v3-int8` | STT | **Android:** the `sherpa-onnx-offline` CLI over the 30 wavs, `nemo_transducer`, `arm64-v8a` (§3.1). **iOS:** `not run`; the shipped Swift example is streaming and microphone only, and the offline runner of §3.2 does not exist yet |
| `whisper-small-ct2` | STT | `not run`: the pinned file is a CTranslate2 build, and CTranslate2 publishes no Android or iOS runtime package; its documented targets are x86-64 and ARM64 desktop and server CPUs, so there is no confirmed phone artefact for that exact file. A sherpa-onnx ONNX export of the same weights is a different file and would need its own row in `THIRD_PARTY.md` |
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

### Why the Piper voices are `not run` on the phone

Two independent blockers, and both have to be fixed before there is a file to
measure:

1. **The T03 file is not a sherpa-onnx VITS file.** The Piper voice ships as
   `<voice>.onnx` + `<voice>.onnx.json`, and the sherpa-onnx VITS path wants its
   own directory (`tokens.txt`, a lexicon, the model). The upstream conversion
   script `scripts/piper/add_meta_data.py` rewrites the `.onnx` in place to
   inject the ONNX metadata sherpa-onnx reads (`is_piper`, `sample_rate`,
   `has_espeak` and the rest) and writes `tokens.txt`. The converted `.onnx` is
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
   wav correctly before timing anything.
2. Record the start battery percentage and the start surface temperature, and
   note which sensor the temperature came from (see §7), in `temp_source`.
3. Cold run: start the tool fresh, run the 30 wavs once, and let the tool print
   its own numbers. This row is `repetition=cold`; it is the cold-load data and
   is not counted among the repetitions.
4. Repetitions: 3 more times, in the same state, over the same 30 wavs, with
   `repetition=1`, `2`, `3`.
5. Record the end battery percentage and the end surface temperature.
6. Battery-per-hour run: leave the STT tool looping over the same 30 wavs for a
   fixed wall-clock window (60 minutes is the default; use the same window on
   both phones) and read the battery before and after. On Android the CLI loops
   from the shell without a pause, because the goal is CPU time, not audio
   throughput; put the number of completed passes in `notes`. If the tool
   cannot loop over files and only records from the microphone, this metric is
   `not run`, with that reason written in the CSV. This row is
   `repetition=battery_loop` and is not one of the 3 repetitions.
7. Let the phone cool down for 10 minutes before the next model.

A note specific to the Android CLI: each repetition is a separate process, so
each row pays its own model load. There is no warm-model row, and `load_s` is
recorded on every row so the reader can see what the load was; do not subtract
it from `decode_s`.

Do the same for the second phone, then move to the next model.

## 7. Metrics

Read the number from the tool where it prints one, and say so in `mem_source`
or `notes`. Do not compute a metric from a different one.

Every metric below is **per run**, that is, per row of the CSV. With the Android
CLI a run is one call over 30 wavs, so its numbers are the batch's numbers:
`audio_s` is the total audio of the 30 files and `decode_s` is the total decode
time the binary printed.

| Metric | Column | How to get it | If the tool has no number |
|---|---|---|---|
| RTF | `rtf` | the real time factor the tool prints for the run (Android: the `Real time factor` line) | `not run`, or total decode seconds ÷ total audio seconds if the tool prints both, noted as such |
| RTF spread | `rtf_p50`, `rtf_p95` | the percentiles over the per-file RTFs, only when the tool prints a time per file | `not run`; the Android CLI prints only the batch total |
| Latency from the end of the audio to the final text, **offline file decode** | `latency_end_of_audio_s` | not a separate number: the whole file is on disk before the decoder starts, so the post-audio cost is exactly `decode_s`. Leave this column `not run` and read `decode_s` | `not run` |
| Latency from the end of the audio to the final text, **real-time (1×) input** | `latency_end_of_audio_s` | the tool's own end-of-audio timestamp, or total time for the file minus `audio_s`, which is only valid when the audio was fed at 1×; write which of the two it was in `notes` | `not run` |
| Audio duration | `audio_s` | the sum of the wav headers of the run | never unknown |
| Decode seconds | `decode_s` | the tool's timing for the run (Android: the `Elapsed seconds` line) | `not run` |
| Model load seconds | `load_s` | the tool's load time (Android: the `recognizer created in` line) | `not run` |
| Threads | `threads` | the number the tool ran with (Android: `--num-threads`, echoed as `num threads`); fixed before the first run | never unknown |
| Peak memory | `peak_mem_mb` | the peak the tool reports | else the largest PSS from `adb shell dumpsys meminfo <package>` sampled right after the run, marked as PSS-after, not peak; else the largest `VmHWM` read from `/proc/<pid>/status` while the process runs, marked as sampled; else `not run`. The Android CLI reports no memory itself |
| Battery while the tool loops | `battery_pct_per_hour` | battery level before and after the fixed window, divided by the window in hours | `not run` |
| Battery level | `battery_start_pct`, `battery_end_pct` | `adb shell dumpsys battery \| grep level`, or the iOS settings screen | `not run` |
| Surface temperature at start and end | `start_temp_c`, `end_temp_c` | a contact or IR thermometer on the back of the phone, next to the SoC, taken at the same spot both times. `temp_source` says which sensor it was | `not run` if the owner has no thermal probe |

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
- `failures`: files that produced no text, and which ones;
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
- `cold`, `1`, `2`, `3`: `n_wavs=30`, `audio_s`, `decode_s`, `rtf`, `load_s`,
  `threads` and the battery/temperature fields are filled when the tool gives
  them. `loop_minutes` and `battery_pct_per_hour` are `not run`.
- `battery_loop`: `loop_minutes`, `battery_start_pct`, `battery_end_pct` and
  `battery_pct_per_hour` are filled. `n_wavs` is the total decoded in the
  window and `audio_s` the total audio of those wavs; `decode_s`, `rtf`,
  `rtf_p50`, `rtf_p95`, `load_s` and `latency_end_of_audio_s` are `not run`,
  because the value of the row is the battery, not the speed.
- `rtf_p50` and `rtf_p95` are filled only when a per-file timing exists (see
  the appendix); otherwise `not run`. They are never derived from the run-level
  `rtf`.
- `input` takes `wav_batch` or `microphone`. A `microphone` row cannot fill
  `audio_s`, so it cannot be scored and should not be a measurement row at all;
  it is only for the interactive check of §6 step 1.

Optional appendix, only when the tool prints a time per file: a second CSV with
`run_id,utterance_id,audio_s,decode_s,rtf`, one row per wav, from which the
`rtf_p50` and `rtf_p95` of the run row are read. Without it those two cells stay
`not run`.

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
- The offline CLI decodes the whole batch after the audio is already on disk,
  so its numbers say nothing about a live microphone session. `decode_s` is the
  cost of transcribing a finished file, and no `latency_end_of_audio_s` exists
  for it.
- The Android CLI prints one `decode_s` and one `rtf` per call, so a single
  number can hide a slow file. That is why `rtf_p50` and `rtf_p95` are columns
  and why they stay `not run` rather than being guessed.
- The battery-per-hour number depends on the screen, the radio state and the
  loop's duty cycle. It is comparable only between runs of this protocol, not
  to a vendor's published figure.
- iOS has no measurement tool yet (§3.2), so an iOS column would today be
  `not run` in every cell.
- Three candidate groups have no confirmed phone file today (§3, §4). `not run`
  there is a finding, not an omission.
