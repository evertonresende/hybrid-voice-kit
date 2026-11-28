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

- speed: real time factor (RTF), and the latency from the end of the audio to
  the final text;
- resources: peak memory when the tool shows it, battery per hour while the
  demo loops, and temperature at the start and the end of a repetition.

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
[THIRD_PARTY.md](../THIRD_PARTY.md). Two host tools are used to get the runtime
and the audio onto the phone:

- **Android:** `adb`, from the Android SDK Platform-Tools. Install the APK or
  push the files with `adb`; record the `adb` version too.
- **iOS:** the sherpa-onnx example app, built with Xcode from the runtime's own
  `ios-swift` project and run on the device. Record the Xcode version and the
  iOS deployment target.

Rules for the tool:

1. **Same version as the benchmark.** Use the sherpa-onnx version pinned in
   `THIRD_PARTY.md` (`2.0.3`). The prebuilt demo APKs are published per release
   and may lag that version, so check which release the APK came from: either
   build the demo from the pinned source, or record the APK's own version in
   the results. A demo from another version is a different measurement.
2. **Write down what the tool was.** Name and version of the APK, the
   command-line binary, or the example app; the ABI; and whether the input was
   a wav file or the microphone.
3. **One artefact per model.** The prebuilt demos ship one model each. Install
   the demo that matches the model under test, and do not swap the model
   files underneath a demo unless the demo documents that.

Which confirmed candidates this covers, as of the T03 check:

| Candidate | Kind | Phone path at the time of writing |
|---|---|---|
| `parakeet-v3-int8` | STT | the sherpa-onnx simulated-streaming demo built for `parakeet_tdt_0.6b_v3`, `arm64-v8a` |
| `whisper-small-ct2` | STT | `not run`: the pinned file is a CTranslate2 build, and CTranslate2 publishes no Android or iOS runtime package; its documented targets are x86-64 and ARM64 desktop and server CPUs, so there is no confirmed phone artefact for that exact file. A sherpa-onnx ONNX export of the same weights is a different file and would need its own row in `THIRD_PARTY.md` |
| `kokoro-pt-pf_dora`, `kokoro-pt-pm_alex` | TTS | `not run`: the sherpa-onnx Kokoro build wires English and Chinese, so pt-BR phonemization is not supported there yet (see the note in `THIRD_PARTY.md`) |
| `piper-pt-faber`, `piper-pt-cadu` | TTS | `not run`: the Piper voice ships as `.onnx` + `.onnx.json`, while the sherpa-onnx VITS path wants its own model directory (`tokens.txt`, lexicon, model). That conversion was not done in T03, so no confirmed phone file exists yet |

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
3. Copy the 30 wavs to the phone:

   ```
   adb push <wav dir> /sdcard/Download/voice-kit
   ```

   On iOS, use the example app's documented import path, or the app's bundle.

The wavs are **never** committed. `data/` is in `.gitignore`, and the sample
ids are already the only part that goes into git.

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
- [ ] no other app in the foreground, and a fresh app start for each
      repetition.

## 6. Procedure

For one model on one phone:

1. Install or start the tool for the model, and check that it transcribes one
   wav correctly before timing anything.
2. Record the start battery percentage and the start temperature, and note
   which sensor the temperature came from (see §7).
3. Cold run: start the app (or the command-line tool) fresh, run the 30 wavs
   once, and let the tool print its own numbers. This run is the cold-load
   data; keep it apart from the repetitions.
4. Repetitions: 3 times, in the same state, over the same 30 wavs.
5. Record the end battery percentage and the end temperature.
6. Battery-per-hour run: turn the *wake word* on only if the tool has one;
   otherwise leave it off. Leave the STT demo looping over the same 30 wavs
   for a fixed wall-clock window (60 minutes is the default; use the same
   window on both phones), and read the battery before and after. If the tool
   cannot loop over files and only records from the microphone, this metric is
   `not run`, with that reason written in the CSV.
7. Let the phone cool down for 10 minutes before the next model.

Do the same for the second phone, then move to the next model.

## 7. Metrics

Read the number from the tool where it prints one, and say so in `mem_source`
or `notes`. Do not compute a metric from a different one.

| Metric | Column | How to get it | If the tool has no number |
|---|---|---|---|
| RTF | `rtf` | the real time factor the tool prints | `not run`, or decode seconds ÷ audio seconds if the tool prints both, noted as such |
| Latency from the end of the audio to the final text | `latency_end_of_audio_s` | the tool's own end-of-utterance timestamp; for a file input, the tool's total time for that file minus its audio duration | `not run` |
| Audio duration | `audio_s` | from the wav header | never unknown |
| Decode seconds | `decode_s` | the tool's timing for the file | `not run` |
| Peak memory | `peak_mem_mb` | the peak the tool reports | else the largest PSS from `adb shell dumpsys meminfo <package>` sampled right after the run, marked as PSS-after, not peak; else `not run` |
| Battery while the demo loops | `battery_pct_per_hour` | battery level before and after the fixed window, divided by the window in hours | `not run` |
| Battery level | `battery_start_pct`, `battery_end_pct` | `adb shell dumpsys battery \| grep level`, or the iOS settings screen | `not run` |
| Temperature at start and end | `start_temp_c`, `end_temp_c` | `adb shell dumpsys battery \| grep temperature`, which reads the battery sensor in tenths of a degree, and is **not** a surface probe | `not run` if the owner has no thermal probe; the column name stays, the note says which sensor it was |

On iOS there is no `adb`: read the battery and the temperature from the
system UI by hand, and write `not run` for anything the example app does not
print.

Other columns:

- `wake_word`: `off`, or `on` when a wake word tool exists and was used;
- `failures`: files that produced no text, and which ones;
- `notes`: anything that differs from this protocol, including a deviation in
  the conditions.

## 8. CSV template

One row per run: per phone, per model, per repetition. Keep the file outside
git until the numbers are written up; the write-up copies the numbers only
from the rows that were actually filled.

```
role,device_model,chip,ram_gb,os,date,run_id,backend_id,tool,tool_version,abi,input,repetition,audio_s,decode_s,rtf,latency_end_of_audio_s,peak_mem_mb,mem_source,battery_start_pct,battery_end_pct,loop_minutes,battery_pct_per_hour,wake_word,start_temp_c,end_temp_c,failures,notes
```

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
- The battery-per-hour number depends on the screen, the radio state and the
  loop's duty cycle. It is comparable only between runs of this protocol, not
  to a vendor's published figure.
- Three candidate groups have no confirmed phone file today (§3). `not run`
  there is a finding, not an omission.
