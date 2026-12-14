# Plan: round 1 (M2, M3 v0, M4 in Python)

Rules for every task: [AGENTS.md](../AGENTS.md). This plan was written on 2026-11-28 from the code at commit `0605551` (the idea document only, no code yet).

Out of round 1: the mobile app, M5 (a real-time event API), and running the phone protocol on real phones.

## Definition of done

- **B1. Python project.** `pyproject.toml`, `src/`, `tests/`. `.venv/bin/python -m pytest` is green, and the GitHub Actions test workflow is green on the last commit.
- **B2. M2, benchmark in Python.**
  - Speech to text with at least 2 on-device models and text to speech with at least 2 voices, in pt-BR, on a fixed sample of the FLEURS `pt_br` test split.
  - Run on Colab.
  - `docs/BENCHMARKS.md` has WER, latency/RTF, memory and the machine, for every model and voice.
  - `docs/PHONE_PROTOCOL.md` says how the owner measures the same models on 2 phones.
- **B3. M3 v0, decision model.**
  - A dataset of pt-BR phrases for a CLOSED list of generic intents.
  - A small decision model (a backbone of at most 1.5B parameters + a decision head) trained on Colab.
  - `docs/DECISION_MODEL.md` has accuracy, calibration (ECE) and the share of turns sent to the server at the chosen threshold.
- **B4. M4, reference pipeline in Python.** One command line: wav → wake word → VAD → STT → decision → chat-completions text server → TTS → wav. It has an end-to-end test with a fake server, and the log shows the latency of each stage.
- **B5. Honest docs.** The README shows the real state of each milestone. `THIRD_PARTY.md` lists every new source with its licence.
- **B6. Leak sweep.** Leak sweep done by the Reviewer.

## Milestones outside round 1

### M1 record

Moved to [MILESTONES.md](MILESTONES.md#m1-record).

### M5 scope

Moved to [MILESTONES.md](MILESTONES.md#m5-scope).

## Gates

| Gate | Meaning |
|---|---|
| none | Runs on the local machine or in CI: code, tests, docs, small scripts. |
| GPU | Needs a Colab runtime. Never on the local machine. |
| DONO | Only the repo owner can do or decide it (history rewrite, private files, a licence call). |

## Principles

1. **Split every heavy piece in three.** Light code tested locally with stubs (gate none) → Colab run, first a smoke run with `--limit`, then the full run (GPU) → write-up of the numbers (none). Each GPU task has three parts:
   - **a**, the script: an editing child; it is pushed, and its CI is green, before the run;
   - **b**, the run: a GPU executor. It runs only code that is already on GitHub, at a SHA whose CI is green. It edits nothing in the repo, and it hands the result files and the cell log over in a directory outside the repo that the orchestrator names;
   - **c**, the results: an editing child copies those files into the repo, unchanged, and writes the Status.
2. **Light imports.** The default and `dev` dependencies are `numpy`, `pytest` and `ruff` only. Heavy libraries (torch, onnxruntime, transformers, the speech runtimes) live in the extras `bench`, `train` and `pipeline`. Those extras are never installed locally or in CI. Heavy imports happen only inside the functions that load a real model. Each module that has such a function has a test that checks that importing it loads none of them.
3. **Every number has its run.** Each result JSON carries a run record: UTC date, command line, git SHA, Python, platform, CPU model, cores, RAM, GPU or none, and the versions of the packages used. Docs copy numbers only from committed JSON. Anything not executed is written as `not run`.
4. **One Colab machine for M2.** One GPU runtime. The on-device candidates are forced to the CPU with a fixed thread count, because a phone has no GPU like that. Only the reference ASR of the TTS check uses the GPU. The CPU model is recorded.
5. **Green CI first.** A Colab run uses a commit whose CI is already green. The history rewrite of D1 (T28) happens before the first Colab run, because the runs record the SHA.
6. **No re-tuning after the test numbers.** Thresholds and temperatures are chosen on validation only. The test set is scored once.
7. **A failure on Colab becomes a fix task `F-xx`:** a local test that reproduces it (red), the fix (green), then the GPU step runs again.
8. **Licences come first.** No model, voice or dataset is downloaded before T03 confirms its licence. A licence doubt that changes the result is a BLOQUEIO for the orchestrator.

## Layout

| Path | In git | What |
|---|---|---|
| `src/hybrid_voice_kit/` | yes | the package: `runinfo.py`, `metrics.py`, `bench/`, `decision/`, `pipeline/` |
| `tests/` | yes | light tests only (stubs, tiny synthetic data) |
| `colab/` | yes | short shell scripts run from a Colab cell |
| `benchmarks/results/` | yes | result JSON files (numbers + run record, no audio) |
| `eval/` | yes | the hand-written decision test set (text only) |
| `artifacts/decision_v0/` | yes | the trained decision head + its config, < 100 KB in total |
| `artifacts/wake_v2/` | yes, from T32a | the wake word head and its `wake.json` (D-W2); the two feature models of D-W1 are never in git |
| `data/`, `models/`, `out/`, `.venv/` | no | downloads, audio and caches (`.gitignore`) |

## Order and dependencies

```mermaid
flowchart TD
  D1["D1 Footer of the first commit<br/>DONO: rewrite"]
  D2["D2 Wake word model for the real pipeline run<br/>DONO: stub, reopened by D-W1"]
  D3["D3 Phone coverage of the M2 candidates<br/>DONO: A and B yes"]
  T01["T01 Python project skeleton<br/>none"]
  T02["T02 Light test workflow in CI<br/>none"]
  T03["T03 Licence check and THIRD_PARTY.md<br/>none"]
  T04["T04 Run record and text metrics<br/>none"]
  T05["T05 FLEURS pt_br sample and manifest<br/>none"]
  T06["T06 STT benchmark runner<br/>none"]
  T07["T07 TTS benchmark runner<br/>none"]
  T27["T27 Whisper small int8 for sherpa-onnx<br/>none"]
  T28["T28 History rewrite of D1<br/>none, push DONO"]
  T08a["T08a M2 Colab script<br/>none"]
  T08b["T08b STT run on Colab<br/>GPU"]
  T08c["T08c STT results into the repo<br/>none"]
  T09b["T09b TTS run on Colab<br/>GPU"]
  T09c["T09c TTS results into the repo<br/>none"]
  T10["T10 docs/BENCHMARKS.md from the results<br/>none"]
  T11["T11 docs/PHONE_PROTOCOL.md<br/>none"]
  T12["T12 Intent list and phrase generator<br/>none"]
  T13["T13 Hand-written test set<br/>none"]
  T14["T14 Calibration and routing metrics<br/>none"]
  T15["T15 Decision model training code<br/>none"]
  T16a["T16a M3 Colab script<br/>none"]
  T16b["T16b Train and score on Colab<br/>GPU"]
  T16c["T16c M3 results into the repo<br/>none"]
  T17["T17 docs/DECISION_MODEL.md from the results<br/>none"]
  T18["T18 Pipeline core with stub stages<br/>none"]
  T19["T19 Chat-completions text client and fake server<br/>none"]
  T20["T20 Pipeline CLI and end-to-end test<br/>none"]
  T21["T21 Real wake word and VAD backends<br/>none"]
  T22["T22 Real STT, decision and TTS backends in the CLI<br/>none"]
  T23a["T23a M4 run code and script<br/>none"]
  T23b["T23b M4 run on Colab<br/>GPU"]
  T23c["T23c M4 results into the repo<br/>none"]
  T24["T24 README state and THIRD_PARTY.md audit<br/>none"]
  T25["T25 Leak sweep<br/>none"]
  T26["T26 Final check of B1–B6<br/>none"]
  F01["F-01 Colab setup without stale torch extensions<br/>none"]
  F02["F-02 Tokenizer config of the reference ASR<br/>none"]
  F03["F-03 Reference ASR on clips over 30 s<br/>none"]
  F04["F-04 Whisper small CT2 audio without PyAV<br/>none"]
  F05["F-05 Refusal of the loop's parser and the whole-log redaction<br/>none"]
  F06["F-06 Portuguese words of the T25 review in the sweep list<br/>none"]
  DW1["D-W1 Feature models of the wake word v2<br/>DONO: measuring only"]
  DW2["D-W2 Where the wake word head lives<br/>recommended: artifacts/wake_v2"]
  DW3["D-W3 The wake word of v2<br/>recommended: the word of v1"]
  DW5["D-W5 Turn voice of the real-wake M4 run<br/>recommended: the voice of T23b"]
  DW6["D-W6 Colab time of the wake word v2<br/>DONO: local + block 1"]
  HEAD["The trainer repo's final head folder<br/>outside this repository"]
  T29["T29 Wake manifest, warm-up and --wake-dir<br/>none"]
  T30["T30 Real-wake path of measure and the report<br/>none"]
  T31["T31 Feature-model fetch and their THIRD_PARTY.md rows<br/>none"]
  T32a["T32a The wake word head into the repo<br/>none"]
  T32b["T32b Real-wake M4 run on Colab<br/>GPU, Colab time DONO"]
  T32c["T32c Real-wake M4 results into the repo<br/>none"]
  T33["T33 README, BENCHMARKS and the M1 record of the wake word v2<br/>none"]
  T01 --> T02
  T01 --> T04
  T01 --> T05
  T03 --> T05
  T03 --> T06
  T04 --> T06
  T05 --> T06
  T03 --> T07
  T04 --> T07
  T05 --> T07
  D3 --> T27
  T06 --> T27
  T11 --> T27
  D1 --> T28
  T05 --> T08a
  T06 --> T08a
  T07 --> T08a
  T27 --> T08b
  T02 --> T08b
  T08a --> T08b
  T28 --> T08b
  T08b --> T08c
  T08b --> T09b
  T09b --> T09c
  T08c --> T10
  T09c --> T10
  T03 --> T11
  T05 --> T11
  T01 --> T12
  T12 --> T13
  T12 --> T14
  T03 --> T15
  T04 --> T15
  T12 --> T15
  T14 --> T15
  T13 --> T16a
  T15 --> T16a
  T02 --> T16b
  T16a --> T16b
  T28 --> T16b
  T16b --> T16c
  T16c --> T17
  T01 --> T18
  T12 --> T18
  T18 --> T19
  T18 --> T20
  T19 --> T20
  T03 --> T21
  T20 --> T21
  T06 --> T22
  T07 --> T22
  T15 --> T22
  T21 --> T22
  D2 --> T23a
  T10 --> T23a
  T16c --> T23a
  T22 --> T23a
  T23a --> T23b
  T23b --> T23c
  T10 --> T24
  T11 --> T24
  T17 --> T24
  T23c --> T24
  T27 --> T24
  T24 --> T25
  T28 --> T25
  T25 --> T26
  T08a --> F01
  T16a --> F01
  F01 --> T08b
  F01 --> T16b
  T07 --> F02
  T08a --> F02
  F01 --> F02
  T07 --> F03
  F02 --> F03
  F02 --> T08b
  F03 --> T08b
  T06 --> F04
  T27 --> F04
  F04 --> T08b
  T23a --> F05
  T23b --> F05
  F05 --> T25
  T25 --> F06
  F06 --> T26
  D2 --> DW1
  DW1 --> DW2
  T29 --> T30
  DW5 --> T30
  DW1 --> T31
  T30 --> T31
  DW2 --> T32a
  T31 --> T32a
  HEAD --> T32a
  T32a --> T32b
  DW6 --> T32b
  T32b --> T32c
  T32c --> T33
```

The "Depends on" column below is the source of truth; the graph is drawn from it. The order in which the open tasks run is in "Execution order" below the table.

| Id | Title | Block | Gate | Depends on | Effort |
|---|---|---|---|---|---|
| D1 | Decide on the footer of the first commit | — | DONO | — | decided 2026-11-28: rewrite (T28) |
| D2 | Wake word model for the real pipeline run | B4 | DONO | — | decided 2026-11-28: stub; reopened 2026-12-01 by D-W1 |
| D3 | Phone coverage of the M2 candidates | B2 | DONO | — | decided 2026-11-28: A and B yes (T27) |
| D-W1 | Feature models of the wake word v2 | wake v2 | DONO | D2 | decided 2026-12-01: measuring only |
| D-W2 | Where the wake word head lives | wake v2 | none; recommended, applied with the owner's authorization | D-W1 | applied 2026-12-01: `artifacts/wake_v2/` |
| D-W3 | The wake word of v2 | wake v2 | none; recommended, applied with the owner's authorization | — | applied 2026-12-01: the word of v1 |
| D-W5 | Turn voice of the real-wake M4 run | wake v2 | none; recommended, applied with the owner's authorization | — | applied 2026-12-01: `kokoro-pt-pf_dora`, latency and integration only |
| D-W6 | Colab time of the wake word v2 | wake v2 | DONO | — | decided 2026-12-01: local + block 1; T32b is outside block 1 |
| T01 | Python project skeleton | B1 | none | — | 1 h |
| T02 | Light test workflow in CI | B1 | none | T01 | 1 h |
| T03 | Licence check and `THIRD_PARTY.md` | B2, B3, B5 | none | — | 2–3 h |
| T04 | Run record and text metrics | B2 | none | T01 | 2 h |
| T05 | FLEURS `pt_br` sample and manifest | B2 | none | T01, T03 | 2 h |
| T06 | STT benchmark runner | B2 | none | T03, T04, T05 | 3 h |
| T07 | TTS benchmark runner | B2 | none | T03, T04, T05 | 3 h |
| T27 | Whisper small int8 for sherpa-onnx | B2 | none; the DONO licence confirmation is in (owner, 2026-11-28) | D3, T06, T11 | 2 h |
| T28 | History rewrite of D1 | B6 | none; the force-push is DONO (decided in D1) | D1 | 1 h, plus the review |
| T08a | M2 Colab script | B2 | none | T05, T06, T07 | 2–3 h |
| T08b | STT run on Colab | B2 | GPU | T02, T08a, T27, T28, F-01, F-02, F-03, F-04 | see the estimate |
| T08c | STT results into the repo | B2 | none | T08b | 0.5 h |
| T09b | TTS run on Colab | B2 | GPU | T08b (same runtime session and script) | see the estimate |
| T09c | TTS results into the repo | B2 | none | T09b | 0.5 h |
| T10 | `docs/BENCHMARKS.md` from the results | B2 | none | T08c, T09c | 2 h |
| T11 | `docs/PHONE_PROTOCOL.md` | B2 | none | T03, T05 | 2 h |
| T12 | Intent list and phrase generator | B3 | none | T01 | 3 h |
| T13 | Hand-written test set | B3 | none | T12 | 2 h |
| T14 | Calibration and routing metrics | B3 | none | T12 | 2–3 h |
| T15 | Decision model training code | B3 | none | T03, T04, T12, T14 | 3 h |
| T16a | M3 Colab script | B3 | none | T13, T15 | 1 h |
| T16b | Train and score the decision model on Colab | B3 | GPU | T02, T16a, T28, F-01 | see the estimate |
| T16c | M3 results into the repo | B3 | none | T16b | 0.5 h |
| T17 | `docs/DECISION_MODEL.md` from the results | B3 | none | T16c | 2 h |
| T18 | Pipeline core with stub stages | B4 | none | T01, T12 | 3 h |
| T19 | Chat-completions text client and fake server | B4 | none | T18 | 2 h |
| T20 | Pipeline CLI and end-to-end test | B4 | none | T18, T19 | 2–3 h |
| T21 | Real wake word and VAD backends | B4 | none | T03, T20 | 2 h |
| T22 | Real STT, decision and TTS backends in the CLI | B4 | none | T06, T07, T15, T21 | 2 h |
| T23a | M4 run code and script | B4 | none | D2, T10, T16c, T22 | 3 h |
| T23b | M4 run on Colab | B4 | GPU | T23a | see the estimate |
| T23c | M4 results into the repo | B4 | none | T23b | 1 h |
| T24 | README state and `THIRD_PARTY.md` audit | B5 | none | T10, T11, T17, T23c, T27 | 2 h |
| T25 | Leak sweep | B6 | none | T24, T28, F-05 | 1 h |
| T26 | Final check of B1–B6 | all | none | T25, F-06 | 1 h |
| T29 | Wake manifest, warm-up and `--wake-dir` | wake v2 | none | — | 4 h |
| T30 | Real-wake path of `measure` and the report | wake v2 | none | T29, D-W5 | 4 h |
| T31 | Feature-model fetch and their `THIRD_PARTY.md` rows | wake v2 | none | D-W1, T30 | 3 h |
| T32a | The wake word head into the repo | wake v2 | none | D-W2, T31, the trainer repo's final head folder | 0.5 h |
| T32b | Real-wake M4 run on Colab | wake v2 | GPU; the Colab time is DONO | T32a, D-W6 | see the estimate |
| T32c | Real-wake M4 results into the repo | wake v2 | none | T32b | 1 h |
| T33 | README, BENCHMARKS and the M1 record of the wake word v2 | wake v2 | none | T32c | 2 h |
| F-01 | Colab setup without stale torch extensions | B2, B3 | none | T08a, T16a | 1 h |
| F-02 | Tokenizer config of the reference ASR | B2 | none | T07, T08a, F-01 | 0.5 h |
| F-03 | Reference ASR on clips over 30 s | B2 | none | T07, F-02 | 0.5 h |
| F-04 | Whisper small CT2 audio without PyAV | B2 | none | T06, T27 | 0.5 h |
| F-05 | Refusal of the loop's parser and the whole-log redaction | B4, B6 | none | T23a, T23b | 1 h, plus the review |
| F-06 | Portuguese words of the T25 review in the sweep list | B6 | none | T25 | 0.5 h, plus the review |

Effort is implementation time. The GPU parts are in hours of a connected Colab runtime, in the estimate below; none of them has been measured.

## Execution order (from 2026-11-28, after the first T16b attempt)

Done: T01–T07, T11–T15, T18–T22, T28 and T16a. The first T16b attempt (at `3beea88`, 2026-11-28) failed in `smoke`, and F-01 is its fix (principle 7). The owner answered both open questions on 2026-11-28: `whisper ok` for the licence of the T27 export repo, which has no licence file of its own, and `GPL T23 ok` for the GPL reading of T23 (see "Owner decisions of 2026-11-28"). The table below is the order as it was planned. Its state on 2026-11-28: orders 1–8 are done, order 5 being the second T16b attempt, at `e26c06f`; orders 4, 6, 7 and 8 went out in one push on 2026-11-28, at `b3daa34`, and its CI run `46183896070` of `tests.yml` is `success` for `tests (3.11)` and `tests (3.13)`. Order 9 ran on 2026-11-28 at `570658b` and failed in the smoke, with T09b not run (T08b Status); F-04 is its fix (principle 7), so the queue resumes at order 9a. Order 9b also used to wait for an owner question that F-04 raises: the licence of PyAV, which faster-whisper installs and imports. The owner answered it on 2026-11-29 (`PyAV ok no bench`, "Owner decisions"), so the yes path holds and order 9b no longer waits for it. The owner approved the M2 run (`M2 ok`, "Owner decisions of 2026-11-28"). Rules for the order:

- one editing child at a time, and each edit is reviewed before its push;
- T28 comes before any Colab run, because the runs record SHAs and T28 changes them all;
- a GPU executor runs only code that is already on GitHub, at a SHA whose CI is green, and edits nothing (principle 1);
- a push happens only when the orchestrator orders it.

| Order | Who | What | Ends with |
|---|---|---|---|
| 1 | editing child | T08a, review, push | green CI |
| 2 | editing child | F-01, review, push. It edits the script of order 1, so it starts after that push | green CI on a tip that holds T08a and F-01 |
| 3 | editing child | F-02, review, push. It edits the files of order 2, so it starts after that push. It may run while order 5 runs, because the GPU executor edits nothing | green CI on a tip that holds F-01 and F-02 |
| 4 | editing child | F-03, review, push. It edits `bench/tts.py` and `tests/test_bench_tts.py`, as order 3 does, so it starts after that push | green CI on a tip that holds F-02 and F-03 |
| 5 | GPU executor | T16b, second attempt, in a runtime session of its own, at the tip of order 2 (T16b "Before the session") | the hand-over files and the cell log |
| 6 | editing child | T16c, review, push | green CI |
| 7 | editing child | T17, review, push | green CI |
| 8 | editing child | T27 once the owner answers, review, push. On a no, the orchestrator drops `whisper-small-int8` from D3-A and T08 instead, and T08b measures the other two ids. The owner answered `whisper ok` on 2026-11-28, so the id stays | green CI |
| 9 | GPU executor | one runtime session at a green tip that holds orders 1, 2, 3, 4 and 8: T08b, then T09b. Ran on 2026-11-28 at `570658b`: the smoke failed, so T09b did not run (T08b Status) | the hand-over files and the cell log |
| 9a | editing child | F-04, review, push. It edits `bench/stt.py` and `tests/test_bench_stt.py`, which T27 (order 8) also edits. Pushed on 2026-11-29 at `e4f2168`; run `46208113349` on `e4f2168bc6e080e8a89f91c77358d4fcb8d1f7b3` is `success` for both `tests (3.11)` and `tests (3.13)` | green CI on a tip that holds F-04 |
| 9b | GPU executor | a new runtime session at a green tip that holds orders 1, 2, 3, 4, 8 and 9a: T08b again from the start, then T09b in the same session (≈ 2.4 h, "Colab runtime estimate"). The second attempt runs in parallel, from `8e0b223`; no result of it is recorded. It waited for the owner's answer on PyAV (F-04 Facts, Licence of PyAV): that answer came on 2026-11-29 (`PyAV ok no bench`, "Owner decisions"), so the yes path holds and this order no longer waits for it. The no path is the alternative that was not taken; it would also wait for another green tip: one that holds the change that removes `whisper-small-ct2` from `BACKENDS`, from the downloads and from `STT_IDS` (the list the `stt` loop of `colab/m2_bench.sh`, line 137, walks in the smoke and in the full run), and leaves `av` out of `setup` (F-04 Facts) | the hand-over files and the cell log |
| 10 | editing child | T08c and T09c, one commit each, review, push. Pushed on 2026-11-29 at `b15729e`; run `46270102491` on `b15729e86e4063b20d80b7da76de583d6ceccfdf` is `success` for both `tests (3.11)` and `tests (3.13)` | green CI |
| 11 | editing child | T10, review, push. Pushed on 2026-11-29 at `04d9161`; run `46273814050` on `04d9161e9ac94bf46016f1b5e5cdeaeedd617b59` is `success` for both `tests (3.11)` and `tests (3.13)` | green CI |
| 12 | editing child | T23a, review, push; the GPL reading of T23 is confirmed first. Pushed on 2026-11-29 at `1ef36cc`; run `46301180795` on `1ef36cce90390ca5396dcebff3b2a70df245a346` is `success` for both `tests (3.11)` and `tests (3.13)` | green CI |
| 13 | GPU executor | a runtime session of its own: T23b | the hand-over file and the cell log |
| 14 | editing child | T23c, review, push. Pushed on 2026-11-29 at `7a1469e`; run `46319719758` on `7a1469e5ab50bbbb039f2395f668439515841dd5` is `success` for both `tests (3.11)` and `tests (3.13)` | green CI |
| 14a | editing child | F-05, review, push. Not during order 13: the T23b executor reads the local checkout until it hands over. Not before order 14 either: if T23b fails, its fix (principle 7) comes first and may edit `measure.py` too, and T23c brings the numbers in while the hand-over is fresh; F-05 changes no number T23b measures. Before order 15, because T24 puts the CLI into the README's Quick start, and before order 16, because the T25 sweep needs this leak class closed. Pushed on 2026-11-29 at `7a1469e`; run `46319719758` on `7a1469e5ab50bbbb039f2395f668439515841dd5` is `success` for both `tests (3.11)` and `tests (3.13)` | green CI on a tip that holds F-05 |
| 15 | editing child | T24, review, push. Pushed on 2026-12-01 at `1479522`; run `46682159796` on `1479522198ed666b1ec902c7044edaa2a49ffb49` is `success` for both `tests (3.11)` and `tests (3.13)` | green CI |
| 16 | Reviewer | T25, review, push. Pushed on 2026-12-01 at `41f50b6`; run `46725702047` on `41f50b6fb0d10c495b1794c3d82b49ed9de21fe8` is `success` for both `tests (3.11)` and `tests (3.13)` | the sweep report |
| 16a | planner | F-06, review, push. After order 16, because `41f50b6`, which order 16 pushed, quoted the final T25 re-check in Portuguese, and the sweep of R3-2 of T25 read 42 of its words as unknown terms. Before order 17, because T26 runs that sweep for B6. Applied directly on 2026-12-01, on top of `fd48b8b`; the review returned APPROVED at `75e02c8`. Pushed on 2026-12-01 at `75e02c8`; run `46748291404` on `75e02c8ec98865b8b7dd6fed2935e1b3b10f0734` is `success` for both `tests (3.11)` and `tests (3.13)` | green CI on a tip where the sweep of R3-2 of T25 prints `out 0` |
| 17 | editing child | T26, review, push. Pushed on 2026-12-01 at `c4f252e`; run `46756668692` on `c4f252e95606242725f0cf35f6503fd89c636918` is `success` for both `tests (3.11)` and `tests (3.13)` | the final check |
| 18 | planner | the wake word v2 record: "Wake word v2", D-W1–D-W6 and T29–T33 in this plan, review, push. The review returned APPROVED at `43a875f`, after two rounds of correction. Pushed on 2026-12-02 at `43a875f`; run `46782269059` on `43a875fc76eaad28a6d5ecc23251d03cf2411093` is `success` for both `tests (3.11)` and `tests (3.13)` | green CI |
| 19 | editing child | T29, review, push. It needs nothing from outside this repository. The review returned APPROVED at `ab4be5c`, after 1 round of correction. Pushed on 2026-12-02 at `ab4be5c`; run `46787892141` on `ab4be5c8ce1c4a7dea9c241fb44f3e336ad95265` is `success` for both `tests (3.11)` and `tests (3.13)` | green CI on a tip that holds T29 |
| 20 | editing child | T30, review, push. After order 19, because it reuses `read_wake_manifest` and the loop's `--wake-dir` of T29. The review returned APPROVED at `20dba96`, after 2 rounds of correction. Pushed on 2026-12-02 at `20dba96`; run `46795370684` on `20dba963952a64c45ac60c87280fba64723ab84c` is `success` for both `tests (3.11)` and `tests (3.13)` | green CI on a tip that holds T29 and T30 |
| 21 | editing child | T31, review, push. After order 20, because the script calls the `measure` flags of T30; D-W1 is decided. The review returned APPROVED at `5951f9b`, after 3 rounds of implementer correction and a 4th round the planner fixed directly. Pushed on 2026-12-02 at `5951f9b`; run `46845417008` on `5951f9ba3a897c16d2e3c95f3bed74a145753a92` is `success` for both `tests (3.11)` and `tests (3.13)` | green CI on a tip that holds T30 and T31 |
| 22 | editing child | T32a, review, push. It waits for the trainer repo's final head folder | green CI on a tip that holds T31 and T32a |
| 23 | GPU executor | T32b, in a runtime session of its own, at the tip of order 22. It waits for the owner's approval of its Colab time (D-W6) | the hand-over files and the cell log |
| 24 | editing child | T32c, review. It is not pushed alone: between orders 24 and 25 the JSON and §6 would say `real` while the README and the §6 prose still say stub | a reviewed commit, pushed with order 25 |
| 25 | editing child | T33, review, then one push with order 24 | green CI on a tip that holds T32c and T33 |

Order 8 takes the next free editing slot as soon as the owner answers, so it may come before order 6 or 7. If it comes before order 3, F-02 builds on it, because both touch `colab/m2_bench.sh`. F-03 and T27 touch different files. T16b left the M2 session on 2026-11-28 so that M3 does not wait for T27; this costs one more install, about 6 min (A2). A failure in a run becomes an `F-xx` task (principle 7) before the next run.

Orders 18–25 are the wake word v2, added on 2026-12-01. Orders 19–21 need nothing from the trainer repo and may run while it trains. Order 22 waits for its final head folder, and order 23 for the owner's approval of the Colab time (D-W6). Orders 24 and 25 go out in one push. The runs of the trainer repo are not orders of this plan.

## Colab runtime estimate

T27 has no Colab run: its numbers come from T08b. The STT, synthesis and M4 work runs on the CPU of the GPU runtime (principle 4), so the unit is hours of a connected GPU runtime. Only the score phase of T09b and the embedding of T16b use the GPU.

**Measured inputs.** These were read on the local machine on 2026-11-28 at `fc90d9f`. The STT and Piper sizes come from the Hugging Face tree API (`https://huggingface.co/api/models/<repo>/tree/<revision>`, the same for `datasets/`) at the pinned revisions of `THIRD_PARTY.md`. The total of each Kokoro voice is not a tree API size: it is the sum of the two files of the `model-files-v1.1` release of `kokoro-onnx`, read on 2026-11-29 from the release API, and §3 of [`BENCHMARKS.md`](./BENCHMARKS.md) documents that query. The durations come from the `num_samples` column of the pinned FLEURS `test.tsv` (563,257 B), parsed with `read_transcripts` and `pick_sample(ids, 200, 0)` of `bench.fleurs`:

- the 200-utterance sample: 2,510.4 s of audio, longest 29.64 s; its first 100 rows (the TTS texts): 1,273.1 s;
- re-read on 2026-11-28 on the same local machine (Linux x86_64, 8 CPUs) with `curl` of the pinned TSV (563,257 B) and the same `read_transcripts` + `pick_sample(ids, 200, 0)`, which gave `n 200`, `total_s 2510.4`, `longest_s 29.64`, `at_or_over_29.5 1` (the 29.64 s one, id `12126840954183360354`), `first30 max_s 26.4` and `first30 at_or_over_29.5 0`. So the count at or over the 29.5 s cut is 1 of 200, and among the first 30 ids, the phone material, it is 0;
- FLEURS `test.tar.gz`: 621,291,324 B;
- STT files: 486,212,372 + 670,576,784 + 375,485,327 = 1,532,274,483 B;
- voices: 353,719,767 (Kokoro, shared by both voices) + 63,228,241 + 63,228,240 = 480,176,248 B;
- reference ASR `model.safetensors`: 3,087,130,976 B. The whole `openai/whisper-large-v3` repo is 24,701,695,487 B, so T08a downloads only that weight file plus the config and tokenizer files;
- Qwen2.5-0.5B-Instruct `model.safetensors`: 988,097,824 B.

**Assumptions.** None of these was measured; each run's JSON replaces them with measured numbers.

- A1: downloads run at 50 MB/s.
- A2: installing the extras takes 6 min per runtime session (torch 2.15.0 and its CUDA wheels replace the preinstalled torch).
- A3: STT RTF at 2 threads is 0.5 for `whisper-small-ct2`, 0.25 for `parakeet-v3-int8` and 1.0 for `whisper-small-int8`.
- A4: synthesis RTF at 2 threads is 0.5 for Kokoro and 0.1 for Piper, and each synthesized clip is as long as the FLEURS clip of its text.
- A5: the reference ASR takes 2 s per clip on the GPU, plus 1 min to load for each of the 4 `score` calls.
- A6: the decision backbone takes 1 min to load and 0.1 s per text, over 516 texts (271 + 66 + 179).
- A7: M4 takes 30 s per CLI process, about 20 s of cold model loads plus one turn.

| Task | Arithmetic | Estimate | If A3–A7 double |
|---|---|---|---|
| T08b | install 6 min (A2) + downloads (621 + 1,532 MB) ÷ 50 MB/s ≈ 1 min + writing the sample ≈ 1 min + smoke, 3 ids × 5 rows ≈ 2.5 min + full, 2,510.4 s × (0.5 + 0.25 + 1.0) = 4,393 s ≈ 73 min | ≈ 84 min ≈ 1.4 h | ≈ 159 min ≈ 2.7 h |
| T09b | same session, no install; downloads (480 + 3,087 MB) ÷ 50 MB/s ≈ 1.2 min + smoke ≈ 3 min + synthesis 1,273.1 s × (0.5 + 0.5 + 0.1 + 0.1) = 1,528 s ≈ 25.5 min + scoring 800 clips (4 voices × (100 synth + 100 floor), since `score` transcribes the floor audio on every call) × 2 s ≈ 26.7 min + 4 ASR loads ≈ 4 min | ≈ 60 min ≈ 1.0 h | ≈ 120 min ≈ 2.0 h |
| T16b | a session of its own: install 6 min (A2) + download 988 MB ≈ 0.3 min + smoke (1 min load + 150 texts × 0.1 s) ≈ 1.3 min + full (1 min + 516 × 0.1 s) ≈ 1.9 min | ≈ 10 min ≈ 0.17 h | ≈ 13 min ≈ 0.22 h |
| T23b | new session: install 6 min + downloads ≤ (671 + 354 + 988 MB) ÷ 50 MB/s ≈ 0.7 min + the input turns ≈ 1 min + smoke, 3 turns × 1 repetition × 30 s = 1.5 min + full, 3 turns × 5 repetitions × 30 s = 7.5 min | ≈ 17 min ≈ 0.28 h | ≈ 26 min ≈ 0.43 h |
| **Total** | the T16b session ≈ 10 min; the M2 session (T08b + T09b) ≈ 144 min; the T23b session ≈ 17 min | **≈ 171 min ≈ 2.9 h** | **≈ 318 min ≈ 5.3 h** |

The T23b row counts one CLI process per turn and repetition: 3 turns × 1 repetition = 3 in the smoke, and 3 × 5 = 15 in the full run, at A7's 30 s each. Its sum is 6 + 0.67 + 1 + 1.5 + 7.5 = 16.67 min, written ≈ 17, and 25.67 min with A3–A7 doubled, written ≈ 26. This row already left FLEURS out of the earlier table, so the only change is that `colab/m4_run.sh` now removes one download from the script: it fetches no 621,291,324 B `test.tar.gz`, because the loop reads only `out/turns/turns.json`. That saving is 621,291,324 B ÷ 50 MB/s = 12.4 s ≈ 0.21 min. The process count also changed: the smoke runs the same 3 turns as the full run, which adds 1 min to the smoke and leaves the full run at 7.5 min.

**Spent.** The first T16b attempt (2026-11-28, `3beea88`, Colab T4) used about 4.5 min ≈ 0.075 h by the executor's count. Its log's own timestamps give 204 s from the clone to the failure, `setup` included. The totals above leave it out. The first T08b attempt (2026-11-28, `570658b`, Colab T4) used about 10.8 min ≈ 0.18 h by the executor's count: the runtime was created at 2026-11-28T23:52:48Z and deleted at 2026-11-29T00:03:34Z. The two timestamp files of its hand-over give 23:52:40Z (create requested) and 00:03:39Z, also ≈ 0.18 h. Its log gives 4.1 min for `setup` (23:53:07Z–23:57:10Z) and 5.1 min for the smoke (23:57:23Z–00:02:29Z). T09b used 0 h. The totals above leave this attempt out too. The rows also leave out the uninstall and the import and CUDA check that F-01 adds to each `setup`, whose time is not measured. F-02 moves the T09b smoke (≈ 3 min) into the T08b block, so the rows of T08b and T09b shift by that much, and the M2 session total does not change. F-03 adds no step to the session. Long-form clips are decoded in sequential 30 s windows, so how long each one costs depends on its length. Which rows pass each cut of F-03 comes from the `audio_s` and `sample_rate` of the T09b JSON, and the `asr_s` of a scored row times its two calls together, the synthesized clip and its floor; both are `not run` until T09b. The benchmark records no count of decoding windows, so the number of windows a clip decodes stays `not run` after T09b too.

**The second T08b attempt.** It runs T08b again from the start in a new runtime, then T09b in the same session, so its estimate is the two rows above: ≈ 84 + 60 = 144 min ≈ 2.4 h, or ≈ 159 + 120 = 279 min ≈ 4.7 h if A3–A7 double. With the first attempt, the GPU time of M2 comes to ≈ 0.18 + 2.4 ≈ 2.6 h. A check with the smoke times of the first attempt gives about the same. Those times are 5 rows per id, so they are only an input to this estimate, never an M2 result. The ratios below were computed from the smoke JSONs on the local machine on 2026-11-29:

- T08b ≈ 76 min ≈ 1.3 h: `setup` 4.1 min, the two checks 0.2 min, the smoke 5.1 min, plus 0.5 min for the 5 `whisper-small-ct2` rows at A3, then the full `stt` 2,510.4 s × (0.248 + 0.827 + 0.5) ≈ 66 min. 0.248 and 0.827 are the smoke `rtf_mean` of `parakeet-v3-int8` and `whisper-small-int8`; `whisper-small-ct2` has no measured row, so it stays at A3 (0.5).
- T09b ≈ 62 min ≈ 1.0 h: the synthesis 1,273.1 s × 1.36 ≈ 29 min, where 1.36 = 0.612 + 0.621 + 0.060 + 0.067 is the `synth_s` of each voice over the 57.6 s of FLEURS audio of the same 5 rows; the scoring 100 rows × 19.6 s ≈ 33 min, where 19.6 s = 5.12 + 4.88 + 4.89 + 4.68 is the mean `asr_s` per row of each voice, both calls; and the 4 ASR loads, ≈ 0.6 min.

**The wake word v2.** The one Colab run of this repository for the wake word v2 is T32b: ≈ 0.3 h, an estimate, not measured. T23b used ≈ 0.17 h of GPU time (T23b Status), and T32b adds the install of `openwakeword` and the two small feature files of T31. The runs of the trainer repo are counted in that repository (D-W6).

---

## Owner decisions of 2026-11-28

| Item | Decision | Where it lands |
|---|---|---|
| D1 | rewrite the history, and force-push `main` after the Reviewer's APPROVED | D1, T28 |
| D2 | stub: no openWakeWord pre-trained weight is accepted (CC BY-NC-SA 4.0). Reopened on 2026-12-01 by `Sim, só medição` (row below): the two shared feature models are accepted for measuring only, and the six pre-trained heads stay not accepted | D2, T23, D-W1 |
| D3-A | yes: T27, the Whisper small int8 export for sherpa-onnx, before T08 | D3, T27 |
| D3-B | yes: text to speech on the phone stays `not run` in round 1 | D3, T27 |
| Defaults | accepted, including the licence of the base model Qwen2.5-0.5B-Instruct (Apache-2.0, row in `THIRD_PARTY.md`) | T16, T17, T24 |
| GPL | accepted only in the benchmark, for `piper-tts`, `espeak-ng`, `phonemizer` and `espeakng-loader` | T09, T23, T24 |
| `whisper ok` (2026-11-28) | the licence of the T27 export repo `csukuangfj/sherpa-onnx-whisper-small` at `8f3c18b358db4d1f2fc1eae49d75cd20989e4309` is accepted: the repo has no licence file of its own, and the weights are the upstream Whisper small weights, MIT | T27, T08, T24 |
| `GPL T23 ok` (2026-11-28) | the `GPL` row above ("accepted only in the benchmark, for `piper-tts`, `espeak-ng`, `phonemizer` and `espeakng-loader`") also covers the T23 measurement, not only T09: T23 may use a Kokoro or a Piper voice, and nothing that ships bundles them | T23, T24 |
| `sem suporte GitHub` (2026-11-28) | no GitHub Support ticket, for now, to purge the old pre-rewrite SHAs that T28 step 9 still serves. The case is recorded in T25 as an owner item | T25 |
| `M2 ok` (2026-11-28) | the owner approved running T08b and T09b on Colab | T08b, T09b |
| `textos FLEURS ok no repo` (2026-11-28) | the FLEURS reference texts may enter the repo inside the result JSON files, in their `reference` field, in T08c and T09c | T08c, T09c |
| `PyAV ok no bench` (2026-11-29) | the owner answered the PyAV question of F-04 with "vc pode fazer o que for necessário ok", and the orchestrator read that as `PyAV ok no bench`: the benchmark may install and import PyAV (`av` 19.0.2, whose wheel bundles `libx264` and `libx265`, GPL-2.0-or-later) only to measure, in the Colab benchmark and in the T23 measurement, and nothing that ships bundles it | T08, T23, T24 |
| `Sim, só medição` (2026-12-01) | D-W1: the two openWakeWord feature models, `melspectrogram.onnx` and `embedding_model.onnx` of the release tag `v0.5.1`, are accepted for measuring only: downloaded only inside a Colab run, never committed, and marked "⚠️ measuring only, not shipped" in `THIRD_PARTY.md`. It reopens D2, from option 2 to option 1 | D2, D-W1, T31, T32a, T33 |
| `Sim, local + Colab bloco 1` (2026-12-01) | D-W6: the wake word v2 starts, with the local work and the first block of Colab runs of the trainer repo. T32b, the one Colab run of this repository, is not in that block | D-W6, T32b |

## D1. Decide on the footer of the first commit

- **Goal:** the owner decides if the history must change before any run records a SHA.
- **Facts:** the message of the first commit (`3846b42`) ends with a footer of the kind AGENTS.md now forbids. Agents never touch `git config`. They rewrite history only on this decision.
- **Options:**
  1. Keep the history as it is.
  2. Reword that message and force-push `main`. Every SHA after it changes.
- **Decision (owner, 2026-11-28):** option 2. The same rewrite also takes out of the whole history the old example that `6716c19` replaced in `tests/test_llm.py`, and that T20 replaced in the T20 text of this plan. T28 is the task. Its force-push waits for the Reviewer's APPROVED. The SHAs in this section are the pre-rewrite ones, on purpose, and T28 does not map them.
- **Why now:** a rewrite after T08b would break the SHA stored in the result JSON files.
- **Files:** the history (T28).
- **Acceptance:**
  - [x] The owner chose option 1 or 2, and the choice is written in the task report: option 2, on 2026-11-28.
  - [x] The Reviewer confirms the footer is gone from the rewritten `main` before the push (T28 step 7), and after the push `origin/main` matches that tip (T28 step 9).
- **Test command:** `git log origin/main --format=%B`, and the checks of T28.
- **Gate:** DONO. A force-push is the owner's call, never an agent's; the owner made it here, once, for T28.
- **Depends on:** —

## D2. Wake word model for the real pipeline run

- **Goal:** T23 knows which wake word model it runs, or knows it runs without one.
- **Facts:**
  - The wake word stage needs an openWakeWord-format model: a trained head plus the shared feature models.
  - The M1 wake word trainer keeps its trained heads out of git, so this repo cannot fetch one.
  - The M1 trainer's licence table marks the shared feature models as unclear for commercial use.
- **Options:**
  1. The owner gives the runner the model files privately (never in git, never in docs) for a measuring-only run, and accepts the unclear status of the feature models for measuring, not for shipping.
  2. No real wake word in round 1. T23 uses the stub wake word, and the README says the real wake word stage is `not run`.
- **Decision (owner, 2026-11-28):** option 2, the stub. No openWakeWord pre-trained weight is accepted, because they are CC BY-NC-SA 4.0 (reopened on 2026-12-01 for the two feature models, measuring only: see below). T23 runs the CLI with `--wake stub` (the real Silero VAD stays on), and the README and `docs/BENCHMARKS.md` say the real wake word stage is `not run`.
- **Reopened (owner, 2026-12-01):** "Sim, só medição" (D-W1). From that date the two shared feature models are accepted for measuring only: option 1 above, with the two files fetched from the public release inside the Colab run instead of a private hand-over. The six pre-trained heads stay not accepted. The decision of 2026-11-28 holds for what round 1 ran: T23 ran with the stub.
- **Files:** none.
- **Acceptance:**
  - [x] The owner chose option 1 or 2, and the choice is written in the task report: option 2, on 2026-11-28.
  - [x] If option 1: the runner has the files on Colab, and no path or file of them appears in git. Not applicable: option 2.
- **Test command:** —
- **Gate:** DONO
- **Depends on:** —

## D3. Phone coverage of the M2 candidates

- **Goal:** the owner decides which M2 candidates get a phone path in round 1.
- **Facts:** the T11 review found that, of the confirmed candidates, only `parakeet-v3-int8` has a phone path (the §3 table of `docs/PHONE_PROTOCOL.md`):
  - `whisper-small-ct2` is a CTranslate2 build, and CTranslate2 has no Android or iOS runtime package;
  - the Kokoro build of sherpa-onnx has no pt-BR phonemization;
  - the Piper voices have the two blockers of §4.
- **Options:**
  - A. Add a sherpa-onnx int8 export of Whisper small as a new STT candidate, so a Whisper model has a phone path.
  - B. Keep text to speech on the phone `not run` in round 1.
- **Decision (owner, 2026-11-28):** A yes and B yes.
  - A: T27 adds `whisper-small-int8`: `csukuangfj/sherpa-onnx-whisper-small` at `8f3c18b358db4d1f2fc1eae49d75cd20989e4309`, 375,485,327 B. It runs before T08, so T08b measures three STT backends. This choice picks the candidate; it did not close its licence. The owner closed it on 2026-11-28 with `whisper ok` (the export repo has no licence file of its own, and the weights are the MIT upstream Whisper small weights; T27 records it in `THIRD_PARTY.md`).
  - B: the Kokoro and Piper rows of the phone protocol stay `not run`, with their reasons.
- **Files:** none (T27 writes them).
- **Acceptance:**
  - [x] The owner chose for A and for B, and the choice is written in the task report: both yes, on 2026-11-28.
- **Test command:** —
- **Gate:** DONO
- **Depends on:** —

## Wake word v2

- **What it is.** On 2026-12-01 the owner approved the start of this front (D-W6): the trainer repo (M1) trains a second wake word head, and T29–T33 plan how this repository runs that head in the M4 loop in place of the stub. The M4 run with the real wake word is `not run` until T32b, which waits for the final head and for the owner's approval of its own Colab time. The decisions are D-W1, D-W2, D-W3, D-W5 and D-W6 below; D-W4 is a lever of the trainer repo alone and has no task here. The tasks are T29–T33, placed after T26, and their order is orders 18–25 of "Execution order".
- **Sources.** Planned on 2026-12-01 from a read-only survey of this repository at `38f79d4` and of the trainer repo at its commit `480d65c`. Every file and line that T29–T33 cite is at `38f79d4`.
- **What this repository takes from the trainer repo:** one folder with the final head, `head.onnx`, and its `wake.json`, in the format of T29, and the numbers that repository measured on that head, each with its command, commit, date and machine (T33). The tasks of the trainer repo are not part of this plan.
- **The names rule.** This plan and every file these tasks touch call the other repository "the trainer repo", and name neither that repository, nor the owner's account, nor a machine path, nor a voice this repository does not use (AGENTS.md).
- **Checks of every commit.** Each commit of T29–T33 runs, on its staged tree, the sweep of R3-2 of T25 (`out 0`) and the accent scan of F-06 (`combining 0`, each new form read in its line), with the scripts that the staged plan holds (gaps 1 and 2 of F-06).

## D-W1. Feature models of the wake word v2

- **Goal:** the real wake word stage can run in the M4 loop of this repository with a head of the trainer repo.
- **Facts:**
  - A head in the openWakeWord format runs on top of two shared feature models, `melspectrogram.onnx` and `embedding_model.onnx`. The trainer repo trains on the files of the release tag `v0.5.1` of the openWakeWord repository, the one the openWakeWord row of `THIRD_PARTY.md` links.
  - Neither file carries a licence of its own, and the openWakeWord README puts every pre-trained model it ships under CC BY-NC-SA 4.0 (the "Wake word" note of `THIRD_PARTY.md`).
  - D2 chose option 2, the stub, on 2026-11-28, and no openWakeWord pre-trained weight was accepted then.
- **Question (2026-12-01).** It was put to the owner in Portuguese and is given here in English: "Can I release it in the kit for measuring only? The files would be downloaded only inside Colab, would never go to git, and THIRD_PARTY would mark '⚠️ measuring only, not shipped'."
- **Decision (owner, 2026-12-01):** "Sim, só medição" (yes, measuring only). This reopens D2: the owner moves from option 2, chosen on 2026-11-28, to option 1, in the form of the question.
  - The two feature files are downloaded only inside a Colab run, from the pinned release tag, and checked against the digests of `wake.json` before any turn is made (T31). They are never committed.
  - Their two rows in `THIRD_PARTY.md` say "⚠️ measuring only, not shipped" (T31).
  - It differs from option 1 as D2 wrote it in one point: the files come from the public release of openWakeWord, not from a private hand-over by the owner.
  - It covers the two feature models only. The six pre-trained heads of openWakeWord stay not accepted and not used. The head that T32b is to run is the trainer repo's (D-W2).
  - Like the `GPL` and `PyAV ok no bench` rows of "Owner decisions of 2026-11-28", it is an owner exception for measuring to the rule of T03, under which a source that is not clearly commercial is not used. Nothing that ships bundles the two files or the head.
- **Files:** this plan: this section, D2, the D2 rows and the T23 notes. `THIRD_PARTY.md` changes in T31 and T32a, and the README in T33.
- **Acceptance:**
  - [x] The owner answered, and the answer and its date are written here: "Sim, só medição", on 2026-12-01.
  - [ ] No feature file is in `git ls-files` at the tips of T31 and T32a (each checks it).
- **Test command:** `git ls-files '*melspectrogram.onnx' '*embedding_model.onnx'` prints nothing.
- **Gate:** DONO
- **Depends on:** D2

## D-W2. Where the wake word head lives

- **Goal:** the head that T32b runs can be read again from this repository.
- **Options:**
  1. Commit `head.onnx` and `wake.json` to `artifacts/wake_v2/`, as `artifacts/decision_v0/` holds the decision head.
  2. A private copy that each run fetches.
- **Decision:** option 1. It is recorded as "recomendado, aplicado com a autorização do dono", that is, **recommended, applied with the owner's authorization** (owner, 2026-11-29: "o que preciso decidir? só faz o recomendado aí"). The owner did not choose it.
  - Why: a committed head makes the run reproducible, `artifacts/decision_v0/` is the precedent, this repository is private, and the head is a small file; T32a records its size.
  - Update (2026-12-03): the repository has been public since 2026-12-03, so this reason no longer holds as written. The requirement does not change here; T32a reviews the reason.
  - The two feature models are never committed (D-W1).
  - The head cannot run without them, so its row in `THIRD_PARTY.md` is never stronger than theirs: "⚠️ measuring only, not shipped" (T32a).
- **Files:** `artifacts/wake_v2/` (T32a).
- **Gate:** none; recommended, applied with the owner's authorization
- **Depends on:** D-W1

## D-W3. The wake word of v2

- **Goal:** the second head can be compared with the first.
- **Decision:** the word stays the one of the trainer repo's first head, so that head is the baseline and each run of the trainer repo changes one variable. It is recorded as "recomendado, aplicado com a autorização do dono", that is, **recommended, applied with the owner's authorization** (owner, 2026-11-29: "o que preciso decidir? só faz o recomendado aí"). The owner did not choose it.
- **In this repository** the word is only the `phrase` of `wake.json`. T30 reads it from there, so no file of this repository writes it by hand.
- **Files:** none.
- **Gate:** none; recommended, applied with the owner's authorization
- **Depends on:** —

## D-W5. Turn voice of the real-wake M4 run

- **Goal:** T32b knows which voice says its turns, and what the run can show.
- **Facts:** the four voices of the registry, `kokoro-pt-pf_dora`, `kokoro-pt-pm_alex`, `piper-pt-faber` and `piper-pt-cadu`, are training voices of the trainer repo's head, by the split of speakers that repository holds at its commit `480d65c` (read on 2026-12-01). T23b used `kokoro-pt-pf_dora`, as the `run.command` of `benchmarks/results/m4-run.json` gives it.
- **Decision:** keep `kokoro-pt-pf_dora`, labelled "latency and integration only": a voice the head was trained on says nothing about its recall, which belongs to the trainer repo's test on voices its training never saw. No new voice row and no change to the registry. It is recorded as "recomendado, aplicado com a autorização do dono", that is, **recommended, applied with the owner's authorization** (owner, 2026-11-29: "o que preciso decidir? só faz o recomendado aí"). The owner did not choose it.
- **The pair.** The statement that the turn voice is a training voice holds for one pair only: the head of `artifacts/wake_v2/` (T32a, by its digest) with `kokoro-pt-pf_dora`. The fact above is read at `480d65c`, before the final head, so T32a reads the split again at the commit of the head. The manifest of T29 is generic and does not say which voices trained a head, so the note of `report.py` gives the statement only when the turn voice and the full digest of the head that the run document records are the pair that the T32a Status confirmed, which T32c copies into `report.py` (T30, T32c). The §6 prose gives it too, for this pair (T33).
- **Files:** none (T30 and T33 write the label; T30, T32c and T33 the statement for the pair).
- **Gate:** none; recommended, applied with the owner's authorization
- **Depends on:** —

## D-W6. Colab time of the wake word v2

- **Goal:** the wake word v2 starts with the Colab time the owner approved.
- **Question (2026-12-01).** It was put to the owner in Portuguese and is given here in English: "Shall I start the wake word v2 now?"
- **Decision (owner, 2026-12-01):** "Sim, local + Colab bloco 1" (yes, the local work plus the first block of Colab runs). The first block is the first runs of the trainer repo, as its plan splits them.
- **In this repository.** The local tasks are T29, T30, T31, T32a, T32c and T33. The one Colab run of this repository is T32b, ≈ 0.3 h by "Colab runtime estimate". It runs after the final head, which comes after the first block, so the first block does not cover it: T32b waits for the owner's approval of its own Colab time, which the orchestrator asks for with the next block or right before T32b.
- **The sweep.** The owner's word `bloco` joins the `pt` list of R3-2 of T25, as an owner's quoted word (gap 1 of F-06).
- **Files:** none.
- **Gate:** DONO
- **Depends on:** —

## T01. Python project skeleton

- **Status:** done, in commit `16aec97`. Re-checked on 2026-11-28: `.venv/bin/python -m pytest -q` (2 passed), `.venv/bin/ruff check .` (clean), `git check-ignore -q` matches `data/`, `models/`, `out/` and `.venv/`, and no heavy library is in the default or `dev` dependencies.
- **Goal:** an installable package that the tests and CI can import (B1).
- **Files:**
  - `pyproject.toml` (new): name `hybrid-voice-kit`, `requires-python = ">=3.11"`, licence Apache-2.0, `src` layout, dependency `numpy` only, extra `dev = [pytest, ruff]`;
  - `src/hybrid_voice_kit/__init__.py` (new, `__version__` only);
  - `tests/test_import.py` (new);
  - `.gitignore` (new): `.venv/`, `__pycache__/`, `*.egg-info/`, `.pytest_cache/`, `.ruff_cache/`, `data/`, `models/`, `out/`.
- **Acceptance:**
  - [x] `python3 -m venv .venv && .venv/bin/pip install -e '.[dev]'` works on the local machine (no AVX), and `import numpy` works there.
  - [x] `.venv/bin/python -m pytest -q` is green.
  - [x] `.venv/bin/ruff check .` is clean.
  - [x] `git check-ignore -q` matches `data/x`, `models/x`, `out/x` and `.venv/`.
  - [x] No PyTorch, ONNX Runtime, a training library or a model library in the default or `dev` dependencies.
- **Test command:** `.venv/bin/python -m pytest -q && .venv/bin/ruff check .`
- **Gate:** none
- **Depends on:** —

## T02. Light test workflow in CI

- **Status:** done, in commit `3bdd2c1`. Re-checked on 2026-11-28: `.venv/bin/python -m pytest -q` (2 passed), `.venv/bin/ruff check .` (clean), and run `46088985356` of `tests.yml` finished `success` on `3bdd2c1` for both `tests (3.11)` and `tests (3.13)`, with `headSha` equal to `git rev-parse origin/main`. Run `46088985356` ran before the D1 rewrite (T28), on the pre-rewrite SHA of that commit; the CI run on the rewritten tip is in the T28 Status.
- **Goal:** the tests and the lint run on every push to `main` and on every pull request (B1).
- **Files:** `.github/workflows/tests.yml` (new).
- **Acceptance:**
  - [x] The workflow runs on `push` to `main` and on `pull_request`, with `permissions: contents: read`.
  - [x] It runs on Python 3.11 and 3.13: `pip install -e '.[dev]'`, `ruff check .`, `python -m pytest -q`.
  - [x] It uses no secret, and no step downloads models or datasets.
  - [x] After the orchestrator's push, `gh run list --workflow tests.yml --branch main -L 1 --json headSha,conclusion` shows `success`, and `headSha` equals `git rev-parse origin/main`.
- **Test command:** `.venv/bin/python -m pytest -q`, then the `gh run list` above.
- **Gate:** none. The local token can already push workflow files and Actions is on for this repo (checked when this plan was written).
- **Depends on:** T01

## T03. Licence check and `THIRD_PARTY.md`

- **Status:** done, in commits `72cbb49` and `1f01fe2`. Re-checked on 2026-11-28: `.venv/bin/python -m pytest -q` (2 passed), `.venv/bin/ruff check .` (clean), every row of `THIRD_PARTY.md` carries all its columns, and the GPL `phonemizer`/`espeakng-loader` stack pulled by `kokoro-onnx` has its own ⚠️ rows.
- **Goal:** every model, voice, dataset and runtime of round 1 is confirmed for commercial use before anything is downloaded (B2, B3, B5).
- **Candidates to confirm** (none of them is a fact yet):
  - STT, at least 2: multilingual Whisper (tiny, base or small; MIT) through faster-whisper or sherpa-onnx; Parakeet TDT 0.6B v3 (CC BY 4.0) through its sherpa-onnx int8 export; another sherpa-onnx pt model if one of them fails.
  - TTS, at least 2 voices, from 2 engines if possible: Kokoro-82M pt-BR voices (Apache 2.0); Piper pt_BR voices whose datasets allow commercial use. The M1 trainer's licence table already lists some; check again from the source, do not copy it.
  - Reference ASR for the TTS check (GPU, never on the phone): Whisper large-v3 (MIT).
  - VAD: Silero VAD (MIT).
  - Decision backbone, at most 1.5B parameters: Qwen2.5-0.5B-Instruct (Apache 2.0), or another model of that size under a commercial licence.
  - Dataset: FLEURS `pt_br` (CC BY 4.0).
  - Runtimes and phonemizers: sherpa-onnx, ONNX Runtime, CTranslate2, transformers, espeak-ng (GPL-3.0).
- **Rules of the check:**
  - The weights, the training data, the runtime and the phonemizer are each checked.
  - Non-commercial, research-only or unclear → not used. If that leaves fewer than 2 STT models or 2 voices → BLOQUEIO.
  - Copyleft parts are marked ⚠️, with a note on whether they would ship on the phone.
  - On-device means the exact file can run on a phone CPU with an existing mobile runtime, and it is at most 700 MB on disk.
- **Files:**
  - `THIRD_PARTY.md` (new). Columns: what, used for, licence, commercial use (✅ / ⚠️ / ❌), source link, exact version or revision, date checked.
  - `docs/BENCHMARKS.md` (new, skeleton): a table of the confirmed candidates (id, exact file, size on disk, runtime). Every result cell says `not run`.
- **Acceptance:**
  - [x] At least 2 STT models and 2 TTS voices are confirmed, each with a pinned version and a source link.
  - [x] Every row of `THIRD_PARTY.md` has all the columns, and none is ❌ unless it is marked "not used".
  - [x] Each confirmed STT file is ≤ 700 MB, with its size written.
  - [x] Each candidate has a short backend id that T06, T07 and T22 will use.
  - [x] `docs/BENCHMARKS.md` has no number other than sizes and versions.
- **Test command:** — (docs only). `.venv/bin/python -m pytest -q` stays green if T01 is already in.
- **Gate:** none
- **Depends on:** —

## T04. Run record and text metrics

- **Status:** done, in commit `038d968`. Re-checked on 2026-11-28: `.venv/bin/python -m pytest -q` (22 passed), `.venv/bin/ruff check .` (clean), the WER cases (one substitution, one insertion, one deletion, an empty hypothesis) give their exact values, `normalize_ptbr("Olá, Mundo!  ")` returns `"olá mundo"`, `run_record` carries every field of principle 3 plus `git_dirty`, and a fake secret in an environment variable does not appear in `json.dumps(run_record(...))`.
- **Goal:** one shared way to stamp results and to score text (B2, B3, B4).
- **Files:**
  - `src/hybrid_voice_kit/runinfo.py` (new): `run_record(packages)` returns the fields of principle 3. It never reads or writes environment values.
  - `src/hybrid_voice_kit/metrics.py` (new): `normalize_ptbr(text)` (NFC, lowercase, no punctuation, single spaces, accents kept), corpus `wer(refs, hyps)` and `cer(refs, hyps)` (total edits ÷ total reference words or characters), `percentile(values, q)`. Pure Python.
  - `tests/test_runinfo.py`, `tests/test_metrics.py` (new).
- **Acceptance:**
  - [x] Known cases give the exact WER: one substitution, one insertion, one deletion, and an empty hypothesis (WER 1.0).
  - [x] `normalize_ptbr("Olá, Mundo!  ")` returns `"olá mundo"`.
  - [x] `run_record` has every field of principle 3 and `git_dirty` (true or false).
  - [x] With a fake secret set in an environment variable, `json.dumps(run_record(...))` does not contain its value.
  - [x] `.venv/bin/python -m pytest -q` is green.
- **Test command:** `.venv/bin/python -m pytest -q tests/test_runinfo.py tests/test_metrics.py`
- **Gate:** none
- **Depends on:** T01

## T05. FLEURS `pt_br` sample and manifest

- **Status:** done, in commit `4f849fa`. Re-checked on 2026-11-28: `.venv/bin/python -m pytest -q` (49 passed), `.venv/bin/ruff check .` (clean), `pick_sample` gave the same ids for the same seed whatever the input order and raised `ValueError` when `n` was bigger than the list, a written manifest read back equal to its rows, `read_transcripts` rejected a short row and a duplicate id, and kept a quoted transcription whole, and importing `bench.fleurs` loaded none of the 13 heavy modules checked. The download path runs offline in the tests against a synthetic TSV and a synthetic `.tar.gz` in memory: `download` and `main` write `audio/<id>.wav` (16 kHz mono 16-bit), `manifest.jsonl`, `ids.txt` and a `source.json` with the pinned revision; a sampled member missing from the archive raises `RuntimeError`; and an empty sample never opens the archive. `download` against the real dataset was not run: the `test` archive is not measured here, and the download runs on Colab in T08.
- **Goal:** every benchmark uses the same fixed sample of the test split (B2).
- **Files:**
  - `src/hybrid_voice_kit/bench/__init__.py`, `src/hybrid_voice_kit/bench/fleurs.py` (new):
    - `pick_sample(ids, n, seed)`: sorts the ids, then `random.Random(seed).sample`;
    - `write_manifest` / `read_manifest`: JSONL with `id`, `audio` (path), `text` (raw transcription), `duration_s`, `sample_rate`;
    - Colab entry `python -m hybrid_voice_kit.bench.fleurs --out data/fleurs_pt_br --n 200 --seed 0`: downloads the `pt_br` test split, writes 16 kHz mono wav files under `data/`, the manifest and `ids.txt`, and records the dataset revision.
  - `tests/test_fleurs.py` (new).
- **Note:** recent `datasets` versions no longer run loading scripts. Use the Parquet export or the original archive, and pin the revision.
- **Acceptance:**
  - [x] `pick_sample` gives the same ids for the same seed, a subset of the input, and a clear error when `n` is bigger than the list.
  - [x] Manifest write then read gives the same rows.
  - [x] Importing `bench.fleurs` loads no heavy library; the download code is only run on Colab (T08).
  - [x] `.venv/bin/python -m pytest -q` is green.
- **Test command:** `.venv/bin/python -m pytest -q tests/test_fleurs.py`
- **Gate:** none
- **Depends on:** T01, T03

## T06. STT benchmark runner

- **Status:** done, in commit `3971a70`, with the fixes `e92d283`, `789f2bb`, `36bfd71` and `0d3cbfc`. Re-checked on 2026-11-28: `.venv/bin/python -m pytest -q` (70 passed), `.venv/bin/ruff check .` (clean), and `tests/test_bench_stt.py` (21 passed). A stub backend with a fake clock gives the exact expected WER, CER and RTF; the first utterance is written as `first_latency_s` and kept out of the RTF mean, p50 and p95, which are `None` when there is no warm utterance. A stub that fails on one utterance is counted in `failures` and the run goes on, and a `duration_s` at or below zero is a failure and no longer a `ZeroDivisionError` outside the block. The JSON has every summary field (`n`, `scored`, `failures`, `wer`, `cer`, `rtf_mean`, `rtf_p50`, `rtf_p95`, `first_latency_s`, `load_s`, `peak_rss_mb`, `threads`) and the run record. Importing `bench.stt` loads none of the 13 heavy modules checked. Both loaders check the pinned directory and its four files before loading, so neither silent Hub fallback nor a bare C++ error can happen, and a wav that is not mono 16-bit 16 kHz is rejected. The two real backends over the FLEURS audio were not run: no model files and no audio exist on the local machine, so the first real numbers are the Colab run of T08.
- **Goal:** one command per STT backend gives WER, RTF and memory with a run record (B2).
- **Files:**
  - `src/hybrid_voice_kit/bench/stt.py` (new):
    - a backend registry `{id: loader}` with the ids from T03; each loader imports its heavy library inside the function;
    - `python -m hybrid_voice_kit.bench.stt --backend <id> --manifest <path> --out benchmarks/results/stt-<id>.json [--limit N] [--threads K]`;
    - per utterance: hypothesis, decode seconds, audio seconds;
    - summary: corpus WER and CER after `normalize_ptbr`, RTF (decode ÷ audio) mean, p50 and p95, latency of the first utterance kept apart from the RTF, model load seconds, peak RSS in MB (`resource.getrusage`, one process per backend), threads, failures;
    - the run record from T04.
  - `pyproject.toml`: extra `bench` with the libraries T03 confirmed.
  - `tests/test_bench_stt.py` (new).
- **Acceptance:**
  - [x] With a stub backend and a fake clock, the summary has the exact expected WER, CER and RTF.
  - [x] A stub that fails on one utterance is counted in `failures`; the run goes on.
  - [x] The JSON has every summary field and the run record.
  - [x] Importing `bench.stt` loads no heavy library.
  - [x] `.venv/bin/python -m pytest -q` is green.
- **Test command:** `.venv/bin/python -m pytest -q tests/test_bench_stt.py`
- **Gate:** none
- **Depends on:** T03, T04, T05

## T07. TTS benchmark runner

- **Status:** done, in commit `3848cc8`, with the review fixes of `0711b76`, `1de7999` and `b630ecf`. Re-checked on 2026-11-28: `.venv/bin/python -m pytest -q` (108 passed), `.venv/bin/ruff check .` (clean), and `tests/test_bench_tts.py` (38 passed). `load_asr` loads the model and the processor with `local_files_only=True` and passes the loaded objects to `pipeline`, because the pinned `transformers==5.24.1` raises `TypeError` when `local_files_only` reaches both its own `hub_kwargs` and `model_kwargs`. A stub voice whose length follows the text and a stub ASR give the exact `audio_s`, `synth_s`, RTF mean, p50 and p95, and the round-trip WER and CER with the reference floor; a streaming stub gives `time_to_first_audio_s`, and a non-streaming one leaves it `None` (rendered as `not measured`). A stub that fails on one text is counted in `synth.failures`, a voice that returns no audio is a failure, and a failed transcription is counted in `score.failures`. The JSON has every `synth` and `score` field and one run record per phase (`run`, `score_run`), so the reference ASR never inflates the voice's peak RSS. Both loaders check the pinned directory and its files before loading, and the reference ASR checks its own. Importing `bench.tts` loads none of the 13 heavy modules checked. Both voice loaders build the ONNX Runtime session themselves on `CPUExecutionProvider` with `--threads` intra-op threads and one inter-op thread (principle 4), and `synth` records `threads`. The synthesized audio keeps the voice's own rate (24 kHz for Kokoro, 22.05 kHz for Piper) and `score` resamples it to 16 kHz with numpy before the reference ASR, so the score phase does not depend on `torchaudio`; the resample is linear interpolation with no anti-alias filter, a known simplification whose effect on the scores was not measured. `score` clears its own fields before writing them again, so a re-run cannot count a row that now fails, and `--limit` bounds only the rows that run attempts. `torch==2.15.0` and `transformers==5.24.1` are in the `bench` extra, which now holds its eight pins in one place; installing and resolving that extra was not run on the local machine (it downloads torch and the CUDA wheels, well past the 500 MB local limit), so it belongs to the Colab runs of T08 and T09. The four real voices over the FLEURS audio were not run: no model files and no audio exist on the local machine, so the first real numbers are the Colab run of T09.
- **Goal:** one command per voice gives speed, memory and intelligibility with a run record (B2).
- **Files:**
  - `src/hybrid_voice_kit/bench/tts.py` (new), in two phases so the reference ASR never inflates the TTS memory:
    - `synth`: synthesizes the texts of the first 100 manifest rows into `out/` (not in git), and measures load seconds, synthesis seconds, audio seconds, RTF (synthesis ÷ audio) mean, p50 and p95, time to first audio when the backend streams (else `not measured`), and peak RSS;
    - `score`: transcribes the synthesized audio with the reference ASR from T03, gives WER and CER against the input text, and also the WER of the same ASR on the original FLEURS audio of the same ids (the floor);
    - a backend registry with the voice ids from T03, heavy imports inside the loaders.
  - `pyproject.toml`: the `bench` extra gets the TTS libraries.
  - `tests/test_bench_tts.py` (new).
- **Acceptance:**
  - [x] With a stub voice (a tone whose length follows the text) and a stub ASR, `synth` and `score` give the exact expected numbers.
  - [x] The JSON has every field above and the run record.
  - [x] Importing `bench.tts` loads no heavy library.
  - [x] `.venv/bin/python -m pytest -q` is green.
- **Test command:** `.venv/bin/python -m pytest -q tests/test_bench_tts.py`
- **Gate:** none
- **Depends on:** T03, T04, T05

## T27. Whisper small int8 for sherpa-onnx

- **Status:** done in code, and the model itself is `not run`. Ran on 2026-11-28 on the local machine (Linux x86_64, 8 CPUs), on top of `af7af27`:
  - `.venv/bin/python -m pytest -q tests/test_bench_stt.py`: red before the `bench/stt.py` change (4 failed, 19 passed; 23 collected, because the two parametrized missing-file and missing-directory tests only then gained the new id's case), green after it (25 passed). The four red cases were `test_the_registry_has_the_three_confirmed_stt_ids` and `test_unknown_backend_lists_every_valid_id`, which assert the three ids, plus the two new ones, `test_whisper_small_int8_loads_portuguese_on_the_cpu` and `test_whisper_small_int8_names_the_file_that_is_missing`. The red run was taken by reverting only `bench/stt.py` to the state of `af7af27` and restoring it.
  - `.venv/bin/python -m pytest -q tests/test_colab_scripts.py`: red after the `colab/m2_bench.sh` change and before the `THIRD_PARTY.md` row (`test_every_revision_in_the_colab_scripts_is_in_third_party`: `m2_bench.sh pins 8f3c18b358db4d1f2fc1eae49d75cd20989e4309, which is not in THIRD_PARTY.md`), green after it.
  - `.venv/bin/python -m pytest -q`: 581 passed (577 before; the two new STT tests and the two parametrized cases the new id adds to the missing-file and missing-directory tests). `.venv/bin/ruff check .`: clean. `bash -n colab/m2_bench.sh`: passed.
  - **`not run`:** the model was not downloaded and not run, on this machine (`curl` fetch, the load and a decode are all `not run`), and neither is the phone. The first real numbers of `whisper-small-int8` come from T08b, which runs every id of `BACKENDS`. The `from_whisper` keyword arguments and the `pt` language are checked only against the fake `sherpa_onnx` module of `tests/test_bench_stt.py`, not against sherpa-onnx 2.0.3, which is not installed here.
  - The licence is closed by the owner's `whisper ok` of 2026-11-28 (the "Owner decisions" table), so the id stays in D3-A and T08.
  - Round 2 of the review, 2026-11-28, on the same local machine (Linux x86_64, 8 CPUs): the ONNX Runtime column became `1.28.2`, read from the `sherpa-onnx==2.0.3` cp313 Linux wheels downloaded with `pip download --no-deps` into `/tmp` (not installed, not imported): `readelf -V` on the extension shows it requires `libonnxruntime.so` at `VERS_1.28.2`, and `strings` on the `libonnxruntime.so` of the `sherpa-onnx-core` wheel shows `1.28.2`; `1.32.0` stays named as the `bench` extra pin. The 29.5 s cut is now scoped to the recognizer input in both `docs/BENCHMARKS.md` and `docs/PHONE_PROTOCOL.md`, and the Colab and phone metrics are stated to use the whole utterance. The `--whisper-language` fallback is the CLI's language auto-detection, not `en`, with the Parakeet-to-Whisper flag table next to the §3.1 loop. The `--stt` CLI acceptance now checks all three ids on `stderr`, and is red on a message that drops `whisper-small-int8` while the old one-id check stayed green; green again with the source unchanged. The sample count and duration stay in "Measured inputs" above, re-read on the same date and machine. `not run` here: the Colab `onnxruntime:` line, the phone run, and any real decode.
  - **Round 4, 2026-11-28, on the local machine (Linux x86_64, 8 CPUs), on top of `e4a88de`.** R1–R3 of "Round 4 of T27" changed docs only: the cut notes of `docs/PHONE_PROTOCOL.md` §4 and §7, and the ONNX Runtime row of `THIRD_PARTY.md`. R4 made the fake stream of `tests/test_bench_stt.py` refuse to decode before `accept_waveform`, and `test_whisper_small_int8_loads_portuguese_on_the_cpu` now checks the sample rate and the samples it gets. With the `accept_waveform` line of `_load_whisper_small_int8` deleted, `tests/test_bench_stt.py` gave 1 failed, 24 passed; with `bench/stt.py` as committed, it gave 25 passed. `.venv/bin/python -m pytest -q` gave 590 passed, and `.venv/bin/ruff check .` was clean. `not run`: any real decode, on Colab or on a phone.
  - **CI:** run `46183896070` of `tests.yml` on `b3daa346d42417e86de5d98ebd823d6365a2566c` (the pushed tip) is `success` for both `tests (3.11)` and `tests (3.13)`, with `headSha` equal to `git rev-parse origin/main`. T27 has no CI box of its own; CI is checked by order 8 of "Execution order", which is now green, and by the "Before the session" line of T08b, which needs `success` on a SHA of `origin/main` that holds T27.
- **Goal:** a third STT backend, `whisper-small-int8`, that also has a phone path, so the phone protocol covers a Whisper model and not only Parakeet (B2, D3-A).
- **Context:**
  - The T11 review found that only `parakeet-v3-int8` runs on the phone. `whisper-small-ct2` is a CTranslate2 build, and CTranslate2 has no mobile runtime (the §3 table of `docs/PHONE_PROTOCOL.md`). D3-A adds the sherpa-onnx int8 export of Whisper small.
  - **Pinned files.** `csukuangfj/sherpa-onnx-whisper-small` at `8f3c18b358db4d1f2fc1eae49d75cd20989e4309`:
    - `small-encoder.int8.onnx`, 112,442,483 B;
    - `small-decoder.int8.onnx`, 262,226,114 B;
    - `small-tokens.txt`, 816,730 B;
    - 375,485,327 B (358.1 MiB) in all, under the 700 MB on-device limit of T03.

    The fp32 files of the same repo are not used. Sizes are from `curl -s https://huggingface.co/api/models/csukuangfj/sherpa-onnx-whisper-small/tree/8f3c18b358db4d1f2fc1eae49d75cd20989e4309`, run on the local machine on 2026-11-28.
  - **Licence.** The export repo has no model card and no licence file: the API's `cardData` has no `license`, and `README.md` gives HTTP 404 at that revision (same date). The weights are the upstream Whisper small weights, MIT (the row "Whisper upstream code and weights" of `THIRD_PARTY.md`). The confirmation of the licence of this exact repo and revision was open with the owner after D3-A chose the candidate. The owner answered `whisper ok` on 2026-11-28, so the licence is closed and `whisper-small-int8` stays in D3-A and T08.
  - **Runtime.** sherpa-onnx 2.0.3, already in the `bench` extra. At tag `v2.0.3`, `sherpa-onnx/python/sherpa_onnx/offline_recognizer.py` has `def from_whisper(cls, encoder, decoder, tokens, language="en", task="transcribe", num_threads=1, decoding_method="greedy_search", debug=False, provider="cpu", tail_paddings=-1, ...)`. The default language is English, so the loader must pass `"pt"`.
  - **The 30 s cut.** At `v2.0.3`, `sherpa-onnx/csrc/offline-recognizer-whisper-impl.h` sets `max_num_frames = 3000`. A wave with `num_frames >= max_num_frames - 50` frames (29.5 s at 10 ms a frame) is cut to its first 2950 frames, and the runtime logs "Only waves less than 30 seconds are supported". Measured from the `num_samples` column of the pinned FLEURS `test.tsv` on 2026-11-28 (see "Colab runtime estimate"):
    - the 200-utterance sample has 1 utterance at or over 29.5 s, and the longest is 29.64 s;
    - the first 30 ids, the phone material, have none.
- **Files:**
  - `src/hybrid_voice_kit/bench/stt.py`:
    - add `whisper-small-int8` to `BACKEND_PACKAGES` (`sherpa-onnx`, `onnxruntime`), to `BACKEND_FILES` (the three names above) and to `BACKENDS`;
    - add the loader `_load_whisper_small_int8(model_dir, threads)` next to `_load_parakeet_v3`. It calls `_check_model_files` first. It then calls `sherpa_onnx.OfflineRecognizer.from_whisper(encoder=..., decoder=..., tokens=..., language="pt", task="transcribe", num_threads=threads, provider="cpu")`, and returns the same `transcribe(path)` as the Parakeet loader, through `_read_wav_float32` (reused, not copied).
  - `tests/test_bench_stt.py`:
    - the exact registry set (today `{"parakeet-v3-int8", "whisper-small-ct2"}`) gets the new id;
    - a fake `sherpa_onnx` module records the `from_whisper` keyword arguments;
    - a missing file is named in the error;
    - the import test still finds none of the heavy modules.
  - `THIRD_PARTY.md`:
    - a backend id row;
    - a model row: MIT from the upstream weights, the note that the export repo has no licence file of its own, the full revision, the date checked;
    - the "Used for" cell of the sherpa-onnx row names both sherpa-onnx ids.
  - `docs/BENCHMARKS.md`:
    - a candidates row: the exact files, 375,485,327 B (358.1 MiB), sherpa-onnx 2.0.3, and ONNX Runtime `1.28.2` — the version the `sherpa-onnx-core` wheel of 2.0.3 embeds in `sherpa_onnx/lib/libonnxruntime.so` (read with `strings`) and that the extension requires as `VERS_1.28.2` (read with `readelf -V`), not the `1.32.0` the `bench` extra pins for the `onnxruntime` package; the paragraph under the table says which runtime uses which (`docs/BENCHMARKS.md`);
    - a Results row of `not run`;
    - one line under Limits on the 29.5 s cut, scoped to the recognizer input, not to the scoring;
  - `docs/PHONE_PROTOCOL.md`:
    - §3 table, a `whisper-small-int8` row. **Android:** the `sherpa-onnx-offline` CLI, one process per wav as in §3.1, with `--whisper-encoder`, `--whisper-decoder`, `--tokens`, `--whisper-language=pt`, `--whisper-task=transcribe` and `--num-threads`. **iOS:** `not run`, for the same reason as `parakeet-v3-int8`. The flag names come from `sherpa-onnx/csrc/offline-whisper-model-config.cc` at `v2.0.3` (`Register("whisper-encoder"`, `Register("whisper-decoder"`, `"whisper-language"`, `Register("whisper-task"`);
    - §3.1, the package bullet of the new id (the three files), the language note (`--whisper-language` left out makes the CLI auto-detect the language, since the `en` default is the Python wrapper's), and the flag-substitution table next to the loop;
    - the last sentence of the `whisper-small-ct2` row ("A sherpa-onnx ONNX export ... would need its own row") points to the new row;
    - the Kokoro and Piper rows stay `not run` (D3-B);
    - the 29.5 s cut, next to the phone material, with the cut scoped to the recognizer input and the timing columns stated to use the whole wav.
  - `colab/m2_bench.sh`, only if T08a is already in `main`: add `whisper-small-int8` to `STT_IDS` (otherwise `stt` never runs the new backend), and add the download of the three files above at the full revision into `models/stt/whisper-small-int8/`, as T08a does for the other ids. Until both are there, `tests/test_colab_scripts.py` fails, because it checks that the script names and runs every id of `BACKENDS`.
  - `docs/PLAN.md`: only the T27 Status line and the boxes below.
- **Not in scope:** downloading or running the model. T27 has no Colab run; the first real numbers of `whisper-small-int8` come from T08b, which runs every id of `BACKENDS`. Also out: the phone build, and any change to `whisper-small-ct2`.
- **Acceptance:**
  - [x] With the fake module, `load_backend("whisper-small-int8", threads=2, model_dir=<tmp dir with the three files>)` passes `language="pt"`, `task="transcribe"`, `num_threads=2`, `provider="cpu"` and the three paths under that directory. A test asserts it (`test_whisper_small_int8_loads_portuguese_on_the_cpu`).
  - [x] A missing file of the new id raises `FileNotFoundError`, and the error names that file (`test_whisper_small_int8_names_the_file_that_is_missing`).
  - [x] An unknown id lists all three valid ids, in `bench.stt` (`test_unknown_backend_lists_every_valid_id`) and in the pipeline CLI (`test_an_unknown_stt_id_lists_the_valid_ones`, and the `--stt` case of `test_the_cli_exits_two_listing_the_valid_ids`, which checks the three ids on the CLI's `stderr`); the exact registry set test names all three (`test_the_registry_has_the_three_confirmed_stt_ids`). The `--stt` case checks all three rather than one, because a one-id check passed while the direct CLI run printed all three: with only `whisper-small-ct2` asserted, a message that dropped `whisper-small-int8` still went green.
  - [x] Importing `bench.stt` and `pipeline.real` still loads no heavy library (`test_importing_bench_stt_loads_no_heavy_library`, `test_importing_the_module_loads_no_heavy_library`).
  - [x] `THIRD_PARTY.md`, `docs/BENCHMARKS.md` and `docs/PHONE_PROTOCOL.md` have the rows above, with the full revision and the byte size, and no number other than sizes, versions and the 29.5 s limit. The ONNX Runtime provenance names the tool for each fact, as the round-2 record fixed: `readelf -V` for the required `VERS_1.28.2` and `strings` for the `1.28.2` embedded in the `sherpa-onnx-core` library, not `readelf -V` for both.
  - [x] If `colab/m2_bench.sh` exists, `STT_IDS` names the new id, it downloads the three files at the pinned revision, and `tests/test_colab_scripts.py` is green.
  - [x] `.venv/bin/python -m pytest -q` is green (581 passed) and `.venv/bin/ruff check .` is clean.
- **Test command:** `.venv/bin/python -m pytest -q tests/test_bench_stt.py tests/test_pipeline_real.py tests/test_colab_scripts.py`
- **Gate:** none for the code; the licence call was DONO, and the owner answered `whisper ok` on 2026-11-28.
- **Depends on:** D3, T06, T11

## T28. Rewrite the history for D1

- **Status:** done. Steps 1–6 ran on 2026-11-28 on the local machine from the local `main` at `6f9d7e2c58a3f864b49f909f68a367dc402a3201` (95 commits), with `origin/main` at `55f873b`: `LEASE` `55f873b308def4f2f124ea1ab65e572752885831` (94 commits, the tip the force-push leases), `REWRITTEN` `73cbdde4a77c9e362e4dcf1ee33147ade3b30482`, and the SHA commit `22079455bc249af013a706318047073ab5b78c39`; 95 commits before the rewrite, 94 after it, 95 at the SHA commit, 96 at the Status commit, and 97 at HEAD with this fix commit. Step 1 gave `no-old-backup`, `both-set`, `9` and `1`; step 3 gave `same-tip-tree`; step 4 gave a 94-line map, seven `0` lines and `same-identities`; step 5 gave `only-shas`, and the SHA commit equals the output of `d1-plan-shas.py` byte for byte, while `git diff --stat refs/original/refs/heads/main main` lists only `docs/PLAN.md`. The Reviewer reported APPROVED before the push. Step 8 ran on 2026-11-28 from HEAD `ec46901d85d161219366dc11e7daf7b752d4a710` (97 commits), after `git rev-parse origin/main` gave `55f873b` and printed `remote-unchanged`: `git push --force-with-lease=main:"$LEASE" origin main` printed `+ 55f873b...ec46901 main -> main (forced update)`. Step 9 gave `git ls-remote origin` as two lines, `ec46901d85d161219366dc11e7daf7b752d4a710	HEAD` and `ec46901d85d161219366dc11e7daf7b752d4a710	refs/heads/main`, both equal to `git rev-parse main`, and `gh repo view --json visibility` gave `PRIVATE`. The CI run `46141475401` of `tests.yml` finished `success` with `headSha` `ec46901d85d161219366dc11e7daf7b752d4a710`. `gh api "repos/{owner}/{repo}/commits/$LEASE" -q .sha` returned `55f873b308def4f2f124ea1ab65e572752885831` and `gh api "repos/{owner}/{repo}/commits/$ROOT" -q .sha` returned `3846b420b202c257d02a90f6fed6fc61f7124432`: GitHub still serves both old commits by their SHA, so the old history is not gone from GitHub, and purging it stays an owner item for T25. The backup ref `refs/original/refs/heads/main` was deleted after the CI success; `git status --porcelain` printed nothing before step 8 and after step 9.
  - **Update (2026-12-03):** the repository was moved to a new repository with the same name, holding only `main`. The pre-rewrite SHAs of this Status do not exist in it, so the statement that GitHub still serves both old commits describes the repository of 2026-11-28, not the current one. The new repository is public since 2026-12-03.
- **Goal:** the history of `main`, on GitHub too, holds neither the footer of the first commit (D1) nor the old example that `6716c19` replaced in `tests/test_llm.py` and that T20 replaced in the T20 text of this plan (B6). Everything else stays byte for byte: every tree apart from that example, and the author and committer lines (names, e-mails, dates) of every commit.
- **Why now:** every Colab run records its SHA (principle 3), and every SHA changes here. So T28 runs before T08b, T09b, T16b and T23b. The SHAs of this section are the pre-rewrite ones, on purpose; step 5 does not map them.
- **Facts.** Checked on the local machine on 2026-11-28, at `55f873b`: 94 commits, linear, no merge, no empty commit.
  - `3846b42` is the root commit (`docs: describe the hybrid voice kit idea (voice on the phone, brain on the server)`). Its message has 9 lines: line 8 is blank, line 9 is the footer.
  - **The old example** is a quoted pt-BR question. It is the value of `TRANSCRIPT` in `tests/test_llm.py` at `6716c19^`. The commands below read it from there into `$OLD`, so nobody types it, and nobody prints it. `$NEW` is the value at `6716c19`.
  - `git log -S"$OLD" main` lists four commits:
    - `06cc648` and `4ce94d1` add it: this plan's T20 text and the test;
    - `0566e1f` and `6716c19` remove it.
  - The old example is in no commit message. In the trees of `main`, it sits in two lines only: the `TRANSCRIPT` line and the T20 acceptance line of this plan.
  - `6716c19` changes only that one line, so it is empty once the old text is replaced everywhere.
  - **Remote.** GitHub has only `HEAD` and `refs/heads/main` (`git ls-remote origin`), and no pull request. Branch protection and rulesets cannot be read on this account's plan (`gh api` answers HTTP 403, "Upgrade to GitHub Pro"), so none is set that could block a force-push.
  - **Local refs.** The local repo also holds refs outside `refs/heads/` that a local tool keeps as checkpoints, and they point at old commits. They are never pushed. T28 neither rewrites nor deletes them.
  - **Tools.** `git filter-branch` ships with the local git 2.43, and T13 R1 already used it. `git filter-repo` and the other history-cleaning tools are not installed, and T28 installs nothing.
  - **Dry run.** On 2026-11-28 the commands of steps 1–5 ran on a scratch clone of `55f873b` and gave this:
    - the rewrite took 5 s and left 93 commits, with the new tip tree equal to the old one;
    - `d1-check.py` passed all 93 pairs, and no blob or message of the new `main` held `$OLD`, the old footer line, or the last word of `$OLD` in any case, with or without its accent (on the old `main`, the same check lists 85 commit-and-file pairs);
    - the author and committer lines stayed the same, even with `GIT_COMMITTER_NAME` and `GIT_COMMITTER_EMAIL` set to probe values in the environment;
    - `d1-plan-shas.py` changed only hex tokens;
    - the rewrite is deterministic: the same input gives the same new SHAs.
- **What changes in each commit:**
  - the root commit: its message loses its last two lines, the blank line and the footer; the tree is the same;
  - each commit whose tree has a file that contains `$OLD`: in that file `$OLD` becomes `$NEW`, and nothing else changes. For this plan, these are `06cc648` up to the parent of `0566e1f`. For the test, they are `4ce94d1` up to the parent of `6716c19`;
  - `6716c19`: dropped by `--prune-empty`. It is empty after the replacement, and its message would describe a change that the new history never had. The count goes down by one;
  - every commit gets a new SHA, because its parent changed. Its message (except the root's) and its author and committer lines stay byte for byte: filter-branch copies them from the old commit, whatever the environment says. T28 never runs `git config`, `git rebase` or `git commit --amend` on old commits. So author and committer keep the noreply e-mail they have today;
  - commit messages that cite a SHA (six of them do) and the older versions of this file keep the SHAs they were written with. Only the current `docs/PLAN.md` is mapped (step 5).
- **Steps.** Run every command from the repo root, in one shell, as the only editing child; no push before step 8. `<scratch>` is a directory outside the repo: the scripts and logs live there and are never committed. Never print `$OLD`, in a log or a report.

  1. Preconditions and the old values:

     ```bash
     git status --porcelain --untracked-files=no          # must print nothing
     git fetch origin && git status -sb | head -1         # main...origin/main; "ahead" is fine, "behind" is not
     [ -z "$(git for-each-ref refs/original)" ] && echo no-old-backup
     LEASE=$(git rev-parse origin/main); echo "$LEASE"     # full SHA, for the report and the push
     ROOT=$(git rev-list --max-parents=0 main)
     DROP=$(git rev-parse 6716c19)
     export OLD=$(git show "$DROP^:tests/test_llm.py" | sed -n 's/^TRANSCRIPT = "\(.*\)"$/\1/p')
     export NEW=$(git show "$DROP:tests/test_llm.py" | sed -n 's/^TRANSCRIPT = "\(.*\)"$/\1/p')
     [ -n "$OLD" ] && [ -n "$NEW" ] && [ "$OLD" != "$NEW" ] && echo both-set
     git cat-file commit "$ROOT" | sed '1,/^$/d' | wc -l              # 9
     git cat-file commit "$ROOT" | sed '1,/^$/d' | sed -n 8p | wc -c  # 1: line 8 is blank
     ```

  2. Write `<scratch>/d1-scrub.sh`, one line:

     ```sh
     grep -rlZF -e "$OLD" . | xargs -0 -r perl -pi -e 's/\Q$ENV{OLD}\E/$ENV{NEW}/g'
     ```

  3. Rewrite `main` only. Never `--all`: that would also rewrite those other local refs.

     ```bash
     FILTER_BRANCH_SQUELCH_WARNING=1 ROOT="$ROOT" SCRUB=<scratch>/d1-scrub.sh \
       git filter-branch --prune-empty \
         --tree-filter 'sh "$SCRUB"' \
         --msg-filter 'if [ "$GIT_COMMIT" = "$ROOT" ]; then head -n -2; else cat; fi' \
         -- main > <scratch>/d1-filter.log 2>&1
     REWRITTEN=$(git rev-parse main); echo "$REWRITTEN"
     git diff --quiet refs/original/refs/heads/main main && echo same-tip-tree
     ```

     `refs/original/refs/heads/main` is now the backup of the old `main`. It stays until step 9.

  4. Write `<scratch>/d1-check.py` (below) and run it. It prints the map, one `old new` pair of full SHAs per line, in history order:

     ```bash
     python3 -I <scratch>/d1-check.py refs/original/refs/heads/main main "$DROP" > <scratch>/d1-map.txt
     wc -l < <scratch>/d1-map.txt                                      # the old count minus one
     git rev-list main | xargs git grep -lF -e "$OLD" | wc -l          # 0
     git log --format=%B main | grep -cF -e "$OLD"                     # 0
     W=${OLD##* }; WA=$(printf %s "$W" | iconv -f UTF-8 -t ASCII//TRANSLIT)   # its last word, with and without the accent
     for w in "$W" "$WA"; do
       git rev-list main | xargs git grep -liF -e "$w" | wc -l         # 0
       git log --format=%B main | grep -ciF -e "$w"                    # 0
     done
     F=$(git cat-file commit "$ROOT" | tail -n 1)
     git log --format=%B main | grep -cF -- "$F"                       # 0
     git log --format='%an|%ae|%cn|%ce' refs/original/refs/heads/main | sort -u > <scratch>/ids-old
     git log --format='%an|%ae|%cn|%ce' main | sort -u | diff <scratch>/ids-old - && echo same-identities
     ```

     `<scratch>/d1-check.py`:

     ```python
     import os, subprocess, sys
     def git(*args):
         return subprocess.run(["git", *args], check=True, capture_output=True).stdout
     def split(commit):
         head, _, msg = git("cat-file", "commit", commit).partition(b"\n\n")
         ids = [x for x in head.split(b"\n") if x.startswith((b"author ", b"committer "))]
         return ids, msg
     old_ref, new_tip, drop = sys.argv[1:4]
     OLD, NEW = os.environb[b"OLD"], os.environb[b"NEW"]
     drop = git("rev-parse", drop).decode().strip()
     olds = git("rev-list", "--reverse", old_ref).decode().split()
     news = git("rev-list", "--reverse", new_tip).decode().split()
     assert drop in olds and len(olds) - 1 == len(news), (len(olds), len(news))
     olds.remove(drop)
     for o, n in zip(olds, news):
         (oi, om), (ni, nm) = split(o), split(n)
         assert oi == ni, f"author or committer differs at {o}"
         if o == olds[0]:
             om = b"".join(om.splitlines(keepends=True)[:-2])
         assert om == nm, f"message differs at {o}"
         for path in git("diff", "--name-only", "--no-renames", o, n).decode().splitlines():
             ob, nb = git("show", f"{o}:{path}"), git("show", f"{n}:{path}")
             assert OLD in ob and ob.replace(OLD, NEW) == nb, f"{path} differs at {o}"
         print(o, n)
     ```

  5. Point the SHAs of this plan at the new history. Write `<scratch>/d1-plan-shas.py` (below), then:

     ```bash
     python3 -I <scratch>/d1-plan-shas.py <scratch>/d1-map.txt docs/PLAN.md > <scratch>/PLAN.md.new
     cmp <(sed 's/\b[0-9a-f]\{7,40\}\b/H/g' docs/PLAN.md) <(sed 's/\b[0-9a-f]\{7,40\}\b/H/g' <scratch>/PLAN.md.new) && echo only-shas
     cp <scratch>/PLAN.md.new docs/PLAN.md
     .venv/bin/python -m pytest -q
     git add docs/PLAN.md
     git commit -m 'docs(plan): point the cited SHAs at the rewritten history' -m '<why, in two or three lines>'
     ```

     The rule: outside the D1 and T28 sections, every token of 7 to 40 lowercase hex characters that is the prefix of exactly one old commit of the map becomes the prefix, of the same length, of that commit's new SHA. The D1 and T28 sections keep the pre-rewrite SHAs, because they are about the old history. `6716c19` has no new commit and appears only in those two sections.

     `<scratch>/d1-plan-shas.py`:

     ```python
     import re, sys
     pairs = dict(line.split() for line in open(sys.argv[1]))
     def swap(match):
         token = match.group(0)
         hits = [new for old, new in pairs.items() if old.startswith(token)]
         return hits[0][: len(token)] if len(hits) == 1 else token
     skip = False
     for line in open(sys.argv[2], encoding="utf-8").read().split("\n")[:-1]:
         if line.startswith("## "):
             skip = line.startswith(("## D1.", "## T28."))
         print(line if skip else re.sub(r"\b[0-9a-f]{7,40}\b", swap, line))
     ```

  6. Write the Status (local commit `docs(plan): record the T28 rewrite before the push`):
     - the T28 Status: `LEASE`, `REWRITTEN`, the SHA commit, the old and new counts, and the outputs of steps 1–5; push pending;
     - one sentence at the end of the T02 Status: "Run `46088985356` ran before the D1 rewrite (T28), on the pre-rewrite SHA of that commit; the CI run on the rewritten tip is in the T28 Status."

     Then hand over to the Reviewer: `LEASE`, `REWRITTEN`, the two commit SHAs and `<scratch>/d1-map.txt`.
  7. **Review.** The Reviewer works on the same machine, before any push, and changes nothing. `git log origin/main..HEAD` no longer works, because every SHA differs, so the Reviewer compares the new `main` with the backup ref:
     1. Derive the values again from the backup, not from `main`:
        - `ROOT=$(git rev-list --max-parents=0 refs/original/refs/heads/main)`;
        - `DROP=$(git log --format=%H -F --grep='test(llm): use a generic question as the sample transcript' refs/original/refs/heads/main)`, exactly one SHA;
        - `OLD` and `NEW` as in step 1, from `$DROP^` and `$DROP`.
     2. `git merge-base --is-ancestor "$LEASE" refs/original/refs/heads/main && echo lease-in-backup`.
     3. Run the Reviewer's own copy of `d1-check.py` (`refs/original/refs/heads/main "$REWRITTEN" "$DROP"`). Every pair passes, and its output equals the child's map (`diff`).
     4. Run the checks of step 4 against `$REWRITTEN`.
     5. Check the SHA commit: `git show "$REWRITTEN":docs/PLAN.md` fed to `d1-plan-shas.py` with the map gives, byte for byte, the `docs/PLAN.md` of the SHA commit; and `git diff --stat "$REWRITTEN" <SHA commit>` lists only `docs/PLAN.md`.
     6. The Status commit changes only the T28 Status and its boxes, and the one T02 sentence.
     7. `git diff --stat refs/original/refs/heads/main main` lists only `docs/PLAN.md`.
     8. `.venv/bin/python -m pytest -q` is green and `.venv/bin/ruff check .` is clean on `main`.
     9. No message or file of the two new commits holds `$OLD`, the old footer line, or `$W` or `$WA` of step 4 in any case.

     The verdict is APPROVED or a list of findings. Findings go back to the child. The fix is a new rewrite from the backup (`git reset --hard refs/original/refs/heads/main`, `git update-ref -d refs/original/refs/heads/main`, then step 3 again); no push happens in between.
  8. **Push, only after APPROVED and on the orchestrator's order** (the owner decided it in D1, once):

     ```bash
     git fetch origin
     [ "$(git rev-parse origin/main)" = "$LEASE" ] && echo remote-unchanged     # else stop: someone pushed
     git push --force-with-lease=main:"$LEASE" origin main
     ```

  9. Check GitHub and CI:

     ```bash
     git ls-remote origin                     # only HEAD and refs/heads/main, both equal to git rev-parse main
     gh run list --workflow tests.yml --branch main -L 1 --json headSha,status,conclusion
     #   wait for status completed and conclusion success, with headSha equal to git rev-parse main
     gh repo view --json visibility -q .visibility                                          # PRIVATE (read only)
     gh api "repos/{owner}/{repo}/commits/$LEASE" -q .sha
     gh api "repos/{owner}/{repo}/commits/$ROOT" -q .sha                   # the old root, with the footer
     ```

     The last two commands show whether GitHub still serves the old tip and the old root by their SHA. `<old tip>` is `$LEASE` (`55f873b`), the tip `origin/main` had before the push, and `$ROOT` is `3846b42`; both were pushed, so both answered on GitHub before the push. The backup ref is not used here: `refs/original/refs/heads/main` is the old local `main` (`6f9d7e2`), which was never pushed, so GitHub answers HTTP 422 for it and the call would say nothing about the old history. GitHub usually serves a pushed commit for a while after a force-push, as an unreferenced object, until its own cleanup. Write in the Status exactly what each call returned, and do not claim that the old history is gone from GitHub. Purging it is a request to GitHub Support, an owner item outside T28, and T25 notes it. After the CI success: `git update-ref -d refs/original/refs/heads/main`. The other local refs stay as they are.
     **Update (2026-12-03):** this paragraph is the record of 2026-11-28 and stays as written. The repository was later moved to a new repository with the same name, holding only `main`. The old commits, the tip and the root of this step among them, do not exist in it. The repository has been public since 2026-12-03.
  10. Close: a commit `docs(plan): mark T28 as done after the force-push` with the CI run id, its conclusion and `headSha`, the `git ls-remote` line, and what each old-SHA call (`$LEASE` and `$ROOT`) returned. It goes out with a normal push, on the orchestrator's order.
- **Re-sync after the push:**
  - Every later child starts with `git fetch origin && git status -sb` and must see `## main...origin/main`, with nothing ahead or behind.
  - Any clone made before the push (another machine, another worktree) has diverged:
    - with no commit of its own, it runs `git fetch origin && git reset --hard origin/main`; on the owner's machines, the owner runs it;
    - with commits of its own, it moves them with `git rebase --onto origin/main <its old origin/main> <branch>`.
  - Today `git worktree list` shows only the main checkout.
- **Acceptance:**
  - [x] Steps 1–4 print `both-set`, `9`, `1`, `same-tip-tree`, seven `0` lines and `same-identities`. `d1-check.py` passes every pair, and the map has one line fewer than the old count.
  - [x] The SHA commit equals the output of `d1-plan-shas.py`. `git diff --stat refs/original/refs/heads/main main` lists only `docs/PLAN.md`.
  - [x] The Reviewer reported APPROVED before the push.
  - [x] The push used `--force-with-lease=main:<LEASE>`. Afterwards `git ls-remote origin` shows only `HEAD` and `refs/heads/main`, both at the new tip.
  - [x] The CI run on the new tip is `success`, and its `headSha` equals `git rev-parse origin/main`.
  - [x] The T28 Status says what each `gh api .../commits/<SHA>` call returned, for `<old tip>` = `$LEASE` and for `$ROOT`.
  - [x] After the push, `git fetch origin && git status -sb` shows `## main...origin/main` in sync on this checkout.
- **Test command:** steps 4, 5 and 7 above, then `.venv/bin/python -m pytest -q`.
- **Gate:** none for the local steps. The force-push is DONO, and the owner decided it in D1.
- **Depends on:** D1

## T08. STT benchmark on Colab

- **Goal:** real STT numbers for every confirmed backend: `whisper-small-ct2`, `parakeet-v3-int8` and `whisper-small-int8` (B2). On a no from the owner on PyAV, `whisper-small-ct2` would leave `BACKENDS` at the SHA of order 9b, so the goal would be the numbers of `parakeet-v3-int8` and `whisper-small-int8`, and the CT2 numbers would stay `not run` (F-04 Facts, Licence of PyAV). That no is the alternative that was not taken: the owner answered on 2026-11-29 (`PyAV ok no bench`, "Owner decisions"), so the goal is the numbers of all three ids as written first.
- **Parts:** T08a writes the script, T08b runs it, T08c brings the results in (principle 1). `colab/m2_bench.sh` also holds the TTS phase of T09, so T09 has no script part.

### T08a. M2 Colab script

- **Status:** done, in commits `a3b0695` (the script and its tests) and `f8a7faa` (the action bump), with the review fixes in one commit after them. Ran on 2026-11-28 on the local machine (Linux x86_64, 8 CPUs):
  - `bash -n colab/m2_bench.sh`: passed; `.venv/bin/python -m pytest -q tests/test_colab_scripts.py`: 73 passed, with the T16a tests unchanged (the `bash -n` cases now also cover the new script); `.venv/bin/python -m pytest -q`: 545 passed; `.venv/bin/ruff check .`: clean.
  - The review fixes: `run_stt` and both phases of `run_tts` keep the Python exit code (`137` from a kill stays `137`), a `require_manifest` helper stops `stt` and `tts` with exit 2 when the manifest is absent, before any backend runs, and the tests cover a failure in the `score` phase, a bad `THREADS`, and the captured argvs through the real parsers of `bench.fleurs`, `bench.stt` and `bench.tts`.
  - `setup`, `stt` and `tts` ran only with the stub `pip`, `python`, `curl` and `nvidia-smi` of `tests/test_colab_scripts.py`, never with the real ones: on this machine the `bench` extra, the downloads, the FLEURS write and both benchmarks are `not run` (T08b and T09b, Colab). The `bench` extra was not installed or resolved.
  - The CI run of the box below is run `46146829227` of `tests.yml` on `a0de25e3361501d2480bab60148517be1f49453b` (the pushed tip): `success` for both `tests (3.11)` and `tests (3.13)`, with `headSha` equal to `git rev-parse origin/main`; `gh run view 46146829227` and its check-runs list no annotation, so no `Node.js 20 is deprecated` one, now that the workflow uses `actions/checkout@v7` and `actions/setup-python@v7`, which declare `node24`.
- **Files:**
  - `colab/m2_bench.sh` (new). Run from the root of a clone at the SHA under test. It never clones, commits, pushes or reads a token.
    - `bash colab/m2_bench.sh setup`:
      1. runs `pip install -e '.[bench]'`, which already holds `torch` and `transformers` (T16b has a session of its own);
      2. downloads each model file at the full revision of `THIRD_PARTY.md`, to where the loaders of `bench.stt` and `bench.tts` look by default: `models/stt/<id>/`, `models/tts/` and `models/asr/whisper-large-v3/`. For the reference ASR, that is only `model.safetensors` and the config and tokenizer files its loader checks, never the whole 24.7 GB repo;
      3. runs `python -m hybrid_voice_kit.bench.fleurs --out data/fleurs_pt_br --n 200 --seed 0`;
      4. prints `nproc`, the CPU model and `nvidia-smi -L`.
    - `bash colab/m2_bench.sh stt [--limit N]`: for each id of `bench.stt.BACKENDS`, one process of `python -m hybrid_voice_kit.bench.stt --backend <id> --manifest data/fleurs_pt_br/manifest.jsonl --out <dir>/stt-<id>.json --threads "$THREADS" [--limit N]`.
    - `bash colab/m2_bench.sh tts [--limit N]`: for each voice of `bench.tts.VOICES`, `synth` on the CPU into `out/tts/<id>/`, then `score` on the GPU (`--asr-device 0`).
    - Rules for every subcommand:
      - `<dir>` is `out/smoke/` with `--limit` and `out/results/` without it;
      - `THREADS=2` by default, and the script stops if `nproc` is smaller;
      - every path is relative to the repo root, so the `command` that `run_record` stores has no machine path;
      - every output goes under `out/`, `data/` or `models/`, which are ignored, so `git_dirty` stays false;
      - `set -euo pipefail`: a failing backend stops the script and names its id (principle 7).
    - The STT ids are those of `bench.stt.BACKENDS` when T08a runs. If T27 is not in yet, `whisper-small-int8` is not one of them, and T27 adds its download (T27 Files).
  - `tests/test_colab_scripts.py` (it exists since T16a: extend it, never overwrite it; light, no network). `bash -n` on every `colab/*.sh` is already there (`test_bash_syntax_passes`, over the glob). Add:
    - `colab/m2_bench.sh` names every id of `bench.stt.BACKENDS` and every voice of `bench.tts.VOICES`;
    - every 40-character hex revision in a `colab/*.sh` is also in `THIRD_PARTY.md`.
  - `.github/workflows/tests.yml`, in a `ci:` commit of its own: `actions/checkout@v4` becomes `@v7`, and `actions/setup-python@v5` becomes `@v7`. The CI run `46143810741` of `3beea88` warns that both target Node.js 20, which GitHub deprecated. They already run forced on Node.js 24 and pass, so nothing breaks today. On 2026-11-28, on the local machine, `gh api repos/<action>/releases/latest -q .tag_name` gave `v7.0.1` for `actions/checkout` and `v7.1.0` for `actions/setup-python`, and the `action.yml` of each at that tag declares `node24`.
  - `docs/PLAN.md`: only the T08a Status line and boxes.
- **Acceptance:**
  - [x] `bash -n colab/m2_bench.sh` passes, and `tests/test_colab_scripts.py` is green, with its T16a tests unchanged.
  - [x] The script pins every download to a full revision, and downloads no file that its loaders do not check.
  - [x] `.venv/bin/python -m pytest -q` is green and `.venv/bin/ruff check .` is clean.
  - [x] The CI run of the pushed tip is `success` for `tests (3.11)` and `tests (3.13)`, and `gh run view <run id>` lists no `Node.js 20 is deprecated` annotation.
- **Test command:** `.venv/bin/python -m pytest -q tests/test_colab_scripts.py`
- **Gate:** none
- **Depends on:** T05, T06, T07

### T08b. STT run on Colab

- **Status:** the second attempt passed. It ran on 2026-11-29 on a Colab Tesla T4 at `8e0b223ec21f737060bec8551f48d1fd8843096b`, whose CI run `46208320898` of `tests.yml` is `success` for both `tests (3.11)` and `tests (3.13)`. All three STT ids have a smoke JSON and a full JSON, each with 0 failures. The F-04 fix held: `whisper-small-ct2` decoded 5/5 in the smoke and then 200/200 in the full run. The runtime stayed open for T09b, which ran in it from 12:25:14Z (t09b.log line 1). The first attempt failed; that record follows the second one here.
  - **The second attempt.** Machine: Tesla T4 (Colab, T4 standard), driver 580.82.07 (CUDA 13.0) and torch on CUDA 13.2; `Intel(R) Xeon(R) CPU @ 2.00GHz`, 2 vCPUs (1 core × 2 threads); 12 GiB RAM (`ram_mb` 12975); Python 3.13.16; platform `Linux-6.6.159+-x86_64-with-glibc2.39`.
    - Bundle sha256 `b7ee6c382f3fc2a0e94b7f1c33fc8a0e3554e1217f985d2252df808a0d27b9f8`, the same on both sides (t08b.log line 3). `git rev-parse HEAD` printed `8e0b223ec21f737060bec8551f48d1fd8843096b`, at the start of T08b (line 14) and again at the start of T09b. `grep -c x-access-token .git/config` printed `0`, and `git status --porcelain` printed nothing before the run, after T08b and after T09b.
    - `setup` ran 11:08:06Z–11:12:48Z. It uninstalled `torchaudio 2.11.0+cu130`, `torchvision 0.29.1+cu130` and `torchao 0.10.0`, then printed `import check: torch 2.15.0+cu132 cuda 13.2 transformers 5.24.1` and `cuda check: Tesla T4 2.0` (lines 288–289), both before `colab/m2_bench.sh: downloading the STT models`. It then wrote `wrote 200 rows to data/fleurs_pt_br/manifest.jsonl`, `colab/m2_bench.sh: nproc 2` and `GPU 0: Tesla T4`.
    - `pip list --format=freeze` is lines 394–1125, 732 entries, among them `av==19.0.2`, `faster-whisper==1.2.1`, `ctranslate2==4.9.1`, `sherpa_onnx==2.0.3`, `sherpa-onnx-core==2.0.3`, `onnxruntime==1.32.0`, `torch==2.15.0`, `transformers==5.24.1`, `phonemizer==3.6.0`, `piper-tts==1.8.0` and `kokoro-onnx==0.6.1`. `onnxruntime: 1.28.2`, the version sherpa-onnx 2.0.3 carries. `asr tokenizer: 108 True`, at 11:12:50Z, before the STT smoke at 11:13:03Z.
    - The smoke: the 11 `wrote` lines all give `0 failure(s)`, and the runner printed `[smoke wrote lines: 11, with 0 failure(s): 11, expected 11]` and `[smoke ok: every wrote line has 0 failure(s)]`. Each smoke JSON has `n` = 5 and 0 failures, and each has `git_sha` `8e0b223`.
    - The full `stt` ran 11:18:40Z–12:25:14Z. `wrote out/results/stt-parakeet-v3-int8.json: 200/200 scored, 0 failure(s), WER 0.049753377653870896, RTF p50 0.207338`; `stt-whisper-small-ct2.json: 200/200 scored, 0 failure(s), WER 0.05940381728500965, RTF p50 0.527047`; `stt-whisper-small-int8.json: 200/200 scored, 0 failure(s), WER 0.06669526056187004, RTF p50 0.835756`. Just before the last one, sherpa-onnx printed `Only waves less than 30 seconds are supported. We process only the first 30 seconds and discard the remaining data`, once. The manifest count line printed `200 1`. The `sha256sum` lines are at the end of t08b.log.
    - GPU time, by the executor's count from runtime creation (11:07:44Z) to deletion (13:29:31Z): 77.5 min ≈ 1.29 h for T08b, and ≈ 2.36 h for T08b and T09b together, under the 5 h ceiling.
    - Nothing of the STT phase is `not run`. The smoke JSONs are `--limit 5`, so their numbers are not M2 results and go into neither this Status nor `docs/BENCHMARKS.md`. They stay in the orchestrator's hand-over directory and are not committed.
  - **The first attempt failed.** It ran on 2026-11-28 on a Colab T4 at `570658b9c9fc46e10981d38cd03a6adc1642d25b`, whose CI run `46184273175` of `tests.yml` is `success`. F-04 has the cause and the fix.
    - Before the run, the bundle had sha256 `017e30b635ed2871f76fa2caadbf0c46445908b738a8147bcbaa2ffd4c594b40` on both sides, `git rev-parse HEAD` printed the SHA, and `git status --porcelain` printed nothing.
    - `setup` passed. It printed the three uninstall lines, `import check: torch 2.15.0+cu132 cuda 13.2 transformers 5.24.1`, `cuda check: Tesla T4 2.0`, `wrote 200 rows to data/fleurs_pt_br/manifest.jsonl` and `nproc 2`. Then the checks printed `onnxruntime: 1.28.2` and `asr tokenizer: 108 True`.
    - The smoke: 10 of the 11 `wrote` lines have `0 failure(s)`. The eleventh is `wrote out/smoke/stt-whisper-small-ct2.json: 0/5 scored, 5 failure(s), WER None, RTF p50 None`, so the runner stopped at its smoke check with rc=3, at 2026-11-29T00:02:29Z.
    - Not run: the full `stt`, the manifest count line, `git status` after the run, the hand-over `sha256sum`, and all of T09b. The runtime was deleted, as the stop rule says, so it did not stay open for T09b.
    - Machine: Tesla T4 (15,360 MiB), driver 580.82.07 (CUDA 13.0); Intel(R) Xeon(R) CPU @ 2.00GHz, 2 vCPUs (1 core × 2 threads); 12 GiB RAM, no swap; Python 3.13.16; platform `Linux-6.6.159+-x86_64-with-glibc2.39`.
    - GPU time: ≈ 0.18 h for T08b, 0 h for T09b ("Colab runtime estimate", "Spent").
    - Files. They stay in the orchestrator's hand-over directory, outside the repo, and none is committed. The runner stopped before its own `sha256sum` line, so the log does not hold these values: each sha256 below was computed again on the local machine on 2026-11-29 and equals the value of the executor's report, which the executor took by hand on the runtime after the stop:
      - `t08b.log`, 447 lines, `babc8d5a5b5ef958444fcdf60ae8a6cd761ebb97a2cceb438ad9c43a03e0c78b`;
      - `data/fleurs_pt_br/ids.txt`, `404f17f66701bc87fb023533f139e5f35144b4475bfd8edcbe1d8bdaff009060`;
      - `out/smoke/stt-parakeet-v3-int8.json` `dc2f9f86e76dc2e6d64b35fa33b66d30921340e922ed30f4d927c22dcc7433e0`, `out/smoke/stt-whisper-small-ct2.json` `eefc60a749cefd7e3366f745b84093d358ca6bc89b00bb5ae56d4e43d0e3e10e`, `out/smoke/stt-whisper-small-int8.json` `a271c36fa5fec1747f4b70ad5c0fa2a792cf835e97036f3522d1550b57ce497d`;
      - `out/smoke/tts-kokoro-pt-pf_dora.json` `f088df9e5ac807b94b04296e61216753108ed4821798b107831c3eb0d6041c79`, `out/smoke/tts-kokoro-pt-pm_alex.json` `62497845f66a0b45ae5cb89fa398e8a740ffcdc790b8401f7af2dd5375c4ad94`, `out/smoke/tts-piper-pt-faber.json` `167707f106ebe47e6ef7b89fd86343ac366e3c87598511bfbc1de5c6f50cce81`, `out/smoke/tts-piper-pt-cadu.json` `e446e12f003f0010e3d637f92cc7828d382afc5f0b7a6551e57c48b550c5be62`.
    - The smoke JSONs are `--limit 5`. Their numbers are not M2 results, and they do not go into `docs/BENCHMARKS.md`. They close no box below: the first attempt met boxes 2, 3 and 4 and not 1 and 5, and the second attempt checks all five again, with its own smoke at its own SHA.
    - The second attempt runs this whole block again from the start, in a new runtime, at a green tip that holds F-04 (order 9b of "Execution order"); T09b follows in the same session. Done: it is the second attempt above.
- **Who:** a GPU executor. It edits nothing in the repo.
- **Before the session, locally:** `gh run list --workflow tests.yml --commit <SHA> --json conclusion -q '.[0].conclusion'` prints `success`, where `<SHA>` is on `origin/main` and holds T08a, F-01, F-02, F-03, F-04 and T27, or T08a, F-01, F-02, F-03, F-04 and the owner's no to T27 (order 9b of "Execution order"); on the owner's no to PyAV, `<SHA>` would also hold the change that drops `whisper-small-ct2` and leaves `av` out of `setup`, as order 9b says. The answer came on 2026-11-29 (`PyAV ok no bench`, "Owner decisions"), so that change is the alternative that was not taken and `<SHA>` needs nothing more than order 9b lists.
- **Colab, GPU runtime.** Bring the code in as in T16b: a git bundle of `main`, with the same sha256 on both sides, so no GitHub token reaches the runtime. Then, from the clone root:

  ```bash
  git checkout --detach <SHA> && git rev-parse HEAD       # <SHA>
  git status --porcelain                                  # nothing
  bash colab/m2_bench.sh setup
  python -m pip list --format=freeze                      # every installed name and version, for the record (F-04)
  python -c 'import sherpa_onnx; print("onnxruntime:", sherpa_onnx.onnxruntime_version)'   # expected: onnxruntime: 1.28.2 (the first attempt printed it)
  python -c 'from transformers import AutoProcessor; t = AutoProcessor.from_pretrained("models/asr/whisper-large-v3", local_files_only=True).tokenizer; print("asr tokenizer:", len(t.all_special_ids), t.convert_tokens_to_ids("<|pt|>") in t.all_special_ids)'   # asr tokenizer: 108 True (F-02)
  bash colab/m2_bench.sh stt --limit 5                    # smoke: out/smoke/stt-<id>.json, n = 5 each
  bash colab/m2_bench.sh tts --limit 5                    # the T09b smoke, moved here by F-02: out/smoke/tts-<id>.json
  bash colab/m2_bench.sh stt                              # full: out/results/stt-<id>.json
  python3 -c 'import json; r=[json.loads(l) for l in open("data/fleurs_pt_br/manifest.jsonl")]; print(len(r), sum(x["duration_s"] >= 29.5 for x in r))'
  ```

  The `onnxruntime:` line prints the ONNX Runtime that the installed
  sherpa-onnx wheel actually carries, which is the version the two
  sherpa-onnx backends run on: `1.28.2` for 2.0.3, and not the `1.32.0` that
  the `bench` extra pins for `onnxruntime`, `kokoro-onnx`, `piper-tts` and
  Silero VAD (`docs/BENCHMARKS.md`). It goes in the cell log, and a value other
  than `1.28.2` is handed over as written instead of being assumed away.

  The T09b smoke runs here, before the full `stt`. So the first real load of the reference ASR, and its first `generate` on the GPU, come about 12 min into the session instead of about 85 min (A1–A3, not measured). If the `asr tokenizer:` line does not print `108 True`, or the smoke fails, the executor stops and hands the log and the smoke JSONs over (principle 7). Here the smoke means both `--limit 5` commands of the block, `stt` and `tts`. It fails when one of them exits non-zero, or when one of their `wrote` lines gives a failure count other than 0 (`0 failure(s)`): `bench.stt`, `synth` and `score` count a failed row and still exit 0, so the exit code alone does not show it.

  The observation is about the JSON field: the M2 JSON files (`stt-<id>.json` and `tts-<id>.json`, smoke and full) have no `warnings` field (F-04), so this block prints none. Only `decision_v0.json` of T16b has that list, and a line that reads `["warnings"]` from an M2 JSON raises `KeyError`, which would stop a runner right after the full `stt`. The failures of a run are in the `wrote` lines and in the `failures` counts of each JSON.

- **Hand-over** (to the directory the orchestrator names, outside the repo): `out/results/stt-*.json`, `data/fleurs_pt_br/ids.txt`, the smoke JSONs `out/smoke/stt-*.json` and `out/smoke/tts-*.json`, and the log of the cells, which includes the last line above. The smoke boxes of T08b and T09b are checked against those smoke JSONs; they stay in the hand-over directory and are not committed. The file `data/fleurs_pt_br/manifest.jsonl` stays in the runtime, but the STT and TTS JSONs include its reference texts, in their `reference` field. No audio, no model file and no secret leaves the runtime.
- **Acceptance:**
  - [x] Each id of `BACKENDS` has a smoke JSON with `n` 5, and then a full JSON.
  - [x] `setup` prints its `import check:` and `cuda check:` lines (F-01) before the first model download (`pip` had already fetched the dependencies).
  - [x] The `asr tokenizer:` line prints `108 True` (F-02), before the STT smoke.
  - [x] The `onnxruntime:` line is in the cell log, with the version the wheel carries (`1.28.2` for sherpa-onnx 2.0.3).
  - [x] The runtime session stays open for T09b.
- **Gate:** GPU
- **Depends on:** T02, T08a, T27 (or the owner's no to it, order 8 of "Execution order"), T28, F-01, F-02, F-03, F-04

### T08c. STT results into the repo

- **Status:** done. The second attempt ran on 2026-11-29 on a Colab Tesla T4 at `8e0b223ec21f737060bec8551f48d1fd8843096b`, whose CI run `46208320898` of `tests.yml` is `success` for both `tests (3.11)` and `tests (3.13)`. The machine was a Tesla T4 (Colab, T4 standard), an `Intel(R) Xeon(R) CPU @ 2.00GHz` with 2 vCPUs (1 core × 2 threads), 12 GiB of RAM (`ram_mb` 12975) and Python 3.13.16. The command is the `stt` branch of `colab/m2_bench.sh` at `THREADS=2`, so `python -m hybrid_voice_kit.bench.stt --backend <id> --manifest data/fleurs_pt_br/manifest.jsonl --out out/results/stt-<id>.json --threads 2`; the run records carry that `command`, `threads` 2 in their `summary` (the `run` object carries `--threads 2` in `command`), `gpu` `Tesla T4` and `git_dirty` false. The T08b Status records the run itself.
  - The four hand-over files were copied unchanged, and `sha256sum` of each copied file equals the value in the T08b cell log (t08b.log, `sha256sum` line at 12:25:14Z):
    - `benchmarks/results/stt-parakeet-v3-int8.json`, 92,126 B, `7f8e59b7932cd4f1a1358684ebd73a8a78a2e4525d41fcdae964a3b490833139`;
    - `benchmarks/results/stt-whisper-small-ct2.json`, 92,234 B, `e568e6d59f6d3fe613217dcdbaf616712993f7103203fb77b89299ec1a87a53e`;
    - `benchmarks/results/stt-whisper-small-int8.json`, 92,336 B, `0ec9bf39bec37a7b1e89e66e3b8d850400f546abbb59a49e35cb35ae8cf037a2`;
    - `benchmarks/results/fleurs_pt_br_ids.txt`, 4,087 B, `404f17f66701bc87fb023533f139e5f35144b4475bfd8edcbe1d8bdaff009060`. It holds the 200 sample ids only, one per line, in the order of the JSONs, with no audio and no text.
  - Every backend of `BACKENDS` has 200 utterances and 0 failures, with `threads` 2 and `git_dirty` false: `parakeet-v3-int8` 200/200 scored at 2026-11-29T11:28:14Z, WER 0.049753377653870896, CER 0.02187075703643903; `whisper-small-ct2` 200/200 at 2026-11-29T11:50:08Z, WER 0.05940381728500965, CER 0.022604675057796043; `whisper-small-int8` 200/200 at 2026-11-29T12:25:13Z, WER 0.06669526056187004, CER 0.025026604528274193. The T08b log's `wrote` lines give the same `200/200 scored, 0 failure(s)`. No row of any JSON carries an `error`, a `score_error` or a `warnings` field, because no M2 JSON has the last one (F-04).
  - The count of manifest rows at or over 29.5 s is 1 of 200, from the log's `200 1` line. It is the 29.64 s row `12126840954183360354`, the only row at or over 29.5 s in each JSON. `whisper-small-int8` cut it at 29.5 s (T27): the log printed, once and just before that JSON's `wrote` line, `Only waves less than 30 seconds are supported. We process only the first 30 seconds and discard the remaining data`. The row still scored, with `decode_s` 30.738585 and `hypothesis` present, so the cut touched its input audio and not the scoring, and the `0 failure(s)` above counts it as scored.
  - No audio, model file, manifest or secret is committed: only the four files above. Re-checked on 2026-11-29 on the local machine (Linux x86_64, 8 CPUs) after the copy: `.venv/bin/python -m pytest -q` gave 591 passed, and `.venv/bin/ruff check .` was clean. No code changed, so the suite is the one of `2733f34`.
- **Files:**
  - `benchmarks/results/stt-<id>.json` (new, one per backend);
  - `benchmarks/results/fleurs_pt_br_ids.txt` (new: the sample ids only, no audio, no text);
  - `docs/PLAN.md` (the T08 Status).

  The files are copied unchanged; `sha256sum` of each committed file equals the hand-over copy.
- **Acceptance:**
  - [x] Every backend of `BACKENDS` has a JSON with 200 utterances, or its failures are listed in it.
  - [x] Each run record has `git_sha` equal to the T08b `<SHA>`, `git_dirty` false, the CPU model, the thread count in `summary.threads` (the `run` object records `--threads 2` in `command`) and the date, and CI was green on that SHA.
  - [x] The Status gives the date, the SHA, the CPU and GPU models, the threads, the failures, and the count of manifest rows at or over 29.5 s from the hand-over log.
  - [x] No audio and no secret is committed.
  - [x] `.venv/bin/python -m pytest -q` is green.
- **Test command:** `.venv/bin/python -m pytest -q`
- **Gate:** none
- **Depends on:** T08b

## T09. TTS benchmark on Colab

- **Goal:** real TTS numbers for every confirmed voice (B2). The GPL parts `piper-tts`, `espeak-ng`, `phonemizer` and `espeakng-loader`, which the Piper and Kokoro voices use, are accepted for this benchmark only (owner, 2026-11-28); nothing that ships bundles them.
- **Parts:** the script is T08a; T09b runs it, T09c brings the results in.

### T09b. TTS run on Colab

- **Status:** done. It ran on 2026-11-29 in the same runtime as the second T08b attempt, right after it, at `8e0b223ec21f737060bec8551f48d1fd8843096b`, whose CI run `46208320898` of `tests.yml` is `success`. The machine is the one of T08b: a Tesla T4 (Colab, T4 standard); `Intel(R) Xeon(R) CPU @ 2.00GHz`, 2 vCPUs (1 core × 2 threads); 12 GiB RAM; Python 3.13.16. `bash colab/m2_bench.sh tts` ran on the clone root at 12:25:14Z–13:28:58Z, so `python -m hybrid_voice_kit.bench.tts synth --voice <id> --manifest data/fleurs_pt_br/manifest.jsonl --out out/tts/<id> --result out/results/tts-<id>.json --threads 2` on the CPU, then `... score --manifest data/fleurs_pt_br/manifest.jsonl --audio-dir out/tts/<id> --result out/results/tts-<id>.json --asr-device 0` on the GPU. Each JSON's `run` and `score_run` carry those `command`s, `git_sha` `8e0b223`, `git_dirty` false and `gpu` `Tesla T4`.
  - Each voice has 100/100 synthesized and 100/100 scored, both with 0 failures, and the eight `wrote` lines of t09b.log give the same counts: four `synthesized` lines (one per voice) and four `scored` lines, 0 failures throughout. Score WER / floor WER: `kokoro-pt-pf_dora` 0.019658 / 0.033761, `kokoro-pt-pm_alex` 0.02094 / 0.033761, `piper-pt-faber` 0.034615 / 0.033761, `piper-pt-cadu` 0.033761 / 0.033761. CER / floor CER: 0.00474 / 0.017357, 0.005032 / 0.017357, 0.009262 / 0.017357 and 0.009627 / 0.017357.
  - The T09b smoke ran in the T08b block: four TTS smoke JSONs, each `n` 5, each with 0 synth and 0 score failures, all with `git_sha` `8e0b223`. They stay in the orchestrator's hand-over directory and none of their numbers is in this Status.
  - The smoke JSONs are `--limit 5`. Their numbers are not M2 results, and they do not go into `docs/BENCHMARKS.md`.
  - GPU time, by the executor's count: 64.3 min ≈ 1.07 h for T09b, and ≈ 2.36 h for T08b and T09b together. The runtime was deleted at 13:29:31Z, and the audio stayed on it.
- **Who:** the same GPU executor, in the same runtime session, right after T08b; no second install.
- **Colab, from the clone root.** The smoke (`tts --limit 5`) already ran in the T08b block, before the full `stt` (F-02):

  ```bash
  bash colab/m2_bench.sh tts                              # full: out/results/tts-<id>.json
  ```

- **Hand-over:** `out/results/tts-*.json` and the cell log; the TTS smoke JSONs go with the T08b hand-over. The synthesized audio stays on the runtime. As in T08b, the observation is about the JSON field: the TTS JSON files have no `warnings` field, so nothing prints one.
- **Acceptance:**
  - [x] Each voice of `VOICES` has a smoke JSON and then a full JSON, both with the `score` fields.
- **Gate:** GPU
- **Depends on:** T08b (same runtime session and script)

### T09c. TTS results into the repo

- **Status:** done. The four hand-over files were copied unchanged, and `sha256sum` of each copied file equals the value in the T09b cell log (t09b.log, the `sha256sum` line at 13:28:58Z):
  - `benchmarks/results/tts-kokoro-pt-pf_dora.json`, 74,939 B, `9f6fe5856063fc4cd723e859dd9e271e98492d0d8c0f6bf353a7a0c1ef51519d`;
  - `benchmarks/results/tts-kokoro-pt-pm_alex.json`, 74,834 B, `3388d746784874a990fcd523c7884a977135fee6f14b80dd4b54d62db300dc3c`;
  - `benchmarks/results/tts-piper-pt-cadu.json`, 75,649 B, `853850fccd94de22f2d2d74ca50dfde7c55003a1639c39f71cc776709f2ced55`;
  - `benchmarks/results/tts-piper-pt-faber.json`, 75,631 B, `166fced819416cdb94cb808471ccd2da939e842daec2120f7f4d9e55842b6f17`.

  **Every confirmed voice has 100 texts, 100 synthesized, 100 scored and 0 failures.** The dates and machines are the T09b ones, at `8e0b223`: `synth` on the CPU at `Intel(R) Xeon(R) CPU @ 2.00GHz`, 2 vCPUs (1 core × 2 threads); synth ran with `--threads 2`; `score` on the GPU at `Tesla T4`. The `run` and `score_run` of each JSON carry `git_dirty` false and that `git_sha`. Each JSON holds the reference ASR floor on the original audio: `floor_hypothesis` is present on all 100 rows of each voice, and the aggregate `floor_wer` / `floor_cer` are in the `score` summary, with the same floor for the four voices, 0.033761 WER and 0.017357 CER.

  **The F-03 modes, per voice.** Computed on 2026-11-29 on the local machine (Linux x86_64, 8 CPUs) from the committed JSONs, with the count of F-03 Facts, `c = round(round(audio_s * sample_rate) * 16000 / sample_rate)`, never a decimal cut on `audio_s`. A mode is the call and the decoding the count predicts, not a decoding that finished. The numbers are `hypothesis` rows / `score_error` rows.

  | voice | rows | plain call `c <= 480_000` | flagged short form `480_000 < c < 480_160` | long form `c >= 480_160` | largest `c` | longest `audio_s` |
  |---|---|---|---|---|---|---|
  | `kokoro-pt-pf_dora` | 100 | 100 / 0 | not run | not run | 316,501 | 19.781333333333333 |
  | `kokoro-pt-pm_alex` | 100 | 100 / 0 | not run | not run | 317,323 | 19.832666666666668 |
  | `piper-pt-faber` | 100 | 100 / 0 | not run | not run | 305,203 | 19.075192743764173 |
  | `piper-pt-cadu` | 100 | 100 / 0 | not run | not run | 337,154 | 21.072108843537414 |

  So every row of every voice stays in the plain call, with a `hypothesis` and no `score_error`, and no clip reaches the flag cut or the long-form cut. The flagged and long-form paths stay `not run`, as F-03 says they would if no clip passed the cut. No row has a `score_error`, so the F-03 rule about an ambiguous error message does not apply here. These counts agree with the executor's report, which gave the same 100 plain rows, 0 flagged, 0 long, 100 with a `hypothesis` and 0 `score_error` per voice, and the same longest clip, 21.07 s in `piper-pt-cadu`.

  The command that generated the maxima and the counts, re-run on 2026-11-29 on the local machine (Linux x86_64, 8 CPUs, `.venv` Python 3.12.3), reading only the four committed JSONs, no inference:

  ```bash
  .venv/bin/python - <<'PY'
  import json

  PATHS = (
      "benchmarks/results/tts-kokoro-pt-pf_dora.json",
      "benchmarks/results/tts-kokoro-pt-pm_alex.json",
      "benchmarks/results/tts-piper-pt-faber.json",
      "benchmarks/results/tts-piper-pt-cadu.json",
  )

  for path in PATHS:
      data = json.load(open(path))
      rows = data["utterances"]
      c = [round(round(r["audio_s"] * r["sample_rate"]) * 16000 / r["sample_rate"]) for r in rows]
      bands = {
          "plain": [i for i, n in enumerate(c) if n <= 480_000],
          "flagged": [i for i, n in enumerate(c) if 480_000 < n < 480_160],
          "long": [i for i, n in enumerate(c) if n >= 480_160],
      }
      cells = []
      for name in ("plain", "flagged", "long"):
          idx = bands[name]
          if not idx:
              cells.append("not run")
          else:
              cells.append(f"{sum('hypothesis' in rows[i] for i in idx)} / {sum('score_error' in rows[i] for i in idx)}")
      print(data["voice"], len(rows), "|", " | ".join(cells), "|", f"{max(c):,}", "|", max(r["audio_s"] for r in rows))
  PY
  ```

  It printed, one line per voice:

  ```
  kokoro-pt-pf_dora 100 | 100 / 0 | not run | not run | 316,501 | 19.781333333333333
  kokoro-pt-pm_alex 100 | 100 / 0 | not run | not run | 317,323 | 19.832666666666668
  piper-pt-faber 100 | 100 / 0 | not run | not run | 305,203 | 19.075192743764173
  piper-pt-cadu 100 | 100 / 0 | not run | not run | 337,154 | 21.072108843537414
  ```

  Every cell equals the table above.

  - `piper-pt-cadu` is the one voice whose full-run WER equals its floor WER exactly, 0.033761. That is what the JSON says, with `scored` 100 and `failures` 0; this Status does not read more into it.
  - `time_to_first_audio_s` is `null` on every row and in the `synth` summary of both Kokoro JSONs, and present on every row and in the `synth` summary of both Piper JSONs (0.745421 for `piper-pt-cadu`, 0.721165 for `piper-pt-faber`). This differs from the executor's report, which said the field is `null` in every TTS JSON. The JSONs are committed as they are, and `docs/BENCHMARKS.md` of T10 reads this column from them.
  - No synthesized audio is committed: only the four JSONs above. Re-checked on 2026-11-29 on the local machine (Linux x86_64, 8 CPUs) after the copy: `.venv/bin/python -m pytest -q` gave 591 passed, and `.venv/bin/ruff check .` was clean. No code changed, so the suite is the one of `2733f34`.
- **Files:** `benchmarks/results/tts-<id>.json` (new, one per voice, copied unchanged), `docs/PLAN.md` (the T09 Status).
- **Acceptance:**
  - [x] Every confirmed voice has a JSON with 100 texts, or its failures are listed in it.
  - [x] The Status gives, per voice, the rows with `audio_s`, the ones `score` tries to transcribe, in three modes, by the 16 kHz count `c = round(round(audio_s * sample_rate) * 16000 / sample_rate)` of F-03 Facts (the boundary), never by a decimal cut on `audio_s`: the plain call (`c <= 480_000`), the flagged short form (`480_000 < c < 480_160`) and the long form (`c >= 480_160`). A mode is the call and the decoding that the count predicts, not a decoding that finished. For each mode the Status gives the rows with a `hypothesis` and the rows with a `score_error`, as two numbers. `score` looks the row up in the manifest, transcribes the synthesized clip and then the floor clip, all in one `try`, so a `score_error` does not say which step raised, and its row has neither `hypothesis` nor `floor_hypothesis`: the Status copies the message as the JSON has it and does not put it on the flag or on the long form. A mode with no row is written as `not run`.
  - [x] Each JSON has the reference ASR floor on the original audio.
  - [x] Each run record has `git_sha` equal to the T08b `<SHA>`, `git_dirty` false, the CPU and GPU models and the date.
  - [x] No synthesized audio is committed.
  - [x] `.venv/bin/python -m pytest -q` is green.
- **Test command:** `.venv/bin/python -m pytest -q`
- **Gate:** none
- **Depends on:** T09b

## T10. `docs/BENCHMARKS.md` from the results

- **Status:** done. Ran on 2026-11-29 on the local machine (Linux x86_64, 8 CPUs), on top of `b51453c`:
  - `.venv/bin/python -m hybrid_voice_kit.bench.report` renders the four blocks of `docs/BENCHMARKS.md` (§1 the run, §2 STT, §3 TTS, §7 limits) from the seven committed result JSON files only; the four blocks in the page are byte for byte its output. `.venv/bin/python -m pytest -q` gave 624 passed and `.venv/bin/ruff check .` was clean. `.venv/bin/python -m pytest -q tests/test_bench_report.py` gave 33 passed.
  - The numbers come from the JSONs at `8e0b223` and nowhere else: STT WER 0.049753 / 0.059404 / 0.066695 for `parakeet-v3-int8` / `whisper-small-ct2` / `whisper-small-int8`, and TTS round-trip WER 0.019658 / 0.02094 / 0.033761 / 0.034615 for `kokoro-pt-pf_dora` / `kokoro-pt-pm_alex` / `piper-pt-cadu` / `piper-pt-faber`. `time_to_first_audio_s` is `not measured` for the two Kokoro voices, whose JSON has `null`, and 0.745421 / 0.721165 for `piper-pt-cadu` / `piper-pt-faber`, as the T09c Status records.
  - The F-03 modes are counted with `c = round(round(audio_s * sample_rate) * 16000 / sample_rate)`: 100 plain rows and 0 flagged and 0 long per voice, 0 `score_error`, so both generated paths stay `not run`. A test pins `count_16k` to `resample_to_16k`: with a band decided by `audio_s <= 30.0`, `<= 30.01`, three cases went red, the two long rows of 30.01 s (24 kHz) and 30.009977324263037 s (22.05 kHz) among them, and green after restoring the count. With the WER cell of `whisper-small-int8` changed in the page, the two block tests went red, and green after restoring it.
  - The 29.5 s cut bullet names the row it touched, `12126840954183360354` at 29.64 s, 1 of the 200 rows, from the JSON `audio_s`.
  - `not run`: the phones (§5) and the pipeline (§6), which no T10 file measures, and the two F-03 paths, which no synthesized clip reaches.
- **Goal:** the M2 numbers in one page, each one traceable to its run (B2).
- **Files:**
  - `src/hybrid_voice_kit/bench/report.py` (new): renders the Markdown tables from `benchmarks/results/*.json`;
  - `docs/BENCHMARKS.md`:
    - machine, commands, dates and SHAs;
    - STT table: backend, file and size, WER, CER, RTF p50 and p95, first-utterance latency, load seconds, peak RSS;
    - TTS table: voice, round-trip WER and CER, reference ASR floor, RTF p50 and p95, time to first audio, load seconds, peak RSS;
    - phones: `not run`, with a link to `PHONE_PROTOCOL.md`;
    - limits: a Colab CPU is not a phone CPU, FLEURS is read speech, the sample size;
  - `tests/test_bench_report.py` (new).
- **Acceptance:**
  - [x] With fixture JSON files, `report.py` gives the expected tables.
  - [x] A test checks that the tables in `docs/BENCHMARKS.md` equal the output of `report.py` on the committed results.
  - [x] Every model and voice from T03 and T27 is in the tables, with numbers or with `not run`.
  - [x] The limits name the 29.5 s cut of `whisper-small-int8` and the number of sample rows it touched (T08c Status).
  - [x] The TTS limits give, per voice, the three modes of T09c, each with its row count, its rows with a `hypothesis` and its rows with a `score_error`. `report.py` counts them from the JSON with the count of F-03 Facts (the boundary). A decimal cut on `audio_s` is wrong: 30.009977… s at 22.05 kHz and exactly 30.01 s at 24 kHz both resample to 480,160 samples, so both are long form, and both fail a `> 30.01` test. A floor call carries no flag when it runs, because every FLEURS clip of the sample is at most 29.64 s ("Measured inputs"); for a row with a `score_error`, the JSON does not say whether its floor call ran. A mode with no row is written as `not run`.
  - [x] `.venv/bin/python -m pytest -q` is green.
- **Test command:** `.venv/bin/python -m pytest -q tests/test_bench_report.py`
- **Gate:** none
- **Depends on:** T08c, T09c

## T11. `docs/PHONE_PROTOCOL.md`

- **Status:** done, in commit `8da81e6`, which applies the round-4 fix list R1–R9. Rounds 1–3 are commits `083d0c6`, `d9b8c5c`, `38b2b98` and `256d188` (the protocol) and `02a3391`, `c269e98`, `ba6eef5` and `675de20` (the plan). Re-checked on 2026-11-28: the `grep -nE` line and both `MISSING` checks of the test command print nothing, and `.venv/bin/python -m pytest -q` gives 108 passed. Each upstream fact the new text states was checked against `v2.0.3` through the GitHub API by the literal string its R item names, before the text was written; the seven iOS sample directories were listed from that tag and each row of the §3.2 table read from the `.swift` file it names. No phone was built or run: every phone cell stays `not run`, and no model or binary was downloaded locally.
- **Goal:** the owner can measure the same models on 2 phones and get numbers that sit next to the Colab ones (B2).
- **Files:**
  - `docs/PHONE_PROTOCOL.md`: change only what R1–R9 name. The content list, kept from rounds 1–3:
    - the phones: one recent, one 4–5 years old; write down the model, chip, RAM and OS version;
    - the tools: the command-line binary of the runtime chosen in T03 (on Android the `sherpa-onnx-offline` CLI, pushed with `adb`, one process per wav so the decode stays batch=1), each with its version; on iOS `not run` until an offline runner over the bundled wavs exists, with that runner's path written down instead of promised;
    - the material: the first 30 ids of `fleurs_pt_br_ids.txt`, as 16 kHz wav, copied to the phone and never into git;
    - the conditions: battery ≥ 80%, airplane mode, fixed brightness, room temperature, 10 minutes of cool-down between models, 3 repetitions;
    - the metrics: RTF (and its p50/p95 only when a per-file time exists), latency from end of audio to final text (only for real-time 1× input; for an offline file decode the metric is `not run` and `decode_s` is the number), peak memory when the tool shows it, battery % per hour while the STT tool loops (with the wake word on only if a tool for it exists; else `not run`), and surface temperature at start and end, from an external probe, with a `temp_source` column so a battery-sensor reading is never mixed in unlabelled;
    - a CSV template for the results, with the run granularity spelled out (`n_wavs`, `threads`, `load_s`, and the allowed `repetition` values `cold`, `1`, `2`, `3` and `battery_loop`), and where they go (a "Phones" section of `docs/BENCHMARKS.md`, with device and date).
  - `THIRD_PARTY.md`: only the ONNX Runtime row (R6).
  - `docs/PLAN.md`: only this Status line, set to done with the round-4 commit, and the acceptance boxes below.
- **Not in scope:**
  - the phone coverage of `whisper-small-ct2`, Kokoro and Piper: it waits for the owner's decision D3 and the proposed task T27. Their three `not run` rows stay as they are. (D3 was decided on 2026-11-28: T27 adds the `whisper-small-int8` row, and the TTS rows stay `not run`.)
  - building or running anything on a phone, the iOS runner included: round 1 excludes the mobile app and phone runs.
  - text outside R1–R9. It passed rounds 1–3 and is not reopened.
- **Round 4 fix list.** Every upstream fact is at tag `v2.0.3` of `k2-fsa/sherpa-onnx`. It is given as a file plus a literal string to search for, not a line number. The `l.` numbers are lines of `docs/PHONE_PROTOCOL.md` at `675de20`.
  - **R1. Capture stdout and stderr together (round-3 finding 1).** Source, `sherpa-onnx/csrc/sherpa-onnx-offline.cc`: `recognizer created in`, `Elapsed seconds`, `Real time factor (RTF)` and the file name (`fprintf(stderr, "%s\n", po.GetArg(i)`) go to stderr. The transcript goes to stdout (`fprintf(stdout, "%s\n", ss[i - 1]->GetResult().AsJsonString()`). That JSON is one line that starts with `{` and has a `"text"` key (`OfflineRecognitionResult::AsJsonString` in `sherpa-onnx/csrc/offline-stream.cc`). The loop's `echo "### $w"` also writes to stdout. A wav that fails to load prints `Failed to read '<file>'` and returns `-1` before `Elapsed seconds`.
    1. §3.1 loop (l. 143–153): send both streams of the whole loop to one file on the phone, with `> log/<run_id>.log 2>&1` after `done`, inside the quoted `adb shell` command (create `log/` first). Then `adb pull` that file. Do not redirect on the host: the phone, not the way `adb` forwards two streams, must decide where each `###` line falls.
    2. §3.1 output list (l. 74–81): add the stdout JSON line with its `"text"` key, and say that the `###` line comes from the shell, on stdout.
    3. l. 156–159 and §6 step 3.2 (l. 319): "capture stdout and stderr" into that one file. A block is everything from one `###` line to the next. Parse by block, and do not state an order of the lines inside a block.
    4. §7 `failures` (l. 410): a file is a failure when its block has no line that starts with `{` and contains `"text"`, or when that `"text"` is empty. A `Failed to read` block is one case.
    5. When `failures` is not empty, `n_wavs`, `audio_s`, `decode_s`, `load_s`, `rtf` and the appendix rows count only the blocks that have an `Elapsed seconds` line. §8 (l. 436) gives `n_wavs=30` only for a run where nothing failed.
  - **R2. Per-file times on iOS (round-3 finding 2).** In §3.2 step 4 (l. 200–202), replace "and, unlike the Android CLI, per-file times for `rtf_p50` and `rtf_p95`" with "and, like the Android CLI loop, per-file times for `rtf_p50` and `rtf_p95`".
  - **R3. The iOS samples (round-3 finding 3).** Replace the prose of l. 171–187 with this table. It covers all seven sample directories under `ios-swift/` and `ios-swiftui/` (the two TTS samples share a row). Claim nothing beyond it. Source: the `.swift` files named in each row. None of the speech-to-text samples contains timing code.

    | Directory | What it builds | Audio input | Prints a decode time |
    |---|---|---|---|
    | `ios-swift/SherpaOnnxAsr` | `SherpaOnnxOnlineModelConfig` (streaming), in `SherpaOnnxAsr/Model.swift` | microphone, `AVAudioEngine` | no |
    | `ios-swiftui/SherpaOnnxAsr` | `sherpaOnnxOnlineRecognizerConfig` (streaming), in `SherpaOnnxAsr/SherpaOnnxViewModel.swift` | microphone, `AVAudioEngine` | no |
    | `ios-swiftui/SherpaOnnx2Pass` | an online first pass plus a `SherpaOnnxOfflineRecognizer` second pass (`SherpaOnnx2Pass/SherpaOnnxViewModel.swift`); `Model.swift` has `paraformer`, `whisper` and `zipformer` offline configs and no `nemo_transducer` | microphone, `AVAudioEngine` | no |
    | `ios-swiftui/SherpaOnnxSubtitle` | `SherpaOnnxOfflineRecognizer` with `whisper` or `paraformer`, plus a Silero VAD (`SherpaOnnxSubtitle/SubtitleViewModel.swift`) | `PhotosPicker` or `fileImporter` (`ContentView.swift`) | no |
    | `ios-swiftui/SherpaOnnxLangID` | spoken language identification (`SherpaOnnxSpokenLanguageIdentificationWrapper`), not speech to text | microphone, `AVAudioEngine` | — |
    | `ios-swiftui/SherpaOnnxTtsLexicon`, `ios-swiftui/SherpaOnnxTtsPhonemize` | text to speech (`SherpaOnnxOfflineTtsWrapper`), not speech to text | — | — |

    After the table, write: none of these seven is a measurement path for `parakeet-v3-int8`. This protocol makes no claim about directories outside `ios-swift/` and `ios-swiftui/`. iOS is `not run` because no runner was built and run, not because none can exist. Delete "There is no iOS equivalent of the `android/` simulated-streaming demo" (l. 177–178), "the one sample" (l. 182) and "Neither sample" (l. 187). In the §3 table (l. 223), the iOS cell becomes: "`not run`; none of the `ios-swift/` and `ios-swiftui/` samples is a measurement path (§3.2), and the offline runner of §3.2 does not exist yet".
  - **R4. Work directory (round-3 note).** In §3.1, define `<workdir>` once, as a directory under `/data/local/tmp/` (example: `/data/local/tmp/phone-bench`). Source: the push example at the end of `build-android-arm64-v8a.sh`, `adb push ./lib*.so /data/local/tmp`. Say not to run the binary from `/sdcard/`, because Android mounts shared storage `noexec`. Mark that as an Android platform rule, not a runtime fact.
  - **R5. Build flags (round-3 note).** Remove `SHERPA_ONNX_ENABLE_C_API=ON` from the build command (l. 112). Source: in `sherpa-onnx/csrc/CMakeLists.txt`, `add_executable(sherpa-onnx-offline sherpa-onnx-offline.cc)` sits under `if(SHERPA_ONNX_ENABLE_BINARY)`. The C API is a separate `add_subdirectory(c-api)` under `if(SHERPA_ONNX_ENABLE_C_API)` in `sherpa-onnx/CMakeLists.txt`. The build script defaults both flags to `OFF`.
  - **R6. ONNX Runtime of the phone build (round-3 note).** Source: `build-android-arm64-v8a.sh` sets `onnxruntime_version=${SHERPA_ONNX_ONNXRUNTIME_VERSION:-1.28.2}` and, with its default `BUILD_SHARED_LIBS=ON`, downloads `onnxruntime-android-${onnxruntime_version}.zip`. In the §3.1 build bullet, say so for an own build. Record the ONNX Runtime version in `tool_version` next to the sherpa-onnx version: for an own build, the script's version; for the release's prebuilt tarball, the version its files show, else `unknown`. In §10, add one bullet: the phone's ONNX Runtime version is recorded on each row, and the doc does not claim it equals the Colab one. In `THIRD_PARTY.md`, the ONNX Runtime row names `1.28.2` (`onnxruntime-android`, downloaded by that script for an own phone build) next to `1.32.0` (PyPI).
  - **R7. The `input` modes (round-3 note).** In §7 (l. 359–368), "only these three modes exist" has two bullets. Say that `input` takes one of two values, `wav_single` and `realtime_1x`, and that `wav_batch` is named only to be rejected, as §8 says (l. 428–435).
  - **R8. What `cold` means (found while replanning).** §6 step 3 (l. 311–315) calls `cold` "a freshly started tool", but every process of the §3.1 loop is freshly started. Define `cold` as a label only: the first of the four passes of that model on that phone, reported apart from `1`–`3`. Claim no cause for a difference. Whether it differs from `1`–`3` is a result of the run, which is `not run` today.
  - **R9. Leftovers in §3.3 (found while replanning).** Rule 1 (l. 210–212): replace "the tag or the APK version" with the tag and which build ran (an own build from the tag, or the release's prebuilt tarball, as in §3.1). Rule 2 (l. 213–215): replace "whether the input was a wav file or the microphone" with "the `input` value of §7".
- **Acceptance:**
  - [x] R1–R9 are applied as written. Each upstream fact the new text states is found at `v2.0.3` by the literal string its R item names.
  - [x] The `grep -nE` line of the test command prints nothing.
  - [x] The two `MISSING` checks of the test command print nothing.
  - [x] Kept from rounds 1–3: every item of the content list is in the document, every tool it names has a row in `THIRD_PARTY.md`, and the document has no measured number.
  - [x] `git diff --stat <this plan's commit>..HEAD` lists only `docs/PHONE_PROTOCOL.md`, `THIRD_PARTY.md` and `docs/PLAN.md`, and the `docs/PLAN.md` change is only the T11 Status line and its acceptance boxes.
  - [x] `.venv/bin/python -m pytest -q` is green.
- **Review rule:** round 4 is the last round. A blocking finding must name an unmet box above, or a false statement in a line the round-4 diff changed. Anything else goes to the orchestrator as a note. It can become a new task, and it does not reopen T11.
- **Test command:**

  ```bash
  f=docs/PHONE_PROTOCOL.md
  grep -nE 'unlike the Android CLI|the one sample|Neither sample|no iOS equivalent|apture stderr|only these three|ENABLE_C_API|streaming and microphone only|APK version|wav file or the|freshly started tool' "$f"
  for s in '2>&1' 'adb pull' '"text"' '/data/local/tmp' 'SherpaOnnx2Pass' 'SherpaOnnxLangID' 'SherpaOnnxTtsLexicon' 'SherpaOnnxTtsPhonemize' 'SherpaOnnxSubtitle' '1.28.2'; do grep -qF -- "$s" "$f" || echo "MISSING in $f: $s"; done
  grep -qF '1.28.2' THIRD_PARTY.md || echo 'MISSING in THIRD_PARTY.md: 1.28.2'
  .venv/bin/python -m pytest -q
  ```

- **Gate:** none
- **Depends on:** T03, T05

## T12. Intent list and phrase generator

- **Status:** done, in commit `81ccc65`. Re-checked on 2026-11-28 on the local machine: `.venv/bin/python -m pytest -q` (158 passed), `.venv/bin/ruff check .` (clean), and `.venv/bin/python -m pytest -q tests/test_dataset.py` (50 passed). `.venv/bin/python -m hybrid_voice_kit.decision.dataset --out data/decision_v0 --seed 0` wrote 271 train rows and 66 valid rows in 0.09 s (wall clock, `time`), 33,728 bytes in total, and two runs of seed 0 gave byte-identical `train.jsonl`, `valid.jsonl` and `source.json`, the second under a different `PYTHONHASHSEED` in another process. Every row is labelled from the closed list, every intent is in both splits, no template id is in both, and no validation text equals a train text after `normalize_ptbr`. The class shares of train at seed 0 sit between 0.137 (`talk_to_support`) and 0.258 (`other`), and seeds 0–5 stay inside 10–40%. The templates are 19 `set_timer`, 18 `play_music`, 17 `order_status`, 25 `talk_to_support` and 42 `other`, and 16 of the `other` templates are near-misses (`other_01`–`other_16`) about a timer, an alarm, music, a playlist, an order, a delivery or support without asking for the action: 15 of them name one of those words literally, and `other_07` is a genre statement. Importing `decision.dataset` loads none of the nine heavy modules checked.
- **Goal:** a closed list of generic intents and a reproducible pt-BR training set (B3).
- **Files:**
  - `src/hybrid_voice_kit/decision/__init__.py`, `src/hybrid_voice_kit/decision/intents.py` (new): the closed list `set_timer`, `play_music`, `order_status`, `talk_to_support`, `other`, in this order (the order is the label index), each with one line of description;
  - `src/hybrid_voice_kit/decision/dataset.py` (new):
    - templates: at least 15 per known intent and at least 30 for `other`, including near-misses that mention timers, music, orders or support without asking for the action;
    - generic slot values only: durations, music genres, "minha playlist", random order numbers;
    - STT-style variants: lowercase, no punctuation, optional accents dropped, numbers as words or as digits;
    - deterministic by seed; train and validation split by template id;
    - `python -m hybrid_voice_kit.decision.dataset --out data/decision_v0 --seed 0` writes JSONL with `text`, `intent`, `template_id`;
  - `tests/test_dataset.py` (new).
- **Acceptance:**
  - [x] The same seed gives the same files.
  - [x] Every label is in the closed list, and every intent is in train and in validation.
  - [x] No template id is in both splits, and no validation text equals a train text after `normalize_ptbr`.
  - [x] Each class is between 10% and 40% of train.
  - [x] The output is under 5 MB, and the run takes seconds on the local machine.
  - [x] `.venv/bin/python -m pytest -q` is green.
- **Test command:** `.venv/bin/python -m pytest -q tests/test_dataset.py`
- **Gate:** none
- **Depends on:** T01

## T13. Hand-written test set

- **Status:** done, in commit `3221a81`, with the review fixes in the commits after it. Re-checked on 2026-11-28 on the local machine:
  - `.venv/bin/python -m pytest -q`: 172 passed; `.venv/bin/ruff check .`: clean; `.venv/bin/python -m pytest -q tests/test_eval_set.py`: 14 passed.
  - The count one-liner of R4: 179 lines, 31 for each known intent and 55 `other`, 27 of them near-misses by `is_near_miss`.
  - `wc -c`: 12514 bytes.
- **Goal:** a test set that the generator did not make, so the score is not a template echo (B3).
- **Files:**
  - `eval/decision_v0_test.jsonl`: at least 30 utterances per known intent and at least 50 `other`, of which at least 20 are near-misses. STT style: lowercase, no punctuation. Generic only: no real people, brands or places. Round 4 changes only line 54 (R2);
  - `tests/test_eval_set.py`: round 4 only deletes one test (R3);
  - `docs/PLAN.md`: round 4 changes only this Status line and the boxes of this section (R4).
- **Not in scope:**
  - notes 4 and 5 of the round-3 review: `is_near_miss` keeps accents (the review found this does not change today's set), and the wording of lines 62 and 143 (the review approved their labels);
  - any new test, and any line of the eval file other than line 54;
  - the accepted limits below.
- **Accepted limits:** the skeleton test matches the whole line, and the line without its first word, against the skeleton of each template. So a template that sits after two or more extra words, or whose words come in another order, can pass it. The round-3 review found two `other` lines of that kind. They stay, because neither is a cheap copy and both keep the label of the template they touch:
  - line 165, `traduz a palavra obrigado`, holds the one-word template `other_26` (`obrigado`);
  - line 173, `hoje é que dia da semana`, holds the four words of `other_36` (`que dia é hoje`) in another order.

  Line 54 was a third case and R2 replaces it. The Status line makes no claim about this class.
- **Round 4 fix list.** Do R1 first, then R2–R4, and nothing else.
  - [x] **R1. Correct the message of the fix commit.** The local commit `fix(eval): remove the template echoes the review found in the test set` says "Restoring the six lines shows the strengthened test fails on them" and "thirty-five changed lines". Both are false. Put back into the file, the old text of its 36 changed lines fails the new skeleton test on old lines 46 and 150 only. `git diff --numstat` of the commit gives 36 changed lines in the eval file. The commit is not pushed, so reword it in place, with no new commit and no force-push. R1 changes the SHA of that commit and of every commit above it, so it goes first. `3221a81` and the commit after it keep their SHAs.

    ```bash
    git status --porcelain --untracked-files=no   # must print nothing
    old=$(git rev-parse HEAD)
    n=$(git rev-list --count origin/main..main)   # 5: the four T13 commits and this plan's commit
    target=$(git log -F --grep='fix(eval): remove the template echoes' --format=%H origin/main..main)
    echo "$target"                                # must be exactly one SHA
    export MSG=<absolute path of a new file outside the repo>
    # the first ```text block of this section, without its 4 leading spaces:
    awk '/^    ```text$/ && !n++ {f=1; next} f && /^    ```$/ {exit} f {sub(/^    /, ""); print}' docs/PLAN.md > "$MSG"
    head -1 "$MSG"                                # the title line
    grep -q '^ ' "$MSG" && echo INDENTED || echo no-indent   # must print no-indent
    FILTER_BRANCH_SQUELCH_WARNING=1 TARGET="$target" \
      git filter-branch --msg-filter 'if [ "$GIT_COMMIT" = "$TARGET" ]; then cat "$MSG"; else cat; fi' -- origin/main..main
    git diff --quiet "$old" HEAD && echo same-tree   # must print same-tree
    [ "$(git rev-list --count origin/main..main)" = "$n" ] && echo same-count
    new=$(git log -F --grep='fix(eval): remove the template echoes' --format=%H origin/main..main)
    git cat-file commit "$new" | sed '1,/^$/d' | diff - "$MSG" && echo same-message
    git update-ref -d refs/original/refs/heads/main
    ```

    The new message, word for word:

    ```text
    fix(eval): remove the template echoes the review found in the test set

    The review named six lines of eval/decision_v0_test.jsonl (14, 46, 106,
    132, 146 and 160) that read as copies of a T12 template. A re-read of the
    file against the templates found more lines of the same kind, so the
    commit rewrites 36 lines in all as fresh phrasing and keeps the intent of
    each one.

    The skeleton test missed two ways a line can copy a template. It
    normalised with normalize_ptbr, which keeps accents, while the generator
    also emits the drop_accents form, and it used fullmatch on the line alone,
    so a one-word prefix hid a copy. The test now drops accents on both sides
    and also tries the line without its first word, and the slotless check
    uses the same key. Run on the old text of the 36 lines, the new test
    fails on two of them (old line 46 against play_music_02 and old line 150
    against talk_to_support_03). The other echoes were found by reading, not
    by the test.
    ```

  - [x] **R2. Replace line 54 of `eval/decision_v0_test.jsonl`.** It is `abre o player e toca rock`, which ends with `toca rock`, a fill of `play_music_01` (`toca {genre}`, genre `rock`). Replace it with exactly this line, intent unchanged, and change no other line:

    ```json
    {"text": "abre o player e solta um rock", "intent": "play_music"}
    ```

    Commit: `fix(eval): replace the test line that ends in a template fill`.
  - [x] **R3. Delete `test_no_text_copies_a_template_without_slots`** from `tests/test_eval_set.py`, and change nothing else in the file. It is redundant: for a template with no slot, `template_skeleton` is the escaped `eval_key` of the whole text, so `test_no_text_matches_a_template_skeleton` fails on every line the deleted test would catch. Commit: `test(eval): drop the slotless check the skeleton test covers`.
  - [x] **R4. Write the Status line and tick the boxes.** On the final tree, run:

    ```bash
    .venv/bin/python -m pytest -q
    .venv/bin/ruff check .
    .venv/bin/python -m pytest -q tests/test_eval_set.py
    .venv/bin/python -c 'import collections,sys; sys.path.insert(0,"tests"); import test_eval_set as t; r=t.read_eval_set(); print(len(r), dict(collections.Counter(x["intent"] for x in r)), sum(t.is_near_miss(x) for x in r if x["intent"]=="other"))'
    wc -c eval/decision_v0_test.jsonl
    ```

    Replace the Status line with this text, the `<...>` filled from that run and nothing else added:

    ```text
    - **Status:** done, in commit `3221a81`, with the review fixes in the commits after it. Re-checked on <date> on the local machine:
      - `.venv/bin/python -m pytest -q`: <n> passed; `.venv/bin/ruff check .`: clean; `.venv/bin/python -m pytest -q tests/test_eval_set.py`: <n> passed.
      - The count one-liner of R4: <lines> lines, <n> for each known intent and <n> `other`, <n> of them near-misses by `is_near_miss`.
      - `wc -c`: <n> bytes.
    ```

    Then tick R1–R4 and the acceptance boxes that the run shows. Commit: `docs(plan): mark T13 as done after round 4`.
- **Acceptance:**
  - [x] Every line has `text` and `intent`, and every intent is in the closed list.
  - [x] The counts above hold.
  - [x] No duplicates, and no line equals generator output for seeds 0, 1 and 2 after `normalize_ptbr`.
  - [x] R1–R4 are applied as written.
  - [x] `git diff --stat "$(git log -F --grep='docs(plan): replan T13 as one final round' --format=%H)"..HEAD` lists only the three files above, with the changes their bullets allow.
  - [x] `.venv/bin/python -m pytest -q` is green, and `.venv/bin/ruff check .` is clean.
- **Review rule:** round 4 is the last round. A blocking finding must name an unmet box above, or a false statement in what round 4 changed: the reworded commit message, line 54, the test file diff, the new Status line, or the messages of the round-4 commits. Anything else goes to the orchestrator as a note. It can become a new task, and it does not reopen T13.
- **Test command:** `.venv/bin/python -m pytest -q tests/test_eval_set.py`
- **Gate:** none
- **Depends on:** T12

## T14. Calibration and routing metrics

- **Status:** done, in commit `b5d1043`, with the review fix of `_nll` in `9a35cb1`. Re-checked on 2026-11-28 on the local machine (Linux x86_64, 8 CPUs):
  - `.venv/bin/python -m pytest -q`: 200 passed; `.venv/bin/ruff check .`: clean; `.venv/bin/python -m pytest -q tests/test_decision_metrics.py`: 28 passed.
  - The hand example gives ECE 0.15 at 2 bins, 0.30 at 15 bins, macro-F1 2/3 and accuracy 0.75.
  - Fixture numbers, from `.venv/bin/python -c 'import sys; sys.path.insert(0,"tests"); import numpy as np, test_decision_metrics as t; from hybrid_voice_kit.decision import metrics as m; p,l=t._calibrated_probs(20_000,seed=7); print("cal", round(m.ece(p,l),4), len(np.unique(p.argmax(1)))); x,y=t._overconfident_logits(5_000,seed=11); T=m.fit_temperature(x,y); print("over", round(T,4), round(m.ece(m.softmax(x),y),4), round(m.ece(m.softmax(x/T),y),4)); p,l=t._calibrated_probs(5_000,seed=5); [print("tau", tg, round(m.pick_threshold(p,l,target_precision=tg),4), m.route_stats(p,l,m.pick_threshold(p,l,target_precision=tg))["kept"], round(100*m.route_stats(p,l,m.pick_threshold(p,l,target_precision=tg))["coverage"],1), round(m.route_stats(p,l,m.pick_threshold(p,l,target_precision=tg))["precision"],3)) for tg in (0.9,0.95)]'`:
    - calibrated fixture, 20,000 rows, seed 7: ECE 0.0111, all five intents predicted;
    - overconfident fixture, 5,000 rows, seed 11: fitted T 3.587, ECE falls from 0.1978 to 0.0217;
    - calibrated fixture, 5,000 rows, seed 5: at a 0.9 target `pick_threshold` returns 0.7840, keeping 1227 turns (24.5% coverage) at a precision of 0.901; at a 0.95 target it returns 0.8768, keeping 715 turns (14.3% coverage) at a precision of 0.951.
  - No real logits and no model were scored: those numbers belong to the Colab run of T16, so the module's output on real data is `not run`.
- **Goal:** the numbers B3 asks for, computed by tested code (B3).
- **Files:**
  - `src/hybrid_voice_kit/decision/metrics.py` (new, numpy):
    - `softmax`;
    - `fit_temperature(logits, labels)`: minimizes the NLL with a 1-D bounded search, T in [0.05, 20];
    - `ece(probs, labels, bins=15)`: equal-width bins on the top probability;
    - `accuracy`, `macro_f1`, `confusion`;
    - `pick_threshold(probs, labels, target_precision=0.95)`: the smallest τ such that the turns kept on the phone (top intent is not `other` and its probability ≥ τ) are right at least 95% of the time;
    - `route_stats(probs, labels, tau)`: share sent to the server, precision and coverage of the turns kept on the phone;
  - `tests/test_decision_metrics.py` (new).
- **Acceptance:**
  - [x] A tiny example computed by hand gives the exact ECE and macro-F1.
  - [x] Perfectly calibrated synthetic data (n ≥ 10,000) gives ECE < 0.02.
  - [x] Overconfident logits give a fitted T > 1, and the ECE goes down after scaling.
  - [x] `pick_threshold` meets the target on its own data, and τ > 1 sends 100% to the server.
  - [x] A top intent of `other` always goes to the server.
  - [x] `.venv/bin/python -m pytest -q` is green.
- **Test command:** `.venv/bin/python -m pytest -q tests/test_decision_metrics.py`
- **Gate:** none
- **Depends on:** T12 (the label order and the index of `other`)

## T15. Decision model training code

- **Status:** done, in commit `8b510db`, with the `reliability_bins` helper of `098bff3`, and the review fixes of `2510fb3` (dtype and device of the backbone), `d430428` (the two temperature bound warnings), `26764b4` (`worst_errors` in the result JSON) and `6c97e86` (the head paths of the result). Re-checked on 2026-11-28 on the local machine (Linux x86_64, 8 CPUs):
  - `.venv/bin/python -m pytest -q`: 242 passed; `.venv/bin/ruff check .`: clean; `.venv/bin/python -m pytest -q tests/test_train.py`: 40 passed; `.venv/bin/python -m pytest -q tests/test_decision_metrics.py`: 30 passed.
  - `.venv/bin/python -c 'import sys; sys.path.insert(0,"tests"); import numpy as np, test_train as t; from hybrid_voice_kit.decision.train import train_head, predict_proba, save_head, load_head; import tempfile, pathlib; f,l=t._separable_toy(); h=train_head(f,l); p=pathlib.Path(tempfile.mkdtemp())/"head.npz"; save_head(p,h); print("max_prob_diff", max(abs(predict_proba(f,load_head(p)).ravel()-predict_proba(f,h).ravel())))'` printed `max_prob_diff 0.0`.
  - `.venv/bin/python -c 'import sys, tempfile; sys.path.insert(0,"tests"); from pathlib import Path; import test_train as t; from hybrid_voice_kit.decision import train; d=Path(tempfile.mkdtemp()); tr,va,te=t._dataset(); doc=train.run(tr,va,te,backbone_id="qwen2.5-0.5b-instruct",embedder=t._stub_embedder,out_dir=d/"artifacts",result_path=d/"results/decision_v0.json"); print("splits", doc["splits"], "head_bytes", (d/"artifacts"/"head.npz").stat().st_size, "test_keys", sorted(doc["test"]), "head_path", doc["head"]["path"], "worst", len(doc["test"]["worst_errors"]))'` printed `splits {'train': 60, 'valid': 30, 'test': 30} head_bytes 748 test_keys ['accuracy', 'confusion', 'ece_after', 'ece_before', 'macro_f1', 'n', 'reliability_bins', 'reliability_bins_before', 'worst_errors'] head_path head.npz worst 0`. That stub `run` wrote into a temporary directory of the command, not into `artifacts/decision_v0/`, and its perfect test set leaves `worst_errors` empty.
  - The real backbone was not loaded and no model was downloaded: `embed` and `load_backbone` run only through stubs of `torch` and `transformers` in `tests/test_train.py`, so the real embedding path is `not run` (T16, Colab). The `train` extra was not installed or resolved.
- **Goal:** a frozen-backbone decision model: a frozen backbone, a pooled hidden state, a linear decision head with calibrated probabilities over the closed list (B3).
- **Files:**
  - `src/hybrid_voice_kit/decision/train.py` (new):
    - `embed(texts, backbone)`: mean-pooled last hidden state with the attention mask, a fixed prompt format, and torch and transformers imported inside the function;
    - `load_backbone(model_id, revision, *, local_files_only, device)`: weights pinned to the revision, in `float32`, on CUDA when it is up;
    - `train_head(X, y)`: multinomial logistic regression in numpy (L2), with no new dependency;
    - `run(...)`: train the head, fit the temperature and pick τ on validation, score the test set once, save `artifacts/decision_v0/head.npz` and `config.json` (backbone id and revision, pooling, label order, T, τ, feature size), and write `benchmarks/results/decision_v0.json` with every metric of T14, the 10 worst test errors and the run record;
    - `python -m hybrid_voice_kit.decision.train --backbone <id> [--limit N]`;
  - `src/hybrid_voice_kit/decision/metrics.py`: add `reliability_bins`, the per-bin table `ece` reads, without changing the `ece` signature;
  - `pyproject.toml`: extra `train`;
  - `tests/test_train.py` (new).
- **Acceptance:**
  - [x] On separable toy features, `train_head` reaches accuracy 1.0.
  - [x] Saving then loading the head gives the same probabilities.
  - [x] `run` with a stub embedder on a tiny dataset writes the JSON with every field and the run record, and τ comes from validation only.
  - [x] Importing `decision.train` loads no heavy library.
  - [x] `.venv/bin/python -m pytest -q` is green.
- **Test command:** `.venv/bin/python -m pytest -q tests/test_train.py`
- **Gate:** none
- **Depends on:** T03, T04, T12, T14

## T16. Train and score the decision model on Colab

- **Goal:** the real M3 v0 numbers (B3). The backbone is Qwen2.5-0.5B-Instruct, whose Apache-2.0 licence the owner accepted with the defaults on 2026-11-28.
- **Parts:** T16a writes the script, T16b runs it, T16c brings the results in (principle 1).

### T16a. M3 Colab script

- **Status:** done. Ran on 2026-11-28 on the local machine (Linux x86_64, 8 CPUs):
  - `bash -n colab/m3_train.sh`: passed; `.venv/bin/python -m pytest -q tests/test_colab_scripts.py`: 26 passed; `.venv/bin/python -m pytest -q`: 498 passed; `.venv/bin/ruff check .`: clean.
  - `bash colab/m3_train.sh` with no argument printed the usage of the three subcommands and exited 2.
  - The subcommands `setup`, `smoke` and `full` ran only with the stub `pip` and `python` of `tests/test_colab_scripts.py`, never with the real ones: on this machine `pip install -e '.[train]'`, the dataset generation and the training are `not run` (T16b, Colab). The `train` extra was not installed or resolved.
- **Files:**
  - `colab/m3_train.sh` (new), run from the root of a clone at the SHA under test, with the same rules as `colab/m2_bench.sh` (no clone, no commit, no token, relative paths, outputs only under `out/` and `data/`, `set -euo pipefail`):
    - `bash colab/m3_train.sh setup`: `pip install -e '.[train]'`, then `python -m hybrid_voice_kit.decision.dataset --out data/decision_v0 --seed 0`;
    - `bash colab/m3_train.sh smoke`: `python -m hybrid_voice_kit.decision.train --backbone qwen2.5-0.5b-instruct --data data/decision_v0 --limit 50 --out-dir out/smoke/decision_v0 --result out/smoke/decision_v0.json`;
    - `bash colab/m3_train.sh full`: `python -m hybrid_voice_kit.decision.train --backbone qwen2.5-0.5b-instruct --data data/decision_v0 --out-dir out/decision_v0 --result out/results/decision_v0.json`;
  - `tests/test_colab_scripts.py`: `colab/m3_train.sh` names a backbone id of `decision.train.BACKBONES`;
  - `docs/PLAN.md`: only the T16a Status line and boxes.
- **Acceptance:**
  - [x] `bash -n colab/m3_train.sh` passes, and `tests/test_colab_scripts.py` is green.
  - [x] `.venv/bin/python -m pytest -q` is green and `.venv/bin/ruff check .` is clean.
- **Test command:** `.venv/bin/python -m pytest -q tests/test_colab_scripts.py`
- **Gate:** none
- **Depends on:** T13, T15

### T16b. Train and score on Colab

- **Status:** the first attempt failed. It ran on 2026-11-28 on a Colab T4 at `3beea88eecf7d7ec1da998a47737c2e34e1e28e6`. `setup` passed, `smoke` stopped with rc=1, and `full` did not run, so there is no result file. F-01 has the cause and the fix. The cell log has 278 lines, sha256 `ffe2cc76f8e7c7ea8c8aa61229f6bc9998dd32011895363e0c6a6e6254c33f3a`, and stays in the orchestrator's hand-over directory. GPU time was about 4.5 min ≈ 0.075 h by the executor's count; the log's own timestamps give 204 s from the clone to the failure. The run below is the second attempt.
- **Who:** a GPU executor, in a runtime session of its own (it left the M2 session on 2026-11-28, so that M3 does not wait for T27). It edits nothing in the repo. If a command fails, it stops, hands the log over and retries nothing, as in the first attempt. The failure then becomes the next `F-xx` (principle 7).
- **Before the session, locally,** after `git fetch origin`:
  - `<SHA>` is the tip of `origin/main` that holds F-01, and `gh run list --workflow tests.yml --commit <SHA> --json conclusion -q '.[0].conclusion'` prints `success`;
  - the code goes to the runtime as a git bundle, not as a clone with a token. The first attempt validated this: the sha256 matched on both sides, the checkout gave the SHA, and `git status` was empty. Principle 1 still holds, because the code that runs is `<SHA>`, which is on `origin/main`:

    ```bash
    git merge-base --is-ancestor <SHA> origin/main && git merge-base --is-ancestor <SHA> main && echo ok
    git bundle create <dir>/hvk.bundle main      # main, not origin/main: a bundle of origin/main alone clones empty
    sha256sum <dir>/hvk.bundle
    ```

    `<dir>` is outside the repo. The bundle goes up in one base64 `PUT` of the runtime's content API. No GitHub token reaches the runtime. The token of the runtime connection is never printed and never written in the log.
- **Colab, GPU runtime:**

  ```bash
  sha256sum hvk.bundle                                    # the same value as locally
  git clone -q hvk.bundle hvk && cd hvk                   # it may warn "remote HEAD refers to nonexistent ref"; the checkout below sets the tree
  git checkout --detach <SHA> && git rev-parse HEAD       # <SHA>
  git status --porcelain                                  # nothing
  nvidia-smi -L                                           # one GPU line
  bash colab/m3_train.sh setup                            # prints the "import check:" and "cuda check:" lines of F-01
  bash colab/m3_train.sh smoke
  bash colab/m3_train.sh full
  python3 -c 'import json, sys; [print(p, json.load(open(p))["warnings"]) for p in sys.argv[1:]]' out/smoke/decision_v0.json out/results/decision_v0.json
  git status --porcelain                                  # nothing
  sha256sum out/results/decision_v0.json out/decision_v0/head.npz out/decision_v0/config.json
  ```

- **Warnings.** `train.py` does not print its warnings. It writes the temperature-bound and no-threshold warnings only into the `warnings` list of the result JSON, which is always there (empty when there is no warning). The `python3 -c` line prints that list into the cell log. T16c reads the warnings from the committed JSON, never from the log (principle 3).
- **Hand-over:** `out/results/decision_v0.json`, `out/decision_v0/head.npz`, `out/decision_v0/config.json`, and the cell log.
- **Estimate:** ≈ 10 min ≈ 0.17 h, or ≈ 13 min ≈ 0.22 h if A3–A7 double ("Colab runtime estimate"). A2 stays an assumption.
- **Acceptance:**
  - [ ] The log shows the same bundle sha256 on both sides, `git rev-parse HEAD` equal to `<SHA>`, and an empty `git status --porcelain` before the run.
  - [ ] The log shows the uninstall lines and the `import check:` and `cuda check:` lines of `setup`.
  - [ ] The smoke run wrote `out/smoke/decision_v0.json`, and the full run wrote `out/results/decision_v0.json`, both valid JSON with the run record.
  - [ ] `out/decision_v0/head.npz` and `out/decision_v0/config.json` exist, and the hand-over has the three result files plus the log.
  - [ ] The cell log holds the lines of every command above: the `warnings` list of both JSON files, the empty `git status` after the run, and the `sha256sum` of the three files.
- **Gate:** GPU
- **Depends on:** T02, T16a, T28, F-01

### T16c. M3 results into the repo

- **Status:** done. Ran on 2026-11-28 on a Colab Tesla T4 at `e26c06fc992bf88e4fb1660bb67a57eb72cae9b5`, the second T16b attempt: the CI run `46148337037` of `tests.yml` on that SHA is `success`. The executor's cell log `t16b.log` has 233 lines and sha256 `4bce473e88afba0f49db4bf7271c9cfc678ba96ef72821ba988abe53f1900380`, and stays outside the repo. The three hand-over files were copied unchanged, and `sha256sum` of each copied file equals the value in that log:
  - `benchmarks/results/decision_v0.json`, 9,260 B, `e5839510708d98555d0dde48768f0a4731601977246e0ea951895314bfce8544`;
  - `artifacts/decision_v0/head.npz`, 36,388 B, `34411f0b408f7a2a777e47c522b01e1cac332721467d8803e5042556434e692a`;
  - `artifacts/decision_v0/config.json`, 591 B, `9a3f99d8f288ea7e43c82e938617fdf844b61268030ba21f8cd583accdc3f4d4`.

  `artifacts/decision_v0/` is 36,979 B in all, under the 100 KB limit. The run record of the committed JSON has `git_sha` `e26c06fc992bf88e4fb1660bb67a57eb72cae9b5`, `git_dirty` false, `gpu` `Tesla T4`, `utc` `2026-11-28T13:19:31Z`, `cpu` `Intel(R) Xeon(R) CPU @ 2.00GHz` and 2 cores. The JSON keeps the `head` paths the run wrote it with, `out/decision_v0/head.npz` and `out/decision_v0/config.json`, while the files are copied into `artifacts/decision_v0/`.

  On the 179 test rows, from `benchmarks/results/decision_v0.json`: accuracy 0.8100558659217877, macro-F1 0.7872542068443941, `ece_before` 0.1383143853326616 and `ece_after` 0.16414337797416678, so the ECE rose after temperature scaling, at T 0.6872012681908553. T is not at a bound of the search (`temperature.hit` is null), and the `warnings` list of the JSON is empty, as it has it. τ is 0.5505488204401526, not `NO_THRESHOLD`: `server_share` is 0.4301675977653632 and 102 of the 179 turns stay on the phone (`coverage` 0.5698324022346368). The precision of the kept turns is 0.9215686274509803: 94 of the 102 kept turns were right, below the target 0.95 on test.

  The smoke JSON is not a result, because `--limit 50` takes the first 50 rows of each split, and the first 50 train rows of `generate(0)` are all `set_timer`, so the smoke head is fitted on one intent for train. Only the train split is that skewed, and the Status says no more than that: in the same selection the validation split holds all five intents (16 `set_timer`, 11 `play_music`, 7 `order_status`, 13 `talk_to_support`, 3 `other`), and the test split holds `set_timer` (31) and `play_music` (19). Re-selected on the local machine on 2026-11-28 (Linux x86_64, 8 CPUs) with `generate(0)` and `eval/decision_v0_test.jsonl`. This Status cites none of the smoke numbers. The full run was `bash colab/m3_train.sh full`, logged at line 217 of `t16b.log` (`+ bash colab/m3_train.sh full`, then the `full run of qwen2.5-0.5b-instruct into out/decision_v0/` line at 218), on the same Colab Tesla T4 on 2026-11-28 at `e26c06fc992bf88e4fb1660bb67a57eb72cae9b5`; the script's `full` branch runs `python -m hybrid_voice_kit.decision.train` with `--out-dir out/decision_v0 --result out/results/decision_v0.json`, the command of the run record. Re-checked on 2026-11-28 on the local machine (Linux x86_64, 8 CPUs) after the copy: `.venv/bin/python -m pytest -q` gave 553 passed and `.venv/bin/ruff check .` was clean. The committed `head.npz` and `config.json` load through `decision.train.load_head` (weights 896×5) and `pipeline.real.read_config` (τ 0.5505488204401526, T 0.6872012681908553, feature size 896).
- **Files:** `benchmarks/results/decision_v0.json`, `artifacts/decision_v0/head.npz`, `artifacts/decision_v0/config.json` (new, copied unchanged), `docs/PLAN.md` (the T16 Status).
- **Reading the result** (notes from earlier children, given on 2026-11-28):
  - `tau == NO_THRESHOLD` (2.0 in `decision.metrics`) means no τ on validation met the precision target. It is read as "100% of the turns go to the server", not as a number to tune. `routing_rule` then renders the fallback alone and never says that a threshold met the target;
  - when the fitted temperature T sits at a bound of the search (0.05 or 20), `train.py` adds a warning to the `warnings` list of the JSON (it prints none). The warning is copied into the Status as it is, from the committed JSON, and the test set is not scored again with another range (principle 6);
  - `reliability_bins`, `reliability_bins_before` and `worst_errors` are in the JSON for T17;
  - the `head` object of the JSON keeps the paths the run wrote it with: `colab/m3_train.sh full` passes `--out-dir out/decision_v0`, so `head.path` is `out/decision_v0/head.npz` and `head.config` is `out/decision_v0/config.json`, while the files are copied into `artifacts/decision_v0/`. Copy the JSON unchanged and do not rewrite those two strings: `report.py` of T17 reads only this JSON, and `docs/DECISION_MODEL.md` links to the copies in `artifacts/decision_v0/`;
  - ECE can rise after temperature scaling. T and τ come from validation (principle 6), and the test set is not scored again with another T or τ. When `ece_after > ece_before`, the Status says so, with both values and T as the JSON has them;
  - the precision of the turns kept on the phone is a test number. When `pick_threshold` finds a τ, the 0.95 target is met on validation by construction, never promised on test. When it returns `NO_THRESHOLD`, no candidate threshold reached the target, and the sentinel value `NO_THRESHOLD` (2.0) sits above every probability, so it routes every turn to the server; there is no validation precision to carry to test. Candidates can keep turns and still miss the target, so the fallback is "no candidate met the target", not "no turn was kept". When `routing.precision < routing.target_precision`, the Status gives `kept`, the count of right turns (`kept` × `precision`, a whole number) and the target, and says "below the target on test", nothing more;
  - the smoke JSON is not a result. `--limit 50` takes the first 50 rows of each split; the first 50 train rows of `generate(0)` are all `set_timer` (the command of the T17 reading rules, run on the local machine on 2026-11-28 at `e26c06f`), so the smoke head is fitted on one intent for train, while its validation and test slices keep several. The Status cites none of its numbers and does not extend the one-intent claim past the train split.
- **Acceptance:**
  - [x] The JSON has, on the test set: accuracy, macro-F1, ECE before and after temperature scaling, T, τ, share sent to the server, precision of the turns kept on the phone, the confusion matrix and the reliability bins.
  - [x] The run record has `git_sha` equal to the T16b `<SHA>`, whose CI is green, `git_dirty` false, the GPU model and the date.
  - [x] The `sha256sum` of each committed file equals the one in the T16b cell log.
  - [x] `artifacts/decision_v0/` is under 100 KB.
  - [x] The Status reads τ, T, the ECE change, the phone precision and the smoke by the rules above.
  - [x] `.venv/bin/python -m pytest -q` is green.
- **Test command:** `.venv/bin/python -m pytest -q`
- **Gate:** none
- **Depends on:** T16b

## T17. `docs/DECISION_MODEL.md` from the results

- **Status:** done. Wrote `src/hybrid_voice_kit/decision/report.py`, `docs/DECISION_MODEL.md` and `tests/test_decision_report.py`. All numbers come from `benchmarks/results/decision_v0.json` and the commands the page names. Re-checked on 2026-11-28 on the local machine (Linux x86_64, 8 cores): `.venv/bin/python -m pytest -q` gave 577 passed, `.venv/bin/python -m pytest -q tests/test_decision_report.py` gave 24 passed, and `.venv/bin/ruff check .` was clean. The `dataset` command of the reading rules was run locally on 2026-11-28 at `178590a` and printed `17 17 53 53 15 31 ['set_timer']`; the page copies that output.

  The round-1 review fixed three things in the page, all on the local machine on 2026-11-28 (Linux x86_64, 8 CPUs):
  - the `dataset` command now prints `VARIANTS_PER_TEMPLATE`, so the "up to four surfaces" sentence has a measured number behind it: the re-run printed `121 {'set_timer': 19, 'play_music': 18, 'order_status': 17, 'talk_to_support': 25, 'other': 42}`, then `271 66`, then `4`, then the two intent counts, then the test counts;
  - the page no longer compares the vocabulary of the two writers, which no command measured. It gives the `pedido` counts the command does measure (`17 17 53 53 15 31`) and says only that they are one word's counts on one intent;
  - the sha256 of the JSON is now tied to the T16b hand-over (`sha256sum` of `out/results/decision_v0.json`, line 229 of `t16b.log`) and re-checked on the committed copy, and the run command is written as `python -m ...`, as the script runs it.
  No model was trained or run for this task: the training, the inference and the extras stay `not run` locally.

  The round-2 review fixed `_cell` in `report.py`, on the local machine on 2026-11-28 (Linux x86_64, 8 CPUs). In the GitHub-flavored Markdown renderer, a text with a literal backslash before a pipe kept its five cells but lost the backslash on the page (Round 4 Facts). `_cell` now doubles every backslash before escaping the pipes. `test_a_literal_backslash_before_a_pipe_survives_the_cell` was red before the change (for `antes \| depois`, it expected three backslashes before the pipe in the raw Markdown and got two) and green after it; the plain-pipe, `\n` and `\r\n` cases of `test_a_text_with_a_pipe_and_a_newline_does_not_break_the_table` passed before and after. The committed JSON has no backslash in any worst-error text, so the rendered block of `docs/DECISION_MODEL.md` did not change and its equality test stays green.

  The round-3 review found that doubling the backslashes put two backslashes in a code span. Round 4 (R5 of "Round 4 of F-03, T16c and T17"), on the local machine on 2026-11-28 (Linux x86_64, 8 CPUs): `_cell` now writes every ASCII punctuation character as a numeric character reference. `test_a_worst_error_text_reaches_the_page_as_literal_text` replaces the table tests of `5773d0d` and `0a7e3be`; it failed on its six cases with the `_cell` of `98815ea` and passed after the change. The ten committed texts hold no ASCII punctuation, so the rendered block of `docs/DECISION_MODEL.md` did not change, and its equality tests stayed green. `.venv/bin/python -m pytest -q tests/test_decision_report.py` gave 33 passed. The GitHub-flavored Markdown rendering is the one of Round 4 Facts; no test of the repo renders Markdown.
- **Goal:** the M3 v0 numbers in one page, with what they do not prove (B3).
- **Files:**
  - `src/hybrid_voice_kit/decision/report.py` (new): renders the results tables from `decision_v0.json`;
  - `docs/DECISION_MODEL.md` (new):
    - the intents;
    - the data: generator, sizes, where the test set came from;
    - the model: backbone, pooling, head;
    - the run: command, date, machine, SHA;
    - results: accuracy, macro-F1, ECE before and after scaling, τ and its rule, share sent to the server, precision of the turns kept on the phone;
    - the confusion matrix and the reliability table, from `reliability_bins` (after scaling) and `reliability_bins_before`;
    - the 10 worst test errors, from `worst_errors`;
    - limits: synthetic training data, a test set written by an agent, no real STT errors, no phone export yet. Validation is held-out templates of the same generator as train, while the test set is hand-written (T13). On this test, the ECE rose after temperature scaling, and the precision of the kept turns is below the target. The run records no validation metric;
  - `tests/test_decision_report.py` (new).
- **Reading rules** (notes from earlier children, given on 2026-11-28):
  - `tau == NO_THRESHOLD` is rendered as "100% to the server", with the reason that no τ met the target on validation. In that branch `report.py` returns the fallback text alone, so the page never also says that a threshold met the target;
  - a temperature at a bound of the search (0.05 or 20) is stated next to T, with the warning from the `warnings` list of the JSON;
  - when `ece_after > ece_before`, `report.py` renders a note next to the ECE: "ECE rose after temperature scaling. T = <T> was fitted on validation; T < 1 sharpens the probabilities (T > 1 softens them). On test, the mean top probability went from <a> to <b>, against an accuracy of <acc>." `<a>` and `<b>` are the count-weighted means of `mean_confidence` over `reliability_bins_before` and `reliability_bins`;
  - when τ is not `NO_THRESHOLD` and `routing.precision` is below `routing.target_precision`, `report.py` renders: "<k> of <n> kept turns were right (<p>). The target <t> is met on validation, where τ was chosen; on test it is not." `<k>` is `round(kept × precision)`;
  - the `order_status` rows predicted as `other` (the confusion matrix of the committed JSON) go to the server, so they cost accuracy and coverage, not phone precision. The phone precision comes from the wrong predictions that are not `other` and that pass τ;
  - the doc may give facts about the data that a command shows, with the command, the date and the machine. On the local machine on 2026-11-28 at `e26c06f`, this command printed `17 17 53 53 15 31 ['set_timer']`: all 17 `order_status` templates and all 53 `order_status` train rows contain the word `pedido`, against 15 of the 31 `order_status` test rows, and the first 50 train rows are all `set_timer`. T17 runs it again and copies its own output:

    ```bash
    .venv/bin/python -c 'from hybrid_voice_kit.decision.dataset import TEMPLATES, generate; import json; tr, _ = generate(0); t = [x for x in TEMPLATES if x.intent == "order_status"]; r = [x for x in tr if x["intent"] == "order_status"]; e = [json.loads(l) for l in open("eval/decision_v0_test.jsonl")]; e = [x for x in e if x["intent"] == "order_status"]; print(sum("pedido" in x.text for x in t), len(t), sum("pedido" in x["text"] for x in r), len(r), sum("pedido" in x["text"] for x in e), len(e), sorted({x["intent"] for x in tr[:50]}))'
    ```

    It does not say that this word causes the errors, because no run measured what the head uses;
  - the doc does not say that the scaling improved calibration, why validation chose T < 1 (no validation metric is recorded), that the phone precision on real traffic is 0.95, or that 0.92 against 0.95 is noise or is not noise;
  - the doc says that principle 6 forbids fitting T or τ again, or changing the templates or the validation split, from these test errors. A v1 generator needs a new hand-written test set, which is out of round 1.
- **Acceptance:**
  - [x] A test checks that the tables in the doc equal the output of `report.py` on the committed JSON.
  - [x] The doc has accuracy, ECE and the share sent to the server at the chosen τ.
  - [x] With a fixture JSON whose τ is `NO_THRESHOLD`, `report.py` renders "100% to the server"; with a fixture whose T is at a bound, it renders the bound note.
  - [x] With a fixture whose `ece_after > ece_before`, `report.py` renders the ECE note with both mean top probabilities. With `ece_after <= ece_before`, it renders none.
  - [x] With a fixture whose `routing.precision` is below `target_precision`, `report.py` renders the precision note with `<k> of <n>`. With a precision at or above the target, or with τ at `NO_THRESHOLD`, it renders none.
  - [x] `.venv/bin/python -m pytest -q` is green.
- **Test command:** `.venv/bin/python -m pytest -q tests/test_decision_report.py`
- **Gate:** none
- **Depends on:** T16c

## T18. Pipeline core with stub stages

- **Status:** done, in commit `83fb53d`, with the accent fix of `09933fd` and the review fixes of `344aaa5`, `3daa48d`, `caed4a4`, `9130afb` and `1f9c46d`. Re-checked on 2026-11-28 on the local machine (Linux x86_64, 8 CPUs):
  - `.venv/bin/python -m pytest -q`: 289 passed; `.venv/bin/ruff check .`: clean; `.venv/bin/python -m pytest -q tests/test_pipeline_core.py`: 47 passed.
  - No real backend ran: the stages are the recorders of the tests, so no model was loaded and no wav was recorded. The real backends are `not run` (T21, T22, Colab).
- **Goal:** the routing logic and the per-stage timing, proven without any model (B4).
- **Files:**
  - `src/hybrid_voice_kit/pipeline/__init__.py`, `src/hybrid_voice_kit/pipeline/core.py` (new):
    - `Stages`: plain callables `wake`, `vad`, `stt`, `decide`, `server`, `tts`;
    - `run_turn(audio, stages, tau)` returns the transcript, intent, probability, route (`local`, `server`, `server_error` or `stopped`), reply text, output audio and the milliseconds of each stage;
    - a confident known intent runs a local action: a fixed pt-BR reply per intent, with no real side effect;
    - a failure of the server stage gives a fixed pt-BR fallback reply, and the error is logged;
    - one log line per stage, `stage=<name> ms=<float>`, then `route=<route> total_ms=<float>`;
  - `src/hybrid_voice_kit/pipeline/audio_io.py` (new): read and write 16 kHz mono 16-bit wav with the stdlib `wave`; any other format is a clear error;
  - `tests/test_pipeline_core.py` (new).
- **Acceptance:**
  - [x] A confident known intent → route `local`; the server stub is never called.
  - [x] `other` → route `server`; the server stub is called once with the transcript.
  - [x] A known intent below τ → route `server`.
  - [x] No wake word, or no speech after it → route `stopped`; STT, server and TTS are not called, and there is no output audio.
  - [x] A server stub that raises → route `server_error`, the fallback reply is spoken, and the error is logged.
  - [x] Every stage that ran has a timing; wav write then read gives the same samples; a stereo or 8 kHz file gives a clear error.
  - [x] `.venv/bin/python -m pytest -q` is green.
- **Test command:** `.venv/bin/python -m pytest -q tests/test_pipeline_core.py`
- **Gate:** none
- **Depends on:** T01, T12

## T19. Chat-completions text client and fake server

- **Status:** done, in commit `733f14a`, with the review fixes of `d30ff25` and `f9da101`. Re-checked on 2026-11-28 on the local machine (Linux x86_64, 8 CPUs): `.venv/bin/python -m pytest -q` gave 321 passed, `.venv/bin/ruff check .` was clean, `.venv/bin/python -m pytest -q tests/test_llm.py` gave 32 passed in 0.58 s, and the same command with `-W always` gave 32 passed in 0.58 s and no warning. The client now rejects a key with a line break or a non-ASCII character without echoing it, follows no redirect, turns a malformed HTTP response into `LlmError`, closes the `HTTPError`, rejects a `base_url` that is not http/https or carries user information, and reads the proxy variables per call; the tests echo the key back in the error body, check `str`, `repr`, the traceback and the `core.run_turn` log, and keep every request on loopback. The fake server polls at 10 ms and interrupts a waiting handler on `stop()`. No real text server was called: every test request went to the loopback fake of `tests/fake_llm.py` on `127.0.0.1`, and no external endpoint was reached, so the client against a real server is `not run`.
- **Goal:** the server stage speaks the chat completions format, and the tests have a fake server (B4).
- **Files:**
  - `src/hybrid_voice_kit/pipeline/llm.py` (new, stdlib `urllib`):
    - `POST {base_url}/chat/completions` with `model`, `messages` (a short pt-BR system prompt + the transcript) and `max_tokens`;
    - `Authorization: Bearer <key>` only when the environment variable `HVK_LLM_API_KEY` is set;
    - a timeout; returns `choices[0].message.content`;
    - a timeout, HTTP ≥ 400, bad JSON or a missing field raises `LlmError` with the status, never the key;
  - `tests/fake_llm.py` (new): `http.server` on `127.0.0.1`, port 0, in a thread; it records the requests and answers as scripted (ok, 500, slow, bad JSON);
  - `tests/test_llm.py` (new).
- **Acceptance:**
  - [x] The fake server sees the right path, model and messages.
  - [x] The auth header is there when the key is set, and absent when it is not.
  - [x] The key value is never in the logs or in the text of any error.
  - [x] 500, timeout and bad JSON each raise `LlmError`.
  - [x] A base URL with or without a trailing `/` works.
  - [x] `.venv/bin/python -m pytest -q` is green.
- **Test command:** `.venv/bin/python -m pytest -q tests/test_llm.py`
- **Gate:** none
- **Depends on:** T18 (same package, and the server stage contract)

## T20. Pipeline CLI and end-to-end test

- **Status:** done, in commit `77c05b3`, with the review fixes of `ac0ebb9` and `e324b2f`. Re-checked on 2026-11-28 on the local machine (Linux x86_64, 8 CPUs): `.venv/bin/python -m pytest -q` gave 351 passed, `.venv/bin/ruff check .` was clean, and `.venv/bin/python -m pytest -q tests/test_pipeline_e2e.py` gave 30 passed in 4.16 s. One CLI turn, over a synthetic wav (0.4 s of a 220 Hz tone at 0.3 amplitude, then 0.3 s of silence, built by `_write_input` of `tests/test_pipeline_e2e.py` with the transcript `quantos dias tem um ano` in the `.txt` beside it), run as `.venv/bin/python -m hybrid_voice_kit.pipeline --in entrada-e-saida/entrada.wav --out entrada-e-saida/saida.wav --server-url http://127.0.0.1:<port>/v1 --server-model modelo-de-teste` against the loopback fake server of `tests/fake_llm.py`, gave the log `stage=wake ms=0.002`, `stage=vad ms=0.389`, `stage=stt ms=0.086`, `stage=decide ms=0.049`, `stage=server ms=33.971`, `stage=tts ms=0.827`, `route=server total_ms=35.323`, exit 0, 1 request at the fake server, and an output wav of 18560 frames, mono, 16000 Hz, 16 bit. The base URL is now checked in `llm.server_stage()` before the turn, so a `--server-url` with a scheme other than http/https or with `user:password` exits 2 with one stderr line and no output file, even on a turn that would stay local; an `--out` that is a directory, a `.txt` that cannot be read, and a `--in` that is not a wav or not mono 16-bit exit 2 the same way, with no traceback. The text server was the loopback fake only: `--backends real`, a real wake word, VAD, STT, decision head and TTS are `not run` (T21, T22).
- **Goal:** the one command line of B4, proven end to end with stub stages and the fake server (B4).
- **Files:**
  - `src/hybrid_voice_kit/pipeline/__main__.py` (new): `python -m hybrid_voice_kit.pipeline --in in.wav --out out.wav --server-url URL --server-model NAME [--tau F] [--backends stub|real]`;
  - `src/hybrid_voice_kit/pipeline/stubs.py` (new): a wake word that fires at the start, an energy VAD, an STT that reads the transcript from the `.txt` file with the same name as the input wav, a keyword decider, a TTS that makes a tone whose length follows the text;
  - `tests/test_pipeline_e2e.py` (new). The input wav is synthetic (tone and silence), made in the test. No recording of a person.
- **Acceptance:**
  - [x] An open question ("quantos dias tem um ano") → exit 0, a valid 16 kHz mono `out.wav`, and the fake server got exactly 1 request with that text.
  - [x] "coloca um timer de cinco minutos" → route `local`, and the fake server got 0 requests.
  - [x] The log has a `stage=` line with milliseconds for `wake`, `vad`, `stt`, `decide`, `server` (when called) and `tts`, plus `total_ms`.
  - [x] Server down (an unused port) → exit 0, the fallback audio, and `route=server_error` in the log.
  - [x] `.venv/bin/python -m pytest -q` is green.
- **Test command:** `.venv/bin/python -m pytest -q tests/test_pipeline_e2e.py`
- **Gate:** none
- **Depends on:** T18, T19

## T21. Real wake word and VAD backends

- **Status:** done, in commit `53bde39`, with the header-order fix of `cba7706` and the review fixes of `9e8801a` (per-turn reset of the wake model and the offset, `None` paths and `bool` guards, NaN checks) and `b65f715` (loader tests). Re-checked on 2026-11-28 on the local machine (Linux x86_64, 8 CPUs, Python 3.12.3), after the two review-fix commits: `.venv/bin/python -m pytest -q` gave 409 passed, `.venv/bin/ruff check .` was clean, and `.venv/bin/python -m pytest -q tests/test_wake_vad.py` gave 57 passed. No model ran: the wake rule, the VAD slice and the two loaders were driven by stubs and fake modules over synthetic arrays, so the real wake word and the real Silero VAD are `not run` (D2 and T23). The extras `pipeline`, `bench` and `train` were not installed or resolved locally.
  - Two facts the code depends on come from the sources, not from a run here: openWakeWord is fed through ONNX Runtime because its default TFLite path needs `tflite-runtime`, whose PyPI metadata 2.14.0 lists wheels only up to `cp311` while the Colab runtime is 3.13; and the openWakeWord pre-trained weights are CC BY-NC-SA 4.0, which is why the module takes model files by path and downloads none.
  - Open point for T23, not resolved here: `openwakeword` 0.6.0 declares `tflite-runtime` as a Linux dependency in its own wheel metadata (`Requires-Dist: tflite-runtime; platform_system == "Linux"`), so resolving the `pipeline` extra on Colab's Python 3.13 is expected to fail on that requirement. A PEP 508 marker in our `pyproject.toml` would not remove that line from the `openwakeword` wheel: it would only make `pip` skip `openwakeword` itself on 3.13. If D2 chooses the openWakeWord path, T23 must install `openwakeword==0.6.0` with `--no-deps` (plus the dependencies its ONNX path uses: a scientific-computing library, a machine-learning helper library, a progress-bar library, an HTTP client library, and the pinned `onnxruntime`) or call the ONNX sessions directly. The install was `not run` locally (AGENTS.md forbids installing these extras here), and T23 must settle it before its run.
- **Goal:** the first two real stages, ready for Colab (B4).
- **Files:**
  - `src/hybrid_voice_kit/pipeline/wake_vad.py` (new):
    - wake word: openWakeWord-format files given by flags (head + feature models), fed in 80 ms blocks (1280 samples at 16 kHz), threshold and patience from flags;
    - VAD: Silero VAD at the version pinned in T03; returns the first speech segment after the wake word;
    - heavy imports inside the loaders;
  - `pyproject.toml`: extra `pipeline`;
  - `tests/test_wake_vad.py` (new).
- **Acceptance:**
  - [x] The block slicer gives 1280-sample blocks and handles a short last block (pure Python test).
  - [x] A missing model file gives an error that names the flag to set.
  - [x] Importing `pipeline.wake_vad` loads no heavy library.
  - [x] No model runs locally.
  - [x] `.venv/bin/python -m pytest -q` is green.
- **Test command:** `.venv/bin/python -m pytest -q tests/test_wake_vad.py`
- **Gate:** none
- **Depends on:** T03, T20 (both live in `pipeline/`)

## T22. Real STT, decision and TTS backends in the CLI

- **Status:** done, in commit `6956ecc`, with the review fixes of `1faf2a3` (the decision backbone on the CPU with `--threads`, `--wake stub` keeping the real Silero VAD, the CLI flag-mapping tests, an input read before any model load, finite temperature/tau checks, and one read of `config.json`). Re-checked on 2026-11-28 on the local machine (Linux x86_64, 8 CPUs, Python 3.12.3): `.venv/bin/python -m pytest -q` gave 472 passed, `.venv/bin/ruff check .` was clean, and `.venv/bin/python -m pytest -q tests/test_pipeline_real.py` gave 63 passed. No model ran: every STT and TTS loader was replaced by a recorder, the decision path was driven by a temporary `head.npz` and `config.json` written by the test, and the wake word and VAD were stubs, fake modules (a fake `torch` that records its thread count) or fake loaders over synthetic arrays, so `--backends real` against the real models is `not run` (T23). The extras `pipeline`, `bench` and `train` were not installed or resolved locally. No path of a machine is written by the module: the STT and TTS loaders read the repo-relative directories of their own registries, and the one temporary file of a turn lives under the system temp directory and is removed with the call.
- **Goal:** `--backends real` runs the same models as the benchmarks and the trained decision head (B4).
- **Files:**
  - `src/hybrid_voice_kit/pipeline/real.py` (new): reuses the loaders of `bench.stt` and `bench.tts` (no copies) and the head of `decision.train`; wires them and `wake_vad` into the CLI with `--stt <id>`, `--tts <id>`, `--decision-dir artifacts/decision_v0`;
  - `src/hybrid_voice_kit/pipeline/__main__.py`;
  - `tests/test_pipeline_real.py` (new).
- **Acceptance:**
  - [x] With the loaders replaced by stubs, `--backends real` maps each flag to the right loader.
  - [x] An unknown `--stt` or `--tts` id gives an error that lists the valid ids.
  - [x] Importing `pipeline.real` loads no heavy library.
  - [x] `.venv/bin/python -m pytest -q` is green.
- **Test command:** `.venv/bin/python -m pytest -q tests/test_pipeline_real.py`
- **Gate:** none
- **Depends on:** T06, T07, T15, T21

## T23. Real pipeline run on Colab

- **Goal:** the latency of each real stage of the loop, measured (B4).
- **D2 = stub.** The wake word is the stub of T20 (`--wake stub`). Under it, `real.wake_stages` returns `stubs.wake_stage()` and keeps the real Silero VAD, which reads from sample zero. The `stage=wake` timing is the stub's, and the JSON and `docs/BENCHMARKS.md` say so; the real wake word stage is `not run`.
- **GPL reading.** The owner accepted `piper-tts`, `espeak-ng`, `phonemizer` and `espeakng-loader` "only in the benchmark". This plan reads the T23 Colab run as a measurement on the same footing as T09: it may use a Kokoro or a Piper voice, for the input turns and for the TTS stage, and nothing that ships bundles them. Both TTS engines pull GPL parts, so the other reading (M2 only) leaves T23 with no confirmed voice. That reading would also leave no way to make the input turns, since no recording of a person may be used. The owner confirmed this reading with `GPL T23 ok` on 2026-11-28, so T23a is clear of the licence question.
- **Parts:** T23a writes the code and the script, T23b runs it, T23c brings the results in (principle 1).
- **Notes from earlier children, given on 2026-11-28:**
  - The command paths that `run_record` stores stay relative. So every command runs from the repo root with relative paths, and the stored `command` holds no machine path.
  - The next notes are not exercised under `--wake stub`. They apply to a later run with a real wake word:
    - one openWakeWord reset costs about 4 s, inside the `stage=wake` timer. A real run should reset only when the model was fed since the last reset (a dirty flag);
    - the predictions stay at zero for the first 400 ms after a reset, so a real input turn needs at least that much audio before the wake phrase;
    - `openwakeword==0.6.0` requires `tflite-runtime`, which has no wheel for cp312 or cp313. A Colab install then needs `--no-deps` plus a scientific-computing library, a machine-learning helper library, a progress-bar library and an HTTP client library, or direct ONNX sessions;
    - the CLI keeps the wake word `threshold` at 0.5 and `patience` at 1. Whether a real run needs other values stays an open point.
    - From 2026-12-01 each of these notes has a task of the wake word v2: the reset, and the threshold and patience, in T29; the zeros after a reset in T29 and T30, as two separate parameters (the warm-up of `wake.json` and the lead-in of the turns); and the install in T31. The 4 s and the 400 ms are not reproduced: these notes, added in `73cbdde`, give no command, machine or run, and T21 ran no model (T21 Status).

### T23a. M4 run code and script

- **Status:** done. Ran on 2026-11-29 on the local machine (Linux x86_64, 8 CPUs, Python 3.12.3), on `6e9475414141da229216bb432cff262ddebf41b3`:
  - `.venv/bin/python -m pytest -q`: 749 passed. `.venv/bin/ruff check .`: clean (`All checks passed!`). `bash -n colab/m4_run.sh`: passed (`bash-n ok`). All three were re-checked on a clean copy of `git archive 6e94754`, with `PYTHONPATH` pointed at that copy's `src`, so the run read the archive and not this working tree.
  - **Round 4 of the review, 2026-11-29, on the local machine (Linux x86_64, 8 CPUs, Python 3.12.3), on top of `ab26192`.** The round-3 review returned CHANGES on `9c50902`; "Round 4 of T23a" is the replan, and R1–R5 apply it. R1: `llm.py` writes no log record; `test_a_refused_connection_logs_no_part_of_the_url` failed with the `llm.py` of `9c50902`. R2: a SIGTERM to the measurement process is `SystemExit(143)`, so `subprocess.run`, while it waits for the CLI, kills and reaps it before the process exits; `test_m4_run_cancellation_ends_the_measurement_its_cli_and_the_server` runs the real `measure` and the real CLI on a FIFO turn, and gave 4 failed without the handler and 4 passed with it. R3: `run` parses the log as the CLI wrote it and hides every value of six characters or more of `cli_args` in the errors it raises; each of the five mutations of R3 made the new test it targets fail. R4: the stderr of the measurement's parser goes through the same redaction; `test_a_refused_command_line_is_reported_with_every_value_hidden` gave 6 failed without it. R5: the T23b cell is compared whole; a commented, echoed, redirected, `|| true` or moved `pip list` gave 1 failed each. `.venv/bin/python -m pytest -q` gave 768 passed, `.venv/bin/ruff check .` was clean, and `bash -n colab/m4_run.sh` passed. `not run`: every model, and a cancellation on Colab.
  - **Plan fix of the final review of round 4, 2026-11-29, on the local machine (Linux x86_64, 8 CPUs, Python 3.12.3), on top of `c363946`.** The final review of `9c50902..c363946` met the seven boxes of round 4 and returned CHANGES with two blocking findings and one note; the planner fixed the two itself, by the rule of the flow after a fourth round that fails, and the note stays a note ("Re-check rule of the plan fix", in "Round 4 of T23a"). `cd43b91` (`measure.py`, `tests/test_pipeline_measure.py`): argparse quotes a refused word of the command line either as it is, with `%s` (an unrecognized argument, an ambiguous option), or as `repr` writes it, with `%r` (an invalid number or choice, an ignored explicit argument). That holds in the `argparse.py` of 3.11.14, 3.12.12 and 3.13.9, read at those tags, and in the 3.12.3 of the machine, which ran. `repr` doubles a backslash and escapes a newline, a control character and, in a word with both quotes, the single quote, so `--reps` given a URL with a backslash in its password printed its user and its password. `_redact_text` now hides each value and each of its parts in both forms. The same commit hides a word that starts with `-` but is not spelled like a flag name, such as `--server-urlhttps://...`, which argparse quotes whole as an unrecognized argument; flag names stay, so the error and the usage still name them. With the `measure.py` of `c363946`, the 24 new tests and the 6 older refused-line cases gave 23 failed, 7 passed (the new flag-name test passes there by design), and 30 passed with `cd43b91`; the same 30 passed with the `argparse.py` of 3.11.14 and of 3.13.9 loaded in place of the stdlib one under 3.12.3. Three mutations gave 20 failed (the `repr` form dropped), 3 failed (every word that starts with `-` kept) and 1 failed (every such word hidden, which turns `--turns` and `--reps` into `<redacted>`). `41432ae` (`tests/test_colab_scripts.py`): `shlex` took the `#` of `--format=freeze# ...` for the start of a comment, but the shell takes it as part of that word, so that line passed while the shell ran the comment words as arguments. The cell is now compared line by line with the literal commands, by a rule of that comparison and not the grammar of the shell: a comment starts at a `#` at the start of a line or after a space or a tab. With the test of `c363946`, the glued `#` gave 1 passed; with `41432ae`, `-k t23b` gave 2 passed, and the five mutations of R5 and the glued `#` gave 2 failed each; the comparison turned back into "any `#` starts a comment" gave 1 failed, 1 passed. Each count above ran on a clean copy of `git archive <sha>`, with `PYTHONPATH=<copy>/src`, `PYTHONDONTWRITEBYTECODE=1` and `-p no:cacheprovider`. On such copies the whole suite gave 792 passed on `cd43b91` and 793 on `41432ae`, `ruff check . --no-cache` was clean and `bash -n colab/m4_run.sh` passed on both; in the repo, `.venv/bin/python -m pytest -q` gave 793 passed and `.venv/bin/ruff check .` was clean. `not run`: every model, and argparse 3.11 and 3.13 on their own interpreters.
  - **Re-check of the plan fix, 2026-11-29, on the local machine (Linux x86_64, 8 CPUs, Python 3.12.3), on top of `59600b5`.** The re-check of `cd43b91`, `41432ae` and `59600b5` returned CHANGES with three blocking findings and two notes; the planner fixed the three itself, and "Re-check of the plan fix: the parser's refusal", in "Round 4 of T23a", gives the decision, its facts and where the notes go. `29b11f6` (`measure.py`, `tests/test_pipeline_measure.py`): the measurement's parser no longer redacts what argparse writes. Its `error` writes the usage, which argparse builds from the parser alone, and one fixed line, `REFUSED`, and exits 2, so its stderr is that usage and that line, with nothing taken from the command line; the held stderr is gone. 30 new tests replace the 26 of the redaction by case: `error` called with a message that quotes a URL, on each of the three parsers (3); every refused line of those 26 plus `-h--URL` and `--` followed by `-chave"sintetica=URL`, each with a plain URL and with one that holds a backslash, a newline, a control character and both quotes, each refusal compared whole with a usage and the fixed line (26); and the usage of `run` with all its flags (1). With the `measure.py` of `59600b5` plus the `REFUSED` constant the tests read, the 30 gave 30 failed under the stdlib `argparse.py` of 3.12.3 and under those of 3.11.14, 3.12.12 and 3.13.9 loaded in its place. In 1 of them under 3.12.3 and 3.11.14, and 2 under 3.12.12 and 3.13.9, the failing check was a marker of the URL on stderr: `-h--URL` with the second URL under all four, and the `--` line with the second URL under 3.12.12 and 3.13.9 only; the others failed the comparison with the fixed refusal. With `29b11f6`, 30 passed under each of the four. Mutations: `error` writing argparse's message again gave 30 failed; the two commands built with plain `argparse.ArgumentParser` gave 13 failed, 17 passed; the 17 are `error` called on the top parser and the eight lines that the top parser refuses, `unknown-flag-equals`, `unknown-flag`, `extra-word`, `invalid-choice`, `choice-after-double-dash`, `single-dash`, `double-dash` and `glued-to-the-flag`, each with both URLs. `285e506` (`tests/test_colab_scripts.py`): the glued and tabbed cases start from a fixed synthetic cell and are compared with literal lists, and the docstring of `_cell_commands` states its rule as the rule of the comparison. With the plan's `pip list` comment moved after a tab, or removed, the test of `59600b5` gave 1 failed, 1 passed (`-k t23b`), and the tests of `285e506` gave 2 passed (`-k 't23b or glued'`); the rule with `[ ]` in place of `[ \t]`, and the rule "any `#` starts a comment", gave 1 failed each (`-k glued`). Each count above ran on a clean copy of `git archive <sha>`, with `PYTHONPATH=<copy>/src`, `PYTHONDONTWRITEBYTECODE=1` and `-p no:cacheprovider`. On such copies the whole suite gave 797 passed on `29b11f6` and on `285e506`, `ruff check . --no-cache` was clean and `bash -n colab/m4_run.sh` passed on both. `not run`: every model, and argparse 3.11 and 3.13 on their own interpreters.
  - **Round 2 of the review, and its red-then-green proof.** Eight commits, all local, none pushed, each with the files it changed:
    - `e430fd4` — `src/hybrid_voice_kit/pipeline/measure.py`, `tests/test_pipeline_measure.py`: `parse_log` reads only a whole `<LEVEL> <message>` line;
    - `1dc7686` — `measure.py`, `test_pipeline_measure.py`: `redact_command_line` resolves the flag against the loop's parser;
    - `ae0a95b` — `llm.py`, `measure.py`, `test_pipeline_measure.py`: the fixed URL error and `_redact_text`;
    - `3a2a952` — `colab/m4_run.sh`, `measure.py`, `test_pipeline_measure.py`: `HVK_FAKE_SERVER` marks the child whose key is dropped;
    - `6f99f74` — `colab/m4_run.sh`, `tests/test_colab_scripts.py`: the INT and TERM traps and the interruption test;
    - `4b2a1b5` — `tests/test_colab_scripts.py`: `-k t23b` ignores comments;
    - `9d668fc` — `tests/test_bench_report.py`: the intro list is compared whole and in order;
    - `6e94754` — `tests/test_pipeline_e2e.py`: the CLI's fixed URL message.
    - `6e94754` is the last commit that changes code or a test; only the plan comes after it. Each mutation below ran on a fresh `git archive 6e94754` copy, with `PYTHONPATH=<copy>/src`, `PYTHONDONTWRITEBYTECODE=1` and `-p no:cacheprovider`, then the copy was deleted.
    - **Finding 1**, the abbreviated URL in the JSON. Mutation: the old redaction body, restored in `redact_command_line` (`measure.py`), which treats only `--server-url` and `--server-url=`. `.venv/bin/python -m pytest -q tests/test_pipeline_measure.py -k every_spelling_of_the_server_url`: 2 failed, 2 passed. The two that fail are `--server-u` and `--server-u=`.
    - **Finding 2**, the host on stderr. Mutation: `git show 0c1ec0a:src/hybrid_voice_kit/pipeline/llm.py > src/hybrid_voice_kit/pipeline/llm.py` (the old `_completions_url`, which lets `urlsplit`'s message through). `tests/test_pipeline_e2e.py -k bad_server_url`: 1 failed, 4 passed; the failure quotes `netloc 'texto.private.invalid℀'`, the NFKC case. `tests/test_pipeline_measure.py -k bad_server_url` stayed green on that mutation, because the runner's scrubber is the second half of the fix; the scrubber has its own tests, `-k scrubber`, 3 passed.
    - **Finding 3**, the lost authentication. Mutation: `sed -i 's/        env=_child_env(bool(os.environ.get(FAKE_SERVER_ENV))),/        env={n: v for n, v in os.environ.items() if n != API_KEY_ENV},/' src/hybrid_voice_kit/pipeline/measure.py` (drop the key for every endpoint, the old behaviour). `tests/test_pipeline_measure.py -k key_survives`: 1 failed. The fake-server test, `-k gets_no_api_key`, stays green under that mutation by design.
    - **Finding 4**, the foreign fragments. Mutation: `parse_log` searches the whole line and drops the level gate (`stage = _STAGE_MESSAGE.search(line)`, `match = _ROUTE_MESSAGE.search(line)`, no `_log_message` call), which is the `0c1ec0a` behaviour. `tests/test_pipeline_measure.py -k 'foreign_message or outside_the_cli_format'`: 4 failed.
    - **Finding 5**, the interruption read as success. Mutation: `git show 0c1ec0a:colab/m4_run.sh > colab/m4_run.sh`. `tests/test_colab_scripts.py -k interrupted_measurement`: 4 failed, and each failure is `assert 0 == 130` or `assert 0 == 143`, the status the old script returned.
    - **Finding 6**, the commented cell line. Mutation: `sed -i '1644s/^  python -m pip list/  # python -m pip list/' docs/PLAN.md`. `tests/test_colab_scripts.py -k t23b`: 1 failed (`assert 0 == 1` from `len(freeze)`).
    - **Finding 7**, the incomplete list. Mutation: `The blocks of §1, §2, §3, §6` + `and §7` replaced by `The blocks of §6` in the intro of `docs/BENCHMARKS.md`. `tests/test_bench_report.py -k generated_block`: 1 failed, `['§6'] != ['§1', '§2', '§3', '§6', '§7']`. A second mutation, the same five names in the order `§6, §1, §2, §3, §7`, also gives 1 failed, so the test checks the order and not only the set.
    - **Finding 8 and the note**, the Status and the estimate, are text; they have no mutation and are checked by reading.
    - With every fix in place, those same selections are green on the clean copy: 4 passed (`-k every_spelling_of_the_server_url`), 5 passed (`tests/test_pipeline_e2e.py -k bad_server_url`), 1 passed (`-k key_survives`), 4 passed (`-k 'foreign_message or outside_the_cli_format'`), 4 passed (`-k interrupted_measurement`), 1 passed (`-k t23b`), 1 passed (`-k generated_block`).
  - **The round-1 record, corrected.** The round-1 Status said `bash -n` passed before `53ad336`, but that commit touched only `docs/PLAN.md` and `tests/test_colab_scripts.py`; its diff holds no line of `colab/m4_run.sh`. The script was changed by `1c6219f` and `100708a` alone in round 1, so `bash -n` ran before those two and on the tree of `53ad336`; it did not run *for* `53ad336`, and that SHA has no part in the script's history.
  - **Round 1 of the review, and its red-then-green proof.** Every code finding below has a test that failed on the code before the fix, and the counts are from the same machine and date, on `53ad336`. Each mutation was applied with the one-line command given, then reverted with `git checkout -- <file>`:
    - **Finding 1**, unanchored patterns. Mutation: `sed -i 's/)\$")/)")/' src/hybrid_voice_kit/pipeline/measure.py` (drops the end anchor of both patterns). `.venv/bin/python -m pytest -q tests/test_pipeline_measure.py -k 'parser'`: 4 failed, 4 passed. The other two halves: `sed -i 's/parsed = check_measurement(parse_log(log), turn)/parsed = parse_log(log)/' src/hybrid_voice_kit/pipeline/measure.py` gave 6 failed, 2 passed on `-k 'route_line or tts_stage or server_stage or zero_exit or stage_the_route or stopped_turn or in_that_order'`; `sed -i 's/    if completed == 0:/    if False:/' src/hybrid_voice_kit/pipeline/measure.py` gave 1 failed on `-k 'no_turn_completes'`.
    - **Findings 2 and 3** are the shell script and the T23b cell. For 2, `require_inputs` asked for `data/fleurs_pt_br/manifest.jsonl` instead of the turns manifest (`local path="data/fleurs_pt_br/manifest.jsonl"` in that function); `.venv/bin/python -m pytest -q tests/test_colab_scripts.py -k 'turns_before_running'` gave 4 failed. For 3, with the `python -m pip list --format=freeze` line removed from the T23b cell, `-k 't23b'` gave 1 failed.
    - **Finding 4**, the secret. Mutation: `sed -i 's/^    record\["command"\] = redact_command_line(record\["command"\])$/    pass/' src/hybrid_voice_kit/pipeline/measure.py`; `-k 'redact'` gave 1 failed, 3 passed. For the key, `sed -i '/^        env=_child_env(),$/d' src/hybrid_voice_kit/pipeline/measure.py` gave 1 failed on `-k 'api_key'`.
    - **Finding 5**, the reserved flags. Mutation: `sed -i 's/^    _check_reserved(cli_args)$/    if any(a in _RESERVED_FLAGS for a in cli_args): raise ValueError("reserved")/' src/hybrid_voice_kit/pipeline/measure.py` (the old exact-string guard); `-k 'spelling or ambiguous or not_reserved'` gave 7 failed, 5 passed.
    - **Finding 6**, the fake server. Mutation: `sed -i '/^  trap stop_server EXIT INT TERM$/d' colab/m4_run.sh`; `-k 'reaps'` gave 2 failed, and each failure is a fake process still alive after the script returned.
    - **Finding 7**, the block order. Mutation: `m4_block(m4)` and `limits_block(stt, tts)` swapped back in `report.render`, under `src/hybrid_voice_kit/bench/report.py`; `tests/test_bench_report.py -k 'order_of_the_page'` gave 1 failed. With the §6 clause removed from the intro of `docs/BENCHMARKS.md`, `-k 'generated_block'` gave 1 failed.
    - With every fix in place, those same selections are green: 8 passed (`-k 'parser'`), 57 passed (`tests/test_pipeline_measure.py`), 110 passed (`tests/test_colab_scripts.py`), 45 passed (`tests/test_bench_report.py`), and 728 passed for the whole suite.
  - The first-round proof of the original commit still stands: with the route branch of `measure.parse_log` made to return `None`, `tests/test_pipeline_measure.py` gave 3 failed, 16 passed, and with `measure.py` restored, 19 passed. The other new tests of that commit were red first as missing modules (`measure`, the M4 block of `report.py`, the `wake` extra, `colab/m4_run.sh`), then green after each piece landed.
  - **The chosen ids, from `docs/BENCHMARKS.md` (T10), before the push:**
    - `--stt parakeet-v3-int8`: the lowest WER of the three, **0.049753** (`docs/BENCHMARKS.md` §2, Results; the `wer` of `benchmarks/results/stt-parakeet-v3-int8.json`, T08c). The other two are `whisper-small-ct2` 0.059404 and `whisper-small-int8` 0.066695.
    - `--tts kokoro-pt-pf_dora`: the lowest round-trip WER of the four voices, **0.019658** (`docs/BENCHMARKS.md` §3, Results; the `score.wer` of `benchmarks/results/tts-kokoro-pt-pf_dora.json`, T09c). The others are `kokoro-pt-pm_alex` 0.02094, `piper-pt-cadu` 0.033761 and `piper-pt-faber` 0.034615.
  - **`not run`:** every model here. The `bench`, `train` and `pipeline` extras were not installed or resolved (AGENTS.md forbids it on this machine, principle 2); the voice loader, the CLI process, the STT, the decision backbone and the VAD ran only through stubs, fake modules and a canned log. The fake text server ran in two ways: in-process in `tests/test_llm.py` (as a daemon thread) and as a subprocess, in `test_the_server_runs_as_a_process_and_writes_its_url`, which starts `fake_llm.serve` with `subprocess.Popen` and talks to it over loopback. It was never the server of a real M4 turn. The first real run of all of it is T23b on Colab.
- **Files:**
  - `pyproject.toml`: `openwakeword==0.6.0` moves out of the `pipeline` extra into a new extra `wake`. Then `pip install -e '.[pipeline]'` no longer pulls `tflite-runtime` on Python 3.13 (T21 Status). Round 1 never installs `wake` (D2).
  - `src/hybrid_voice_kit/pipeline/measure.py` (new; heavy imports only inside the functions that load a voice):
    - three fixed, generic pt-BR request texts, each with the route it is expected to take: one known intent (route `local`), one open question (route `server`), and one near-miss in the style of `other_01`–`other_16` of T12 (route `server`);
    - `make_turns(voice_id, out_dir)`: synthesizes each text with a voice of `bench.tts` (its loader, not a copy) and resamples it to 16 kHz mono 16-bit with the resampler of `bench.tts`. It writes 0.5 s of silence, the speech and 0.5 s of silence as `out_dir/turn-<n>.wav`;
    - `run(turns, reps, cli_args, result_path)`: runs the CLI with `--backends real --wake stub` as one process per repetition, and parses the `stage=<name> ms=<float>` and `route=<route> total_ms=<float>` lines of its log. A zero exit is not enough: `check_measurement` refuses a log with no route line, no total, or a stage sequence other than the one its route runs (a `local` turn has no `server` stage, a `stopped` turn none past the VAD), so a silent run cannot be stamped as a result; and the whole run raises when no turn reached the TTS stage. Both patterns are anchored at the end of the line, so `ms=1.2oops` is not read as `1.2`. It writes `m4-run.json` with, for each turn, the expected and the seen route of each repetition; for each stage that ran, p50 and p95 in ms (`metrics.percentile`); `wake: "stub"`; and the run record, whose `command` has every `--server-url` value replaced by `<redacted>` (the URL may come from Colab Secrets). The measurement process runs without `HVK_LLM_API_KEY` in its environment only when `HVK_FAKE_SERVER` is set, which `colab/m4_run.sh` does for the loopback fake it starts, because that fake keeps the headers it receives in memory; against a real endpoint the key stays, because that endpoint needs it. `cli_args` is refused when any argument resolves, as the loop's own parser resolves it, to `--backends` or `--wake`, including `--wake=real` and the unique prefix `--back`;
    - diagnostics and cancellation ("Round 4 of T23a"): the log is parsed as the CLI wrote it, and only a diagnostic is redacted. The measurement's own parser, `_Parser`, refuses a command line with its usage and one fixed line, `REFUSED`, so nothing on its stderr is taken from the command line ("Re-check of the plan fix: the parser's refusal"). `_redact_text` hides, in the CLI output or log that an error of `run` quotes, every value of six characters or more of `cli_args`, whatever flag carried it, with its netloc, host and path when they have six characters or more, each as it is and as `repr` writes it; a word that starts with `-` is a value too unless it is spelled like a flag name. That redaction goes by case: a `cli_args` word that the loop's parser refuses and quotes in a form of its own, such as `-h--URL` with both quotes in the URL, gets through, until F-05 gives the loop's parser the refusal of `_Parser`. A SIGTERM to the measurement process becomes `SystemExit(143)`, so `subprocess.run`, while it waits for the CLI of the turn, kills and reaps it before the process exits;
    - `python -m hybrid_voice_kit.pipeline.measure turns|run ...`, relative paths only.
  - `src/hybrid_voice_kit/pipeline/llm.py`: a bad `base_url` raises a fixed message that quotes no part of it (round 2), and the module writes no log record, so no DEBUG handler sees the URL ("Round 4 of T23a", R1). `tests/test_pipeline_e2e.py` tests the first, and `tests/test_llm.py` the second.
  - `colab/m4_run.sh` (new), with the rules of `colab/m2_bench.sh`:
    - `setup --stt <id> --tts <id>`: `pip install -e '.[bench,train,pipeline]'`, then downloads, at the revisions of `THIRD_PARTY.md`, that STT, that voice and the backbone. These extras include `bench`, so this `setup` brings `av` through `faster-whisper`, as the T08b `setup` does; on the owner's no to PyAV it would leave `av` absent too, and T23b would wait for the green tip of that change (F-04 Facts, Licence of PyAV). The answer came on 2026-11-29 (`PyAV ok no bench`, "Owner decisions"), so the yes path holds: `setup` keeps `av` and T23b waits for nothing more;
    - `setup` writes no FLEURS sample: the M4 loop reads only `out/turns/turns.json` and the synthetic WAVs, so `setup` does not download or extract FLEURS, and neither `smoke` nor `full` requires a FLEURS manifest;
    - `smoke --stt <id> --tts <id>`: one repetition per turn, into `out/smoke/`;
    - `full --stt <id> --tts <id>`: 5 repetitions per turn, into `out/results/m4-run.json`;
    - `setup` does what F-01 added to the other two scripts. Right after its `pip install`, it runs `pip uninstall -y torchaudio torchvision torchao`, then the one-line import and CUDA check of F-01, for what this run imports (at least `transformers.models.qwen2.modeling_qwen2` and `silero_vad`), before downloading the benchmark models. The F-01 test over `colab/*.sh` fails until it has the uninstall;
    - the text server is the loopback fake of `tests/fake_llm.py`, started by the script on `127.0.0.1` (T23a adds what it needs to run that fake as a process). The owner may give a real endpoint through Colab Secrets instead. The script records the fake's PID and a `trap` kills and reaps exactly that process on exit, interrupt or failure, so no fake outlives the smoke or the full run;
  - `src/hybrid_voice_kit/bench/report.py`: the "Pipeline (M4)" section, from `m4-run.json`; `render()` emits the five blocks in the page order (§1, §2, §3, §6, §7), not the order it computes them in.
  - `tests/test_pipeline_measure.py` (new): the parser on a fake log, p50 and p95 on a fixture, expected against seen routes, every field of the JSON and the run record; no model runs (stub voice, stub CLI). `tests/test_colab_scripts.py` covers `colab/m4_run.sh`, and the report test covers the M4 section.
  - `docs/PLAN.md`: the T23a Status, with the chosen ids.
- **The choice of `--stt` and `--tts`:** from `docs/BENCHMARKS.md` (T10), the STT id with the lowest WER and the voice with the lowest round-trip WER. They are written in the T23a Status before the push, so the run cannot pick them after the fact.
- **Acceptance:**
  - [x] `bash -n colab/m4_run.sh` passes. The `pipeline` extra no longer lists `openwakeword` and the `wake` extra does; a test reads the extras from `pyproject.toml` with `tomllib`.
  - [x] With a stub voice and a recorded fake log, `measure.run` writes the expected p50, p95 and routes, and the JSON says `wake: "stub"`.
  - [x] Importing `pipeline.measure` loads no heavy library.
  - [x] `measure.run` refuses a log with no measurement, a routed turn without the stages of its route, and a run in which no turn reached the TTS stage; the parser reads no prefix of a number. Round-1 findings 1 and 5.
  - [x] `colab/m4_run.sh` downloads no FLEURS sample, requires only the turns manifest, and reaps the fake server it starts. Round-1 findings 2 and 6; the T23b cell records `pip list --format=freeze` (finding 3).
  - [x] The run record redacts `--server-url`, and the measurement process runs without `HVK_LLM_API_KEY` when the text server is the loopback fake that `colab/m4_run.sh` started (`HVK_FAKE_SERVER`), and with it against a real endpoint. Round-1 finding 4 and round-2 finding 3.
  - [x] `bench.report.render` emits the five blocks in page order, and the intro of `docs/BENCHMARKS.md` names §6. Round-1 finding 7.
  - [x] `.venv/bin/python -m pytest -q` is green and `.venv/bin/ruff check .` is clean.
- **Test command:** `.venv/bin/python -m pytest -q tests/test_pipeline_measure.py tests/test_colab_scripts.py tests/test_bench_report.py`
- **Gate:** none
- **Depends on:** D2, T10, T16c, T22

### T23b. M4 run on Colab

- **Status:** done. Ran on 2026-11-29 in a Colab runtime of its own, on the pushed tip `5df8b37b752fd1e15b5a9256b9e221edd2c88089`, whose CI run `46301392982` of `tests.yml` is `success`. `setup`, `smoke` and `full` each exited 0, and every repetition took the route it was expected to take.
  - **Machine.** A Tesla T4 (Colab, T4 standard; 15,360 MiB, driver 580.82.07, CUDA 13.0 as `nvidia-smi` reports it, torch built for cu132 and reporting CUDA 13.2), an `Intel(R) Xeon(R) CPU @ 2.00GHz` with 2 vCPUs (1 core × 2 threads), 12 GiB of RAM (`ram_mb` 12975, no swap), Python 3.13.16 and platform `Linux-6.6.159+-x86_64-with-glibc2.39`. The loop ran on the CPU with `THREADS=2`, as the `command` of each record holds.
  - **Bundle and checkout.** Bundle sha256 `14b00f3f7d059fc271fe09ef29cb839bc10c689944029724c1d9eea013fc3672`, the same on the local machine and in the runtime (t23b.log line 3). `git rev-parse HEAD` printed `5df8b37b752fd1e15b5a9256b9e221edd2c88089`, and `git status --porcelain` printed nothing before the run (`[end status before]`) and after it (`[end status after]`).
  - **Setup** ran 19:35:52Z–19:39:29Z. It uninstalled `torchaudio-2.11.0+cu130`, `torchvision-0.29.1+cu130` and `torchao-0.10.0` (F-01), then printed `import check: torch 2.15.0+cu132 cuda 13.2 transformers 5.24.1` and `cuda check: Tesla T4 2.0` before downloading the benchmark models. It then downloaded `parakeet-v3-int8`, `kokoro-pt-pf_dora` and the decision backbone, wrote `wrote 3 turns to out/turns/turns.json`, and printed `nproc 2`, `cpu Intel(R) Xeon(R) CPU @ 2.00GHz` and `GPU 0: Tesla T4`.
  - **`pip list --format=freeze`** exited 0 with 733 entries (lines 327–1060 of the log); the main ones are `av==19.0.2`, `faster-whisper==1.2.1`, `ctranslate2==4.9.1`, `kokoro-onnx==0.6.1`, `onnxruntime==1.32.0`, `sherpa-onnx-core==2.0.3`, `silero-vad==6.3`, `torch==2.15.0`, `transformers==5.24.1`, `phonemizer==3.6.0`, `piper-tts==1.8.0`, `espeakng-loader==0.2.4`, `huggingface_hub==1.33.0`, `numpy==2.4.6` and `hybrid-voice-kit==0.1.0`. `openwakeword` is not installed, because `setup` installs no `wake` extra (D2).
  - **Smoke** ran 19:39:30Z–19:40:20Z and wrote `out/smoke/m4-run.json: 3 turn(s) x 1 repetition(s), wake stub`, rc=0. **Full** ran 19:40:20Z–19:44:20Z and wrote `out/results/m4-run.json: 3 turn(s) x 5 repetition(s), wake stub`, rc=0. Both files load with `json.load`, with the keys `['reps', 'run', 'stages', 'turns', 'wake']`. Their `sha256sum`, as the log's line at 19:44:20Z gives it: smoke `2db577bb839f44d8db4d49818f35d6bed173699ebdf39b093ae72beed2d809f4`, full `7b70bfe80f332fc31a7916dcba55414fb0f49f2d3e4bfcbcb2bbd784e43cb828`.
  - **Routes.** In the full run, rep 1–5 of turn 1 (`coloca um timer de cinco minutos`) took `local` 5/5 against the expected `local`; turn 2 (`qual é a previsão do tempo`) took `server` 5/5 against `server`; turn 3 (`o timer de cinco minutos não funcionou`) took `server` 5/5 against `server`. The smoke's one repetition per turn took the same three routes. No repetition failed, and no stage the route predicts is missing.
  - **GPU time.** The runtime was created at 2026-11-29T19:35:29Z (requested 19:35:22Z) and deleted at 19:45:25Z, about 9 min 56 s ≈ 0.17 h. `delete_runtime` returned ok, and `list_runtimes` afterwards returned `{}`.
  - **No leak.** Only the log and the two JSONs left the runtime, and the log has 0 matches for `.wav`, so no audio did. In all three files, `https?://`, `127.0.0.1`, `colab.dev` and `eyJ` have 0 matches; the only `token` matches are the names of two tokenizer libraries and the HF note "Please set a HF_TOKEN", which carries no value; the only `secret` match is a keyring storage backend class. The text server was the loopback fake, and `--server-url` is `'<redacted>'` in both records.
  - **`not run`:** the real wake word stage, which is the stub's (D2). The smoke's numbers are not committed and go into neither this Status nor `docs/BENCHMARKS.md`.
- **Who:** a GPU executor, in a new runtime session. It edits nothing in the repo.
- **Before, locally:** CI is `success` on `<SHA>`, the pushed tip that holds T23a and `artifacts/decision_v0/` from T16c.
- **Colab, GPU runtime, from the root of a clone made as in T08b:**

  ```bash
  git checkout --detach <SHA> && git rev-parse HEAD       # <SHA>
  git status --porcelain                                  # nothing
  bash colab/m4_run.sh setup --stt <id> --tts <id>
  python -m pip list --format=freeze                      # every installed name and version, for the record
  bash colab/m4_run.sh smoke --stt <id> --tts <id>
  bash colab/m4_run.sh full --stt <id> --tts <id>
  ```

- **Hand-over:** `out/results/m4-run.json` and the cell log. No audio.
- **Acceptance:**
  - [x] The smoke run wrote its JSON under `out/smoke/`, and the full run wrote `out/results/m4-run.json`, both valid JSON with the run record. The log's `wrote` lines and the two `json.load` checks give it.
  - [x] The cell log holds the lines of the three commands. Lines 51, 1061 and 1067 are the `+ bash colab/m4_run.sh setup|smoke|full …` lines, each followed by its `[rc=0 …]`.
  - [x] No audio file leaves the runtime. The hand-over was the log and the two JSONs, and the log has 0 `.wav` matches.
- **Gate:** GPU
- **Depends on:** T23a

### T23c. M4 results into the repo

- **Status:** done. Ran on 2026-11-29 on the local machine (Linux x86_64, 8 CPUs, Python 3.12.3), on top of `f9c4295`, with no code change.
  - **The copy.** `benchmarks/results/m4-run.json` was copied unchanged from the T23b hand-over, and its `sha256sum` equals the one in the T23b cell log (t23b.log line 1077 at 19:44:20Z): `7b70bfe80f332fc31a7916dcba55414fb0f49f2d3e4bfcbcb2bbd784e43cb828`, 3,279 B. `cmp` against the hand-over copy is byte-identical. The smoke JSON stays in the hand-over directory and is not committed.
  - **No `report.py` change was needed.** The JSON already carries `p50_ms` and `p95_ms` for each of the six stages, and `route` for each repetition, so `m4_stage_table` and `m4_turns_table` render it as it is. T23c asks for no percentile of the total, and the JSON holds no total percentile, so none is written: the `total_ms` of each repetition stays in the JSON, and the page reports no p50 or p95 of it. `.venv/bin/python -m hybrid_voice_kit.bench.report` was run after the copy, and the §6 block of `docs/BENCHMARKS.md` is byte for byte its output.
  - **Red then green.** With `benchmarks/results/m4-run.json` in place and `docs/BENCHMARKS.md` still holding the `not run` block, `tests/test_bench_report.py` gave 1 failed, 44 passed, the failure being `test_the_doc_holds_the_rendered_blocks_of_the_committed_json` on the pipeline block. After pasting the rendered block, 45 passed.
  - **The numbers.** Stage p50 / p95 in ms over 15 repetitions each (`server` over 10, because only turns 2 and 3 take the server stage; turn 1 is `local` and has none): `wake` 0.002 / 0.003, `vad` 34.56 / 49.33, `stt` 485.678 / 961.707, `decide` 745.452 / 1305.461, `server` 33.293 / 37.302, `tts` 1619.183 / 2409.827. The routes were as expected in all 15 repetitions: turn 1 `local` 5/5, turn 2 `server` 5/5, turn 3 `server` 5/5.
  - **The run record** of `m4-run.json` has `git_sha` `5df8b37b752fd1e15b5a9256b9e221edd2c88089` (the T23b `<SHA>`), `git_dirty` false, `cpu` `Intel(R) Xeon(R) CPU @ 2.00GHz`, `gpu` `Tesla T4`, `utc` `2026-11-29T19:44:20Z`, and `--server-url '<redacted>'` in its `command`.
  - **Wake word.** The JSON says `wake: "stub"`, and §6 of `docs/BENCHMARKS.md` says the wake word stage is the stub and the real one is `not run`.
  - **No leak, no audio.** Both hand-over JSONs were grepped before the copy: 0 matches for `https?://`, `127.0.0.1`, `colab.dev`, `eyJ`, `/content` and a home-directory path, and no `token`, `secret` or `api_key` word. No audio is committed; `git ls-files` holds no `.wav`.
  - **Checks.** `.venv/bin/python -m pytest -q` gave 797 passed, `.venv/bin/ruff check .` was clean and `bash -n colab/m4_run.sh` passed; the counts are the pre-commit run of this Status and are repeated in the commit message.
- **Files:** `benchmarks/results/m4-run.json` (new, copied unchanged); `docs/BENCHMARKS.md`, whose "Pipeline (M4)" section is rendered by `bench/report.py`; `docs/PLAN.md` (the T23 Status).
- **Acceptance:**
  - [x] The JSON has p50 and p95 for every stage that ran, and the route of each turn. The six stages each carry `p50_ms` and `p95_ms`, and each of the 15 repetitions carries its `route`.
  - [x] A turn that routes in an unexpected way is reported as it is, not tuned away. Here no turn did: every repetition took its expected route, and `m4_turns_table` prints the seen routes one by one, so a different one would show.
  - [x] The run record has `git_sha` equal to the T23b `<SHA>`, `git_dirty` false, the CPU and GPU models and the date.
  - [x] `docs/BENCHMARKS.md` says the wake word stage is the stub and the real one is `not run`.
  - [x] Output audio is not committed. `git ls-files` holds no `.wav`, and the runtime handed over no audio.
  - [x] `.venv/bin/python -m pytest -q` is green (the report test now covers the M4 section). 797 passed.
- **Test command:** `.venv/bin/python -m pytest -q tests/test_bench_report.py`
- **Gate:** none
- **Depends on:** T23b

## T24. README state and `THIRD_PARTY.md` audit

- **Status:** reopened for rounds 3, 4, 5, 6, 7, 8, 9, 10 and 11 ("Round 3 of T24", "Round 4 of T24", "Round 5 of T24", "Round 6 of T24", "Round 7 of T24", "Round 8 of T24", "Round 9 of T24", "Round 10 of T24" and "Round 11 of T24"). The re-check of round 11 was the last one; its class-B findings are the known limits of "Known limits of T24". Rounds 1 and 2 were done, in commits `57e98b4` (the `THIRD_PARTY.md` audit), `d123d51` (the new test) and `3d6d0f9` (the `README.md`), on 2026-11-29 on the local machine (Linux x86_64, 8 CPUs, Python 3.12.3), on top of `231c20d`. They are local commits: this child does not push. Round 2 of the review is in `7fa206f` (the licence table), `1af9e55` (the test), `b642ed9` (the trainer link), `55bd30a` (the generic table and prior art), `8f4713a` (the readiness wait), `646fbe8` (the routed share and the app) and `a91521e` (the M5 link and this record).
  - **The audit.** The sources were read from the extras of `pyproject.toml` (base, `dev`, `bench`, `train`, `pipeline` and `wake`), from `colab/m2_bench.sh`, `colab/m3_train.sh` and `colab/m4_run.sh`, and from `BACKEND_FILES` of `bench.stt` and `bench.tts` plus `BACKENDS`, `VOICES` and `BACKBONES`. Every model, voice, dataset, runtime and library they name has a row with its licence and its pinned version or revision. The `PyAV` row was already in, from F-04.
  - **`THIRD_PARTY.md`.** The openWakeWord and TFLite Runtime rows moved to *Runtimes and phonemizers*. The ONNX Runtime "Used for" cell now names sherpa-onnx (`parakeet-v3-int8`, `whisper-small-int8`), kokoro-onnx, Piper, Silero VAD and the openWakeWord ONNX path of the `wake` extra. The four GPL rows (`piper-tts`, `espeak-ng`, `phonemizer`, `espeakng-loader`) say they serve only the measurement runs (the T09 benchmark and the T23 measurement), never shipped. The audit also added the `huggingface_hub` row: `colab/m4_run.sh` imports it for `snapshot_download`; its licence is Apache-2.0, 1.33.0, read from the PyPI JSON on 2026-11-29 without downloading a model. No owner decision was added.
  - **Red, then green.** With the new `tests/test_third_party.py` and the table before the audit, `.venv/bin/python -m pytest -q tests/test_third_party.py` gave 3 failed, 2 passed: the reds were `test_openwakeword_and_tflite_are_runtimes`, `test_onnx_runtime_names_every_user` and `test_gpl_rows_serve_the_measurement_only`. The dependency and backend-id tests were green before and after, because those rows already existed. After the `THIRD_PARTY.md` change, the same command gave 5 passed.
  - **`README.md`.** The status line is `round 1, in progress`; the milestone table gives M0–M5 a state and a link each (`M1` points at the M1 scope in `docs/PLAN.md` and describes the trainer generically; `M5` points at the M5 scope in the same plan); the building blocks table describes the choices confirmed in T03 generically, with the exact names in `THIRD_PARTY.md`; the Quick start runs the venv, the tests and the CLI with `--backends stub`, and waits for the fake's readiness file before it reads it; the measured table names its run and links its page; the phone runs and the real wake word stage are `not run`. The Quick start was run once on the local machine with a 1 s synthetic 16 kHz wav and the loopback fake: rc 0, `route=local`, a reply wav written. No model ran.
  - **Round 2 of the review.** The eight findings are applied:
    - Finding 1 (`b642ed9`): the trainer link is gone from the idea and the milestone table; both say what it executed (training on synthetic voices), and the milestone points at the M1 scope in `docs/PLAN.md`.
    - Finding 2 (`55bd30a`): the building blocks table and Prior art use generic descriptions; the Prior art links and the personal account names are gone, and the exact names stay in `THIRD_PARTY.md`.
    - Finding 3 (`7fa206f`): `setuptools` (`>= 77`, the `[build-system]` requirement), `tokenizers` 0.23.3, `safetensors` 0.8.0, `protobuf` 6.33.6, `pathvalidate` 3.3.1 and `dlinfo` 2.0.0 have rows, each with its licence and the run that observed it, distinct from a pin. The versions and the dependency chain come from the F-04 record and the PyPI JSON read on 2026-11-29.
    - Finding 4 (`7fa206f`): eSpeak NG 1.52.0 is `GPL-3.0-or-later`, the licence its tag declares; the `espeakng-loader` row says it bundles espeak-ng 1.52.0, read from the wheel as `libespeak-ng.so.1.52.0`. The measurement-only restriction is unchanged.
    - Finding 5 (`8f4713a`): the Quick start removes a stale `out/server-url`, waits up to 30 s for the new one to have content and stops the fake. Run on the local machine with a 1 s synthetic wav: rc 0, `route=local`, a reply wav written; no model ran.
    - Finding 6 (`1af9e55`): the coverage tests compare the normalised first column of the expected section, the dependency test reads `[build-system].requires`, and the GPL test requires `T09`, `T23` and `never shipped`. Each of the four mutations of the review turned the new suite red alone: removing the `sherpa-onnx` row (1 failed), the `openWakeWord` row (2 failed), the `whisper-small-ct2` backend row (1 failed), and `T09` from the `piper-tts` row (1 failed). The correct tree passed 5.
    - Finding 7 (`a91521e`): the M5 row links the M5 scope in `docs/PLAN.md`; the milestone sentence no longer claims a link that was `—`; the test counts are per revision below; the numbers box says the evidence is for the measured metrics.
    - Finding 8 (`646fbe8`): the routed share is the fraction of the 179 test rows that the rule evaluated on Colab routed locally (102 of 179), and the mobile app is written `not run`.
  - **Checks per revision.** The review measured 865 tests at `737aa65` and at `57e98b4`; the five tests of `tests/test_third_party.py` arrive in `d123d51`, and `d123d51` and `3d6d0f9` hold 870. Each Round 2 commit held 870 on its own tree (`7fa206f`, `1af9e55`, `b642ed9`, `55bd30a`, `8f4713a`, `646fbe8`), with `.venv/bin/ruff check .` clean and `bash -n colab/m4_run.sh` at 0. `a91521e` ran the same three checks first: 870 passed, ruff clean, `bash -n` 0.
  - **`not run`:** the phone measurements, the real wake word stage, the mobile app and M5, as the README says.
  - **Round 3.** The four commits are `54d9e0b` (the manifest and the licence table), `d8fe7eb` (the boundary tests), `7b6bf42` (the README) and `850a8c3` (the M1 record, the M5 scope and this record), on 2026-11-30 on the local machine (Linux x86_64, 8 CPUs, Python 3.12.3).
    - Red, then green: the new `tests/test_third_party.py` on the tree of `a91521e` plus the manifest gives 2 failed, 9 passed (`test_every_installed_distribution_has_its_row_version_and_licence` and `test_every_ci_action_has_a_row`); on the tree of `d8fe7eb` it gives 11 passed, and the whole suite gives 876 passed.
    - Each mutation of R3-6, on the tree of `d8fe7eb`: M1 1 failed, 10 passed; M2 1 failed, 10 passed; M3 1 failed, 10 passed; M4 1 failed, 10 passed; M5 1 failed, 10 passed; M6 1 failed, 10 passed; M7 2 failed, 9 passed; M8 1 failed, 10 passed; M9 1 failed, 10 passed; M10 1 failed, 10 passed; M11 3 failed, 8 passed; M12 1 failed, 10 passed.
    - `.venv/bin/python -m pytest -q` gave 876 passed, `.venv/bin/ruff check .` was clean and `bash -n colab/m4_run.sh` gave 0 before each commit; the first commit gave 870.
    - The new Quick start block, run once on the local machine with a 1 s synthetic tone and the loopback fake, gave rc 0, `INFO route=local total_ms=1.174` and a reply of 26,924 B; with `out/quickstart/missing.wav` it gave rc 2 and no reply; no fake process was left, and `git status --porcelain` listed `README.md` only.
    - `not run`: every model, the CI versions (O6) and the phone runs.
  - **Round 4.** The planner fixed the round-3 review directly ("Round 4 of T24"), on 2026-11-30 on the local machine (Linux x86_64, 8 CPUs, Python 3.12.3), on top of `850a8c3`, in seven commits: `f822404` (the PyAV cell), `c2f514a` (the tests), `2796aea` (the README), `6094e9d` (the SHAs of this Status and the R3-3 count), `c9d9c5b` (this record and "Round 4 of T24"), `b7c8332` (the alias lookup and the repeated JSON keys, R4-2) and the commit `docs(plan): record the T24 round-4 alias and JSON-key fix` (this record, updated).
    - Red, then green: the `tests/test_third_party.py` of `b7c8332` on the tree of `850a8c3` gives 1 failed, 10 passed (`test_every_installed_distribution_has_its_row_version_and_licence`, on `av`: `'BSD-3-Clause' not quoted`); on the tree of `b7c8332` it gives 11 passed.
    - The 37 mutations of R4-3: with the test of `850a8c3`, the 12 of R3-6, the 2 extras of the review and C1 are red, and the other 22 of round 4 are green; with the test of `b7c8332`, all 37 are red, each on its named test. M11 now gives 4 failed, 7 passed.
    - `.venv/bin/python -m pytest -q` gave 876 passed, `.venv/bin/ruff check .` was clean and `bash -n colab/m4_run.sh` gave 0 before each of the seven commits. Round 4 adds no test function, so each of the seven commits holds 876 tests.
    - `benchmarks/results/installed.json` is byte for byte the file of `850a8c3`.
    - `not run`: every model, the CI versions (O6), the phone runs, and CI on these commits, which are not pushed.
  - **Round 5.** The planner fixed the round-4 review directly ("Round 5 of T24"), on 2026-11-30 on the local machine (Linux x86_64, 8 CPUs, Python 3.12.3), on top of `869cc6f`, in nine commits: `62d4180` (the tables), `a106955` (the workflows), `d60e200` (the pins, URLs and download calls of the scripts), `837cc57` (the installs and the `pyproject.toml` tables), `5998103` (the JSON types), `edb9e25` (the wheel name and the module docstring), `8a18bc5` (R5-0, R4-1 and this record), `11e187a` (the accepted script forms, anchored on both sides) and the commit `docs(plan): record the T24 round-5 anchoring fix` (this record, updated).
    - Red, then green: with the test of `869cc6f` on its tree, the nine mutations of the review and the fifteen of the planner give 11 passed each; with the test of `11e187a` on its tree, each one fails its named test (R5-2). Five of the fifteen (S5, S6, S7, P2 and F1) still gave 11 passed with the test of `edb9e25`, which `11e187a` fixed. The 37 mutations of R4-3 keep the counts of its "New test" column.
    - `.venv/bin/python -m pytest -q` gave 876 passed, `.venv/bin/ruff check .` was clean and `bash -n colab/m4_run.sh` gave 0 before each of the nine commits. Round 5 adds no test function, so each of the nine commits holds 876 tests.
    - `THIRD_PARTY.md`, `README.md` and `benchmarks/results/installed.json` are byte for byte the files of `869cc6f`.
    - `not run`: every model, the CI versions (O6), the phone runs, and CI on these commits, which are not pushed.
  - **Round 6.** The planner fixed the round-5 review directly ("Round 6 of T24"), on 2026-12-01 on the local machine (Linux x86_64, 8 CPUs, Python 3.12.3), on top of `06b64ea`, in eight commits: `4c1aeb0` (the `pip` lines), `0c4b253` (the pin of an unrecorded extra), `dd4fffe` (the wheel tags), `c3112d6` (a pipe in a heading), `11a6055` (R4-1, R5-0, the Round 5 corrections, "Round 6 of T24" and this record), `c5b9634` (the `wake` requirements read from their own list), `858315e` (the docstring of the `pip` reader) and the commit `docs(plan): record the T24 round-6 follow-up` (this record and "Round 6 of T24", updated).
    - Red, then green: the five mutations of the review that passed and the five of the planner (G1–G10 of R6-2) give 11 passed with the test of `06b64ea` on its tree, and fail their named test with the test of `858315e` on its tree. With the whole suite, G1, G3, G4, G5 and G10 give 876 passed on `06b64ea` and fail at `858315e` (R6-2).
    - The 61 mutations of R4-3 and R5-2 give the counts of their "New test" columns at `858315e`, and the runs of R6-3 give the results that its tables write.
    - The whole suite gave 876 passed, `.venv/bin/ruff check .` was clean and `bash -n colab/m4_run.sh` gave 0 before each of the eight commits: `.venv/bin/python -m pytest -q -p no:cacheprovider` before the first five, `.venv/bin/python -m pytest -q` before the last three. Round 6 adds no test function, so each of the eight commits holds 876 tests.
    - `THIRD_PARTY.md`, `README.md` and `benchmarks/results/installed.json` are byte for byte the files of `869cc6f`.
    - `not run`: every model, the CI versions (O6), the phone runs, and CI on these commits, which are not pushed.
  - **Round 7.** The planner fixed the round-6 review directly ("Round 7 of T24"), on 2026-12-01 on the local machine (Linux x86_64, 8 CPUs, Python 3.12.3), on top of `d09821a`, in five commits: `3703f67` (a requirement with an `@`), `68aa177` (the run block by its lines), `017c4a4` (the reason given for the refused `pip` lines), `db6ca08` (R5-0, R6-1, "Round 7 of T24" and this record) and the commit `docs(plan): record the T24 round-7 follow-up` (R5-0, "Round 7 of T24" and this record, updated).
    - Red, then green: D1, D2, D3 and D5 of R7-2 give 876 passed with the whole suite at `d09821a`, and 2 failed, 874 passed at `017c4a4`; D1, D2 and D3 give 2 failed, 874 passed at `3703f67` too.
    - At `017c4a4`, the 61 mutations of R4-3 and R5-2 give the counts of their "New test" columns, G1, G4, G6 and G8 the counts of R6-2, and the 139 runs of R4-3, R5-2, R6-2 and R6-3 give 125 red and 14 green (R7-2).
    - `.venv/bin/python -m pytest -q` gave 876 passed, `.venv/bin/ruff check .` was clean and `bash -n colab/m4_run.sh` gave 0 before each of the five commits. Round 7 adds no test function, so each of the five commits holds 876 tests.
    - `THIRD_PARTY.md`, `README.md` and `benchmarks/results/installed.json` are byte for byte the files of `869cc6f`.
    - `not run`: every model, the CI versions (O6), the phone runs, and CI on these commits, which are not pushed.
  - **Round 8.** The planner fixed the round-7 re-check directly ("Round 8 of T24"), on 2026-12-01 on the local machine (Linux x86_64, 8 CPUs, Python 3.12.3), on top of `fbb98b6`, in four commits: `57b3342` (a `PIP_` word), `f8cb8ef` (R5-0, "Round 8 of T24" and this record), `04c8f88` (a `setup.py` or `setup.cfg`) and the commit `docs(plan): record the T24 round-8 follow-up` (R5-0, "Round 8 of T24" and this record, updated).
    - Red, then green: E1 and E2 of R8-2 give 876 passed with the whole suite at `fbb98b6`, and 2 failed, 874 passed at `57b3342`; Bsetup and Bcfg give 876 passed at `57b3342`, and 2 failed, 874 passed at `04c8f88`.
    - At `57b3342` and at `04c8f88`, the 61 mutations of R4-3 and R5-2, G1, G4, G6 and G8, D1–D5, WFnested, PipNumpy and the 139 runs give the results of R7-2 (R8-2).
    - `.venv/bin/python -m pytest -q` gave 876 passed, `.venv/bin/ruff check .` was clean and `bash -n colab/m4_run.sh` gave 0 before each of the four commits. Round 8 adds no test function, so each of the four commits holds 876 tests.
    - `THIRD_PARTY.md`, `README.md` and `benchmarks/results/installed.json` are byte for byte the files of `869cc6f`.
    - `not run`: every model, the CI versions (O6), the phone runs, and CI on these commits, which are not pushed.
  - **Round 9.** The planner fixed the round-8 re-check directly ("Round 9 of T24"), on 2026-12-01 on the local machine (Linux x86_64, 8 CPUs, Python 3.12.3), on top of `707e60e`, in nine commits: `f7ff335` (I1 read from the environment that runs the suite), `456ffa2` (a suite case for each reading rule), `63cd20c` (R4-1, R5-0, R8-1, the Test command, "Round 9 of T24" and this record), `7135ea6` (a case for each anchor of an accepted form), `7413094` (R5-0, "Round 9 of T24" and this record, updated), `8f7b2ad` (a distribution installed from a URL), `ead197e` (a case for each comparison), `cd92a5c` (R4-1, R5-0, "Round 9 of T24" and this record, updated) and the commit `docs(plan): record the T24 round-9 decision runs` (R9-1, R9-2 and this record, updated). The last four apply the three questions that `7413094` left to the orchestrator (R9-0), on the same day and machine.
    - Tests per commit: `f7ff335` holds 877, with the new environment test; `456ffa2` and `63cd20c` hold 956, with the 78 cases and the valid-input check of `tests/test_third_party_refusals.py`; `7135ea6` and `7413094` hold 972, with 94 cases; `8f7b2ad` holds 973, with the case of a distribution installed from a URL; `ead197e`, `cd92a5c` and the commit after it hold 995, with 117 cases. Before each commit, `.venv/bin/python -m pytest -q` gave that count passed, `.venv/bin/ruff check .` was clean and `bash -n colab/m4_run.sh` gave 0.
    - Red, then green: the runs of R9-2.
    - `THIRD_PARTY.md`, `README.md`, `benchmarks/results/installed.json`, `pyproject.toml` and `.github/workflows/tests.yml` are byte for byte the files of `869cc6f`.
    - `not run`: every model, the CI versions (O6), the phone runs, and CI on these commits, which are not pushed; the new environment test has run only in the local `.venv` and in the venvs of R9-2; an extra of `pyproject.toml` other than `dev`, installed into the local `.venv`.
  - **Round 10.** The planner fixed the round-9 re-check directly ("Round 10 of T24"), on 2026-12-01 on the local machine (Linux x86_64, 8 CPUs, Python 3.12.3), on top of `5019254`, in three commits: `d39401b` (a case for each bound of an accepted form), `a449fdd` (R4-1, R9-0, R9-1, R9-2, "Round 10 of T24" and this record) and the commit `docs(plan): record the T24 round-10 follow-up` (R9-0, R9-1, "Round 10 of T24" and this record, updated).
    - Tests per commit: `d39401b`, `a449fdd` and the commit after it hold 1023, with 145 cases, 28 of them new. Before each commit, `.venv/bin/python -m pytest -q` gave 1023 passed, `.venv/bin/ruff check .` was clean and `bash -n colab/m4_run.sh` gave 0.
    - Red, then green: the runs of R10-2.
    - `THIRD_PARTY.md`, `README.md`, `benchmarks/results/installed.json`, `pyproject.toml` and `.github/workflows/tests.yml` are byte for byte the files of `869cc6f`.
    - `not run`: every model, the CI versions (O6), the phone runs, and CI on these commits, which are not pushed; the new environment test has run only in the local `.venv` and in the venvs of R9-2 and R10-2.
  - **Round 11.** The planner fixed the round-10 re-check directly ("Round 11 of T24"), on 2026-12-01 on the local machine (Linux x86_64, 8 CPUs, Python 3.12.3), on top of `49d404d`, in seven commits: `48e4ca1` (the voice ids of `colab/m4_run.sh` tied to the registry), `8e30988` (a row of its own for each downloaded file), `2c57c55` (a file name of the registries holds no folder), `bcb0078` (findings 2 and 3 and note 4), `97f4a41` (R3-1, R4-1, R5-0, "Round 11 of T24" and this record), `9b13113` (the STT file lists of `colab/m4_run.sh` tied to the registry) and the commit `docs(plan): record the T24 round-11 follow-up` (R5-0, "Round 11 of T24" and this record, updated).
    - Tests per commit: `48e4ca1` holds 1024, with the new voice test; `8e30988` holds 1040, with the new I4 test and 160 cases, 15 of them new; `2c57c55`, `bcb0078` and `97f4a41` hold 1043, with three registry cases; `9b13113` and the commit after it hold 1044, with the STT list test. Before each commit, `.venv/bin/python -m pytest -q` gave that count passed, `.venv/bin/ruff check .` was clean and `bash -n colab/m4_run.sh` gave 0, in the working tree; for `48e4ca1`, whose files the tree held together with those of `8e30988`, the three ran on a `git archive` of `49d404d` with its one file, with `-p no:cacheprovider` and `ruff --no-cache`.
    - Red, then green: the runs of R11-2.
    - `THIRD_PARTY.md`, `README.md`, `benchmarks/results/installed.json`, `pyproject.toml`, `.github/workflows/tests.yml` and `colab/` are byte for byte the files of `869cc6f`.
    - `not run`: every model, the CI versions (O6), the phone runs, and CI on these commits, which are not pushed. No file of R11-2 was downloaded: the file lists come from the Hugging Face tree API and `gh api`.
  - **Closing.** The planner fixed the three class-A findings of the round-11 re-check directly, by the closing rule of "Known limits of T24", on 2026-12-01 on the local machine (Linux x86_64, 8 CPUs, Python 3.12.3), on top of `d4130a2`, in three commits: `36b2922` (both links of a root file, in the docstrings of `_location` and `test_every_downloaded_file_has_a_row_of_its_own`), `8161c50` (the `fleurs` sentence of R11-0, and both links of a root file in I4, R4-1 and R11-0) and the commit `docs(plan): record the T24 closing rule and known limits` (the closing rule, the known limits, the re-check rule of round 11 and this record).
    - Tests per commit: each of the three holds 1044; none adds a test, and `36b2922` changes two docstrings only. Before each commit, with only that commit's changes in the tree, `.venv/bin/python -m pytest -q` gave 1044 passed, `.venv/bin/ruff check .` was clean and `bash -n colab/m4_run.sh` gave 0.
    - The two links of a root file: on the tree of `36b2922`, `_location` gives `''` for `https://huggingface.co/csukuangfj/sherpa-onnx-whisper-small` and for its `blob/8f3c18b358db4d1f2fc1eae49d75cd20989e4309/small-encoder.int8.onnx`, `'test_wavs'` for its `blob/8f3c18b358db4d1f2fc1eae49d75cd20989e4309/test_wavs/0.wav` and `None` for its `tree/8f3c18b358db4d1f2fc1eae49d75cd20989e4309`. On a `git archive` of `d4130a2`, with `PYTHONPATH` set to the `src/` of the copy, the whole suite gave 1044 passed with the Source link of the Whisper row changed to that `blob` link of `small-encoder.int8.onnx`, and 1 failed, 1043 passed with it changed to that `tree` link: `test_every_downloaded_file_has_a_row_of_its_own`, `0 rows`.
    - The boxes: each box of the Acceptance list keeps the evidence written in it and in the bullets above. None of the four class-B findings names a missing row or a false line in `README.md` or `THIRD_PARTY.md`, so no box is opened.
    - `THIRD_PARTY.md`, `README.md`, `benchmarks/results/installed.json`, `pyproject.toml`, `.github/workflows/tests.yml` and `colab/` are byte for byte the files of `869cc6f`.
    - `not run`: the runs of the four class-B findings, and CI on these commits, which are not pushed.
- **Goal:** the README claims only what ran, and every source is listed with its licence (B5).
- **Files:**
  - `README.md`:
    - a status line that is no longer "idea";
    - each milestone M0–M5 with its state (done, partial or not started) and a link to its evidence; `M1` points at the M1 scope in `docs/PLAN.md` and describes the trainer generically, and `M5` at the M5 scope there;
    - the Building blocks table with the choices confirmed in T03, described generically, with the exact names in `THIRD_PARTY.md`;
    - a Quick start: venv, tests, the CLI with `--backends stub`, after a stale readiness file is removed and the new one has content;
  - `THIRD_PARTY.md`:
    - the openWakeWord and TFLite Runtime rows move to the "Runtimes and phonemizers" section (a note from earlier children, given on 2026-11-28);
    - the "Used for" cell of the ONNX Runtime row names every user it has by then: sherpa-onnx (`parakeet-v3-int8`, `whisper-small-int8`), kokoro-onnx, Piper, Silero VAD, and the openWakeWord ONNX path of the `wake` extra;
    - the GPL rows say they serve only the measurement runs — the benchmark (T09; and T23 if the owner confirmed the T23 GPL reading) — never anything that ships (owner, 2026-11-28);
    - round 2 adds `setuptools`, `tokenizers`, `safetensors`, `protobuf`, `pathvalidate` and `dlinfo`, and marks eSpeak NG 1.52.0 as `GPL-3.0-or-later`, the version the `espeakng-loader` wheel bundles;
  - `tests/test_third_party.py` (new): every requirement in `pyproject.toml` (the `[build-system]` ones and the `wake` extra included) and every backend id in the registries has a row in `THIRD_PARTY.md`, compared by the exact first column.
- **Acceptance:**
  - [x] Every milestone has a state, and every "done" or "partial" links to a doc or a result JSON. M0 links to `docs/PLAN.md`, M2 to `docs/BENCHMARKS.md`, M3 to `docs/DECISION_MODEL.md` and `decision_v0.json`, and M4 to `docs/BENCHMARKS.md` §6 and `m4-run.json`. M1 is done in its own repository, outside this one, so its evidence is the M1 scope in `docs/PLAN.md`; M5, not started, links the M5 scope there too.
  - [x] Every measured metric in the README is also in a committed JSON of its run; everything else that did not run says `not run`, the real wake word stage and the phone runs included. The measured table of the README copies the values of `docs/BENCHMARKS.md` §2, §3 and §6 and `docs/DECISION_MODEL.md` §5, each from the JSON of its run.
  - [x] Every model, voice, dataset, runtime and library named in the code or in the docs has a row in `THIRD_PARTY.md`. The audit added the `huggingface_hub` row; round 2 added `setuptools`, `tokenizers`, `safetensors`, `protobuf`, `pathvalidate` and `dlinfo` . Round 3 replaces this boundary with R3-1 of "Round 3 of T24".
  - [x] The `THIRD_PARTY.md` changes above are in: the two rows moved to the runtimes table, the ONNX Runtime cell names every user, and the four GPL rows say measurement only, with `T09`, `T23` and `never shipped`; eSpeak NG 1.52.0 is `GPL-3.0-or-later`, and the `espeakng-loader` row names the 1.52.0 library its wheel bundles.
  - [x] `.venv/bin/python -m pytest -q` is green. 870 passed; `tests/test_third_party.py` alone passed 5.
  - [x] The Quick start removes a stale `out/server-url` and waits, with a timeout, for the new file to have content before it reads it. Run once on the local machine with a 1 s synthetic wav and the loopback fake: rc 0, `route=local`, a reply wav written; no model ran.
  - [x] The building blocks, the idea reference and Prior art use generic descriptions; no product, company, person or personal URL is left in them, and the exact names stay in `THIRD_PARTY.md`.
  - [x] The routed share is the fraction of the 179 test rows that the rule evaluated on Colab routed locally (102 of 179), and the mobile app is written `not run`.
  - [x] `tests/test_third_party.py` fails on each of the four review mutations and passes on the correct tree: the removed `sherpa-onnx`, `openWakeWord` and `whisper-small-ct2` rows and the removed `T09` reference.
  - [x] The CI run of the pushed tip is `success` for `tests (3.11)` and `tests (3.13)`. Pushed on 2026-12-01 at `1479522`; run `46682159796` on `1479522198ed666b1ec902c7044edaa2a49ffb49` is `success` for both.
- **Test command:** `.venv/bin/python -m pytest -q tests/test_third_party.py tests/test_third_party_refusals.py`
- **Gate:** none
- **Depends on:** T10, T11, T17, T23c (or T23's BLOQUEIO, written as `not run`), T27

### Round 3 of T24

Planned on 2026-11-29 and 2026-11-30 (UTC) on the local machine (Linux x86_64, 8 CPUs, Python 3.12.3), on top of `a91521e`. The review of round 2 returned CHANGES on `a91521e`, with six blocking findings and two notes. This section replans T24. The implementer applies R3-4 as written, in the order of its commits. Until step P2 of R3-4 reopens them, the T24 Status and boxes above stay the record of rounds 1 and 2.

- **Why each round found more.** Three edges were never written down, so each review drew its own:
  - **The inventory** had no definition of a source and no committed manifest to compare the table against. The table followed "named in the code or in the docs"; the reviews read "installed by a recorded run".
  - **The names rule** of AGENTS.md was applied to the lines a review cited, with no list of the names the README may keep.
  - **The facts** were checked on the cited lines only. A read of the whole README finds more. It points at an "M1 scope" and an "M5 scope" that this plan does not have, and lines 11, 54, 55, 56 and 57 state design goals as facts of today.

  The orchestrator named the first two. The third has the same cause, on the facts. So this round writes the three edges (R3-1, R3-2, R3-3) and one edit list (R3-4), and the re-check (R3-8) is against them.
- **Decisions of this round.** Each one below is recorded as "recomendado, aplicado com a autorização do dono", that is, **recommended, applied with the owner's authorization** (owner, 2026-11-29: "o que preciso decidir? só faz o recomendado aí"). The owner chose none of them.
  - R3-D1: the inventory boundary of R3-1.
  - R3-D2: the names rule of R3-2.
  - R3-D3: the licence marks of R3-1 for the NVIDIA, MPL-2.0 and none-declared rows. Each NVIDIA wheel's licence file was read and grants install and use, so these rows are not "unclear" under the rule of `THIRD_PARTY.md`, and no result changes. This is not a BLOQUEIO.
  - R3-D4: the Prior art section of the README is cut (R3-3).
- **What the planner checked, and where.** Everything below was read or run on the local machine on 2026-11-29 and 2026-11-30 (UTC). No model was downloaded, nothing ran inference, and nothing was installed in `.venv`.
  - **The T23b cell log.** The T23b hand-over, outside the repo; the orchestrator gives its path. Its sha256 is `619acda81e8fd54caeb7e7395b056a76cb14a067724b4c0afab9f41ca442eadf`, 1,079 lines. The resolver lines of `setup` are lines 51–279. The freeze is lines 327–1059, with 733 entries; line 1060 is its `[rc=0 …]`.
  - **The local `.venv`.** `.venv/bin/python -m pip list --format=freeze` printed nine entries, and `.venv/lib/python3.12/site-packages/*.dist-info/METADATA` was read for each.
  - **PyPI.** The JSON of each of the 79 distribution versions of the manifest. The PEP 658 `METADATA` of each wheel the manifest names, about 3–20 KB each.
  - **Wheel licence files**, read by HTTP range requests on the zip, without downloading the wheels: every NVIDIA wheel of the manifest, `cuda-bindings`, `kokoro-onnx`, `espeakng-loader` and `torch`. The `cuda-toolkit` wheel was downloaded whole (2,607 B) into a scratch folder, and its zip listing was read; nothing in it was run.
  - **`gh api`:** the trainer of M1 (its visibility and licence, and its README at the commit given in R3-4 P1), the `espeakng-loader` repository (MIT), `actions/checkout` and `actions/setup-python` (MIT, tag `v7`).
  - **The model card** of `Systran/faster-whisper-small` at `536b0662742c02347bc0e980a01041f333bce120`: "`--quantization float16`" and "the model weights are saved in FP16".
  - **NVIDIA's CUDA EULA page**, for the grant clause: "Install and use the SDK".
  - **Every result JSON** of `benchmarks/results/`, by a script, against each number, date, machine and `--threads 2` claim of the README.
  - **A scratch copy** of `git archive a91521e`, with every edit of R3-4 applied. It ran the whole suite (876 passed), `ruff check . --no-cache` (clean), `bash -n colab/m4_run.sh` (0) and the mutations of R3-6. The Quick start block of R3-4 ran in the repo, writing only under the ignored `out/`.

#### R3-1. The inventory boundary (R3-D1)

A source of `THIRD_PARTY.md` is exactly what I1–I6 below list. Each of I1–I5 has a test in the new `tests/test_third_party.py` (R3-4, file 4), so whether a row is missing does not depend on who reviews.

| # | In the boundary | The row it needs | Test |
|---|---|---|---|
| I1 | Every requirement of `pyproject.toml`: `[build-system].requires`, `dependencies` and every extra, `wake` included. | A row of *Models, voices and datasets*, *Runtimes and phonemizers* or *Installed dependencies*. Without backticks and in PEP 503 form, its first cell is the distribution name. The exceptions are the four `ALIASES` of the test: `torch` → `PyTorch`, `av` → `PyAV`, `onnxruntime` → `ONNX Runtime`, `silero-vad` → `Silero VAD`. | `test_every_pyproject_requirement_has_a_row` |
| I2 | Every distribution of the committed manifest `benchmarks/results/installed.json`. | The same row. Its version cell holds each version a record observed, as a whole dotted token, so `0.8.1` does not match `10.8.1`. Its Licence cell holds the `declared` string, not inside a longer token, so `BSD` does not match `BSD-3-Clause`. | `test_every_installed_distribution_has_its_row_version_and_licence`, `test_the_manifest_is_well_formed`, `test_the_manifest_holds_every_recorded_requirement`, `test_every_run_record_package_is_in_the_manifest` |
| I3 | Every backend id of `stt.BACKENDS`, `tts.VOICES` and `train.BACKBONES`. | A row of *Backend ids* whose first cell, without backticks, is the id, hyphens kept. | `test_every_backend_id_has_a_row` |
| I4 | Every pinned download. These are each `<NAME>_REPO` with its `<NAME>_REV` in `colab/*.sh`; the `KOKORO_RELEASE` tag, with the repository of its release URL; `fleurs.DATASET_REPO` with `DATASET_REVISION`; and each `model_id` of `train.BACKBONES` with its `revision`. From round 11, also each file of a `download_hf` call or a release URL of `colab/*.sh` (R11-0). | A row of *Models, voices and datasets* whose Source link holds the repository and whose version cell holds the revision or the tag. Each file of round 11 has exactly one such row of its own: for a `download_hf` file, one whose Source link is a `blob/<ref>/` link into the file's folder, or, for a file at its root, the repository itself or a `blob/<ref>/<file>` link to a file at the root; for a release file, one whose *Used for* cell holds the file name as a whole backticked span. | `test_every_pinned_download_has_a_model_row`, `test_every_downloaded_file_has_a_row_of_its_own` |
| I5 | Every `uses:` action of `.github/workflows/*.yml`. | A row of the new *CI actions* section, with the ref in backticks in its version cell. | `test_every_ci_action_has_a_row` |
| I6 | The host tools of `docs/PHONE_PROTOCOL.md`. | The existing *Host tools for the phone measurement* rows, unchanged. | none new: R3-3 does not sweep that doc |

Out of the boundary, each with its reason:

- **O1. Colab image packages that no resolver line names.** That is 660 of the 733 freeze entries, the build-wheel package and an imaging helper among them. They belong to the image, not to what the extras install. `torchaudio`, `torchvision` and `torchao` are not in the freeze at all, because `setup` uninstalls them before it (F-01).
- **O2. The closure of the `wake` extra.** No run installed it (D2). Its direct requirement `openwakeword` is in by I1, and the `TFLite Runtime` row stays.
- **O3. The installs of T08b, T09b and T16b.** `.[bench]` and `.[train]` are subsets of the T23b `.[bench,train,pipeline]`. The packages of their committed run records are tied to the manifest by `test_every_run_record_package_is_in_the_manifest`. All of them match the T23b versions; the planner checked each.
- **O4. Components bundled inside a wheel, beyond what its metadata declares.** The exception is the closed list the table already records: FFmpeg, x264 and x265 inside PyAV; espeak-ng 1.52.0 inside `espeakng-loader`; ONNX Runtime 1.28.2 inside `sherpa-onnx-core`; and the compound expression of the `torch` wheel. Round 3 opens no other wheel for bundles. The licence files read for R3-D3 are the fallback of the licence rule below, not a bundle audit.
- **O5. The machine.** This is the OS and the commands the scripts call (`bash`, `curl`, `git`, `sha256sum`, `nvidia-smi`, `lscpu`), the Colab runtime and its NVIDIA driver, and the CI runner image. Each run record names its machine (principle 3). CPython has its row.
- **O6. The versions that CI installs.** CI installs `.[dev]` with the newest `pip`, and no run recorded those versions. I2 holds the versions that the local `.venv` recorded.

**The manifest.** It is `benchmarks/results/installed.json` (R3-4, file 1): 80 entries, 16,522 B, sha256 `2d054abc6793399eb7d1efc914e6308b82220e55dd09fb9c958c2e0266e09ff6`. Each entry has `name` (PEP 503), `version`, `record`, `wheel` and `declared`.

- **Record `t23b`, 72 entries.** It holds the 71 distributions that the `Collecting` and `Requirement already satisfied:` lines of the log name between line 51 (`+ bash colab/m4_run.sh setup …`) and line 279 (`Successfully installed …`), minus `hybrid-voice-kit`. It also holds `pip`, the installer that the Quick start, CI and the Colab scripts call. Each version is the one the freeze gives.
- **Record `local-dev`, 8 entries.** These are the freeze of the local `.venv`, minus `hybrid-voice-kit`: `iniconfig` 2.3.1, `numpy` 2.5.5, `packaging` 26.4, `pip` 24.0, `pluggy` 1.7.0, `pygments` 2.21.0, `pytest` 9.2.0 and `ruff` 0.17.6.
- **`wheel`.** For `t23b`, this is the file named by the log's `Downloading` line for that distribution. When the log reports the distribution as already satisfied, it is the PyPI wheel of that version for CPython 3.13 on manylinux x86_64, else the `abi3` one, else `py3-none-any`. For `local-dev` it is `null`, because the metadata is the installed `METADATA`.
- **`declared`, the licence rule.** It is the wheel metadata's `License-Expression`. Without one, it is `License`, when that field is one line of at most 80 characters. Without that, it is the last segment of each `License ::` classifier, joined by `; `. Otherwise it is `null`. When the value is `null` or a proprietary reference, the row also names the licence file the wheel carries. Without such a file, it names the repository licence, with the date it was read.

The reviewer can re-derive the names and versions of `t23b` from the log with this snippet. It prints 71 lines, the same lines in the same order as the `t23b` entries of the manifest without `pip` (the planner ran it on 2026-11-30). `newline=""` keeps the carriage returns of the progress bars inside their lines, so the indexes stay the line numbers of the log:

```python
import re, sys
norm = lambda name: re.sub(r"[-_.]+", "-", name).lower()
log = open(sys.argv[1], encoding="utf-8", newline="").read().split("\n")
names = {norm(m.group(1)) for line in log[50:279]
         if (m := re.match(r"(?:Collecting|Requirement already satisfied:) ([A-Za-z0-9._-]+)", line))}
freeze = {norm(name): version for name, version in (line.split("==", 1) for line in log[326:1059])}
for name in sorted(names - {"hybrid-voice-kit"}):
    print(f"{name}=={freeze[name]}")
```

**The marks (R3-D3).** The *Commercial use* cell follows the `declared` string, by this closed table:

| `declared` | Mark |
|---|---|
| `MIT`, `MIT License`, `BSD`, `BSD License`, `BSD-2-Clause`, `BSD-3-Clause`, `3-Clause BSD License`, `Apache-2.0`, `Apache 2.0`, `Apache 2.0 License`, `Apache Software License`, `Apache licensed, as found in the LICENSE file`, `ISC License`, `PSF-2.0`, `Apache-2.0 OR BSD-2-Clause`, `Apache-2.0 AND CNRI-Python`, `BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0`, and the `torch` expression | ✅ |
| `MPL-2.0`, `MPL-2.0 AND MIT` (`certifi`, `tqdm`) | ⚠️ weak copyleft (MPL-2.0, file by file); used unmodified on Colab only, never shipped |
| `GPL-3.0-or-later`, `GNU General Public License v3 or later (GPLv3+)` | the existing GPL rows, unchanged: `⚠️ copyleft…`, ending with the restriction that `GPL_RESTRICTION` of the test pins |
| `LicenseRef-NVIDIA-Proprietary`, `LicenseRef-NVIDIA-SOFTWARE-LICENSE`, `NVIDIA Proprietary Software` | ✅ the wheel's licence file grants install and use; Colab GPU runtime only, never redistributed or shipped |
| `null`: `cuda-toolkit` | ✅ no code of its own: it only requires the NVIDIA libraries of the rows below. Its wheel holds only `METADATA`, `WHEEL` and `RECORD`. |
| `null`: `kokoro-onnx`, `espeakng-loader` | their existing marks. The `kokoro-onnx` wheel's `LICENSE` is the MIT text. The `espeakng-loader` wheel has no licence file, and its repository is MIT. |

The NVIDIA licence files, as read in their wheels:

- **The same 59,200-character `License.txt`.** This is NVIDIA's End User License Agreement, whose chapter 2 is the "CUDA Toolkit Supplement". It is in `nvidia-cublas`, `nvidia-cuda-cccl`, `nvidia-cuda-cupti`, `nvidia-cuda-nvrtc`, `nvidia-cuda-runtime`, `nvidia-cufft`, `nvidia-cufile`, `nvidia-cusolver`, `nvidia-cusparse`, `nvidia-nvjitlink` and `nvidia-nvshmem-cu13`. Its §1.1.1 grants "Install and use the SDK".
- **The "License Agreement for NVIDIA Software Development Kits".** It is in `nvidia-cudnn-cu13` (`License.txt`) and in `nvidia-cusparselt-cu13` (`nvidia/cusparselt/LICENSE.txt`), and it grants "(i) Install and use the SDK".
- **The NVIDIA Software License of CUDA Python.** It is in `cuda-bindings` (`LICENSE`), and it grants "(a) install and use the SOFTWARE".
- **Open texts.** `nvidia-nccl-cu13` carries the BSD-3-Clause text, and `nvidia-nvtx` the Apache-2.0 text, although both declare `LicenseRef-NVIDIA-Proprietary`.

#### R3-2. The names rule (R3-D2)

AGENTS.md says: "Nenhum nome de empresa, produto, cliente, pessoa, e-mail ou caminho de máquina em código, docs ou commits. Exemplos só genéricos."

Two sentences of the same file require names:

- "Só fontes com licença comercial, e cada uma vai no THIRD_PARTY.md". A source that is listed is named.
- "Número só junto com a execução que o gerou (comando, data, máquina)". A number names its machine.

AGENTS.md itself also names Python, Colab, GitHub and Apache 2.0. The reading applied here: the two specific sentences win over the general ban, for exactly the names they need and only where they need them. For every other name, the ban holds.

**Allowed in `README.md`.** This list is closed: after R3-4, the README holds no other proper name.

- **N1. The project's own names:** `hybrid-voice-kit`, its module, files, scripts, extras (`dev`, `bench`, `train`, `pipeline`), flags, intent ids and routes, and `modelo-de-teste`.
- **N2. The backend ids of the registries:** `parakeet-v3-int8`, `whisper-small-ct2`, `whisper-small-int8`, `kokoro-pt-pf_dora` and `piper-pt-cadu`, the ones the README uses. They are the repo's identifiers, the values that `--stt` and `--tts` take. The sources behind them are named in `THIRD_PARTY.md`.
- **N3. The dataset a number was measured on:** FLEURS `pt_br`. A number names its run, and its CC BY 4.0 licence requires attribution.
- **N4. The distributions a README command installs,** named in that command or in the sentence that says what it installs: `numpy`, `pytest` and `ruff`, plus `python3` and `pip` as commands.
- **N5. The run machine, as its run record writes it:** Colab, Tesla T4, and Python with its version.
- **N6. Licence identifiers:** Apache 2.0 and Apache-2.0, MIT, GPL, CC BY 4.0, non-commercial.
- **N7. Generic technical terms and open formats:** pt-BR and Brazilian Portuguese, WER, CPU, GPU, LLM, API, JSON, CLI, ASR, int8, FP16, wav, p50 and p95, and the `mermaid` fence of the diagram.

**Not allowed in `README.md`.** Any other name of a company, product, service, operating system, person, account, repository, e-mail or machine path. A source the README needs is described by its role, and its name is in `THIRD_PARTY.md`. R3-3 lists each such name that round 3 removes, by line, without writing it here.

**Other docs** (`docs/*.md`, `THIRD_PARTY.md`). Besides N1–N7, they may name:

- any source that has a row in `THIRD_PARTY.md`;
- the platforms those rows target, which the phone protocol needs to be followed;
- the hosts of a source link (PyPI, Hugging Face, GitHub);
- the name of a licence, as its own text names it (for example the NVIDIA licences of R3-1).

They name nothing else of the banned kinds. Round 3 sweeps only `README.md`, and the text it adds to `THIRD_PARTY.md` and `docs/PLAN.md` follows this rule. The other docs and the code go to T25 (B6), which applies this same rule. Known there, and outside round 3:

- the vendor of the API, in "…-compatible", in `src/hybrid_voice_kit/pipeline/llm.py` (2), the CLI help of `__main__.py` (1), `tests/fake_llm.py` (1) and `tests/test_llm.py` (1);
- B3 and B4 of the definition of done in this plan, which name a decision-model idea and the same API vendor.

#### R3-3. The README sweep

Every line of `README.md` at `a91521e` was read against R3-2 and against the facts. "keep" means the line stays byte for byte. "change" refers to R3-4, file 3.

| Lines | Verdict | Why |
|---|---|---|
| 1–2 | keep | the title (N1) |
| 3–7 | change | "`partial` on the phones" reads as a partial phone run, and "the loop runs" says nothing about where. The new text: `partial` because the phones are `not run`, and the loop ran on Colab (T23b). |
| 8–10 | keep | the tagline names nothing. "open source": `LICENSE` is Apache 2.0. |
| 11 | change | It states the phone as doing the work today (finding 3). The new text states the design and the round-1 state. |
| 12–14 | keep | layout |
| 15 | change | It names two vendors of hosted voice APIs (R3-2). Now generic; the claim is a conditional, true by its own terms. |
| 16 | keep | layout |
| 17 | change | It names a brand of voice assistant (R3-2). Now generic. |
| 18–21 | keep | the pattern, as design |
| 22 | change | finding 4 |
| 23–42 | keep | the heading and the diagram, which are design and name nothing (N7 for the fence) |
| 43–46, 48 | keep | the design list of "The idea". The intents of line 46 are the closed list of `docs/DECISION_MODEL.md` §1. |
| 47 | change | It names the API vendor (finding 3). Now "a chat-completions API", the path that `llm.py` calls. |
| 49 | keep | layout |
| 50 | change | It names a decision-model idea, and its pointer to Prior art goes with R3-D4. Now it states the round-1 head: `head.npz` holds `weights` 896 × 5 and `bias` 5, a linear head (`docs/DECISION_MODEL.md` §3). |
| 51–53 | keep | layout |
| 54 | change | It names a board computer and the two mobile operating systems (R3-2). It also states a phone run that is `not run` (finding 3). |
| 55 | change | "the server" is not in the repo: the repo holds `llm.py` and the loopback fake. No phone layer exists to be "checked against it by tests". The line names a model format by product. |
| 56 | change | "Wake word … tested in Brazilian Portuguese": in this repo the wake word stage is the stub (D2). The new text says what was measured in pt-BR. |
| 57 | change | "Audio stays on the phone" was stated as a fact of today. The new text states it as design, with the measured local turn: `docs/BENCHMARKS.md` §6, turn 1, `local` 5 of 5. |
| 58 | change | "Every model ships with…": no model ships. The new text is principle 3 and the limits sections (`docs/BENCHMARKS.md` §7, `docs/DECISION_MODEL.md` §7). |
| 59–67 | keep | Line 67 matches D2: the pre-trained weights are CC BY-NC-SA 4.0. |
| 68 | change | "the same inference runtime as speech to text" is not exact. The VAD runs through `onnxruntime` 1.32.0 (`load_silero_vad(onnx=True)`, `src/hybrid_voice_kit/pipeline/wake_vad.py:220`). sherpa-onnx carries its own ONNX Runtime 1.28.2, and `whisper-small-ct2` runs on CTranslate2. |
| 69 | change | finding 5 |
| 70 | keep | frozen, 0.5B, linear head, Apache-2.0 backbone (the Qwen row) |
| 71 | change | finding 5 |
| 72–73 | keep | the reference ASR runs on the GPU in the score phase. The sample is 200 utterances of a CC BY 4.0 test split. |
| 74 | change | The vague "same inference runtime" is now the Apache-2.0 runtime of two STT ids, which `docs/PHONE_PROTOCOL.md` §3.1 builds. |
| 75 | keep | `llm.py` and `tests/fake_llm.py` |
| 76–81 | keep | M0 |
| 82 | change | finding 4 |
| 83–85 | keep | The dates equal the `utc` of the run records: STT and TTS 2026-11-29, decision 2026-11-28, M4 2026-11-29. |
| 86 | change | It linked a "M5 scope" that did not exist. Now `docs/PLAN.md#m5-scope` (R3-4, P1). |
| 87–95 | keep | layout and the intro of the table |
| 96–105 | keep | Each value equals its JSON: 0.049753, 0.059404, 0.066695 (`summary.wer`, n 200); 0.019658 (`score.wer`, n 100); 0.745421 s (`synth.time_to_first_audio_s`); 0.8101, 102 of 179, 0.9216 (`test.accuracy`, `routing.kept`, `routing.precision`); 485.678 / 961.707 and 1619.183 / 2409.827 (`stages`). |
| 106–113 | keep | Every STT, TTS synth and M4 command holds `--threads 2`, and every record has `gpu` Tesla T4. |
| 114–115 | change | `.[dev]` also installs what `pytest` requires (I2). |
| 116–123 | keep | the commands |
| 124–149 | change | finding 7 |
| 150–157 | keep | The stub run prints `INFO stage=<name> ms=<float>` lines and a final `INFO route=local total_ms=<float>` (run on 2026-11-29 and 2026-11-30). The three scripts exist. |
| 158–161 | change | It names two engines (finding 3), and it read as if only three candidates had no phone run. The new text: every phone row is `not run`, with the paths of `docs/PHONE_PROTOCOL.md` §3.3. |
| 162–170 | keep | D2, the app, M5 and the first open question |
| 171 | change | It names a mobile operating system (R3-2). |
| 172–176 | keep | true, and they name nothing |
| 177–190 | delete | R3-D4. The Prior art claims cannot carry a source without names that R3-2 forbids, so they go. The pointer of line 50 goes with them. |
| 191–193 | keep | the licence |

Of the 193 lines, 23 entries change or delete, and the rest stay.

#### R3-4. Edit list

**Commits.** Four commits, in this order, each one `tipo(escopo): resumo` with the why. Add each file by name. `git log -1 --format=%B | grep -ciE 'co-authored'` must print 0. Before each commit, run `.venv/bin/python -m pytest -q`, `.venv/bin/ruff check .` and `bash -n colab/m4_run.sh`, and see them green.

1. `docs(third-party): list every installed source and its declared licence`: files 1 and 2. The old test still passes on this tree: 870.
2. `test(third-party): check the table against the manifest, the downloads and CI`: file 4. Red first: with file 4 on the tree of `a91521e` plus file 1, `tests/test_third_party.py` gives 2 failed, 9 passed. The two are `test_every_installed_distribution_has_its_row_version_and_licence` and `test_every_ci_action_has_a_row`. On the tree of commit 1 it gives 11 passed, and the whole suite gives 876.
3. `docs(readme): state the round-1 state and name only what the rule allows`: file 3.
4. `docs(plan): add the M1 record and the M5 scope, and record T24 round 3`: file 5.

**File 1, `benchmarks/results/installed.json`** (new). Write this content byte for byte, with a final newline. Its sha256 must be `2d054abc6793399eb7d1efc914e6308b82220e55dd09fb9c958c2e0266e09ff6`.

```json
{
  "records": {
    "t23b": "The T23b cell log (sha256 619acda81e8fd54caeb7e7395b056a76cb14a067724b4c0afab9f41ca442eadf, kept outside the repo): every distribution named by a `Collecting` or `Requirement already satisfied:` line of `bash colab/m4_run.sh setup` (log lines 51-279), plus `pip`, with the version of `python -m pip list --format=freeze` (log lines 327-1059); Colab, Tesla T4, CPython 3.13.16, Linux x86_64, git 5df8b37b752fd1e15b5a9256b9e221edd2c88089, 2026-11-29.",
    "local-dev": "`.venv/bin/python -m pip list --format=freeze` of the local `.venv`, installed with `pip install -e '.[dev]'`; local machine, CPython 3.12.3, Linux x86_64, 2026-11-29."
  },
  "rule": "declared = License-Expression of the wheel metadata; else License when it is one line of at most 80 characters; else the License :: classifiers, last segment, joined by \"; \"; else null. The metadata is the PEP 658 file of `wheel` on PyPI, or the installed METADATA for `local-dev`.",
  "distributions": [
    {
      "name": "annotated-doc",
      "version": "0.0.5",
      "record": "t23b",
      "wheel": "annotated_doc-0.0.5-py3-none-any.whl",
      "declared": "MIT"
    },
    {
      "name": "anyio",
      "version": "4.16.0",
      "record": "t23b",
      "wheel": "anyio-4.16.0-py3-none-any.whl",
      "declared": "MIT"
    },
    {
      "name": "attrs",
      "version": "26.1.0",
      "record": "t23b",
      "wheel": "attrs-26.1.0-py3-none-any.whl",
      "declared": "MIT"
    },
    {
      "name": "av",
      "version": "19.0.2",
      "record": "t23b",
      "wheel": "av-19.0.2-cp312-abi3-manylinux_2_28_x86_64.whl",
      "declared": "BSD-3-Clause"
    },
    {
      "name": "certifi",
      "version": "2026.10.23",
      "record": "t23b",
      "wheel": "certifi-2026.10.23-py3-none-any.whl",
      "declared": "MPL-2.0"
    },
    {
      "name": "click",
      "version": "8.5.0",
      "record": "t23b",
      "wheel": "click-8.5.0-py3-none-any.whl",
      "declared": "BSD-3-Clause"
    },
    {
      "name": "cloudpickle",
      "version": "3.1.2",
      "record": "t23b",
      "wheel": "cloudpickle-3.1.2-py3-none-any.whl",
      "declared": "BSD-3-Clause"
    },
    {
      "name": "ctranslate2",
      "version": "4.9.1",
      "record": "t23b",
      "wheel": "ctranslate2-4.9.1-cp313-cp313-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
      "declared": "MIT"
    },
    {
      "name": "cuda-bindings",
      "version": "13.0.3",
      "record": "t23b",
      "wheel": "cuda_bindings-13.0.3-cp313-cp313-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl",
      "declared": "LicenseRef-NVIDIA-SOFTWARE-LICENSE"
    },
    {
      "name": "cuda-pathfinder",
      "version": "1.8.5",
      "record": "t23b",
      "wheel": "cuda_pathfinder-1.8.5-py3-none-any.whl",
      "declared": "Apache-2.0"
    },
    {
      "name": "cuda-toolkit",
      "version": "13.2.2",
      "record": "t23b",
      "wheel": "cuda_toolkit-13.2.2-py2.py3-none-any.whl",
      "declared": null
    },
    {
      "name": "dlinfo",
      "version": "2.0.0",
      "record": "t23b",
      "wheel": "dlinfo-2.0.0-py3-none-any.whl",
      "declared": "MIT"
    },
    {
      "name": "espeakng-loader",
      "version": "0.2.4",
      "record": "t23b",
      "wheel": "espeakng_loader-0.2.4-py3-none-manylinux_2_17_x86_64.manylinux2014_x86_64.whl",
      "declared": null
    },
    {
      "name": "faster-whisper",
      "version": "1.2.1",
      "record": "t23b",
      "wheel": "faster_whisper-1.2.1-py3-none-any.whl",
      "declared": "MIT"
    },
    {
      "name": "filelock",
      "version": "4.2.7",
      "record": "t23b",
      "wheel": "filelock-4.2.7-py3-none-any.whl",
      "declared": "MIT"
    },
    {
      "name": "flatbuffers",
      "version": "25.12.19",
      "record": "t23b",
      "wheel": "flatbuffers-25.12.19-py2.py3-none-any.whl",
      "declared": "Apache 2.0"
    },
    {
      "name": "fsspec",
      "version": "2025.12.0",
      "record": "t23b",
      "wheel": "fsspec-2025.12.0-py3-none-any.whl",
      "declared": "BSD-3-Clause"
    },
    {
      "name": "h11",
      "version": "0.16.0",
      "record": "t23b",
      "wheel": "h11-0.16.0-py3-none-any.whl",
      "declared": "MIT"
    },
    {
      "name": "hf-xet",
      "version": "1.8.0",
      "record": "t23b",
      "wheel": "hf_xet-1.8.0-cp38-abi3-manylinux2014_x86_64.manylinux_2_17_x86_64.whl",
      "declared": "Apache-2.0"
    },
    {
      "name": "httpcore",
      "version": "1.0.9",
      "record": "t23b",
      "wheel": "httpcore-1.0.9-py3-none-any.whl",
      "declared": "BSD-3-Clause"
    },
    {
      "name": "httpx",
      "version": "0.28.1",
      "record": "t23b",
      "wheel": "httpx-0.28.1-py3-none-any.whl",
      "declared": "BSD-3-Clause"
    },
    {
      "name": "huggingface-hub",
      "version": "1.33.0",
      "record": "t23b",
      "wheel": "huggingface_hub-1.33.0-py3-none-any.whl",
      "declared": "Apache-2.0"
    },
    {
      "name": "idna",
      "version": "3.20",
      "record": "t23b",
      "wheel": "idna-3.20-py3-none-any.whl",
      "declared": "BSD-3-Clause"
    },
    {
      "name": "iniconfig",
      "version": "2.3.1",
      "record": "local-dev",
      "wheel": null,
      "declared": "MIT"
    },
    {
      "name": "jinja2",
      "version": "3.1.6",
      "record": "t23b",
      "wheel": "jinja2-3.1.6-py3-none-any.whl",
      "declared": "BSD License"
    },
    {
      "name": "joblib",
      "version": "1.6.0",
      "record": "t23b",
      "wheel": "joblib-1.6.0-py3-none-any.whl",
      "declared": "BSD-3-Clause"
    },
    {
      "name": "kokoro-onnx",
      "version": "0.6.1",
      "record": "t23b",
      "wheel": "kokoro_onnx-0.6.1-py3-none-any.whl",
      "declared": null
    },
    {
      "name": "markdown-it-py",
      "version": "4.2.0",
      "record": "t23b",
      "wheel": "markdown_it_py-4.2.0-py3-none-any.whl",
      "declared": "MIT License"
    },
    {
      "name": "markupsafe",
      "version": "3.0.4",
      "record": "t23b",
      "wheel": "markupsafe-3.0.4-cp313-cp313-manylinux2014_x86_64.manylinux_2_17_x86_64.manylinux_2_28_x86_64.whl",
      "declared": "BSD-3-Clause"
    },
    {
      "name": "mdurl",
      "version": "0.1.2",
      "record": "t23b",
      "wheel": "mdurl-0.1.2-py3-none-any.whl",
      "declared": "MIT License"
    },
    {
      "name": "mpmath",
      "version": "1.3.0",
      "record": "t23b",
      "wheel": "mpmath-1.3.0-py3-none-any.whl",
      "declared": "BSD"
    },
    {
      "name": "networkx",
      "version": "3.7",
      "record": "t23b",
      "wheel": "networkx-3.7-py3-none-any.whl",
      "declared": "BSD-3-Clause"
    },
    {
      "name": "numpy",
      "version": "2.5.5",
      "record": "local-dev",
      "wheel": null,
      "declared": "BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0"
    },
    {
      "name": "numpy",
      "version": "2.4.6",
      "record": "t23b",
      "wheel": "numpy-2.4.6-cp313-cp313-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
      "declared": "BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0"
    },
    {
      "name": "nvidia-cublas",
      "version": "13.4.1.3",
      "record": "t23b",
      "wheel": "nvidia_cublas-13.4.1.3-py3-none-manylinux_2_27_x86_64.whl",
      "declared": "LicenseRef-NVIDIA-Proprietary"
    },
    {
      "name": "nvidia-cuda-cccl",
      "version": "13.0.85",
      "record": "t23b",
      "wheel": "nvidia_cuda_cccl-13.0.85-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl",
      "declared": "LicenseRef-NVIDIA-Proprietary"
    },
    {
      "name": "nvidia-cuda-cupti",
      "version": "13.2.86",
      "record": "t23b",
      "wheel": "nvidia_cuda_cupti-13.2.86-py3-none-manylinux_2_25_x86_64.whl",
      "declared": "LicenseRef-NVIDIA-Proprietary"
    },
    {
      "name": "nvidia-cuda-nvrtc",
      "version": "13.2.86",
      "record": "t23b",
      "wheel": "nvidia_cuda_nvrtc-13.2.86-py3-none-manylinux2010_x86_64.manylinux_2_12_x86_64.whl",
      "declared": "LicenseRef-NVIDIA-Proprietary"
    },
    {
      "name": "nvidia-cuda-runtime",
      "version": "13.2.86",
      "record": "t23b",
      "wheel": "nvidia_cuda_runtime-13.2.86-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl",
      "declared": "LicenseRef-NVIDIA-Proprietary"
    },
    {
      "name": "nvidia-cudnn-cu13",
      "version": "9.26.0.51",
      "record": "t23b",
      "wheel": "nvidia_cudnn_cu13-9.26.0.51-py3-none-manylinux_2_27_x86_64.whl",
      "declared": "LicenseRef-NVIDIA-Proprietary"
    },
    {
      "name": "nvidia-cufft",
      "version": "12.2.0.57",
      "record": "t23b",
      "wheel": "nvidia_cufft-12.2.0.57-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl",
      "declared": "LicenseRef-NVIDIA-Proprietary"
    },
    {
      "name": "nvidia-cufile",
      "version": "1.17.1.22",
      "record": "t23b",
      "wheel": "nvidia_cufile-1.17.1.22-py3-none-manylinux_2_27_x86_64.whl",
      "declared": "LicenseRef-NVIDIA-Proprietary"
    },
    {
      "name": "nvidia-cusolver",
      "version": "12.2.0.11",
      "record": "t23b",
      "wheel": "nvidia_cusolver-12.2.0.11-py3-none-manylinux_2_27_x86_64.whl",
      "declared": "LicenseRef-NVIDIA-Proprietary"
    },
    {
      "name": "nvidia-cusparse",
      "version": "12.7.10.12",
      "record": "t23b",
      "wheel": "nvidia_cusparse-12.7.10.12-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl",
      "declared": "LicenseRef-NVIDIA-Proprietary"
    },
    {
      "name": "nvidia-cusparselt-cu13",
      "version": "0.8.1",
      "record": "t23b",
      "wheel": "nvidia_cusparselt_cu13-0.8.1-py3-none-manylinux2014_x86_64.whl",
      "declared": "NVIDIA Proprietary Software"
    },
    {
      "name": "nvidia-nccl-cu13",
      "version": "2.30.7",
      "record": "t23b",
      "wheel": "nvidia_nccl_cu13-2.30.7-py3-none-manylinux_2_18_x86_64.whl",
      "declared": "LicenseRef-NVIDIA-Proprietary"
    },
    {
      "name": "nvidia-nvjitlink",
      "version": "13.4.92",
      "record": "t23b",
      "wheel": "nvidia_nvjitlink-13.4.92-py3-none-manylinux2010_x86_64.manylinux_2_12_x86_64.whl",
      "declared": "LicenseRef-NVIDIA-Proprietary"
    },
    {
      "name": "nvidia-nvshmem-cu13",
      "version": "3.7.2",
      "record": "t23b",
      "wheel": "nvidia_nvshmem_cu13-3.7.2-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl",
      "declared": "LicenseRef-NVIDIA-Proprietary"
    },
    {
      "name": "nvidia-nvtx",
      "version": "13.2.86",
      "record": "t23b",
      "wheel": "nvidia_nvtx-13.2.86-py3-none-manylinux1_x86_64.manylinux_2_5_x86_64.whl",
      "declared": "LicenseRef-NVIDIA-Proprietary"
    },
    {
      "name": "onnxruntime",
      "version": "1.32.0",
      "record": "t23b",
      "wheel": "onnxruntime-1.32.0-cp313-cp313-manylinux_2_28_x86_64.whl",
      "declared": "MIT License"
    },
    {
      "name": "packaging",
      "version": "26.4",
      "record": "local-dev",
      "wheel": null,
      "declared": "Apache-2.0 OR BSD-2-Clause"
    },
    {
      "name": "packaging",
      "version": "26.3",
      "record": "t23b",
      "wheel": "packaging-26.3-py3-none-any.whl",
      "declared": "Apache-2.0 OR BSD-2-Clause"
    },
    {
      "name": "pathvalidate",
      "version": "3.3.1",
      "record": "t23b",
      "wheel": "pathvalidate-3.3.1-py3-none-any.whl",
      "declared": "MIT License"
    },
    {
      "name": "phonemizer",
      "version": "3.6.0",
      "record": "t23b",
      "wheel": "phonemizer-3.6.0-py3-none-any.whl",
      "declared": "GNU General Public License v3 or later (GPLv3+)"
    },
    {
      "name": "pip",
      "version": "24.0",
      "record": "local-dev",
      "wheel": null,
      "declared": "MIT"
    },
    {
      "name": "pip",
      "version": "26.2.2",
      "record": "t23b",
      "wheel": "pip-26.2.2-py3-none-any.whl",
      "declared": "MIT"
    },
    {
      "name": "piper-tts",
      "version": "1.8.0",
      "record": "t23b",
      "wheel": "piper_tts-1.8.0-cp39-abi3-manylinux_2_17_x86_64.manylinux2014_x86_64.manylinux_2_28_x86_64.whl",
      "declared": "GPL-3.0-or-later"
    },
    {
      "name": "pluggy",
      "version": "1.7.0",
      "record": "local-dev",
      "wheel": null,
      "declared": "MIT"
    },
    {
      "name": "protobuf",
      "version": "6.33.6",
      "record": "t23b",
      "wheel": "protobuf-6.33.6-cp39-abi3-manylinux2014_x86_64.whl",
      "declared": "3-Clause BSD License"
    },
    {
      "name": "pygments",
      "version": "2.21.0",
      "record": "local-dev",
      "wheel": null,
      "declared": "BSD-2-Clause"
    },
    {
      "name": "pygments",
      "version": "2.21.0",
      "record": "t23b",
      "wheel": "pygments-2.21.0-py3-none-any.whl",
      "declared": "BSD-2-Clause"
    },
    {
      "name": "pytest",
      "version": "9.2.0",
      "record": "local-dev",
      "wheel": null,
      "declared": "MIT"
    },
    {
      "name": "pyyaml",
      "version": "6.0.3",
      "record": "t23b",
      "wheel": "pyyaml-6.0.3-cp313-cp313-manylinux2014_x86_64.manylinux_2_17_x86_64.manylinux_2_28_x86_64.whl",
      "declared": "MIT"
    },
    {
      "name": "regex",
      "version": "2025.11.3",
      "record": "t23b",
      "wheel": "regex-2025.11.3-cp313-cp313-manylinux2014_x86_64.manylinux_2_17_x86_64.manylinux_2_28_x86_64.whl",
      "declared": "Apache-2.0 AND CNRI-Python"
    },
    {
      "name": "rich",
      "version": "13.9.4",
      "record": "t23b",
      "wheel": "rich-13.9.4-py3-none-any.whl",
      "declared": "MIT"
    },
    {
      "name": "ruff",
      "version": "0.17.6",
      "record": "local-dev",
      "wheel": null,
      "declared": "MIT"
    },
    {
      "name": "safetensors",
      "version": "0.8.0",
      "record": "t23b",
      "wheel": "safetensors-0.8.0-cp310-abi3-manylinux_2_17_x86_64.manylinux2014_x86_64.whl",
      "declared": "Apache Software License"
    },
    {
      "name": "setuptools",
      "version": "80.10.2",
      "record": "t23b",
      "wheel": "setuptools-80.10.2-py3-none-any.whl",
      "declared": "MIT"
    },
    {
      "name": "shellingham",
      "version": "1.5.4",
      "record": "t23b",
      "wheel": "shellingham-1.5.4-py2.py3-none-any.whl",
      "declared": "ISC License"
    },
    {
      "name": "sherpa-onnx",
      "version": "2.0.3",
      "record": "t23b",
      "wheel": "sherpa_onnx-2.0.3-cp313-cp313-manylinux2014_x86_64.manylinux_2_17_x86_64.whl",
      "declared": "Apache licensed, as found in the LICENSE file"
    },
    {
      "name": "sherpa-onnx-core",
      "version": "2.0.3",
      "record": "t23b",
      "wheel": "sherpa_onnx_core-2.0.3-py3-none-manylinux2014_x86_64.whl",
      "declared": "Apache-2.0"
    },
    {
      "name": "silero-vad",
      "version": "6.3",
      "record": "t23b",
      "wheel": "silero_vad-6.3-py3-none-any.whl",
      "declared": "MIT License"
    },
    {
      "name": "sympy",
      "version": "1.14.0",
      "record": "t23b",
      "wheel": "sympy-1.14.0-py3-none-any.whl",
      "declared": "BSD"
    },
    {
      "name": "tokenizers",
      "version": "0.23.3",
      "record": "t23b",
      "wheel": "tokenizers-0.23.3-cp310-abi3-manylinux_2_17_x86_64.manylinux2014_x86_64.whl",
      "declared": "Apache Software License"
    },
    {
      "name": "torch",
      "version": "2.15.0",
      "record": "t23b",
      "wheel": "torch-2.15.0-cp313-cp313-manylinux_2_28_x86_64.whl",
      "declared": "Apache-2.0 AND Apache-2.0 WITH LLVM-exception AND BSD-2-Clause AND BSD-3-Clause AND BSL-1.0 AND ISC AND MIT AND Zlib"
    },
    {
      "name": "tqdm",
      "version": "4.67.3",
      "record": "t23b",
      "wheel": "tqdm-4.67.3-py3-none-any.whl",
      "declared": "MPL-2.0 AND MIT"
    },
    {
      "name": "transformers",
      "version": "5.24.1",
      "record": "t23b",
      "wheel": "transformers-5.24.1-py3-none-any.whl",
      "declared": "Apache 2.0 License"
    },
    {
      "name": "triton",
      "version": "3.9.0",
      "record": "t23b",
      "wheel": "triton-3.9.0-cp312-abi3-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
      "declared": "MIT"
    },
    {
      "name": "typer",
      "version": "0.27.3",
      "record": "t23b",
      "wheel": "typer-0.27.3-py3-none-any.whl",
      "declared": "MIT"
    },
    {
      "name": "typing-extensions",
      "version": "4.16.0",
      "record": "t23b",
      "wheel": "typing_extensions-4.16.0-py3-none-any.whl",
      "declared": "PSF-2.0"
    }
  ]
}
```

**File 2, `THIRD_PARTY.md`.** After T1–T5, its sha256 must be `293f0b4ce9ea86953ac3a2f6463846a0424790c71c3549a3bf6e4e4918b72ee0`.

**T1.** After the paragraph that ends "No model, voice or dataset was downloaded for it either.", insert a blank line, then this paragraph:

```markdown
Round 3 of T24 fixed the boundary of this file, from metadata read on
2026-11-29. Every distribution of the committed manifest
[`benchmarks/results/installed.json`](benchmarks/results/installed.json) has a
row, with each version a record observed and the licence its wheel metadata
declares, quoted as declared. Every pinned download has a row in *Models,
voices and datasets*, and every CI action has one in *CI actions*.
`tests/test_third_party.py` checks all three. The boundary is written in
"Round 3 of T24" of [`docs/PLAN.md`](docs/PLAN.md). No model, voice or dataset
was downloaded for it.
```

**T2.** Replace these cells. A row is found by its first cell; each old cell must match exactly.

| Row | Column | Old cell | New cell |
|---|---|---|---|
| `` sherpa-onnx `` | Licence | `` Apache-2.0 `` | `` Apache-2.0 (`Apache licensed, as found in the LICENSE file` in the wheel metadata) `` |
| `` ONNX Runtime `` | Licence | `` MIT `` | `` MIT (`MIT License` in the wheel metadata) `` |
| `` transformers `` | Licence | `` Apache-2.0 `` | `` Apache-2.0 (`Apache 2.0 License` in the wheel metadata) `` |
| `` tokenizers `` | Licence | `` Apache-2.0 `` | `` Apache-2.0 (`Apache Software License` in the wheel metadata) `` |
| `` safetensors `` | Licence | `` Apache-2.0 `` | `` Apache-2.0 (`Apache Software License` in the wheel metadata) `` |
| `` protobuf `` | Licence | `` BSD-3-Clause `` | `` BSD-3-Clause (`3-Clause BSD License` in the wheel metadata) `` |
| `` PyTorch `` | Licence | `` BSD-3-Clause `` | `` BSD-3-Clause, the project `LICENSE`; the Linux x86_64 CPython 3.13 wheel declares `Apache-2.0 AND Apache-2.0 WITH LLVM-exception AND BSD-2-Clause AND BSD-3-Clause AND BSL-1.0 AND ISC AND MIT AND Zlib` `` |
| `` kokoro-onnx `` | Licence | `` MIT `` | `` MIT (the wheel's `LICENSE` file; its metadata declares none) `` |
| `` pathvalidate `` | Licence | `` MIT `` | `` MIT (`MIT License` in the wheel metadata) `` |
| `` phonemizer `` | Licence | `` GPL-3.0-or-later `` | `` GPL-3.0-or-later (`GNU General Public License v3 or later (GPLv3+)` in the wheel metadata) `` |
| `` espeakng-loader `` | Licence | `` MIT wrapper, bundling espeak-ng 1.52.0 (GPL-3.0-or-later) `` | `` MIT wrapper (the repository licence, read with `gh api` on 2026-11-29; the wheel has no licence file and its metadata declares none), bundling espeak-ng 1.52.0 (GPL-3.0-or-later) `` |
| `` numpy `` | Licence | `` BSD-3-Clause `` | `` `BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0`, as the wheel metadata declares it `` |
| `` numpy `` | Exact version or revision | `` 2.5.5 (local `.venv`) `` | `` 2.4.6 (T23b); 2.5.5 (local `.venv`) `` |
| `` setuptools `` | Exact version or revision | `` `>= 77` (build requirement of `pyproject.toml`; no version observed) `` | `` 80.10.2 (T23b, required by `torch`); the build requirement of `pyproject.toml` is `>= 77` `` |
| `` Silero VAD `` | Licence | `` MIT `` | `` MIT (`MIT License` in the wheel metadata) `` |

**T3.** After the `CPython` row of *Runtimes and phonemizers*, insert a blank line, then the first block below (the heading, the intro and the table header), then the 54 rows of the second block, in its order.

```markdown
## Installed dependencies

Every distribution of `benchmarks/results/installed.json` that has no row above:
the rest of what `pip install -e '.[bench,train,pipeline]'` installed on Colab in
T23b, and of what `pip install -e '.[dev]'` installed in the local `.venv`. The
Licence cell quotes, in backticks, what the wheel metadata declares; when that
is a proprietary reference or nothing, it also names the licence file the wheel
carries.

| What | Used for | Licence | Commercial use | Source link | Exact version or revision | Date checked |
|---|---|---|---|---|---|---|
```

```markdown
| `annotated-doc` | Required by `typer` (Colab only) | `MIT` | ✅ | https://pypi.org/project/annotated-doc/ | 0.0.5 (T23b) | 2026-11-29 |
| `anyio` | Required by `httpx` (Colab only) | `MIT` | ✅ | https://pypi.org/project/anyio/ | 4.16.0 (T23b) | 2026-11-29 |
| `attrs` | Required by `phonemizer` (Colab only) | `MIT` | ✅ | https://pypi.org/project/attrs/ | 26.1.0 (T23b) | 2026-11-29 |
| `certifi` | Required by `httpx` (Colab only) | `MPL-2.0` | ⚠️ weak copyleft (MPL-2.0, file by file); used unmodified on Colab only, never shipped | https://pypi.org/project/certifi/ | 2026.10.23 (T23b) | 2026-11-29 |
| `click` | Required by `huggingface-hub` (Colab only) | `BSD-3-Clause` | ✅ | https://pypi.org/project/click/ | 8.5.0 (T23b) | 2026-11-29 |
| `cloudpickle` | Required by `joblib` (Colab only) | `BSD-3-Clause` | ✅ | https://pypi.org/project/cloudpickle/ | 3.1.2 (T23b) | 2026-11-29 |
| `cuda-bindings` | Required by `torch` (Colab only) | `LicenseRef-NVIDIA-SOFTWARE-LICENSE`; the wheel's `LICENSE` is the NVIDIA Software License of CUDA Python | ✅ the wheel's licence file grants install and use; Colab GPU runtime only, never redistributed or shipped | https://pypi.org/project/cuda-bindings/ | 13.0.3 (T23b) | 2026-11-29 |
| `cuda-pathfinder` | Required by `cuda-bindings` (Colab only) | `Apache-2.0` | ✅ | https://pypi.org/project/cuda-pathfinder/ | 1.8.5 (T23b) | 2026-11-29 |
| `cuda-toolkit` | Required by `torch` (Colab only) | none declared; the wheel holds only `METADATA`, `WHEEL` and `RECORD` | ✅ no code of its own: it only requires the NVIDIA libraries of the rows below | https://pypi.org/project/cuda-toolkit/ | 13.2.2 (T23b) | 2026-11-29 |
| `filelock` | Required by `torch` (Colab only) | `MIT` | ✅ | https://pypi.org/project/filelock/ | 4.2.7 (T23b) | 2026-11-29 |
| `flatbuffers` | Required by `onnxruntime` (Colab only) | `Apache 2.0` | ✅ | https://pypi.org/project/flatbuffers/ | 25.12.19 (T23b) | 2026-11-29 |
| `fsspec` | Required by `torch` (Colab only) | `BSD-3-Clause` | ✅ | https://pypi.org/project/fsspec/ | 2025.12.0 (T23b) | 2026-11-29 |
| `h11` | Required by `httpcore` (Colab only) | `MIT` | ✅ | https://pypi.org/project/h11/ | 0.16.0 (T23b) | 2026-11-29 |
| `hf-xet` | Required by `huggingface-hub` (Colab only) | `Apache-2.0` | ✅ | https://pypi.org/project/hf-xet/ | 1.8.0 (T23b) | 2026-11-29 |
| `httpcore` | Required by `httpx` (Colab only) | `BSD-3-Clause` | ✅ | https://pypi.org/project/httpcore/ | 1.0.9 (T23b) | 2026-11-29 |
| `httpx` | Required by `huggingface-hub` (Colab only) | `BSD-3-Clause` | ✅ | https://pypi.org/project/httpx/ | 0.28.1 (T23b) | 2026-11-29 |
| `idna` | Required by `httpx` (Colab only) | `BSD-3-Clause` | ✅ | https://pypi.org/project/idna/ | 3.20 (T23b) | 2026-11-29 |
| `iniconfig` | Required by `pytest` (tests) | `MIT` | ✅ | https://pypi.org/project/iniconfig/ | 2.3.1 (local `.venv`) | 2026-11-29 |
| `jinja2` | Required by `torch` (Colab only) | `BSD License` | ✅ | https://pypi.org/project/jinja2/ | 3.1.6 (T23b) | 2026-11-29 |
| `joblib` | Required by `phonemizer` (Colab only) | `BSD-3-Clause` | ✅ | https://pypi.org/project/joblib/ | 1.6.0 (T23b) | 2026-11-29 |
| `markdown-it-py` | Required by `rich` (Colab only) | `MIT License` | ✅ | https://pypi.org/project/markdown-it-py/ | 4.2.0 (T23b) | 2026-11-29 |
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
| `nvidia-nvjitlink` | Required by `cuda-toolkit` (Colab only) | `LicenseRef-NVIDIA-Proprietary`; the wheel's `License.txt` is NVIDIA's End User License Agreement, with the CUDA Toolkit supplement | ✅ the wheel's licence file grants install and use; Colab GPU runtime only, never redistributed or shipped | https://pypi.org/project/nvidia-nvjitlink/ | 13.4.92 (T23b) | 2026-11-29 |
| `nvidia-nvshmem-cu13` | Required by `torch` (Colab only) | `LicenseRef-NVIDIA-Proprietary`; the wheel's `License.txt` is NVIDIA's End User License Agreement, with the CUDA Toolkit supplement | ✅ the wheel's licence file grants install and use; Colab GPU runtime only, never redistributed or shipped | https://pypi.org/project/nvidia-nvshmem-cu13/ | 3.7.2 (T23b) | 2026-11-29 |
| `nvidia-nvtx` | Required by `cuda-toolkit` (Colab only) | `LicenseRef-NVIDIA-Proprietary`; the wheel's `License.txt` is the Apache-2.0 text | ✅ the wheel's licence file grants install and use; Colab GPU runtime only, never redistributed or shipped | https://pypi.org/project/nvidia-nvtx/ | 13.2.86 (T23b) | 2026-11-29 |
| `packaging` | Required by `onnxruntime` (Colab) and by `pytest` (tests) | `Apache-2.0 OR BSD-2-Clause` | ✅ | https://pypi.org/project/packaging/ | 26.3 (T23b); 26.4 (local `.venv`) | 2026-11-29 |
| `pip` | Installer that the Quick start, CI and the Colab scripts call | `MIT` | ✅ | https://pypi.org/project/pip/ | 26.2.2 (T23b); 24.0 (local `.venv`) | 2026-11-29 |
| `pluggy` | Required by `pytest` (tests) | `MIT` | ✅ | https://pypi.org/project/pluggy/ | 1.7.0 (local `.venv`) | 2026-11-29 |
| `pygments` | Required by `rich` (Colab) and by `pytest` (tests) | `BSD-2-Clause` | ✅ | https://pypi.org/project/pygments/ | 2.21.0 (T23b); 2.21.0 (local `.venv`) | 2026-11-29 |
| `pyyaml` | Required by `ctranslate2` (Colab only) | `MIT` | ✅ | https://pypi.org/project/pyyaml/ | 6.0.3 (T23b) | 2026-11-29 |
| `regex` | Required by `transformers` (Colab only) | `Apache-2.0 AND CNRI-Python` | ✅ | https://pypi.org/project/regex/ | 2025.11.3 (T23b) | 2026-11-29 |
| `rich` | Required by `typer` (Colab only) | `MIT` | ✅ | https://pypi.org/project/rich/ | 13.9.4 (T23b) | 2026-11-29 |
| `shellingham` | Required by `typer` (Colab only) | `ISC License` | ✅ | https://pypi.org/project/shellingham/ | 1.5.4 (T23b) | 2026-11-29 |
| `sherpa-onnx-core` | Required by `sherpa-onnx` (Colab only) | `Apache-2.0` | ✅ | https://pypi.org/project/sherpa-onnx-core/ | 2.0.3 (T23b) | 2026-11-29 |
| `sympy` | Required by `torch` (Colab only) | `BSD` | ✅ | https://pypi.org/project/sympy/ | 1.14.0 (T23b) | 2026-11-29 |
| `tqdm` | Required by `faster-whisper` (Colab only) | `MPL-2.0 AND MIT` | ⚠️ weak copyleft (MPL-2.0, file by file); used unmodified on Colab only, never shipped | https://pypi.org/project/tqdm/ | 4.67.3 (T23b) | 2026-11-29 |
| `triton` | Required by `torch` (Colab only) | `MIT` | ✅ | https://pypi.org/project/triton/ | 3.9.0 (T23b) | 2026-11-29 |
| `typer` | Required by `transformers` (Colab only) | `MIT` | ✅ | https://pypi.org/project/typer/ | 0.27.3 (T23b) | 2026-11-29 |
| `typing-extensions` | Required by `torch` (Colab only) | `PSF-2.0` | ✅ | https://pypi.org/project/typing-extensions/ | 4.16.0 (T23b) | 2026-11-29 |
```

**T4.** After the `Xcode and the Apple SDKs` row of *Host tools for the phone measurement*, and before the blank line that comes before `## Notes`, insert a blank line, then:

```markdown
## CI actions

These run on the CI host for `.github/workflows/tests.yml`. They are not
dependencies of the package and are not shipped in this repository.

| What | Used for | Licence | Commercial use | Source link | Exact version or revision | Date checked |
|---|---|---|---|---|---|---|
| `actions/checkout` | Checks out the repository in `.github/workflows/tests.yml` | MIT | ✅ | https://github.com/actions/checkout | `v7`, the moving tag the workflow names; not pinned to a commit | 2026-11-29 |
| `actions/setup-python` | Installs CPython 3.11 and 3.13 in `.github/workflows/tests.yml` | MIT | ✅ | https://github.com/actions/setup-python | `v7`, the moving tag the workflow names; not pinned to a commit | 2026-11-29 |
```

**T5.** In *Notes*, insert this bullet before the bullet that starts with `- **Kokoro on the phone.**`:

```markdown
- **Colab-only licences.** The NVIDIA rows of *Installed dependencies* are
  proprietary: each wheel's licence file grants install and use, and the PyPI
  `torch` wheel installs them only on the Colab GPU runtime. Nothing here
  redistributes them, and a phone app would not carry them. `certifi` is
  MPL-2.0 and `tqdm` is MPL-2.0 and MIT, both used unmodified on Colab.
```

**File 3, `README.md`.** The line numbers are those of `README.md` at `a91521e`. Apply the edits from the bottom up, so each number still points at its line. Each edit replaces the whole of its lines with the block given; an empty block deletes them. After the edits, the sha256 must be `2e1f37a367e5a8fef3e3f53eea99dbfc8e7a49ae1d5545a6c3752f1ec1bf2436`.

**Lines 177–190.** Delete them.

**Line 171.** Replace with:

````markdown
- The audio session rules of each mobile system (always-on listening, sharing the mic with the app's own recorder).
````

**Lines 158–161.** Replace with:

````markdown
- **The phones.** No phone measured any speech to text model or voice, so every
  phone row is `not run`. [PHONE_PROTOCOL.md](docs/PHONE_PROTOCOL.md) is the
  procedure the owner follows; it gives `parakeet-v3-int8` and
  `whisper-small-int8` a path on one of the two mobile systems, and
  `whisper-small-ct2` and the four voices none in round 1 (§3.3 there).
````

**Lines 124–149.** Replace with:

````markdown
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
````

**Lines 114–115.** Replace with:

````markdown
Python 3.11 or newer, as [pyproject.toml](pyproject.toml) requires. The default
install is light: `numpy`, plus `pytest` and `ruff` for development, and the
packages that `pytest` requires ([THIRD_PARTY.md](THIRD_PARTY.md)).
````

**Line 86.** Replace with:

````markdown
| **M5** An event API shaped like a realtime speech API | not started, out of round 1 | [M5 scope](docs/PLAN.md#m5-scope) |
````

**Line 82.** Replace with:

````markdown
| **M1** Publish the pt-BR wake word trainer, in its own repository | done, outside this repository: published under Apache-2.0; it trained on synthetic voices and records no phone run | [M1 record](docs/PLAN.md#m1-record) |
````

**Line 74.** Replace with:

````markdown
| Mobile runtime | the Apache-2.0 runtime that runs `parakeet-v3-int8` and `whisper-small-int8` | the phone protocol builds it; no phone run in round 1 |
````

**Line 71.** Replace with:

````markdown
| Text to speech | four voices of two engines: two Apache-2.0 voices, and two MIT voices, one of them fine-tuned from a CC BY 4.0 voice | both engines phonemize through GPL code, and one engine's runtime is GPL: measurement runs only, never shipped |
````

**Lines 68–69.** Replace with:

````markdown
| Voice activity | an MIT model | runs on an MIT inference runtime |
| Speech to text | three candidates: two int8 exports, and one FP16 build that runs with int8 compute | two runtimes; the exact ids and their WER are in [BENCHMARKS.md](docs/BENCHMARKS.md) |
````

**Lines 54–58.** Replace with:

````markdown
- **Mobile first.** The voice side is meant to run on the phone. Round 1 measured it on a Colab CPU, and every phone run is `not run`.
- **Python first.** Training, the reference pipeline, its text-server client and every benchmark are Python. A phone layer is meant to stay thin: run exported models and match the Python reference in tests. Round 1 has no phone layer.
- **Portuguese first.** Speech to text and the voices are measured in Brazilian Portuguese, on FLEURS `pt_br`; the decision dataset and the M1 wake word trainer are Brazilian Portuguese too.
- **Cost by design.** The design keeps the audio on the device and sends only text to the server. A turn the decision model keeps never reaches the server: in the M4 run, the known-intent turn took the `local` route in 5 of 5 repetitions ([BENCHMARKS.md §6](docs/BENCHMARKS.md#6-pipeline-m4)).
- **Honest numbers.** Every number comes from the committed result JSON of its run, with its command, date and machine, and each results page states its limits ([BENCHMARKS.md §7](docs/BENCHMARKS.md#7-limits), [DECISION_MODEL.md §7](docs/DECISION_MODEL.md#7-limits)).
````

**Line 50.** Replace with:

````markdown
The decision model is a small model with a decision head that returns calibrated probabilities over typed options instead of free text. Round 1 trains a linear head on a frozen 0.5B open backbone ([DECISION_MODEL.md](docs/DECISION_MODEL.md)); a version small enough to run on a phone, for app intents, is the goal.
````

**Line 47.** Replace with:

````markdown
5. **Text LLM on the server** (the "back-end brain"): any model behind a chat-completions API. It only sees text, so it is much cheaper than audio.
````

**Line 22.** Replace with:

````markdown
M1, a separate pt-BR wake word trainer published in its own repository, trained a wake word on synthetic voices and checked its export for mobile runtimes on a Colab CPU; it records no phone run ([M1 record](docs/PLAN.md#m1-record)). This project extends the idea to the whole conversation loop.
````

**Line 17.** Replace with:

````markdown
A cheaper pattern keeps the audio on the device:
````

**Line 15.** Replace with:

````markdown
A hosted realtime voice API that bills audio in both directions charges for every second people talk. For an assistant that is always one word away, inside a normal app, that cost grows with every minute of use.
````

**Line 11.** Replace with:

````markdown
The design: the phone does the listening and the speaking, and the server only gets text. A small decision model on the phone picks what it can answer alone and what needs the big model on the server. Round 1 builds and measures that loop in Python, on a Colab machine; no phone has run it yet.
````

**Lines 3–7.** Replace with:

````markdown
> **Status: round 1, in progress.** M2 was measured on Colab and is `partial`,
> because the phones are `not run`; M3 v0 is `done`; M4 is `partial`, because
> the Python loop ran on Colab and the mobile app is out of round 1; M5 is
> `not started`. The states, the numbers and their sources are under
> [Milestones](#milestones) and [Measured so far](#measured-so-far).
````

After file 3, run the new Quick start block from the repo root. It must give rc 0, a `route=local` line and `out/quickstart/reply.wav`. Then replace `--in out/quickstart/in.wav` with `--in out/quickstart/missing.wav` in a copy of the block and run that. It must give rc 2. Afterwards, as a separate command, `ps -eo pid,comm,args | awk '$2 ~ /^python/ && /fake_llm\.py/'` must print nothing, and `git status --porcelain` must list `README.md` only: the block writes under the ignored `out/`. The planner's runs on 2026-11-29 and 2026-11-30 gave: rc 0, `INFO route=local total_ms=1.271` and a reply of 26,924 B; rc 2 for the missing input; no fake left; and no file of the block in `git status`. A silent input gives `route=stopped` and no reply, which is why the block writes a tone.

**File 4, `tests/test_third_party.py`.** Replace the whole file with this content. Its sha256 must be `68b4e3ca0dee4ae02ef8d9af76a641ab6c2873aa915ac45292469fc5953ad288`.

```python
"""The licence table covers every source inside the T24 boundary (B5).

The boundary is "Round 3 of T24" in ``docs/PLAN.md``. The table is the one
committed in ``THIRD_PARTY.md``, and the installed set is the committed manifest
``benchmarks/results/installed.json``. A requirement, a backend id, a pinned
download, a CI action or an installed distribution with no row, a row whose
version or declared licence differs from the manifest, or a loosened GPL
restriction turns one of these tests red. Names are compared exactly.
"""

import json
import re
import tomllib
from pathlib import Path

from hybrid_voice_kit.bench import fleurs, stt, tts
from hybrid_voice_kit.decision import train

ROOT = Path(__file__).resolve().parents[1]
THIRD_PARTY = ROOT / "THIRD_PARTY.md"
PYPROJECT = ROOT / "pyproject.toml"
RESULTS = ROOT / "benchmarks" / "results"
MANIFEST = RESULTS / "installed.json"
COLAB = ROOT / "colab"
WORKFLOWS = ROOT / ".github" / "workflows"

BACKEND_IDS = "Backend ids"
MODELS = "Models, voices and datasets"
RUNTIMES = "Runtimes and phonemizers"
INSTALLED = "Installed dependencies"
CI = "CI actions"
DISTRIBUTION_SECTIONS = (MODELS, RUNTIMES, INSTALLED)

ALIASES = {
    "av": "PyAV",
    "onnxruntime": "ONNX Runtime",
    "silero-vad": "Silero VAD",
    "torch": "PyTorch",
}
"""Distributions whose row is named after the project, not the distribution."""

UNRECORDED_EXTRAS = ("wake",)
"""Extras that no recorded run installed (D2); only their direct requirements count."""

RECORDS = ("local-dev", "t23b")

GPL_ROWS = ("piper-tts", "espeak-ng", "phonemizer", "espeakng-loader")
"""The rows whose licence is copyleft (owner, 2026-11-28)."""

GPL_RESTRICTION = (
    "measurement runs only (the T09 benchmark and the T23 measurement), never shipped"
)


def _distribution(name):
    """Return the PEP 503 normal form of a distribution name."""
    return re.sub(r"[-_.]+", "-", name).lower()


def _sections():
    """Return the Markdown tables of ``THIRD_PARTY.md`` as ``{heading: rows}``."""
    sections = {}
    heading = None
    for line in THIRD_PARTY.read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            heading = line[3:].strip()
            sections[heading] = []
        elif heading is not None and line.startswith("|"):
            sections[heading].append(
                [cell.strip() for cell in line.strip().strip("|").split("|")]
            )
    return sections


def _rows(sections, heading):
    """Return the data rows of one section, without its header and separator."""
    rows = sections.get(heading, [])
    return [row for row in rows[2:] if any(cell.strip("-: ") for cell in row)]


def _key(row):
    """Return the first cell of a row without its backticks."""
    return row[0].strip("`")


def _distribution_rows():
    """Return ``{key: row}`` over the sections whose rows are distributions."""
    sections = _sections()
    return {
        _key(row): row for heading in DISTRIBUTION_SECTIONS for row in _rows(sections, heading)
    }


def _row_for(name, rows):
    """Return the row of a distribution, or ``None`` when it has none."""
    alias = ALIASES.get(_distribution(name))
    if alias is not None:
        return rows.get(alias)
    matches = [row for key, row in rows.items() if _distribution(key) == _distribution(name)]
    return matches[0] if matches else None


def _package_name(requirement):
    """Return the distribution name of a PEP 508 requirement string."""
    return re.split(r"[<>=!~;\[\s]", requirement, maxsplit=1)[0]


def _pin(requirement):
    """Return the version of an ``name==version`` requirement, or ``None``."""
    match = re.fullmatch(r"[A-Za-z0-9._-]+==([0-9][0-9.]*)", requirement.strip())
    return match.group(1) if match else None


def _requirements(*, recorded_only=False):
    """Return every requirement of ``pyproject.toml``, the build ones included."""
    data = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))
    names = list(data["build-system"]["requires"])
    names.extend(data["project"]["dependencies"])
    for extra, requirements in data["project"]["optional-dependencies"].items():
        if not (recorded_only and extra in UNRECORDED_EXTRAS):
            names.extend(requirements)
    return names


def _manifest():
    """Return the distributions of the committed manifest."""
    return json.loads(MANIFEST.read_text(encoding="utf-8"))["distributions"]


def _versions(cell):
    """Return every dotted version written in a cell, each as a whole token."""
    return re.findall(r"\d+(?:\.\d+)+", cell)


def _holds(cell, text):
    """Return whether ``text`` is in ``cell`` and not part of a longer token."""
    return re.search(r"(?<![\w-])" + re.escape(text) + r"(?![\w-])", cell) is not None


def _backend_ids():
    """Return every backend id of the registries."""
    return sorted({*stt.BACKENDS, *tts.VOICES, *train.BACKBONES})


def _pinned_downloads():
    """Return the ``(repo, revision or tag)`` pairs that the scripts and registries pin."""
    pins = {(fleurs.DATASET_REPO, fleurs.DATASET_REVISION)}
    pins.update((b["model_id"], b["revision"]) for b in train.BACKBONES.values())
    for script in sorted(COLAB.glob("*.sh")):
        text = script.read_text(encoding="utf-8")
        repos = dict(re.findall(r'^([A-Z0-9_]+)_REPO="([^"]+)"$', text, re.MULTILINE))
        revisions = dict(re.findall(r'^([A-Z0-9_]+)_REV="([0-9a-f]{40})"$', text, re.MULTILINE))
        assert repos.keys() == revisions.keys(), script.name
        pins.update((repos[name], revisions[name]) for name in repos)
        releases = re.findall(r'^KOKORO_RELEASE="([^"]+)"$', text, re.MULTILINE)
        sources = set(re.findall(r"https://github\.com/([^/]+/[^/]+)/releases/download/", text))
        pins.update((source, tag) for source in sources for tag in releases)
    return sorted(pins)


def test_every_pyproject_requirement_has_a_row():
    rows = _distribution_rows()
    missing = [
        _package_name(requirement)
        for requirement in _requirements()
        if _row_for(_package_name(requirement), rows) is None
    ]
    assert missing == []


def test_every_backend_id_has_a_row():
    keys = {_key(row) for row in _rows(_sections(), BACKEND_IDS)}
    missing = [backend_id for backend_id in _backend_ids() if backend_id not in keys]
    assert missing == []


def test_openwakeword_and_tflite_are_runtimes():
    sections = _sections()
    runtime_keys = {_key(row) for row in _rows(sections, RUNTIMES)}
    model_keys = {_key(row) for row in _rows(sections, MODELS)}
    for name in ("openWakeWord", "TFLite Runtime"):
        assert name in runtime_keys
        assert name not in model_keys


def test_onnx_runtime_names_every_user():
    rows = {_key(row): row for row in _rows(_sections(), RUNTIMES)}
    used_for = rows["ONNX Runtime"][1]
    for user in (
        "sherpa-onnx",
        "parakeet-v3-int8",
        "whisper-small-int8",
        "kokoro-onnx",
        "Piper",
        "Silero VAD",
        "openWakeWord",
    ):
        assert user in used_for
    assert "`wake` extra" in used_for


def test_gpl_rows_serve_the_measurement_only():
    rows = {_key(row): row for row in _rows(_sections(), RUNTIMES)}
    for name in GPL_ROWS:
        commercial = rows[name][3]
        assert commercial.startswith("⚠️ copyleft")
        assert commercial.endswith(GPL_RESTRICTION)


def test_the_manifest_is_well_formed():
    entries = _manifest()
    assert entries == sorted(entries, key=lambda entry: (entry["name"], entry["record"]))
    assert len({(entry["name"], entry["record"]) for entry in entries}) == len(entries)
    for entry in entries:
        assert entry["name"] == _distribution(entry["name"])
        assert re.fullmatch(r"\d+(?:\.\d+)+", entry["version"])
        assert entry["record"] in RECORDS


def test_the_manifest_holds_every_recorded_requirement():
    recorded = {(entry["name"], entry["version"]) for entry in _manifest()}
    names = {name for name, _version in recorded}
    problems = []
    for requirement in _requirements(recorded_only=True):
        name = _distribution(_package_name(requirement))
        pin = _pin(requirement)
        if name not in names:
            problems.append(f"{name}: not in the manifest")
        elif pin is not None and (name, pin) not in recorded:
            problems.append(f"{name}: the pin {pin} is not the recorded version")
    assert problems == []


def test_every_installed_distribution_has_its_row_version_and_licence():
    rows = _distribution_rows()
    problems = []
    for entry in _manifest():
        row = _row_for(entry["name"], rows)
        if row is None:
            problems.append(f"{entry['name']}: no row")
            continue
        if entry["version"] not in _versions(row[5]):
            problems.append(f"{entry['name']}: {entry['version']} not in {row[5]!r}")
        if entry["declared"] is not None and not _holds(row[2], entry["declared"]):
            problems.append(f"{entry['name']}: {entry['declared']!r} not in {row[2]!r}")
    assert problems == []


def test_every_run_record_package_is_in_the_manifest():
    recorded = {(entry["name"], entry["version"]) for entry in _manifest()}
    missing = []
    for path in sorted(RESULTS.glob("*.json")):
        if path == MANIFEST:
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        for record in (data.get("run"), data.get("score_run")):
            for name, version in ((record or {}).get("packages") or {}).items():
                if (_distribution(name), version) not in recorded:
                    missing.append(f"{path.name}: {name}=={version}")
    assert missing == []


def test_every_pinned_download_has_a_model_row():
    rows = _rows(_sections(), MODELS)
    missing = [
        f"{repo}@{revision}"
        for repo, revision in _pinned_downloads()
        if not any(repo in row[4] and revision in row[5] for row in rows)
    ]
    assert missing == []


def test_every_ci_action_has_a_row():
    rows = {_key(row): row for row in _rows(_sections(), CI)}
    missing = []
    for workflow in sorted(WORKFLOWS.glob("*.yml")):
        text = workflow.read_text(encoding="utf-8")
        for action, ref in re.findall(r"^\s*-?\s*uses:\s*([\w.-]+/[\w.-]+)@(\S+)\s*$", text, re.MULTILINE):
            row = rows.get(action)
            if row is None or f"`{ref}`" not in row[5]:
                missing.append(f"{action}@{ref}")
    assert missing == []
```

**File 5, `docs/PLAN.md`.**

**P1.** At the top of the file, in *Definition of done*, after the line `- **B6. Leak sweep.** Leak sweep done by the Reviewer.` and its blank line, and before `## Gates`, insert:

```markdown
## Milestones outside round 1

### M1 record

- **What M1 is.** The idea document of `0605551` defines M1 as publishing the pt-BR wake word trainer in its own repository, under Apache 2.0, in Python. This repository does not name or link that one (AGENTS.md).
- **Published.** `gh api` on 2026-11-29 showed that repository public, with the Apache-2.0 licence.
- **What ran**, as its public README records it, read through `gh api` on 2026-11-29 at commit `51a9cc3c9371a6b4464590b4d8e436b7f12a1869`, the last commit that changed that file: one example word ran end to end on a Colab GPU runtime on 2026-11-28 (synthetic utterances of the word, the training of a small detection head, and an evaluation on synthetic voices that the training never saw), and the export for mobile runtimes was checked against the reference models on the CPU of that runtime.
- **Not run**, by the same README: a measurement with real people. It records no run on a phone.
- So the README calls M1 `done` as a published trainer that ran on synthetic voices, and makes no phone claim for it.

### M5 scope

- M5 is an event API shaped like a realtime speech API, from the idea document of `0605551`. It is out of round 1 (the top of this plan) and `not started`.
```

**P2.** In the T24 Status, at the start of its first line (not the quote here), replace `` - **Status:** done, in commits `57e98b4` (the `THIRD_PARTY.md` audit), `` with `` - **Status:** reopened for round 3 ("Round 3 of T24"). Rounds 1 and 2 were done, in commits `57e98b4` (the `THIRD_PARTY.md` audit), ``.
**P3.** In the T24 Acceptance list (not the quotes here):
- delete the sentence `` The only other numbers are the Python version of `pyproject.toml`, the wav format and the `--seconds` timeout of the Quick start, none of them a measurement. ``, with the space before it, from the second box. The README holds other numbers that are not measurements (`0.5B`, the 300 tries and the 0.1 s wait), and the box now only states that each metric can be traced;
- in the third box, replace `` ; `tests/test_third_party.py` pins the exact first-column keys of the `pyproject.toml` requirements (the `[build-system]` ones included) and the backend ids. `` with `` . Round 3 replaces this boundary with R3-1 of "Round 3 of T24". ``. The removed claim was false at `a91521e`: the test compared normalised keys.
**P4.** At the end of the T24 Status bullets, add a bullet `**Round 3.**` that records:
- the four SHAs, the date and the machine;
- the red count of commit 2 and the green count of commit 2;
- the count of each mutation of R3-6;
- the whole suite, ruff and `bash -n`;
- the two Quick start runs above;
- `not run`: every model, the CI versions (O6) and the phone runs.

Then tick the boxes of R3-7 that hold. A box that does not hold stays `[ ]`, and the implementer returns it as a BLOQUEIO.

#### R3-5. The findings of round 2, as edits

1. **The missing installed sources** (`sherpa-onnx-core`, `flatbuffers`, `hf-xet`, `iniconfig`, `packaging`, `pluggy`, `pygments`). These land in file 1 (the manifest), in file 2 T3 (their rows and the 47 other rows of the closure) and in file 4 (I2). The coverage box is reopened as R3-7 box 1. The run recorded `sherpa-onnx-core` 2.0.3, `flatbuffers` 25.12.19, `hf-xet` 1.8.0 and `packaging` 26.3 (T23b), and `iniconfig` 2.3.1, `packaging` 26.4, `pluggy` 1.7.0 and `pygments` 2.21.0 (local `.venv`).
2. **The `torch` licence.** This is file 2 T2, the `PyTorch` Licence cell: the project's `LICENSE` and the full expression of the wheel. The wheel `torch-2.15.0-cp313-cp313-manylinux_2_28_x86_64.whl` is the one the T23b log downloaded. Its `METADATA` declares `Apache-2.0 AND Apache-2.0 WITH LLVM-exception AND BSD-2-Clause AND BSD-3-Clause AND BSL-1.0 AND ISC AND MIT AND Zlib`, and its `dist-info/licenses/LICENSE` is the BSD-3-Clause text, clause 3 included.
3. **The names and the mobile claim.** In file 3, lines 15, 17, 47, 50, 54, 55, 158–161 and 171 lose their names, under R3-2. Lines 11 and 54–58 state the phone as the goal and give the round-1 state. Lines 177–190 are cut (R3-D4).
4. **The trainer.** File 3, lines 22 and 82, and file 5 P1, the M1 record. The facts are from `gh api` on 2026-11-29: the repository is public and Apache-2.0, and its README, at `51a9cc3c9371a6b4464590b4d8e436b7f12a1869`, records training on synthetic voices and a check of the export on the CPU of a Colab runtime. It records no phone run.
5. **The int8 builds and the GPL voices.** File 3, lines 69 and 71.
   - Two of the candidates are int8 exports (`encoder.int8.onnx` and the `-int8` repos). The third is stored in FP16, as its card at the pinned revision says, and it is loaded with `compute_type="int8"` (`src/hybrid_voice_kit/bench/stt.py:97`).
   - The four voices are Apache-2.0 and MIT (`THIRD_PARTY.md`, the Kokoro and Piper voice rows). The GPL parts are the phonemizer stack and the Piper runtime (the four GPL rows).
6. **The two tests that let regressions pass.** File 4.
   - `test_every_backend_id_has_a_row` compares the id with the first cell, without backticks and with its hyphens.
   - `test_gpl_rows_serve_the_measurement_only` requires that each GPL cell start with `⚠️ copyleft` and end with `GPL_RESTRICTION`, the full affirmative restriction.
   - Mutations M2 and M3 of R3-6 turn them red.
7. **The Quick start.** File 3, lines 124–149: a subshell, a trap that kills and reaps the fake without masking the CLI's status, and an audible synthetic input under `out/quickstart/`.
8. **The terms of the FLEURS texts in the result JSONs.** No change. The matches are words of the public FLEURS texts and of the hypotheses scored against them, inside committed result JSONs, which principle 1 copies unchanged. T25 reports them as benchmark text, not as leaks.

- **The evidence note of the review** (the "only other numbers" sentence). File 5 P3.

#### R3-6. Mutations

The planner ran each one on the scratch copy with every edit of R3-4, then restored it. The implementer repeats them on the tree of commit 2 and records the counts in P4. Each is applied to `THIRD_PARTY.md` or to the manifest, then `.venv/bin/python -m pytest -q tests/test_third_party.py` runs.

| # | Mutation | Result |
|---|---|---|
| M1 | delete the `sherpa-onnx-core` row | 1 failed, 10 passed |
| M2 | the `whisper-small-ct2` backend id written `whispersmallct2` | 1 failed, 10 passed |
| M3 | `measurement runs only` → `used outside measurement runs` in the `piper-tts` row | 1 failed, 10 passed |
| M4 | the `PyTorch` Licence cell back to `BSD-3-Clause` | 1 failed, 10 passed |
| M5 | `2.4.6 (T23b); ` removed from the `numpy` row | 1 failed, 10 passed |
| M6 | the `nvidia-cusparselt-cu13` version cell `10.8.1 (T23b)` | 1 failed, 10 passed |
| M7 | the `sherpa-onnx` entry removed from the manifest | 2 failed, 9 passed |
| M8 | the Piper revision changed in both Piper voice rows | 1 failed, 10 passed |
| M9 | delete the `actions/setup-python` row | 1 failed, 10 passed |
| M10 | the `mpmath` Licence cell `` `BSD-3-Clause` `` instead of `` `BSD` `` | 1 failed, 10 passed |
| M11 | the `torch` version of the manifest `2.14.1` | 3 failed, 8 passed |
| M12 | delete the `Qwen2.5-0.5B-Instruct weights` row | 1 failed, 10 passed |

The Piper revision changed in one Piper row only stays green, by design: the other row still pins the same repository at the same revision.

#### R3-7. Acceptance of round 3

These boxes hold at `850a8c3`. At the round-4 HEAD, boxes 1, 2, 3 and 4 are superseded as "What round 4 supersedes" in "Round 4 of T24" says.

- [x] The manifest is file 1, byte for byte, and every distribution in it has a row with each observed version and its declared licence (I2). `THIRD_PARTY.md` has the sha256 of file 2.
- [x] I1, I3, I4 and I5 hold, and the new `tests/test_third_party.py` passes 11. On the tree of `a91521e` plus file 1, it gives 2 failed, 9 passed.
- [x] Each mutation of R3-6 gives its count.
- [x] `README.md` has the sha256 of file 3. Every proper name in it is in N1–N7, and every changed line of R3-3 states only what its source in R3-3 says.
- [x] The Quick start block gives rc 0 and a reply wav, and rc 2 with a missing input. No fake process is left, and `git status --porcelain` lists no file the block wrote.
- [x] `docs/PLAN.md` has the M1 record and the M5 scope, and the README links reach them (`#m1-record`, `#m5-scope`).
- [x] `.venv/bin/python -m pytest -q` gives 876 passed, `.venv/bin/ruff check .` is clean and `bash -n colab/m4_run.sh` gives 0, before each of the four commits; the first commit gives 870.

#### R3-8. Re-check rule of the round 3 plan

The next review checks:

1. **The edit list.** Each item of R3-4 is applied as written: the three sha256 values, the cells of T2, and the blocks of P1–P4.
2. **The inventory.** R3-1 holds: the tests of I1–I5 pass, each mutation of R3-6 turns them red, and the manifest matches the log. The reviewer reruns the snippet of R3-1 on the T23b log, which the orchestrator gives. A `declared` value can be checked against the PEP 658 `METADATA` of its `wheel`.
3. **The names.** Every proper name of the final `README.md` is in N1–N7, and the lines that R3-4 adds to `THIRD_PARTY.md` and `docs/PLAN.md` follow the rule for other docs.
4. **The facts.** Every line of the final `README.md` against its row in R3-3. Each changed line must say only what the source named there says. A kept line is a finding only if a committed file or a recorded run contradicts it.
5. **Regressions** in the lines that round 3 changed, in any of the five files.

Outside the re-check, and not a CHANGES of round 3:

- names in the other docs and in the code (T25, as R3-2 lists);
- the history of `231c20d` and earlier, and of `3d6d0f9` (T25);
- everything O1–O6 puts out of the boundary;
- a new kind of source that I1–I6 do not list. That one goes to the orchestrator as a proposal for a new `F-xx` task, with the boundary unchanged until the orchestrator decides.

### Round 4 of T24

Fixed on 2026-11-30 (UTC) on the local machine (Linux x86_64, 8 CPUs, Python 3.12.3), on top of `850a8c3`. The review of round 3 returned CHANGES on `850a8c3`, with nine blocking findings. By the rule of the flow, round 4 is the planner's: the planner fixed it directly, with no implementer.

- **Finding 1 is not a CHANGES.** It blocked the `Author` header of the round-3 commits. That header is the noreply identity that AGENTS.md keeps ("Não mexa no `git config`: o e-mail noreply já está configurado"), the one of every commit of this repo. It matched a term that the orchestrator had put in the leak search by mistake. The orchestrator made the `Author` header an exception, so round 4 changes no identity, no `git config` and no existing commit for it.
- **Why each review found more.** Each review found new strings that a test let through, for two causes:
  - **Containment instead of equality.** The GPL test took a prefix and a suffix of the cell. The version check took the numeric part of a version. The download test took a substring of the Source link and of the version cell. The licence check took the declared string anywhere outside a longer token, the ONNX Runtime test took substrings of its cell, and `_pin` read only a numeric version. Findings 2, 3 and 4 have this cause.
  - **Readers that skip what they cannot parse.** The `uses:` regex skipped a line with a comment, so that action was never compared (finding 5), and the format test never read `wheel` (finding 6). In the same way, the shell regex skipped an assignment in another form, a `dict` kept one of two rows with the same key, and a `|` line outside its table, or inside an HTML comment, was read as a row.

  So round 4 fixes the class, not the strings: every test reads its input whole or fails, and compares the value that its name promises with `==`. R4-1 writes that promise for each test.
- **What round 4 supersedes.** The boxes of R3-7 hold at `850a8c3`. At the round-4 HEAD:
  - R3-4 file 2 and R3-7 box 1: `THIRD_PARTY.md` differs from file 2 in the PyAV Licence cell only. Its sha256 is `25ef2f8c920e637cf4333ad4140be603c409a08203f447ed706e6c20675e53d8`.
  - R3-4 file 3 and R3-7 box 4: `README.md` differs from file 3 in line 58 only. Its sha256 is `b30cdfb10b69a4f223e2d8ef78e7ed658bc46d30bc1ea160be24262e47638f7f`.
  - R3-4 file 4 and R3-7 box 2: `tests/test_third_party.py` is the file of `b7c8332`, sha256 `407d1d7f19de0fb22177ead63e0fc99a69087b66d7dd42f85b902be473e24934`. Its red, then green, is in the `Round 4` bullet of the T24 Status.
  - How a value matches, in the "row it needs" cells of R3-1 I2, I4 and I5 and in R3-5 item 6: the comparisons are those of R4-1.
  - R3-6 M11 and R3-7 box 3: M11 now gives 4 failed, 7 passed (R4-3).
  - File 1, the manifest, is unchanged: sha256 `2d054abc6793399eb7d1efc914e6308b82220e55dd09fb9c958c2e0266e09ff6`.

#### R4-1. What each test reads and compares

Ten tests read `THIRD_PARTY.md`, all through one shared reader, and fail when it cannot read the file: every test below but `test_the_manifest_is_well_formed`, `test_the_manifest_holds_every_recorded_requirement` and `test_every_run_record_package_is_in_the_manifest`, which read only the manifest, `pyproject.toml` and the result JSONs. The file holds no HTML tag, no code fence and no escaped pipe. Each `## ` section has at most one table: a run of lines that start and end with `|`, with a blank line before and after it. Any other line with a `|` fails, and so does a `|` line after that run. A row loses one outer `|` at each end and is split at every other `|`, empty cells kept, as GFM splits it; the second line of the run is the delimiter row, and every row has the header's cell count. The reader checks the structure of every table, *Host tools for the phone measurement* included, but no test looks a row of *Host tools* up by its first cell. Each section that a test looks up by first cell has one row per first cell without backticks, and the three distribution sections together have one row per PEP 503 form of it. Every JSON is read with `json`, and a key repeated in one object fails. Which changes these readers must catch, and the token by which each one finds what it reads, is R5-0 of "Round 5 of T24".

| Test | Reads, and fails on what it cannot read | Compares with `==` |
|---|---|---|
| `test_every_distribution_of_this_environment_has_a_row` | the distributions that `importlib.metadata` finds on the `sys.path` of the suite, and the tables; one with a `direct_url.json` (PEP 610), but `hybrid-voice-kit`, fails | the PEP 503 name of each, but `hybrid-voice-kit`, against the first cell of one distribution row, as in the next test; the version is not compared (O6) |
| `test_every_pyproject_requirement_has_a_row` | `pyproject.toml` with `tomllib`: `[build-system].requires`, `dependencies` and every extra, each a list of strings; a top-level table other than `[build-system]`, `[project]` and `[tool]` fails | the name of each requirement against the first cell of one distribution row: for the four `ALIASES`, the exact cell they give; for any other name, both in PEP 503 form. A requirement of an extra that no run recorded (`UNRECORDED_EXTRAS`, that is `wake`) must be `name==version`, and that version must be the first token, up to its first space, of a `"; "` statement of the version cell of its row |
| `test_every_backend_id_has_a_row` | `stt.BACKENDS`, `tts.VOICES` and `train.BACKBONES` | each id against a whole first cell of *Backend ids*, without backticks |
| `test_openwakeword_and_tflite_are_runtimes` | the tables | `openWakeWord` and `TFLite Runtime` against whole first cells of *Runtimes and phonemizers*, and against none of *Models, voices and datasets* |
| `test_onnx_runtime_names_every_user` | the tables | the whole *Used for* cell of `ONNX Runtime` against `ONNX_RUNTIME_USERS` |
| `test_gpl_rows_serve_the_measurement_only` | the tables | the whole *Commercial use* cell of `piper-tts`, `espeak-ng`, `phonemizer` and `espeakng-loader` against `GPL_CELLS`, where `espeakng-loader` has its own text |
| `test_the_manifest_is_well_formed` | the manifest, with `json`: `records` an object, `rule` and each record text strings, `distributions` a list of objects, and `name`, `version` and `record` strings | the top keys against `records`, `rule` and `distributions`; the record names against `RECORDS`; the keys of each entry against `FIELDS`; `wheel` is `null` for `local-dev`, and for `t23b` a wheel file name whose parts hold only the characters that the wheel spec allows (no path separator, no space), whose three tags are each one or more non-empty components joined by dots, and whose PEP 503 distribution and version equal the entry's |
| `test_the_manifest_holds_every_recorded_requirement` | `pyproject.toml`, as `test_every_pyproject_requirement_has_a_row` reads it, without the requirements of `wake`; a requirement with `==` must be `name==version` | the PEP 503 name of each requirement against a name of the manifest, and `(name, the whole version after ==)` against a `(name, version)` of the manifest |
| `test_every_installed_distribution_has_its_row_version_and_licence` | the manifest and the tables | the row as in `test_every_pyproject_requirement_has_a_row`; the version against the first token, up to its first space, of a `"; "` statement of the version cell, where the rest of that statement is exactly ``(local `.venv`)`` for `local-dev` and anything else for `t23b`; and `declared` against the whole Licence cell or a whole backticked span of it |
| `test_every_run_record_package_is_in_the_manifest` | each result JSON: a `run` object, a `score_run` that is absent, `null` (what the TTS bench writes before it scores) or an object, and in each record a `packages` object of string versions | `(PEP 503 name, version)` against a pair of the manifest |
| `test_every_pinned_download_has_a_model_row` | `colab/*.sh`, outside comment lines. Every word that ends in `_REPO`, `_REV` or `_RELEASE` is its one `NAME="value"` assignment, at the start of a line, with a value of its kind (`<owner>/<name>`, 40 hex digits, or a tag), or a plain `$NAME` or `${NAME}`. Every word with `://`, `github.com` or `huggingface.co`, in any case, is the `download_hf` URL `https://huggingface.co/$repo/resolve/$revision/$path`, inside the `download_hf` function and once per script, or `https://github.com/<owner>/<repo>/releases/download/$<NAME>_RELEASE/<file>`. Every download call is `download_hf "$<N>_REPO" "$<N>_REV"`, each a whole argument, followed from round 11 by a path that R5-0 accepts, or `snapshot_download(repo_id='$<N>_REPO', revision='$<N>_REV')`; `hf_hub_download`, `from_pretrained`, `huggingface-cli` and `hf download` fail. Then `fleurs` and `train.BACKBONES` | `(repository, version cell)` of a *Models, voices and datasets* row. The Source link is one `https` URL with no query or fragment, on `huggingface.co` (with `datasets/` for a dataset) or `github.com`, and its repository is that prefix and the next two path segments. The version cell is whole: `` `<revision>` `` or `` tag `<tag>` `` |
| `test_every_downloaded_file_has_a_row_of_its_own` | the files of `_downloaded_files` (round 11): each `download_hf` path and each release URL of `colab/*.sh`, read as in the previous test, and the tables; a file name of `stt.BACKEND_FILES`, `tts.BACKEND_FILES` or `tts.ASR_FILES` with a `/` fails | for each file, the rows of *Models, voices and datasets* whose repository, as in the previous test, and whole version cell are the file's, and whose Source link points into the file's folder (`_location`: `""` for the repository itself and for a `blob/<ref>/<file>` link to a file at the root, the folder of a `blob/<ref>/<folder>/<file>` link, none for any other link) or, for a release file, whose *Used for* cell holds the file name as a whole backticked span: exactly one row |
| `test_every_ci_action_has_a_row` | every file of `.github/workflows`, which must be `*.yml` or `*.yaml`: every line with the word `uses`, in any case, outside a comment line, is `- uses: <owner>/<repo>@<ref>`, with optional quotes and an optional ` #` comment; an explicit `? uses` key, a flow mapping or another key before `uses` fails | `<owner>/<repo>` against a whole first cell of *CI actions*, and `<ref>` against the first backticked span of its version cell |

The workflow reader takes `*.yaml` too, because the CI host runs both extensions; R3-1 I5 named `*.yml` only.

Outside the promise, by design:

- text around the compared value: prose before or after a quoted licence, after a version token, or past the repository in the path of a Source link;
- a `null` `declared`: R3-1 has the row name the licence file in prose, which is read by hand;
- the label of a `t23b` version, other than that it is not the `local-dev` one;
- the *Commercial use* cells other than the four GPL rows: the marks of R3-D3 are read by hand;
- the spelling of a first cell within its PEP 503 form, except the four `ALIASES` keys, which are exact: `hf_xet` and `hf-xet` are one key, as I1 says.

#### R4-2. The findings, as edits

| Finding | Commit | What changed |
|---|---|---|
| 2 | `c2f514a` | `GPL_CELLS` holds the whole cell of each GPL row, the `espeakng-loader` one with `via the bundled espeak-ng`, and the test compares the four cells with `==`. |
| 3 | `c2f514a` | `_states` compares the whole first token of a statement, so `1.8.0rc1` is not `1.8.0`, and ties the `local-dev` version to its label. In the same test, `_quotes` replaces `_holds`; `f822404` quotes the PyAV licence as its wheel declares it, since that cell was the only one with neither form. `_pin` reads the whole version after `==`. |
| 4 | `c2f514a` | `_repository` parses the Source link with `urllib.parse.urlsplit` and returns its host and repository, and the version cell is compared whole. |
| 5 | `c2f514a` | `_ci_actions` reads every `uses` key, quotes and comments included, or fails, and the ref is compared with the first backticked span. The shell reader of the downloads fails the same way on an assignment or a release URL it cannot read. |
| 6 | `c2f514a` | The format test compares the keys of each entry with `FIELDS`, checks `wheel` per record, and compares the wheel file name with the entry. |
| 7 | `2796aea` | Line 58 of `README.md` says `Every measured number comes from`. |
| 8 | `6094e9d` | The four `this commit` of the T24 Status name `a91521e` (three of them) and `850a8c3` (one). |
| 9 | `6094e9d` | R3-3 says 23 entries change or delete. |
| — | `b7c8332` | Found by the planner's own check, after `c9d9c5b`. `c2f514a` looked the four `ALIASES` rows up by the PEP 503 form of their first cell, so C1 of R4-3 passed, which the test of `850a8c3` caught; the alias lookup is by exact key again. `json.loads` kept the last of two equal keys (C2, C3); every JSON the tests read now fails on a repeated key. |

#### R4-3. Mutations

Each mutation was applied to a scratch copy of `git archive` of the tree named, then `.venv/bin/python -m pytest -q -p no:cacheprovider -rf tests/test_third_party.py` ran in that copy, on 2026-11-30 on the local machine. Each edit had to match exactly once, or exactly as many times as the row says, and a mutation counts as red only when its named test fails. The old test is the one of `850a8c3`, run on the tree of `850a8c3`. The new test is the one of `b7c8332`, run on the tree of `b7c8332`. A row of `THIRD_PARTY.md` is found by its first cell. Without a mutation, both trees give 11 passed.

The named tests: `installed` is `test_every_installed_distribution_has_its_row_version_and_licence`, `backend` is `test_every_backend_id_has_a_row`, `gpl` is `test_gpl_rows_serve_the_measurement_only`, `onnx` is `test_onnx_runtime_names_every_user`, `format` is `test_the_manifest_is_well_formed`, `holds` is `test_the_manifest_holds_every_recorded_requirement`, `records` is `test_every_run_record_package_is_in_the_manifest`, `pinned` is `test_every_pinned_download_has_a_model_row` and `ci` is `test_every_ci_action_has_a_row`.

| # | Class | Mutation | Named test | Old test | New test |
|---|---|---|---|---|---|
| M1 | R3-6 | delete the `sherpa-onnx-core` row | `installed` | 1 failed, 10 passed | 1 failed, 10 passed |
| M2 | R3-6 | the `whisper-small-ct2` backend id written `whispersmallct2` | `backend` | 1 failed, 10 passed | 1 failed, 10 passed |
| M3 | R3-6 | `measurement runs only` → `used outside measurement runs` in the `piper-tts` row | `gpl` | 1 failed, 10 passed | 1 failed, 10 passed |
| M4 | R3-6 | the `PyTorch` Licence cell back to `BSD-3-Clause` | `installed` | 1 failed, 10 passed | 1 failed, 10 passed |
| M5 | R3-6 | `2.4.6 (T23b); ` removed from the `numpy` row | `installed` | 1 failed, 10 passed | 1 failed, 10 passed |
| M6 | R3-6 | the `nvidia-cusparselt-cu13` version cell `10.8.1 (T23b)` | `installed` | 1 failed, 10 passed | 1 failed, 10 passed |
| M7 | R3-6 | the `sherpa-onnx` entry removed from the manifest | `holds`, `records` | 2 failed, 9 passed | 2 failed, 9 passed |
| M8 | R3-6 | the Piper revision set to 40 zeros in both Piper voice rows (2 matches) | `pinned` | 1 failed, 10 passed | 1 failed, 10 passed |
| M9 | R3-6 | delete the `actions/setup-python` row | `ci` | 1 failed, 10 passed | 1 failed, 10 passed |
| M10 | R3-6 | the `mpmath` Licence cell `` `BSD-3-Clause` `` instead of `` `BSD` `` | `installed` | 1 failed, 10 passed | 1 failed, 10 passed |
| M11 | R3-6 | the `torch` version of the manifest `2.14.1` | `holds`, `installed`, `records` | 3 failed, 8 passed | 4 failed, 7 passed: `format` fails too, since the `torch` wheel names 2.15.0 |
| M12 | R3-6 | delete the `Qwen2.5-0.5B-Instruct weights` row | `pinned` | 1 failed, 10 passed | 1 failed, 10 passed |
| X1 | extra of the review | `hf-xet` `1.8.0 (T23b)` → `1.8.1 (T23b)` | `installed` | 1 failed, 10 passed | 1 failed, 10 passed |
| X2 | extra of the review | the `pygments` Licence cell `` `MIT` `` | `installed` | 1 failed, 10 passed | 1 failed, 10 passed |
| R2 | finding 2 | the `piper-tts` cell `⚠️ copyleft; shipping is permitted; measurement runs only (…), never shipped` | `gpl` | 11 passed | 1 failed, 10 passed |
| R3 | finding 3 | `hf-xet` `1.8.0 (T23b)` → `1.8.0rc1 (T23b)` | `installed` | 11 passed | 1 failed, 10 passed |
| R4 | finding 4 | the Qwen Source link `https://example.org/?repo=Qwen/Qwen2.5-0.5B-Instruct` | `pinned` | 11 passed | 1 failed, 10 passed |
| R5 | finding 5 | delete the `actions/setup-python` row, and `uses: actions/setup-python@v7 # Python` in the workflow | `ci` | 11 passed | 1 failed, 10 passed |
| R6 | finding 6 | `wheel` removed from the `torch` entry | `format` | 11 passed | 1 failed, 10 passed |
| A2 | class of 2 | the `espeakng-loader` cell without `via the bundled espeak-ng` | `gpl` | 11 passed | 1 failed, 10 passed |
| B5 | class of 2 | the ONNX Runtime users `Piper, not Silero VAD,` | `onnx` | 11 passed | 1 failed, 10 passed |
| A3 | class of 3 | `numpy` ``2.5.5 (T23b); 2.4.6 (local `.venv`)``: the two versions swapped | `installed` | 11 passed | 1 failed, 10 passed |
| A3L | class of 3 | the `filelock` Licence cell `` `MIT AND GPL-3.0-only` `` | `installed` | 11 passed | 1 failed, 10 passed |
| A3P | class of 3 | `torch==2.15.0rc1` in the three extras of `pyproject.toml` (3 matches) | `holds` | 11 passed | 1 failed, 10 passed |
| A4 | class of 4 | the Qwen Source link `https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-copy` | `pinned` | 11 passed | 1 failed, 10 passed |
| A4R | class of 4 | the FLEURS revision with a `0` appended, 41 hex digits | `pinned` | 11 passed | 1 failed, 10 passed |
| A5 | class of 5 | delete the `actions/setup-python` row, and `uses: "actions/setup-python@v7"` in the workflow | `ci` | 11 passed | 1 failed, 10 passed |
| A5R | class of 5 | the `actions/setup-python` version cell starts `` `v6`, then `v7`, `` | `ci` | 11 passed | 1 failed, 10 passed |
| B1 | class of 5 | `PIPER_REPO` and `PIPER_REV` in single quotes in both scripts, and both Piper voice rows deleted | `pinned` | 11 passed | 1 failed, 10 passed |
| A6 | class of 6 | the `torch` `wheel` `null` | `format` | 11 passed | 1 failed, 10 passed |
| A6W | class of 6 | the `torch` `wheel` `torch-2.14.1-cp313-cp313-manylinux_2_28_x86_64.whl` | `format` | 11 passed | 1 failed, 10 passed |
| B2 | reader | a second `hf-xet` row, `9.9.9 (T23b)`, before the right one | `installed` | 11 passed | 2 failed, 9 passed: every test that reads the distribution rows |
| B3 | reader | the `hf-xet` row between a `<!--` line and a `-->` line | `installed` | 11 passed | 8 failed, 3 passed: every test that reads the table |
| B4 | reader | the `hf-xet` row moved below the *Installed dependencies* table, after a blank line | `installed` | 11 passed | 8 failed, 3 passed: every test that reads the table |
| C1 | reader | the `PyTorch` first cell written `pytorch` | `installed` | 2 failed, 9 passed | 2 failed, 9 passed (at `c2f514a`: 11 passed, fixed in `b7c8332`) |
| C2 | reader | in the `torch` entry of the manifest, `"version": "9.9.9",` before its `"version": "2.15.0",` | `format` | 11 passed | 4 failed, 7 passed: every test that reads the manifest |
| C3 | reader | in `run.packages` of `m4-run.json`, `"torch": "9.9.9",` before its `"torch": "2.15.0",` | `records` | 11 passed | 1 failed, 10 passed |

So the old test passes 22 of the 23 mutations of round 4, and fails only C1. The new test fails all 37, each on its named test.

#### Re-check rule of the plan fix (round 4)

The next review checks:

1. **Findings 2 to 9** of the round-3 review, as R4-2 writes them, at their commits.
2. **The class of each test.** Each test of `tests/test_third_party.py` reads what its row of R4-1 says and fails on what it cannot read, and it compares the value that row names with `==`. Each mutation of R4-3 stays red, on its named test, with the counts there.
3. **Regressions** in the lines that round 4 changed: the PyAV Licence cell of `THIRD_PARTY.md`, line 58 of `README.md`, `tests/test_third_party.py`, the five lines of `6094e9d`, the first line and the `Round 4` bullet of the T24 Status, the note under R3-7, and this section.

Outside the re-check, and not a CHANGES of round 4:

- **A new mutation is a finding only if it breaks the exact comparison that its test promises** in R4-1: a value that the "Compares" column names, compared with something other than `==`, or an input that the "Reads" column names, skipped instead of failing. A mutation outside both columns, or one that "Outside the promise" lists, is not a finding; it can go to the orchestrator as a proposal.
- **The `Author` header** of the commits, by the exception of finding 1.
- everything that R3-8 already puts outside.

### Round 5 of T24

Fixed on 2026-11-30 (UTC) on the local machine (Linux x86_64, 8 CPUs, Python 3.12.3), on top of `869cc6f`. The review of round 4 returned CHANGES on `869cc6f`, with six blocking findings and one note. It confirmed findings 2 to 9 of round 3, the 37 mutations of R4-3, 876 passed at each commit, the PyAV cell against the `METADATA` of its wheel, the Quick start, the hashes and the leak search. The planner fixed round 5 directly, with no implementer.

- **Why round 4 missed these.** R4-1 promised that each test reads its input whole or fails, but each reader found its candidates by the shape of the one form it accepted: `uses` followed by a colon, a `NAME=` line, a release URL with a lower-case `github.com`, a line that starts with `|`. A valid form with another shape was never a candidate, so it was skipped instead of failing: the explicit `? uses` key, `+=`, a second assignment, `GITHUB.COM`, a second leading `|`. The JSON reader turned a value of the wrong type into an empty inventory, and the wheel pattern took any character but `-`. Round 5 changes how a reader finds its candidates: by a token, as R5-0 writes.
- **Why each round found more.** No one had written which edits the tests must catch, so the implicit goal became "reject any edit an adversary makes to the inputs", which has no end. R5-0 writes the goal, and the re-check rule of round 5 limits a finding to it.

#### R5-0. Threat model of the T24 tests

This scope is recorded as "recomendado, aplicado com a autorização do dono", that is, **recommended, applied with the owner's authorization** (owner, 2026-11-29: "o que preciso decidir? só faz o recomendado aí"). The owner did not choose it.

**What the tests must catch.** An honest edit by a later task, a person's or an agent's, that leaves `THIRD_PARTY.md` behind the inputs of R3-1, or that breaks a value of the table that R4-1 compares:

- I1: a requirement added to `pyproject.toml` or its `==` pin changed, and a distribution installed, by any channel, in the environment that runs the suite: in CI, what the workflow installs before its Test step (round 9);
- I2: a distribution added to or changed in the manifest, and a package of a run record in a result JSON;
- I3: a backend id added to a registry;
- I4: a pin added or changed in `colab/*.sh`, a download added there, one more file of a pinned repository or release among them (round 11), and a pin of `fleurs` or `train.BACKBONES`;
- I5: an action added to a workflow, or its ref changed;
- the table: a row deleted, moved, duplicated, or changed in a cell that R4-1 compares.

Each of these changes a source that a run installs, downloads or executes, and the table is the only record of its licence (B5).

**What a reader does with a form it does not know: it fails.** Each reader finds its candidates by a token and accepts only the forms that this list gives for that token. The readers of `colab/` and `.github/workflows` skip a comment line, a line whose first non-blank character is `#`:

- **`THIRD_PARTY.md`.** Token: a pipe anywhere in a line; an HTML tag, a code fence or an escaped pipe anywhere in the file. Accepted: a row that starts and ends with a pipe, in a run with a blank line before and after it, split as GFM splits it and with the header's cell count. A tag, a fence or an escaped pipe has no accepted form.
- **`.github/workflows`.** Token: any file of the folder, and the word `uses` in any case. Accepted: a `*.yml` or `*.yaml` file, and one `- uses: <owner>/<repo>@<ref>` line, with optional quotes and an optional ` #` comment.
- **`colab/*.sh`, pins.** Token: a word that ends in `_REPO`, `_REV` or `_RELEASE`. Accepted: its one `NAME="value"` assignment at the start of a line, with a value of its kind (`<owner>/<name>`, 40 hex digits, or a tag), and a plain `$NAME` or `${NAME}`.
- **`colab/`.** Token: any file of the folder. Accepted: a `*.sh` script.
- **`colab/*.sh`, URLs.** Token: a word with `://`, `github.com` or `huggingface.co`, in any case. Accepted: the `download_hf` URL `https://huggingface.co/$repo/resolve/$revision/$path`, inside the `download_hf` function and once per script, and `https://github.com/<owner>/<repo>/releases/download/$<NAME>_RELEASE/<file>`.
- **`colab/*.sh`, download calls.** Token: `download_hf`, `snapshot_download`, `hf_hub_download`, `from_pretrained`, `huggingface-cli` and `hf download`. Accepted: the `download_hf() {` definition, `download_hf "$<N>_REPO" "$<N>_REV"` with each a whole argument, `import snapshot_download` followed by `;`, and `snapshot_download(repo_id='$<N>_REPO', revision='$<N>_REV')`. The other four have no accepted form. From round 11, a `download_hf` call names an assigned `<N>_REPO`, and its two pins are followed by a space and a double-quoted path, then a space or the end of the line (`DOWNLOAD_PATH`): folders, each a name of `[\w.-]` characters or `$short`, then a file of those characters and `$<name>` variables. `$short` stands for the part after the last `-` of each id of `tts.PIPER_VOICES`, as `colab/m4_run.sh` derives it (`${id##*-}`); `test_m4_run_accepts_only_the_registered_voices` ties the voice ids of that script to `tts.VOICES`, and `test_m2_bench_setup_downloads_exactly_the_files_the_loaders_check` ties the files of `colab/m2_bench.sh` to the registries. A file name is read at the folder that its path writes, so a file of `stt.BACKEND_FILES` or `tts.ASR_FILES`, which `$name` takes, or of `tts.BACKEND_FILES`, whose Piper files the `$voice.$suffix` of `colab/m2_bench.sh` writes, may hold no `/`. In `colab/m4_run.sh`, `$name` takes an `STT_FILES_*` line, which `test_m4_run_lists_the_files_the_stt_loaders_check` ties to `stt.BACKEND_FILES` (from `9b13113`).
- **The environment that runs the suite.** Token: every distribution that `importlib.metadata` finds on the `sys.path` of the suite, this project left out. Accepted: one whose PEP 503 name has a distribution row, as in I1, and that has no `direct_url.json` (PEP 610), which pip writes for an install from a URL, a path or a VCS (`8f7b2ad`). From round 9 on, this item replaces the reader of the `pip` lines of `colab/*.sh` and the workflows ("Round 9 of T24").
- **`pyproject.toml`.** Token: every top-level table and every requirement list. Accepted: `[build-system]`, `[project]` and `[tool]`, and lists of strings without an `@`.
- **The JSON files.** Token: every value that a test iterates. Accepted: the type the test expects. The manifest's `records` is an object, `rule` and the record texts are strings, and its entries are objects with string `name`, `version` and `record`. Each result JSON has a `run` object, a `score_run` that is absent, `null` or an object, and a `packages` object of string versions. A repeated key fails.

A false red on an honest edit costs a rewrite into an accepted form, or a reviewed change of the test when no accepted form fits; a false green costs a source without its licence. So a form outside this list fails even when its tool accepts it, such as a step with `id` before `uses`. The token and the accepted form decide every case: an edit whose token is in this list and whose form is not accepted fails. Each accepted form is matched whole, on both sides, so a prefix or a suffix around it is not that form.

**What stays out, and why.**

- **Evasion on purpose.** This covers a key spelled with YAML escapes, a name or URL built at run time (`eval`, concatenation, `source`, indirect expansion), a pin in a variable whose name does not end in `_REPO`, `_REV` or `_RELEASE`, and a downloader outside the list above. The inputs live in a private repository where every change is reviewed, and whoever writes them can edit the tests as well. So the tests guard against an omission, not against an adversary.
- **Inputs that no reader reads.** These are the Python code under `src/` beyond the registries of I3 and I4, a file that a script calls or sources, a URL or a download in a workflow `run:` step, a container image, `apt-get` and the rest of the machine (O5), and the versions CI installs (O6). A new kind of source goes to the orchestrator as an `F-xx` proposal, as R3-8 says.
- **An environment that does not run the suite** (round 9). The environment test sees only the distributions where the suite runs, so these stay outside I1: what a Colab script installs, since it runs only on Colab; a workflow step after the Test step, another job and another workflow; and the build environment, which pip makes for the build backend and removes after the build, with what a `setup.py`, a `setup.cfg` or another backend adds to it. Of that build environment, the tests read only `[build-system].requires`. The test compares names and refuses a `direct_url.json` (`8f7b2ad`), so a listed name installed from a URL, a path or a VCS fails (Durl of R9-2); the index that a release came from is not read, since pip writes no `direct_url.json` for an install by name from an index or from `--find-links` (base and Dfind of R9-2). What a Colab run installed reaches the tests when that run is recorded in the manifest (I2, "When the manifest is recorded" below). The versions of the environment are not compared (O6).
- **When the manifest is recorded.** R3-1 writes the manifest from the log of a run, by hand. The tests compare the table with the manifest, not with that log, so an install that a later run makes reaches them only when the manifest is recorded again.
- **The constants of the test** (`GPL_CELLS`, `ONNX_RUNTIME_USERS`, `ALIASES`, and the tokens and forms above). A change there changes the promise, and it is reviewed as code.
- Everything that "Outside the promise" of R4-1 lists.

#### What round 5 supersedes

- "What round 4 supersedes", the `tests/test_third_party.py` item: the file is now the one of `11e187a`, sha256 `b51b8b7767d4bab3c7c463cc604e41093024ef3c60d9cc0a2dfda6daa1cf13a8`.
- R4-1: the paragraph before its table, and its rows for `test_every_pyproject_requirement_has_a_row`, `test_the_manifest_is_well_formed`, `test_the_manifest_holds_every_recorded_requirement`, `test_every_run_record_package_is_in_the_manifest`, `test_every_pinned_download_has_a_model_row` and `test_every_ci_action_has_a_row`, are rewritten in place for round 5. The R4-1 of `869cc6f` is in the history.
- The counts of R4-3 are unchanged: each of the 37 gives the count of its "New test" column (R5-2).
- `THIRD_PARTY.md`, `README.md` and the manifest are byte for byte the files of `869cc6f`, with the sha256 values that "What round 4 supersedes" gives.

#### R5-1. The findings, as edits

| Finding | Commit | What changed |
|---|---|---|
| 1 | `a106955` | Every line with the word `uses`, in any case, outside a comment line, must be one `- uses: <owner>/<repo>@<ref>` line, and every file of `.github/workflows` must be `*.yml` or `*.yaml`. CI installs `.[dev]`, that is `pytest` and `ruff`, and no YAML parser, so the reader keeps the one-line form and rejects the others, as the finding allows. |
| 2 | `d60e200` | Each word that ends in `_REPO`, `_REV` or `_RELEASE` is its one assignment, validated before it is stored, or a plain expansion: a second assignment, `+=` or any other use fails. Every URL, and every `github.com` or `huggingface.co` word in any case, must be the `download_hf` URL or a release URL with a lower-case host. Every download call passes a `*_REPO` and its `*_REV`. At `d60e200`, S5, S6 and S7 of R5-2 and a second `download_hf` function (R6-3) still gave 11 passed; `11e187a` closes them. |
| 3 | `62d4180` | A row loses one outer pipe per end and keeps its empty cells, so a second leading pipe changes the cell count and fails. Every line with a pipe, but a `## ` heading, must be a row, with a blank line before and after its table, and an HTML tag or an escaped pipe fails. A pipe in a heading fails from `c3112d6` on (R6-1). |
| 4 | `5998103` | Each result JSON needs a `run` object; `score_run` is absent, `null` or an object; `packages` is an object of string versions. |
| 5 | `edb9e25` | Each part of the wheel name takes only the characters that the wheel spec allows, and the build tag starts with a digit, so a `/`, a `\` or a space fails before the distribution and the version are compared. |
| 6 | `8a18bc5` | The R4-1 paragraph names the eight tests that read `THIRD_PARTY.md` and the three that do not, and says that the shared reader checks the structure of *Host tools* but that no test looks a row up there. The other R4-1 sentences that round 5 made false are rewritten too ("What round 5 supersedes"). |
| 7 | `5998103` | The manifest's `records` must be an object, so a list of its names fails. `rule`, the record texts and the string fields of each entry are typed too. |
| — | `837cc57` | Not a finding, but the class of R5-0 I1: a name after the accepted `pip install` of a line (P1), and a `[dependency-groups]` table (Q1), now fail. A name before it on the line (P2) still gave 11 passed until `11e187a`, and a command split over two lines (G1, R6-2) until `4c1aeb0`. |
| — | `11e187a` | Found by the planner's own check, after `8a18bc5`. Three accepted forms were matched as a prefix or a suffix: `"$ASR_REV"0` after the accepted `download_hf` prefix (S5), a pin word with a lower-case prefix, which the pin reader did not see while the download call took it (S6), and a named package before an accepted `pip install` at the end of the line (P2). A copy of `download_hf` under another name reused its URL with literal arguments (S7), and a non-`.sh` file in `colab/` was not read (F1). Each accepted form is now matched whole, a pin is any word that ends in `_REPO`, `_REV` or `_RELEASE`, the `download_hf` URL is accepted only inside that function and once per script, and every file of `colab/` must be `.sh`. |

#### R5-2. Mutations

Each mutation was applied to a scratch copy of `git archive` of the tree named, with `PYTHONPATH` set to the `src` of that copy. Then `.venv/bin/python -m pytest -q -p no:cacheprovider -rf tests/test_third_party.py` ran in that copy, on 2026-11-30 on the local machine. Each edit had to match exactly once, and a mutation counts as red only when its named test fails. The old test is the one of `869cc6f`, on the tree of `869cc6f`; the new test is the one of `11e187a`, on the tree of `11e187a`. Without a mutation, both trees give 11 passed. The named tests are those of R4-3, plus `pyproject` for `test_every_pyproject_requirement_has_a_row`. The review's nine mutations ran from its own definitions, unchanged.

| # | Class | Mutation | Named test | Old test | New test |
|---|---|---|---|---|---|
| N5yaml | finding 1 | the `actions/setup-python` step written with the explicit key `- ? uses` and `: actions/setup-python@v7` on the next line, and its row deleted | `ci` | 11 passed | 1 failed, 10 passed |
| N5dash | finding 1 | the same step written `- id: test-python`, then `uses: actions/setup-python@v7`, its row kept | `ci` | 11 passed | 1 failed, 10 passed |
| N5shell | finding 2 | `ASR_REV+="0"` after the `ASR_REV` assignment of `colab/m2_bench.sh` | `pinned` | 11 passed | 1 failed, 10 passed |
| N5shadow | finding 2 | `ASR_REV="bad"` before that assignment | `pinned` | 11 passed | 1 failed, 10 passed |
| Nurl | finding 2 | a Kokoro release URL of `colab/m2_bench.sh` with the host `GITHUB.COM` and the repository `example-org/example-model` | `pinned` | 11 passed | 1 failed, 10 passed |
| Ntable | finding 3 | a second pipe at the start of the `whisper-small-ct2` row | `backend` | 11 passed | 8 failed, 3 passed: every test that reads the table |
| Nrecords | finding 4 | `run.packages` of `m4-run.json` replaced by `[]` | `records` | 11 passed | 1 failed, 10 passed |
| N6path | finding 5 | `folder/` before the platform tag of the `torch` wheel | `format` | 11 passed | 1 failed, 10 passed |
| Nschema | note 7 | the manifest's `records` replaced by the list of its names | `format` | 11 passed | 1 failed, 10 passed |
| Y1 | R5-0, workflows | the `actions/setup-python` step written with the single-quoted explicit key `- ? 'uses'`, and its row deleted | `ci` | 11 passed | 1 failed, 10 passed |
| S1 | R5-0, pins | the ASR download of `colab/m2_bench.sh` passes `"${ASR_REV/06/07}"` | `pinned` | 11 passed | 1 failed, 10 passed |
| S2 | R5-0, URLs | the ASR files fetched with `download_url` from `https://huggingface.co/example-org/example-model/resolve/main/$name` | `pinned` | 11 passed | 1 failed, 10 passed |
| S3 | R5-0, download calls | `download_hf` called with `"example-org/example-model"` and 40 `1` digits | `pinned` | 11 passed | 1 failed, 10 passed |
| S4 | R5-0, download calls | `snapshot_download(repo_id='example-org/example-model')` in `colab/m4_run.sh` | `pinned` | 11 passed | 1 failed, 10 passed |
| P1 | R5-0, installs | `example-package` added to the `pip install` of the `colab/m4_run.sh` setup | `pyproject`, `holds` | 11 passed | 2 failed, 9 passed |
| Q1 | R5-0, `pyproject.toml` | a `[dependency-groups]` table with `example-package==1.0` | `pyproject`, `holds` | 11 passed | 2 failed, 9 passed |
| T1 | R5-0, tables | a second `hf-xet` row, `9.9.9 (T23b)`, without its outer pipes, right after the last row of its table | `installed` | 11 passed | 8 failed, 3 passed: every test that reads the table |
| J1 | R5-0, JSON types | `run` of `decision_v0.json` replaced by `[]` | `records` | 11 passed | 1 failed, 10 passed |
| W1 | R5-0, wheel | `folder\` (a backslash) before the platform tag of the `torch` wheel | `format` | 11 passed | 1 failed, 10 passed |
| S5 | anchoring | `"$ASR_REV"0`: a `0` right after the closing quote, in the ASR download of `colab/m2_bench.sh` | `pinned` | 11 passed | 1 failed, 10 passed |
| S6 | anchoring | the ASR pin renamed `asr_REPO` and `asr_REV`, in its assignments and its download, with a revision of 40 `1` digits | `pinned` | 11 passed | 1 failed, 10 passed |
| S7 | anchoring | a copy of `download_hf` named `download_hf_file`, called for the ASR files with `"example-org/example-model"` and 40 `1` digits | `pinned` | 11 passed | 1 failed, 10 passed |
| P2 | anchoring | `pip install example-package && ` before the install of the `colab/m4_run.sh` setup | `pyproject`, `holds` | 11 passed | 2 failed, 9 passed |
| F1 | anchoring | a new `colab/fetch.py` that calls `hf_hub_download` on `example-org/example-model` | `pinned` | 11 passed | 3 failed, 8 passed: every test that reads `colab/` |

The YAML of N5yaml, N5dash and Y1 is valid: PyYAML 6.0.1 of the system Python, outside the `.venv` and outside the tests, read each one as a step with the `uses` and the `with` of the original; N5yaml and Y1 add no key, and N5dash adds `id: test-python` (R6-3). S5, S6, S7, P2 and F1 gave 11 passed with the test of `edb9e25` on its tree.

The 37 mutations of R4-3, on the tree of `11e187a`, are all red on their named tests, with the counts of the "New test" column of R4-3. M7 still gives 2 failed, M11 4, B2 2, B3 8, B4 8, C1 2 and C2 4, and each of the others 1 failed, 10 passed.

#### Re-check rule of the plan fix (round 5)

The next review checks:

1. **Findings 1 to 6 and note 7** of the round-4 review, as R5-1 writes them, at their commits.
2. **The mutations.** The nine of the review and the fifteen of R5-2 give their counts at `11e187a`, and the 37 of R4-3 give the counts of its "New test" column.
3. **R5-0.** Each token of its list finds its candidates in `tests/test_third_party.py`, and any form but the accepted one fails.
4. **Regressions** in the lines that round 5 changed: `tests/test_third_party.py`, R4-1, the first line and the `Round 5` bullet of the T24 Status, and this section.

Outside the re-check, and not a CHANGES of round 5:

- **A new mutation is a finding only if it is a change that R5-0 says the tests catch,** written with a token of its list in a form that is not the accepted one, and the tests stay green. A mutation outside R5-0 is a note: one that "What stays out" lists, or one with no token in the list. A note can go to the orchestrator as a proposal.
- **The `Author` header** of the commits, by the exception of finding 1 of round 3 ("Round 4 of T24").
- everything that R3-8 and the re-check rule of round 4 already put outside.

### Round 6 of T24

Fixed on 2026-12-01 (UTC) on the local machine (Linux x86_64, 8 CPUs, Python 3.12.3), on top of `06b64ea`. The review of round 5 returned CHANGES on `06b64ea`, with six blocking findings. It confirmed findings 1 to 6 and note 7 of round 4, the 61 mutations of R4-3 and R5-2, 876 passed at each of the nine round-5 commits, the scope, the leak search and the record of R5-0. The planner fixed round 6 directly, with no implementer. A first round-6 planner was stopped on 2026-11-30 before any commit; its one uncommitted edit, the `pip` reader, was checked here by the mutations of R6-2 and committed as `4c1aeb0`.

- **Two kinds of finding.** Findings 1 and 2 are holes of R5-0: an honest edit left `THIRD_PARTY.md` behind with the whole suite green. Round 6 closes them in the test. Findings 3 to 6 are sentences of R4-1, R5-0 and R5-2 that promised more than the code did. For each one, round 6 took the smaller change that makes the plan true: the code for 3 and 4, where one pattern or one assert does it, and the sentence for 5 and 6.
- **The sentences.** Round 6 reread the sentences that round 5 wrote in R4-1, R5-0 and "Round 5 of T24" about what a reader does. R6-2 and R6-3 hold the runs behind the ones it kept, and R6-4 lists the ones that changed or went.

#### R6-1. The findings, as edits

| Finding | Commit | What changed |
|---|---|---|
| 1 | `4c1aeb0` | The token of the install reader is the word `pip` or `pip3` alone. Each such line, outside a comment line, must be one of three whole forms, and in a workflow it must be inside a `run: \|` block (R5-0). A `pip` line continued by a `\` is none of them, and the `pip` line of G3, under `run: >`, is not inside a `run: \|` block, so both fail. In K10, a split before the `pip` word leaves a whole accepted line. |
| 2 | `0c4b253`, `c5b9634` | `test_every_pyproject_requirement_has_a_row` requires each requirement of `wake` to be `name==version`, with that version stated in the version cell of its row (R4-1). The manifest comparison still leaves `wake` out, so the dependencies that `openwakeword` pulls in are still not required (O2). `0c4b253` skipped a requirement of `wake` whose string was also in a recorded group (G10); `c5b9634` reads the requirements of `wake` from its own list. |
| 3 | `dd4fffe` | Each of the three tags of a wheel name is one or more non-empty components joined by dots. Every wheel of the manifest still matches. |
| 4 | `c3112d6` | A `## ` heading with a pipe fails, so "Any other line with a `\|` fails" of R4-1 holds as written. |
| 5 | `11a6055` | R5-0 no longer says that a reader names the file and the line; it says that the reader fails. The same commit corrects the sentences of R6-4. |
| 6 | the same commit | The PyYAML sentence of R5-2 says that N5dash adds `id: test-python` to the step. |

#### R6-2. Mutations of the findings

The round-5 scripts were not kept. A new script rebuilt the 61 mutations of R4-3 and R5-2 from the words of their rows, and on the tree of `06b64ea` each gave the count of its "New test" column. N5dash keeps its table row: with the row deleted, it gives 1 failed, 10 passed on the tree of `869cc6f`, not the 11 passed of its "Old test" column, and with the row kept it gives 11 passed there.

Each mutation was applied to a scratch copy of `git archive` of the tree named, with `PYTHONPATH` set to the `src` of that copy, and each edit had to match exactly as many times as written. Then `.venv/bin/python -m pytest -q -p no:cacheprovider -rf --tb=line tests/test_third_party.py` ran in that copy, on 2026-12-01 on the local machine. A mutation counts as red only when its named test fails. The old test is the one of `06b64ea` on its tree, and the new test is the one of `858315e` on its tree; without a mutation, both give 11 passed. The whole suite is `.venv/bin/python -m pytest -q -p no:cacheprovider` in the same copy. The named tests are those of R5-2.

| # | Finding | Mutation | Named test | Old test | New test | Whole suite, old → new |
|---|---|---|---|---|---|---|
| G1 | 1, the review's | in the `Install` step of the workflow, after `python -m pip install -e '.[dev]'`, a `python -m pip \` line and an `install example-package==1.0` line | `pyproject`, `holds` | 11 passed | 2 failed, 9 passed | 876 passed → 2 failed, 874 passed |
| G2 | 1, the review's | the same two lines in the `setup` of `colab/m2_bench.sh`, after its `pip install -e '.[bench]'` | `pyproject`, `holds` | 11 passed | 2 failed, 9 passed | 3 failed, 873 passed → 5 failed, 871 passed |
| G3 | 1, the planner's | a new workflow step with `run: >`, then `python -m pip install -e '.[dev]'` and `example-package==1.0` on two lines, which YAML folds into one command | `pyproject`, `holds` | 11 passed | 2 failed, 9 passed | 876 passed → 2 failed, 874 passed |
| G4 | 2, the review's | `openwakeword==0.6.0` → `openwakeword==0.5.1` in `wake`, and in the expectation of `test_the_wake_extra_holds_openwakeword_and_the_pipeline_extra_does_not` | `pyproject` | 11 passed | 1 failed, 10 passed | 876 passed → 1 failed, 875 passed |
| G5 | 2, the planner's | the same requirement written `openwakeword~=0.5.1`, in `wake` and in that expectation | `pyproject` | 11 passed | 1 failed, 10 passed | 876 passed → 1 failed, 875 passed |
| G6 | 3, the review's | `-cp313-cp313-` → `-cp313.-cp313-` in the `torch` wheel of the manifest | `format` | 11 passed | 1 failed, 10 passed | — |
| G7 | 3, the planner's | `-manylinux_2_28` → `-.manylinux_2_28` in that wheel, an empty first component of the platform tag | `format` | 11 passed | 1 failed, 10 passed | — |
| G8 | 4, the review's | a `## Audit \| maintenance` section, with one line of text, before `## Notes` | `installed` | 11 passed | 8 failed, 3 passed: every test that reads the table | — |
| G9 | 4, the planner's | `## Notes` → `## Notes \| audit` | `installed` | 11 passed | 8 failed, 3 passed | — |
| G10 | 2, the planner's | `"numpy"` added to `wake`, and to the expectation of that functional test; `numpy` is also a base dependency | `pyproject` | 11 passed | 1 failed, 10 passed | 876 passed → 1 failed, 875 passed |

The review ran G1 with another package name; that run, repeated here, gives the same counts as G1. G2 breaks three setup tests of `tests/test_colab_scripts.py` with the old test too, because those tests fix the order of the commands of that script.

At `858315e`, the 37 mutations of R4-3 give the counts of its "New test" column and the 24 of R5-2 the counts of its "New test" column, each red on its named test.

#### R6-3. Runs behind the reader sentences

Each row ran as in R6-2, on the tree of `858315e` unless a tree is named. The rows marked "review" are the other 13 mutations of the round-5 review, rebuilt from its words; each was red with the test of `06b64ea` too. The `K` rows are probes: they show where a reader stops.

| # | Sentence it backs | Mutation | Named test | Result |
|---|---|---|---|---|
| Pfence | a code fence fails (R4-1, R5-0) | a fenced block of one line before `## Notes` | `installed` | 8 failed, 3 passed |
| Pescape | an escaped pipe fails | a backslash and a pipe between `Piper` and `Silero VAD` in the ONNX Runtime row | `onnx` | 8 failed, 3 passed |
| E1, review | an HTML tag fails | `<b>` and `</b>` around `Silero VAD` in that row | `onnx` | 8 failed, 3 passed |
| Pblank | a table has a blank line before it | the blank line above the *Backend ids* table removed | `backend` | 8 failed, 3 passed |
| Pdelim | the second line of the run is the delimiter row | the delimiter row of *Backend ids* removed | `backend` | 8 failed, 3 passed |
| Phost | the reader checks the structure of *Host tools* | a second leading pipe in its `adb` row | `installed` | 8 failed, 3 passed |
| Phostdel | no test looks a row of *Host tools* up | its `CMake` row deleted | none | 11 passed |
| Pdupbackend | one row per first cell, in *Backend ids* | the `silero-vad` row twice | `backend` | 1 failed, 10 passed |
| Pdupci | the same, in *CI actions* | the `actions/checkout` row twice | `ci` | 1 failed, 10 passed |
| P503dup | one row per PEP 503 form in the distribution sections | a copy of the `hf-xet` row whose first cell is `` `hf_xet` `` | `pyproject`, `installed` | 2 failed, 9 passed |
| P503ok | a name that is not an alias is compared in PEP 503 form | the `faster-whisper` first cell written `faster_whisper` | none | 11 passed |
| Wext | every file of `.github/workflows` is `*.yml` or `*.yaml` | a `notes.txt` there | `ci` | 3 failed, 8 passed: `ci`, and `pyproject` and `holds`, which read the workflows for their `pip` lines |
| Wyaml | `*.yaml` is read | `tests.yml` renamed `tests.yaml` | none | 11 passed |
| WUSES | the word `uses` in any case | `- USES: actions/setup-python@v7` | `ci` | 1 failed, 10 passed |
| Wcomment | the workflow reader skips a comment line | `# - uses: example-org/example-action@v1` after the checkout step | none | 11 passed |
| Waddaction | I5, an action added | a step `- uses: example-org/example-action@v1` | `ci` | 1 failed, 10 passed |
| E2, review | a flow mapping fails | the `actions/setup-python` step as a flow mapping, its row deleted | `ci` | 1 failed, 10 passed |
| E3, review | I5, a ref changed | `actions/checkout@v7` → `@v8` | `ci` | 1 failed, 10 passed |
| E4, review | a pin word in another use fails | `readonly` before the `ASR_REV` assignment of `colab/m2_bench.sh` | `pinned` | 1 failed, 10 passed |
| E5, review | I4, a pin changed | another 40-digit hex `ASR_REV` | `pinned` | 1 failed, 10 passed |
| Sreponame | a `*_REPO` value of another kind fails | `ASR_REPO="whisper-large-v3"` | `pinned` | 1 failed, 10 passed |
| Sbrace | `${NAME}` is accepted | `echo "reference ASR at ${ASR_REV}"` in `colab/m2_bench.sh` | none | 11 passed |
| Saddpin | I4, a pin and a download added | `EXAMPLE_REPO="example-org/example-model"`, an `EXAMPLE_REV` of 40 `1` digits, and a `download_hf` of the two | `pinned` | 1 failed, 10 passed |
| E7, review | the `download_hf` URL is `https` | `http` in that URL | `pinned` | 1 failed, 10 passed |
| Stwice | the `download_hf` URL once per script | a second `download_hf` function in `colab/m2_bench.sh` | `pinned` | 1 failed, 10 passed |
| Shfhub, Shfcli, Shfdl, E8 (review) | `hf_hub_download`, `huggingface-cli`, `hf download` and `from_pretrained` have no accepted form | each one, on the reference ASR or `example-org/example-model`, in a new line of a script | `pinned` | 1 failed, 10 passed each |
| E6, review | every file of `colab/` is `*.sh` | a `colab/setup.bash` | `pinned` | 3 failed, 8 passed |
| Sfleurs, Sbackbone | I4, a pin of `fleurs` or `train.BACKBONES` | `DATASET_REVISION`, or the `revision` of the backbone, set to 40 `1` digits | `pinned` | 1 failed, 10 passed each |
| Sfrag | the Source link has no fragment | `#readme` after the Qwen link | `pinned` | 1 failed, 10 passed |
| Ipip3 | the token `pip3` | `pip3 install example-package` after the install of the `colab/m4_run.sh` setup | `pyproject`, `holds` | 2 failed, 9 passed |
| Ipip3ok | `pip3` before an accepted form | that install written with `pip3` | none | 11 passed |
| K10 | a split before the `pip` word leaves a whole line | the `-e` install of the workflow written as `python -m \` and then `pip install -e '.[dev]'` | none | 11 passed |
| K1 | `cache: pip` has no accepted form | `cache: pip` under the `with:` of `actions/setup-python` | `pyproject`, `holds` | 2 failed, 9 passed |
| K2 | `pip list` has none | `pip list --format=freeze` after the `colab/m4_run.sh` install | `pyproject`, `holds` | 2 failed, 9 passed |
| K3 | a command without the word `pip` is not a candidate | `pipx install example-package` there | none | 11 passed |
| K4 | the script reader skips a comment line | `# pip install example-package` there | none | 11 passed |
| K5 | a `pip` line outside a `run: \|` block fails | the `Install` block replaced by `run: python -m pip install -e '.[dev]'` | `pyproject`, `holds` | 2 failed, 9 passed |
| K9 | a URL in a workflow `run:` step is read by no reader ("What stays out") | `curl -fsSL https://example.org/model.bin -o model.bin` in the `Install` block | none | 11 passed |
| K6 | a requirement without `==` has no version compared | `setuptools>=77` → `setuptools>=81`; its row keeps `>= 77` in prose, which "Outside the promise" of R4-1 leaves out | none | 11 passed |
| K7 | `- run: \|` opens a block | the `Install` step written `- run: \|`, without its `name` | none | 11 passed |
| K8 | `run: \|-` does not | the `Install` step with `run: \|-` | `pyproject`, `holds` | 2 failed, 9 passed |
| E9, review | a requirement list holds strings | a `1` in `bench` | `pyproject`, `holds` | 2 failed, 9 passed |
| Tstr | an extra is a list | `wake = "openwakeword==0.6.0"` | `pyproject`, `holds` | 2 failed, 9 passed |
| Taddreq | I1, a requirement added | `"example-package>=1.0"` in `bench` | `pyproject`, `holds` | 2 failed, 9 passed |
| Tpinform | a requirement with `==` is `name==version` | `torch==2.15.0; sys_platform == 'linux'` in `pipeline` | `holds` | 1 failed, 10 passed |
| E13, review | I3, a backend id added | `example-stt` in `stt.BACKENDS` | `backend` | 1 failed, 10 passed |
| Jtopkey | the top keys of the manifest | a `note` key | `format` | 1 failed, 10 passed |
| Jreckey | the record names of `records` against `RECORDS` | a third record, `ci`, in `records` | `format` | 1 failed, 10 passed |
| E10 (review), Jrectext | `rule` and the record texts are strings | `rule` as an object; the `t23b` record text `1` | `format` | 1 failed, 10 passed each |
| Jdistobj | `distributions` is a list | `distributions` as an object | `format` | 4 failed, 7 passed: every test that reads the manifest |
| Jentrylist | each entry is an object | its first entry as a list of its values | `format` | 4 failed, 7 passed |
| Jvernum | `version` is a string | the `local-dev` `pytest` version as the number `9.2` | `format` | 2 failed, 9 passed: `installed` too |
| Jrecname | each `record` is one of `RECORDS` | that entry's `record` set to `ci` | `format` | 2 failed, 9 passed: `installed` too |
| Jlocalwheel | `wheel` is `null` for `local-dev` | a wheel name on that entry | `format` | 1 failed, 10 passed |
| Jspace | a space in a wheel name fails | a space inside the platform tag of the `torch` wheel | `format` | 1 failed, 10 passed |
| Jbuild, Jbuildok | the build tag starts with a digit | `-x1-` as the build tag of that wheel; `-1-` | `format` | 1 failed, 10 passed; 11 passed |
| E11, review | I2, a distribution added | an `example-package` 1.0 entry in the manifest | `installed` | 1 failed, 10 passed |
| E12, review | I2, a package of a run record | `example-package` 1.0 in `run.packages` of `m4-run.json` | `records` | 1 failed, 10 passed |
| Jscorelist, Jscorenull | `score_run` is absent, `null` or an object | `score_run` of `tts-piper-pt-faber.json` as a list; as `null` | `records` | 1 failed, 10 passed; 11 passed |
| Jpkgnum | the versions of `packages` are strings | `torch` as the number `2.15` in `run.packages` of `m4-run.json` | `records` | 1 failed, 10 passed |

The rows of R5-1 describe single commits, so their sentences ran on those trees:

| Tree | Red on the named test | 11 passed |
|---|---|---|
| `a106955` | N5yaml, N5dash, Y1, E2, WUSES and Wext, on `ci` | Wyaml, Wcomment |
| `d60e200` | N5shell, N5shadow, E4, S1, Nurl, E7, S2, S3, S4, Shfhub, Shfcli and Shfdl, on `pinned` | Sbrace; and S5, S6, S7 and Stwice, which `11e187a` closes |
| `62d4180` | Ntable, T1, Pblank, B3, E1, Pescape and Pfence: 8 failed, 3 passed | G8, which `c3112d6` closes |
| `837cc57` | P1 and Q1, on `pyproject` and `holds` | P2, which `11e187a` closes, and G1, which `4c1aeb0` closes |
| `5998103` | J1, Nrecords, Jscorelist and Jpkgnum on `records`; Nschema, E10, Jrectext and Jvernum on `format` | Jscorenull |
| `edb9e25` | N6path, W1, Jspace and Jbuild, on `format` | Jbuildok; G6, which `dd4fffe` closes; S5, S6, S7, P2 and F1, as R5-2 says; and Stwice |
| `11e187a` | the 37 of R4-3 and the 24 of R5-2, with the counts of their "New test" columns; Stwice, on `pinned` | none |
| `869cc6f` | none | the 24 of R5-2, its "Old test" column |

The YAML of N5yaml, N5dash and Y1 was read again on 2026-12-01 on the local machine, by a script outside the repo run with the system Python 3.12.3 and its PyYAML 6.0.1, outside the `.venv` and outside the tests. `yaml.safe_load` of each variant of `.github/workflows/tests.yml`, against the original: the second step of N5yaml and of Y1 is equal to the original one; that of N5dash has the same `uses` and `with`, and one more key, `id: test-python`.

#### R6-4. The sentences that changed or went

- "Why round 4 missed these": "by a token that is wider than every form" is now "by a token". The `pip` token of round 5 was not wider than a command split over two lines (finding 1).
- R4-1, `test_every_pyproject_requirement_has_a_row`: its install clause points at R5-0, and its Compares cell adds the pin of `wake` (G4, G5).
- R4-1, `test_the_manifest_is_well_formed`: the three tags (G6, G7).
- R4-1, `test_the_manifest_holds_every_recorded_requirement`: it leaves out `wake`, and it compares each name with a name of the manifest (M7 of R4-3, Taddreq). Both were in the code of `06b64ea`, not in the row.
- R5-0, I1: "added to or re-pinned in" is now "added to `pyproject.toml` or its `==` pin changed", since a floor is not compared (K6), and "installs" is now "installs with `pip`" (K3).
- R5-0: "The later task picks the form of its edit, so the tests must see it in any form that the tool reading the file accepts: bash, the YAML of the CI host, GFM, JSON or TOML." is gone. An install without the word `pip` (K3) and the evasions of "What stays out" are forms that bash and YAML accept and that no reader sees.
- R5-0: "it fails, and names the file and the line" is now "it fails" (finding 5): at `858315e` the message of Ntable is the section name, and that of Nschema is `assert (False)`. "Each reader finds its candidates by a token, outside a comment line (…), and accepts one form per token" is now "Each reader finds its candidates by a token and accepts only the forms that this list gives for that token", and the comment line belongs to the readers of `colab/` and the workflows (K4, Wcomment). The `THIRD_PARTY.md` reader has no comment line: a `## ` line with a pipe fails (G9). The download calls have four accepted forms.
- R5-0, installs: rewritten for `4c1aeb0` (G1–G3, P1, P2, Ipip3, Ipip3ok, K1–K5, K7, K8, K10).
- R5-0: "A false red on an honest edit costs one rewrite into the accepted form, and the message names the line" is now "costs a rewrite into an accepted form, or a reviewed change of the test when no accepted form fits, as for `cache: pip`" (K1).
- R5-1, rows 2, 3 and `837cc57`: each now names what still passed at its commit, and the commit that closes it (the second table of R6-3).
- R5-2, N5dash: "its row kept" (R6-2).
- Round 6 itself, after `11a6055`: the first sentence of "The sentences", which said that every reader sentence of round 5 and of round 6 was checked against a run, is gone, since R6-3 does not hold a run for every clause of those sentences. "A command split by a `\` or by a folded YAML scalar is none of them, so it fails" (R6-1) and its copy in R5-0 now say which split fails (K10). R6-2 no longer says that each failing assert is the check that its mutation targets. R6-1 adds `c5b9634` to finding 2 (G10).
- R5-2, after its table: "read each one as the same step as the original" is now "read each one as a step with the `uses` and the `with` of the original; N5yaml and Y1 add no key, and N5dash adds `id: test-python`" (finding 6, R6-3). "Each red was read from its message on the tree of `11e187a`: the line, the word, the URL or the value of that mutation, not another check." is gone: the message of Ntable names a section, and those of Nschema and E10 name no value.

#### What round 6 supersedes

- "What round 5 supersedes", the `tests/test_third_party.py` item: the file is now the one of `858315e`, sha256 `a803c5e6c1cef5506e57ab92e0f86dbe866b86ae30be69f5df749368ef24a953`.
- R4-1: the rows of `test_every_pyproject_requirement_has_a_row`, `test_the_manifest_is_well_formed` and `test_the_manifest_holds_every_recorded_requirement`; R5-0: I1, the paragraph after that list, "What a reader does", the installs item and the paragraph after the readers; "Why round 4 missed these"; R5-1 rows 2, 3 and `837cc57`; R5-2, the N5dash row and the paragraph after the table. Each is rewritten in place for round 6, and the text of `06b64ea` is in the history.
- The counts of R4-3 and R5-2 are unchanged at `858315e` (R6-2).
- `THIRD_PARTY.md`, `README.md` and the manifest are byte for byte the files of `869cc6f`, with the sha256 values that "What round 4 supersedes" gives.

#### Re-check rule of the plan fix (round 6)

The next review blocks only in three cases:

1. An honest, plausible edit of a later task that leaves `THIRD_PARTY.md` behind the entries I1–I5 of R3-1 with the whole suite green, shown with the mutation.
2. A false statement in a line that round 6 changed: the lines of `4c1aeb0`, `0c4b253`, `dd4fffe`, `c3112d6`, `11a6055`, `c5b9634`, `858315e` and of the `docs(plan)` commit after `858315e`.
3. A break of AGENTS.md.

Everything else is a note for the orchestrator. The `Author` header of the commits stays out, by the exception of finding 1 of round 3 ("Round 4 of T24").

### Round 7 of T24

Fixed on 2026-12-01 (UTC) on the local machine (Linux x86_64, 8 CPUs, Python 3.12.3), on top of `d09821a`. The review of round 6 returned CHANGES on `d09821a`, with three blocking findings and three notes. It confirmed the six findings of round 5, the 139 runs of R4-3, R5-2, R6-2 and R6-3, 876 passed at each of the eight round-6 commits, the scope and the leak search. The planner fixed round 7 directly, with no implementer.

#### R7-1. The findings, as edits

| Finding | Commit | Kind | What changed |
|---|---|---|---|
| 1 | `3703f67` | code | `_requirements` fails on a requirement with an `@`, such as `name @ <url>`, in `[build-system].requires`, `dependencies` and every extra. The `pyproject.toml` item of R5-0 says so. |
| 2 | `68aa177` | sentences, shrunk or gone | The docstring of `_run_blocks` names its lines: after a `run: \|` or `- run: \|` line, those that are blank or indented deeper than `run`, up to the first line that is neither. Its clause "YAML keeps the line breaks of such a block" and the clause of `_check_installs` "a line that YAML folds into the next one is not inside a `run: \|` block" are gone. R5-0 and R6-1 change the same way (R7-3). No code changed. |
| 3 | `017c4a4` | sentence, gone | "Any other install brings a distribution that `pyproject.toml` does not name." is gone from the docstring of `_check_installs`. No code changed. |
| note 5 | `db6ca08` | count | The count of the 139 runs is in R7-2. |

Notes 4 and 6 stay notes.

#### R7-2. Runs

Each run was made as in R6-2, by the script of R6-2, kept outside the repo, on 2026-12-01 on the local machine. For K1, K2, K5 and K8, that script still expected 11 passed and no named test; round 7 set them to the results of R6-3, 2 failed, 9 passed on `pyproject` and `holds` (note 5).

| # | Finding | Mutation | Whole suite at `d09821a` | Whole suite at `017c4a4` |
|---|---|---|---|---|
| D1 | 1, the review's | `"packaging @ git+https://github.com/example-org/packaging.git@<rev>"` added to `dependencies`, with 40 `1` digits as `<rev>` | 876 passed | 2 failed, 874 passed: `pyproject`, `holds` |
| D2 | 1 | `"packaging @ https://files.example.org/packaging-24.0-py3-none-any.whl"` added to `dependencies` | 876 passed | 2 failed, 874 passed: `pyproject`, `holds` |
| D3 | 1 | `"packaging @ https://files.example.org/packaging-24.0.tar.gz"` added to `bench` | 876 passed | 2 failed, 874 passed: `pyproject`, `holds` |
| D4 | 1 | D2 without spaces, `"packaging@https://files.example.org/packaging-24.0-py3-none-any.whl"` | 2 failed, 874 passed: `pyproject`, no row, and `holds`, not in the manifest | 2 failed, 874 passed: `pyproject`, `holds` |
| D5 | 1 | `setuptools>=77` in `[build-system].requires` replaced by `"setuptools @ https://files.example.org/setuptools-80.0.0-py3-none-any.whl"` | 876 passed | 2 failed, 874 passed: `pyproject`, `holds` |
| WFnested | 2, the review's | a step after `Lint` whose `env` holds `EXAMPLE: \|` with the lines `run: \|` and `pip install -e '.[dev]'`, and whose `run` is `echo "$EXAMPLE"` | 876 passed | 876 passed |
| PipNumpy | 3, the review's | `python -m pip install numpy` after the `-e` install of the workflow | 2 failed, 874 passed: `pyproject`, `holds` | 2 failed, 874 passed: `pyproject`, `holds` |

D1 to D4 give the same whole-suite counts at `3703f67`. WFnested stays green: `_run_blocks` reads lines and indentation, so the `run: |` line of the `env` block starts a block. Its YAML was read on 2026-12-01 on the local machine by a script outside the repo, with the system Python 3.12.3 and its PyYAML 6.0.1, outside the `.venv` and the tests: besides its `name`, the new step has `env`, whose `EXAMPLE` holds the two lines, and `run`, which is `echo "$EXAMPLE"`.

At `017c4a4`, with `tests/test_third_party.py` alone:

- the 37 mutations of R4-3 and the 24 of R5-2 give the counts of their "New test" columns, each red on its named test;
- D5 gives 2 failed, 9 passed on `pyproject` and `holds`. I3upgrade, `python -m pip3 install --upgrade pip` in the workflow, and I3uninstall, `pip3 uninstall -y torchaudio torchvision torchao` in `colab/m2_bench.sh`, give 11 passed, as Ipip3ok does;
- G1, G4, G6 and G8 give the counts of R6-2. With the whole suite, G1 gives 2 failed, 874 passed, G4 and G6 1 failed, 875 passed, and G8 8 failed, 868 passed;
- the 139 runs of R4-3, R5-2, R6-2 (with the review's G1 under another package name) and R6-3 give 125 red on their named tests and 14 green, with 11 passed: K3, K4, K6, K7, K9, K10, Phostdel, P503ok, Wyaml, Wcomment, Sbrace, Ipip3ok, Jbuildok and Jscorenull. Each of the 139 gives the same count and the same failed tests as the review's run at `d09821a`.

#### R7-3. The sentences that changed or went

- `_requirements`, docstring: "a requirement with an `@`, such as `name @ <url>`," is added to what fails (D1–D5).
- `_run_blocks`, docstring: shrunk. "; YAML keeps the line breaks of such a block" is gone; a block starts after a `run: |` or `- run: |` line and ends at the first line that is neither blank nor deeper than `run` (K5, K7, K8, G3, WFnested).
- `_check_installs`, docstring: two sentences gone. "and a line that YAML folds into the next one is not inside a `run: |` block" (finding 2), and "Any other install brings a distribution that `pyproject.toml` does not name." (finding 3, PipNumpy).
- R5-0, `pyproject.toml`: "lists of strings" is now "lists of strings without an `@`" (D1–D5).
- R5-0, installs: shrunk. "inside a block whose header line is exactly `run: |` (or `- run: |`), since YAML keeps the line breaks of that block; under `run: |-` it fails" is now the definition of the `_run_blocks` docstring. "outside a `run: |` block, which YAML may fold into the next line" is now "of a workflow outside such a block". "that installs nothing" is now "in another form": `pip uninstall -y <names>` installs nothing and is accepted (K1, K2, PipNumpy). "; `pip3` may stand for its first `pip`" is added (Ipip3ok, I3upgrade, I3uninstall).
- R6-1, finding 1: shrunk. "a line that YAML folds into the next one" is now "the `pip` line of G3, under `run: >`", and "A split before the `pip` word leaves a whole accepted line (K10)" is now "In K10, a split before the `pip` word leaves a whole accepted line".

#### What round 7 supersedes

- "What round 6 supersedes", the `tests/test_third_party.py` item: the file is now the one of `017c4a4`, sha256 `fbe2685105d90bf32b608c53cb6f8cb30bdcf8bfab9a89ea948523fcf61cee9e`.
- R5-0, the installs and `pyproject.toml` items, and the R6-1 row of finding 1, are rewritten in place for round 7; the text of `d09821a` is in the history.
- `THIRD_PARTY.md`, `README.md` and the manifest are byte for byte the files of `869cc6f`.

#### Re-check rule of the plan fix (round 7)

The next review blocks only in three cases:

1. An honest, plausible edit of a later task that leaves `THIRD_PARTY.md` behind the entries I1–I5 of R3-1 with the whole suite green, shown with the mutation.
2. A false statement in a line that round 7 changed: the lines of `3703f67`, `68aa177`, `017c4a4` and of the `docs(plan)` commits after `017c4a4`.
3. A break of AGENTS.md.

Everything else is a note for the orchestrator. The `Author` header of the commits stays out, by the exception of finding 1 of round 3 ("Round 4 of T24").

### Round 8 of T24

Fixed on 2026-12-01 (UTC) on the local machine (Linux x86_64, 8 CPUs, Python 3.12.3), on top of `fbb98b6`. The re-check of round 7 returned CHANGES on `fbb98b6`, with one blocking finding and one note. It confirmed the three blocking findings and note 5 of round 6, the 139 runs, the 61 mutations, requirements with a PEP 508 marker or extra, edits of I2 to I5, 876 passed at each commit, the scope and the leak search. The planner fixed round 8 directly, with no implementer.

The install reader read only the `pip` command line, but pip takes its options from two more channels: its environment variables and its configuration files. Round 8 names the three channels in R5-0, refuses the `PIP_` variables and names what stays out. The accepted `pip install -e` line also runs the setuptools build backend, which reads a `setup.py` or `setup.cfg` beside `pyproject.toml`; the planner's check of the class found that, and round 8 refuses both files.

#### R8-1. The finding, as an edit

| Finding | Commit | Kind | What changed |
|---|---|---|---|
| 1 | `57b3342` | code | The install reader takes a word that starts with `PIP_` as a token beside the word `pip`, so its line must be an accepted form; `pip uninstall -y` accepts one as a name (finding 3 of the round-8 re-check; round 9 removes this reader). `f8cb8ef` writes the class into the installs item and "What stays out" of R5-0. |
| the class | `04c8f88` | code | `_requirements` fails on a `setup.py` or `setup.cfg` at the root. The `pyproject.toml` item of R5-0 says so. |
| note 2 | — | none | No sentence changed: R5-0 already says that `pip3` may stand for its first `pip`. The message of `db6ca08` is not rewritten. |

#### R8-2. The class and its runs

| Channel | Reader | Runs |
|---|---|---|
| an option on the command line, such as `-r` | fails: another form | Creq |
| a `PIP_` environment variable, `PIP_CONFIG_FILE` included | fails: the `PIP_` token | E1, E2 |
| `pip config`, or a line that names a configuration file at one of its paths | fails: the word `pip` | Cconfig, Cwrite |
| a configuration file found by its path, through `HOME`, `XDG_CONFIG_HOME`, `XDG_CONFIG_DIRS` or a virtual environment | stays out (R5-0) | Xxdg |
| another installer, with its variables and files | stays out (R5-0) | K3 of R6-3 |
| the build backend: the `setup_requires` of a `setup.py` or `setup.cfg` | fails: the file | Bsetup, Bcfg |
| the build backend: a `dependencies` list moved to `[tool.setuptools.dynamic]` | fails: `[project]` has no `dependencies` | Bdynamic |

The class and the plausible test of the re-check rule below are recorded as "recomendado, aplicado com a autorização do dono", that is, recommended, applied with the owner's authorization (owner, 2026-11-29: "o que preciso decidir? só faz o recomendado aí"). The owner did not choose them.

Each run was made as in R6-2, by the script of R7-2 with these rows added, kept outside the repo, on 2026-12-01 on the local machine. A file that a row names is added to the copy, at the path it gives from the root. `example-package==1.0` stands for the package of the review's run.

| # | Channel | Mutation | Whole suite at `fbb98b6` | at `57b3342` | at `04c8f88` |
|---|---|---|---|---|---|
| E1 | `PIP_` variable, the review's | an `env` with `PIP_REQUIREMENT: requirements-ci.txt` in the `Install` step of the workflow, and `requirements-ci.txt` with `example-package==1.0` | 876 passed | 2 failed, 874 passed | 2 failed, 874 passed |
| E2 | `PIP_` variable, the planner's | `export PIP_CONFIG_FILE=install.conf` before the `pip install` of `colab/m4_run.sh`; `install.conf` with `[install]` and `requirement = requirements-colab.txt`; and `requirements-colab.txt` with `example-package==1.0` | 876 passed | 2 failed, 874 passed | 2 failed, 874 passed |
| Creq | command line | `-r requirements-ci.txt` after the `-e` install of the workflow, and that file | 2 failed, 874 passed | 2 failed, 874 passed | 2 failed, 874 passed |
| Cconfig | `pip config` | `python -m pip config set install.requirement requirements-ci.txt` before that install, and that file | 2 failed, 874 passed | 2 failed, 874 passed | 2 failed, 874 passed |
| Cwrite | a configuration file at its path | a `printf` of `[install]` and `requirement = requirements-colab.txt` into `"$HOME/.config/pip/pip.conf"`, before the `pip install` of `colab/m4_run.sh`, and that file | 2 failed, 874 passed | 2 failed, 874 passed | 2 failed, 874 passed |
| Xxdg | stays out | a top-level `env` of the workflow with `XDG_CONFIG_HOME: ${{ github.workspace }}/ci-config`; `ci-config/pip/pip.conf` with `[install]` and `requirement = requirements-ci.txt`; and that file | 876 passed | 876 passed | 876 passed |
| Bsetup | build backend | a `setup.py` that calls `setup(setup_requires=["example-package==1.0"])` | 876 passed | 876 passed | 2 failed, 874 passed |
| Bcfg | build backend | a `setup.cfg` with `[options]` and `setup_requires = example-package==1.0` | 876 passed | 876 passed | 2 failed, 874 passed |
| Bdynamic | build backend | `"dependencies"` added to `dynamic`, the `dependencies` line of `[project]` removed, and `dependencies = { file = ["requirements-ci.txt"] }` under `[tool.setuptools.dynamic]`, with `numpy` and `example-package==1.0` in that file | 2 failed, 874 passed | 2 failed, 874 passed | 2 failed, 874 passed |

Every failed run fails `pyproject` and `holds`, and no other test. With `tests/test_third_party.py` alone, each run gives 11 passed where the whole suite gives 876 passed, and 2 failed, 9 passed where it gives 2 failed, 874 passed. The review's run, E1 with the review's own package in `requirements-ci.txt`, repeated here, gives the counts of E1 at the three commits.

pip reads these channels. On 2026-12-01 on the local machine, with pip 24.0 of the `.venv`, a script outside the repo ran `create_command("install").parse_args` under `env -i`, with a home folder without pip configuration, and read each requirements file with `parse_requirements`; nothing was installed. On `-e .[dev]` it got `example-package==1.0` under `PIP_REQUIREMENT=requirements-ci.txt` and under `XDG_CONFIG_HOME` set to the `ci-config` folder of Xxdg, and no requirements file without them; on `-e .[bench,train,pipeline]` it got `example-package==1.0` under `PIP_CONFIG_FILE=install.conf`.

The build backend reads `setup.py` and `setup.cfg`. On 2026-12-01 on the local machine, setuptools 80.9.0, downloaded into a scratch folder outside the `.venv` and run by the system Python 3.12.3, returned `['example-package==1.0']` from `build_meta.get_requires_for_build_editable` on a copy of `57b3342` with the file of Bsetup, and again with the file of Bcfg. Its metadata step failed on `packaging.licenses`, which the `packaging` of that Python lacks, and so did the same call on the copy without either file; nothing was installed.

At `57b3342` and at `04c8f88`, with `tests/test_third_party.py` alone:

- the 37 mutations of R4-3 and the 24 of R5-2 give the counts of their "New test" columns, each red on its named test;
- the 139 runs of R4-3, R5-2, R6-2 and R6-3 give the same count and the same failed tests as at `017c4a4` (R7-2): 125 red and 14 green;
- D1–D5 and PipNumpy give 2 failed, 9 passed on `pyproject` and `holds`; WFnested, I3upgrade and I3uninstall give 11 passed.

With the whole suite at `57b3342` and at `04c8f88`, D1–D5 and PipNumpy give 2 failed, 874 passed on `pyproject` and `holds`, WFnested 876 passed, G1 2 failed, 874 passed, G4 and G6 1 failed, 875 passed, and G8 8 failed, 868 passed, as in R7-2.

#### What round 8 supersedes

- "What round 7 supersedes", the `tests/test_third_party.py` item: the file is now the one of `04c8f88`, sha256 `0c22aa245face63b51bd6f6ff341d78f63c4c24b1b44e9fa8094ebcc197ebf1e`.
- R5-0, the installs and `pyproject.toml` items and "What stays out", gain round 8 in place; the text of `fbb98b6` is in the history.
- `THIRD_PARTY.md`, `README.md` and the manifest are byte for byte the files of `869cc6f`.

#### Re-check rule of the plan fix (round 8)

The next review blocks only in three cases:

1. An honest, plausible edit of a later task that leaves `THIRD_PARTY.md` behind the entries I1–I5 of R3-1 with the whole suite green, shown with the mutation. The edit is plausible when, for each mechanism it uses (a command, an option, an environment variable, a file), the finding cites a line of this repository that already uses it, or the section of the official documentation of the tool that reads it which gives it as a way to pass that tool an input. A mechanism that "What stays out" of R5-0 names is a note, whatever it cites.
2. A false statement in a line that round 8 changed: the lines of `57b3342`, `04c8f88` and of the `docs(plan)` commits after `57b3342`.
3. A break of AGENTS.md.

Everything else is a note for the orchestrator. The `Author` header of the commits stays out, by the exception of finding 1 of round 3 ("Round 4 of T24").

### Round 9 of T24

Fixed on 2026-12-01 (UTC) on the local machine (Linux x86_64, 8 CPUs, Python 3.12.3), on top of `707e60e`. The re-check of round 8 returned CHANGES on `707e60e`, with four blocking findings and one note. It confirmed the reproduction of `PIP_REQUIREMENT`, E2, Bsetup, Bcfg, Creq, Cconfig, Cwrite, Bdynamic, D1, G1, PipNumpy and a sample of the 61, 876 passed at each commit, the scope, the leak search and the record of the owner's authorization. The planner fixed round 9 directly, with no implementer.

#### R9-0. I1 by its result

Since round 5, each round found one more channel by which pip installs: a continued line, `name @ <url>`, `PIP_REQUIREMENT`, `setup.py`, and now a local build backend and the `working-directory` of a step. Each of them is documented somewhere, so a reader of the channels has no end. Round 9 reads I1 by what ends up installed:

- **Declared:** the requirement lists of `pyproject.toml`, read whole as before (R3-1 I1 and R5-0), with the `@` refusal.
- **Installed:** every distribution of the environment that runs the suite, this project left out, has a distribution row, by name (`test_every_distribution_of_this_environment_has_a_row`), and, from `8f7b2ad` on, none of them may have a `direct_url.json` (PEP 610), which pip writes for an install from a URL, a path or a VCS. In CI that is the hosted Python with what the workflow installed into it before its Test step.
- **Out:** an environment that does not run the suite: what a Colab script installs (it reaches the tests when its run is recorded in the manifest, I2), a step after Test, another job or workflow, and the build environment of pip, with what a backend, a `setup.py` or a `setup.cfg` adds to it. The versions are not compared (O6), nor the index that a release came from: pip writes no `direct_url.json` for an install by name from an index or from `--find-links` (base and Dfind of R9-2). "What stays out" of R5-0 says so.
- **The cost:** an edit of a Colab script that installs a new distribution stays green until its run is recorded (P1, P2, V1colab, Ipip3, E2config and Cwrite of R9-2); a listed name installed by name from `--find-links` stays green (Dfind); and an edit of the workflow fails in CI, not in the local `.venv`. A workflow install of a listed name from a URL, such as a fork, stayed green at `7135ea6` (Durl), where the `@` refusal makes the same requirement red in `pyproject.toml` (D1); from `8f7b2ad` on it fails too.
- **The local `.venv`.** The test reads the environment that runs the suite, whoever installed into it, so a tool installed into the local `.venv` turns the suite red when it installs a distribution without a row (Tool of R9-2) or one with a `direct_url.json` (Durl and Dvcs of the `ead197e` table of R9-2), and leaves it green when each distribution it installs has a row and no `direct_url.json` (ToolListed of R10-2). That is intended: the `local-dev` record of the manifest is the `pip list` of that `.venv`, installed with `pip install -e '.[dev]'`. In a fresh venv built by the `Install` step at `ead197e`, `python -m pip install <tool>`, a REPL tool from PyPI that installs itself and five dependencies, none with a row, gave 1 failed, 994 passed (Tool of R9-2). With `-q` the message shows two of the six names and `Left contains 6 more items`; `python -m pytest -vv tests/test_third_party.py::test_every_distribution_of_this_environment_has_a_row` names all six. `python -m pip uninstall -y` of those six gave 995 passed (ToolGone), and the venv that never held the tool gives 995 passed (base), so a tool kept in another environment is not read. I1 asks a row for each requirement that `pyproject.toml` declares (Declared above) and for each distribution of the environment that runs the suite, this project left out (Installed above), whether or not that distribution is a requirement. An extra of `pyproject.toml` other than `dev`, installed into the `.venv`: not run.

R9-0 is recorded as "recomendado, aplicado com a autorização do dono", that is, recommended, applied with the owner's authorization (owner, 2026-11-29: "o que preciso decidir? só faz o recomendado aí"). The owner did not choose it. The three questions that `7413094` left to the orchestrator are recorded the same way, as "recomendado, aplicado com a autorização do dono" (owner, 2026-11-29: "o que preciso decidir? só faz o recomendado aí"), and the owner did not choose them either: the comparisons get cases (R9-1), a `direct_url.json` fails ("Installed" above), and a tool in the local `.venv` turns the suite red when it installs a distribution without a row or one with a `direct_url.json` ("The local `.venv`" above).

#### R9-1. The findings, as edits

| Finding | Commit | What changed |
|---|---|---|
| 1, a local build backend | `f7ff335` | Outside I1 by R9-0: pip installs build requirements into a build environment that it removes after the build. The `setup.py` and `setup.cfg` refusal of `04c8f88`, which guarded the same environment, is gone, and no backend rule was added. |
| 2, `working-directory` | `f7ff335` | Covered by R9-0: the step installs `example-ci-tools` and the review's own package into the environment that runs the suite, and the new test fails on both (R9-2). |
| 3, `uninstall -y PIP_example` | `f7ff335` | The reader of the `pip` lines is gone with its `PIP_` token and its docstring (`_check_installs`, `_run_blocks`, `PIP_WORD`, `PIP_LINE`, `RUN_BLOCK`), and so are the installs item of R5-0 and its sentence. The R8-1 row now says that `pip uninstall -y` accepted a `PIP_` word as a name. |
| 4, cases in the suite | `456ffa2`, `7135ea6` | `tests/test_third_party_refusals.py` holds a case for each reading rule: each assert of a reader that refuses a form, a type or a structure, and each alternative of a token pattern (`456ffa2`); and each anchor or bound of an accepted form, which a loosened rule (a `fullmatch` made a `match`, an end anchor or a lookaround dropped, a backreference widened, the wheel build tag or tag component relaxed) would let through (`7135ea6`; 28 more of them got a case in `d39401b`, R10-2). A case writes small valid inputs to a temporary folder, makes one edit (from `d39401b` on, two for a case of `FIRST_EDITS`), points the path constants of `test_third_party` there and expects one reader or test to fail with the message of its rule; `test_the_valid_inputs_pass` checks that the inputs without an edit pass. The asserts that shared a message now have their own. The comparisons of R4-1 are not reading rules; they got their own cases later (the comparisons row below). |
| note 5, Xxdg | `f7ff335` | Covered by R9-0 (R9-2). |
| left open, Durl | `8f7b2ad` | `_unlisted_distributions` fails, with its own message, on a distribution other than this project that has a `direct_url.json` (PEP 610); the case `installed from a URL` gives `a` that file. The valid tree gives this project an editable `direct_url.json`, as `pip install -e` writes one, so `test_the_valid_inputs_pass` shows that the project is left out. |
| left open, the comparisons | `ead197e` | A case for each comparison of R4-1. The unit is each last assert of a test, each condition that records a missing row, a missing manifest entry or a wrong cell, and each condition of `_row_for`, `_states` and `_repository` that refuses a value, each removed alone by dropping it or by making it accept everything. Each case calls a test, not a helper. The valid tree now has tables with the real cell positions (`Used for`, `Licence`, `Commercial use`, `Source` and `Version` at cells 1 to 5), a `wake` extra pinned through the `torch` alias, and the registries pointed at tree values (`REGISTRIES`), so `test_the_valid_inputs_pass` runs every test. Twenty-two cases cover the 32 conditions (R9-2). The host check and the two-segment check of `_repository` are outside the unit: removed alone, neither lets a link pass that it refused, since the repository it returns holds the host and both segments and every pin has the host `huggingface.co` or `github.com` and a non-empty owner and name; without the two-segment check, a link of one segment raises `IndexError` instead of failing the comparison (R9-2). The table cases that named the two-cell rows of `456ffa2` now name rows of the new tables. |
| left open, the local `.venv` | none | Intended (R9-0). |

#### R9-2. Runs

All on 2026-12-01 on the local machine, by scripts outside the repo.

**The environment of CI.** The last green run of the workflow before round 9, `46319932188` on `231c20d`, set up CPython 3.11.18 and 3.13.18. Their `actions/python-versions` archives hold `pip` and, for 3.11 only, `setuptools` 79.0.1; the workflow then installed `hybrid-voice-kit`, `iniconfig`, `numpy`, `packaging`, `pluggy`, `pygments`, `pytest` and `ruff` (its log). Each of these but `hybrid-voice-kit`, which R9-0 leaves out, has a row. Neither archive holds a `direct_url.json` (the `linux-26.04-x64` ones, the image of that run, read on 2026-12-01), and its `setup.sh` reinstalls `pip` by name (`pip install --upgrade --force-reinstall pip`). The new test has not run in CI: these commits are not pushed.

**The Install step, mutated, in a fresh environment.** For each row but Durl, which ran at `7135ea6`, a `git archive` of `456ffa2` got the mutation; a new `python3.12 -m venv` outside the repo (the system Python 3.12.3, not the 3.11 and 3.13 of CI), with `HOME` and the pip cache in scratch folders, ran the commands of the mutated `Install` step with its `env` and `working-directory`; then that venv ran `python -m pytest -q` in the copy. `<package>==<version>`, the review's own package pinned to one version, stands for a distribution without a row.

| # | Mutation | Installed beyond the base | Whole suite |
|---|---|---|---|
| base | none | nothing: `pip` 26.3 and the eight of the workflow, as in CI 3.13 | 956 passed |
| R9wd | finding 2: a step `working-directory: ci-tools` with `python -m pip install -e '.[dev]'`, and `ci-tools/pyproject.toml` with `dev = ["<package>==<version>"]` | `<package>`, `example-ci-tools` | 1 failed, 955 passed: the new test, on both |
| E1review | the reproduction of `PIP_REQUIREMENT`: `env: PIP_REQUIREMENT: requirements-ci.txt` in `Install` | `<package>` | 1 failed, 955 passed: the new test |
| Xxdg | note 5: a top-level `env: XDG_CONFIG_HOME` with `ci-config/pip/pip.conf` naming `requirements-ci.txt` | `<package>` | 1 failed, 955 passed: the new test |
| Creq | `-r requirements-ci.txt` after the `-e` install | `<package>` | 1 failed, 955 passed: the new test |
| V1wf | `python -m pip \` and `install <package>==<version>` on the next line, after the `-e` install | `<package>` | 1 failed, 955 passed: the new test |
| PipNumpy | `python -m pip install numpy` after the `-e` install | nothing: `numpy` was there | 956 passed |
| R9uninstall | finding 3: `python -m pip uninstall -y PIP_example` after the `-e` install | nothing; pip skips the name, not installed | 956 passed |
| R9backend | finding 1: `build-backend = "backend"`, `backend-path = ["_custom_build"]` and the review's wrapper, which adds `<package>==<version>` to `get_requires_for_build_editable` | nothing; pip logs `Installing backend dependencies` for the build | 956 passed: outside I1 (R9-0) |
| Bsetup | a `setup.py` with `setup_requires=["<package>==<version>"]` | nothing; pip logs `Installing backend dependencies` for the build | 956 passed: outside I1 (R9-0) |
| Durl | at `7135ea6`: `python -m pip install "packaging @ <the PyPI URL of the packaging 24.0 wheel>"` after the `-e` install | nothing new: `packaging` 24.0 from a URL replaces 26.4 | 972 passed: outside I1 at `7135ea6`; from `8f7b2ad` on it fails (below) |

At `ead197e`, in the same way:

| # | Change to the `Install` step | Installed beyond the base | Whole suite |
|---|---|---|---|
| base | none | nothing: `pip` 26.3 and the eight of the workflow | 995 passed |
| Durl | `python -m pip install "packaging @ <the PyPI URL of the packaging 24.0 wheel>"` after the `-e` install | nothing new: `packaging` 24.0 from a URL, with a `direct_url.json` | 1 failed, 994 passed: the new test, `installed from a URL: ['packaging']` |
| Dvcs | at `cd92a5c`, whose tests are those of `ead197e`: `python -m pip install "packaging @ git+https://github.com/pypa/packaging@24.0"` after the `-e` install | nothing new: `packaging` 24.0 from git, with a `direct_url.json` that holds `vcs_info` | 1 failed, 994 passed: the new test, `installed from a URL: ['packaging']` |
| Dfind | `python -m pip download --no-deps -d ../wheels packaging==24.0` and `python -m pip install --no-index --find-links ../wheels packaging==24.0` after the `-e` install | nothing new: `packaging` 24.0 by name, without a `direct_url.json` | 995 passed: outside I1 (R9-0) |
| Tool | `python -m pip install <tool>`, a REPL tool from PyPI, after the `-e` install | `<tool>` and five dependencies, none with a row | 1 failed, 994 passed: the new test, on the six |
| ToolGone | Tool, then `python -m pip uninstall -y` of those six | nothing | 995 passed |

For a path, the `direct_url.json` of this project in the local `.venv`, which `pip install -e '.[dev]'` installed, holds `dir_info` with `editable: true` and a `file://` URL.

**Each rule removed alone.** For each of the 82 rules and pattern alternatives, a copy of `456ffa2` got `tests/test_third_party.py` with that rule removed (an assert made `pass`, one condition of an assert dropped, or one alternative cut from its pattern), and the case of that rule failed: 82 of 82 with the two T24 files, and 82 of 82 with the whole suite, 69 of them as 1 failed, 955 passed. At `7135ea6`, the same 82 and 17 loosenings (`fullmatch` made `match` for a row, a delimiter cell, a pin, an assignment, a pin value, a release URL, a `uses` line and an action; the end of the REV argument, the two backreferences, both lookarounds of `import snapshot_download` and the `$` of the `download_hf() {` definition dropped or widened; the closing brace of `${NAME}`; the wheel build tag and tag component) give 99 of 99 with the two T24 files, and 99 of 99 with the whole suite, 77 of them as 1 failed, 971 passed. At `ead197e`, the 99 and the `direct_url.json` rule of `8f7b2ad` give 100 of 100 with the two T24 files, and 100 of 100 with the whole suite, 77 of them as 1 failed, 994 passed.

**The comparisons.** At `7135ea6`, each of 16 comparisons of R4-1 was removed alone: the eleven last comparisons of the ten tests that end in one (two in `test_openwakeword_and_tflite_are_runtimes`), the pin of an unrecorded extra, the `local-dev` label, the exact alias lookup, the `https` scheme and the query or fragment of a Source link. With the whole suite, the alias lookup gives 2 failed, 970 passed, on the committed table; the other 15 give 972 passed. At `ead197e`, each of the 32 comparisons of R9-1 was removed alone: the 16 above, with the query and the fragment apart, and 15 more, namely the `no row` of the requirement test and of the installed test, the PEP 503 match of `_row_for`, the stated pin of `wake`, the backend filter, the manifest name and pin, the `_states` call and its token, the `_quotes` call, the run pair, the pinned pair, the one-URL check of a Source link, and the action and ref checks. Each turned the case of its comparison red: 32 of 32 with the two T24 files, and 32 of 32 with the whole suite, 21 of them as 1 failed, 994 passed. The host and the two-segment checks of `_repository`, removed alone, give 130 passed with the two files and 995 passed with the whole suite. With the Source of the `m` row of the valid tree cut to one segment, `https://huggingface.co/o`, `test_the_valid_inputs_pass` fails on the missing pin with the two-segment check, and raises `IndexError` without it; dropping its `datasets/` branch makes `test_the_valid_inputs_pass`, `test_every_pinned_download_has_a_model_row` and four Source link cases fail.

**The earlier runs.** The script of R8-2, with the three mutations of the review added (R9backend, R9wd, R9uninstall) and its counts set to the twelve tests of `tests/test_third_party.py`, ran its 161 mutations at `456ffa2`, with that file alone:

- 124 give their expected result with one more passed test: among them 34 of the 37 of R4-3 and 19 of the 24 of R5-2, red on their named tests; D1–D5 and Bdynamic, 2 failed, 10 passed; the greens of R7-2 and R8-2, Xxdg included; and R9backend, R9wd and R9uninstall, 12 passed.
- 14 that break a table (B2, B3, B4, Ntable, T1, V4head, O4head, E1html, Pfence, Pescape, Pblank, Pdelim, Phost, P503dup) fail one more test, the new one, which reads the table too. 3 that add a file to `colab/` or the workflows (F1, E6ext, Wext) fail only their named test: `_requirements` no longer reads those folders.
- 20 that install through `pip` give 12 passed and no longer make sense in the `.venv`, whose environment no edit of a workflow or a script changes. V1wf, V1wfg, O1fold, K5oneline, K8strip, PipNumpy, E1env, Creq, Cconfig and E1review are workflow installs, which the new test judges in the environment that the workflow builds; V1wf, PipNumpy, Creq and E1review ran there (table above). P1, P2, V1colab, Ipip3, E2config and Cwrite are Colab installs, outside I1 by R9-0. K1cache and K2list install nothing. Bsetup and Bcfg reach only the build environment, outside I1 by R9-0.

With the whole suite at `456ffa2`, D1 gives 2 failed, 954 passed (`pyproject` and `holds`).

#### What round 9 supersedes

- R5-0: I1, the installs item, the `pyproject.toml` item, the paragraph after the list and an item of "What stays out" are rewritten in place for round 9. R4-1 counts nine tests that read `THIRD_PARTY.md`, gains the row of the new test and loses the installs. For `8f7b2ad`, the environment item and "What stays out" of R5-0 and that row of R4-1 are rewritten again, for the `direct_url.json` refusal. The text of `707e60e` is in the history.
- R5-1, R5-2, R6-1 to R6-3, R7-1 to R7-3, R8-1 and R8-2 record the reader of the `pip` lines and the `setup.py` and `setup.cfg` refusal at their commits; from `f7ff335` on, both are gone.
- "What round 8 supersedes", the `tests/test_third_party.py` item: the file is now the one of `456ffa2`, sha256 `4a2d002c85f318af081c0f3f0d7e051ff7b6a9ab3a81b5c071577cafda6616cb`; it is unchanged at `7135ea6`, and at `8f7b2ad` it is sha256 `b664cf1fa86a1d6f5f8f119c57490f01daa8bf3503648e157dc446449ea64a93`. `tests/test_third_party_refusals.py` is new: at `7135ea6` its sha256 is `2327f2c608dfa70a508ea894d52abf0c348dbffa1225ca8278e145101e3b409f`, and at `ead197e` it is `e9e307039101dde343a96ba8b9a8a46e1c17aa8bf0e049bd2059d9fe0ae63673`.
- `THIRD_PARTY.md`, `README.md`, the manifest, `pyproject.toml` and the workflow are byte for byte the files of `869cc6f`.

#### Re-check rule of the plan fix (round 9)

The next review checks findings 1 to 4, note 5 and the three questions left open at the commits of R9-1, and blocks only in three cases:

1. An honest, plausible edit of a later task that leaves `THIRD_PARTY.md` behind I1–I5 with the whole suite green, by the boundary of R9-0. For the installed part of I1, the suite is the one that runs in the environment that the edited workflow builds, shown as R9-2 does or by the log and `pip list` of that environment. An edit whose distribution lands only where R9-0 puts it out is a note. Plausible keeps its round-8 meaning.
2. A false statement in a line that round 9 changed: the lines of `f7ff335`, `456ffa2`, `7135ea6`, `8f7b2ad`, `ead197e` and of the `docs(plan)` commits after `456ffa2`.
3. A break of AGENTS.md. A reading rule or a comparison of `tests/test_third_party.py`, as R9-1 defines them, without a case in `tests/test_third_party_refusals.py` that fails when it is removed alone, is one.

Everything else is a note for the orchestrator. The `Author` header of the commits stays out, by the exception of finding 1 of round 3 ("Round 4 of T24").

### Round 10 of T24

Fixed on 2026-12-01 (UTC) on the local machine (Linux x86_64, 8 CPUs, Python 3.12.3), on top of `5019254`. The re-check of round 9 returned CHANGES on `5019254`, with four blocking findings. No reproduction of the re-check blocked under case 1 inside the boundary of R9-0. The planner fixed round 10 directly, with no implementer.

#### R10-1. The findings, as edits

| Finding | Commit | What changed |
|---|---|---|
| 1, a package name in the reproductions | the `docs(plan)` commits after `d39401b` | R9-1 and R9-2 call the review's package "the review's own package" or `<package>`. Under the same rule of AGENTS.md, the planner also replaced the REPL tool of Tool and ToolGone and its five dependencies, which have no row either, with `<tool>` and "five dependencies" in R9-0 and R9-2. The names stay in the history: the package came in with `63cd20c`, the tool and its dependencies with `cd92a5c`. No commit message holds them. This is a note for T25. |
| 2, two bounds without a case | `d39401b` | A case for each of 28 bounds and anchors of an accepted form, the two of the review among them (R10-2). For the two bounds of an `==` pin, a case of `FIRST_EDITS` makes a first edit before its own. R9-1 row 4 now points here. |
| 3, a tool in the local `.venv` | the `docs(plan)` commits after `d39401b` | R9-0 now says when such a tool turns the suite red: when it installs a distribution without a row, or one with a `direct_url.json`. It stays green when each distribution it installs has a row and no `direct_url.json` (ToolListed, R10-2). |
| 4, three references | the `docs(plan)` commits after `d39401b` | The environment test is now the first row of R4-1, so the two rows that said "the first test" now name `test_every_pyproject_requirement_has_a_row`: the `holds` row and the row of the installed test. R9-2 leaves `hybrid-voice-kit` out of "has a row", as R9-0 does. It also names Durl as the row that ran at `7135ea6`. |

These lines are rewritten in place. The text of `5019254` is in the history. At `d39401b`, `tests/test_third_party.py` is the file of `8f7b2ad`, and `tests/test_third_party_refusals.py` has sha256 `14dead06d2d78cbec6f29444abe0b9ffc8161ba469f3f452660188bfdb18487b`.

#### R10-2. Runs

All on 2026-12-01 on the local machine, by scripts outside the repo.

**The bounds and anchors of the accepted forms.** The unit is every pattern of an accepted form: those that a reader matches whole, `TABLE_ROW`, `ASSIGNMENT`, `PIN_VALUE`, `FUNCTION`, `RELEASE_URL`, `USES_STEP`, `ACTION` and `WHEEL` and the inline patterns of a delimiter cell, an `==` pin and a manifest version, and `DOWNLOAD_CALL`, which a reader matches from the start of a call. The token patterns are out (`PIN_NAME`, `URL`, `DOWNLOADER`, `USES_WORD` and the tag pattern); their alternatives have had cases since `456ffa2`. A script reads those patterns from `tests/test_third_party.py` and loosens each `+`, `?` and `{n}` and each anchor outside a character class and an escape, one at a time (a `*` has no bound to loosen):

- a `+` becomes `*`, and a `?` becomes `{0,2}`;
- `{40}` becomes `{39,40}` and `{40,41}`, and `{3}` becomes `{2,3}` and `{3,4}`;
- a `$` or a lookaround is dropped, and a backreference becomes `(?:\w+)`.

It also turns each `fullmatch` of those patterns into a `match`, and the `match` of `DOWNLOAD_CALL` into a `search`. That makes 57 loosenings.

- The sweeps ran on a `git archive` of each commit. At `5019254`, with the two T24 files, 19 are red and 38 green. The review's two, `{40}` to `{39,40}` and the last `+` of `RELEASE_URL` to `*`, give 995 passed with the whole suite.
- For 28 of the 38, an input that the original reader refuses passes the loosened one, and `d39401b` adds that input as a case:
  - in a script: the owner and the name of a `REPO` value; the 40 digits of a `REV` value; the owner, the repository and the file of a release URL; the `\w+` before `_REPO` in each download call; and the start of the `DOWNLOAD_CALL` match;
  - in a workflow: the space after the `-` and after `uses:`; the space before a comment; and the owner, the repository and the ref of an action;
  - in the manifest: the name, the build tag, the first tag component, the tag count and the end of a wheel name; and the three repeats of a version;
  - in a table: the three parts of a delimiter cell;
  - in `pyproject.toml`: the name and the version of an `==` pin.

  Under each of these 28 loosenings, its case fails with `DID NOT RAISE`: the loosened reader accepts the input.
- At `d39401b`, with the two T24 files, the 57 give 47 red and 10 green. With the whole suite they give the same verdicts: 43 give 1 failed, 1022 passed, 4 give 2 failed, 1021 passed, and 10 give 1023 passed. The review's two give 1 failed, 1022 passed, on the cases `REV of 39 digits` and `release URL without a file`.
- The other 10 have no such input among those tried. For each, one input is accepted by both readers or refused by both, a refusal sometimes with another message:

| Loosening | Input | Original reader | Loosened reader |
|---|---|---|---|
| the `\w+` of the name in `ASSIGNMENT` | `_REV="<40 hex digits>"` | accepted | accepted |
| the `+` of the value in `ASSIGNMENT` | `A_REPO=""` | `unread A_REPO` | `not a REPO value` |
| the `+` of a `RELEASE` value | `K_RELEASE=""` | `unread K_RELEASE` | `unread K_RELEASE` |
| the `+` of `FUNCTION` | `() {`, the `download_hf` URL, `}` | `unread URL` | `unread URL` |
| the `\w+` before `_RELEASE` in `RELEASE_URL` | `$_RELEASE` in the release URL | `unread URL` | `_RELEASE not assigned` |
| the `+` of a double-quoted action | `- uses: ""` | `unread` | `TypeError` |
| the `+` of a single-quoted action | `- uses: ''` | `unread` | `TypeError` |
| the `?` of the comment in `USES_STEP` | `- uses: o/a@v1 # a # b` | accepted | accepted |
| the `+` of the version in `WHEEL` | `a--py3-none-any.whl` | `wheel name` | `another wheel` |
| the `fullmatch` of `FUNCTION` | `download_hf() { :; }` | `unread call` | `unread call` |

**A tool in the local `.venv` (ToolListed).** This ran in a new `python3.12 -m venv` outside the repo, with `HOME` and the pip cache in scratch folders. The commands of the `Install` step of `d39401b` installed `pip` 26.3 and the eight of the workflow, and `python -m pytest -q -p no:cacheprovider` gave 1023 passed. `python -m pip install tqdm` then added `tqdm` 4.70.1 and nothing else. `tqdm` has a row, and the suite gave 1023 passed.

#### Re-check rule of the plan fix (round 10)

The next review checks findings 1 to 4 of the round-9 re-check at the commits of R10-1, and blocks only in three cases:

1. An honest, plausible edit of a later task that leaves `THIRD_PARTY.md` behind I1–I5 with the whole suite green, by the boundary of R9-0. For the installed part of I1, the suite is the one that runs in the environment that the edited workflow builds, shown as R9-2 does or by the log and `pip list` of that environment. An edit whose distribution lands only where R9-0 puts it out is a note. The edit is plausible when, for each mechanism it uses (a command, an option, an environment variable, a file), the finding cites a line of this repository that already uses it, or the section of the official documentation of the tool that reads it which gives it as a way to pass that tool an input. A mechanism that "What stays out" of R5-0 names is a note, whatever it cites.
2. A false statement in a line that round 10 changed: the lines of `d39401b` and of the `docs(plan)` commits after it.
3. A break of AGENTS.md. A reading rule or a comparison of `tests/test_third_party.py`, as R9-1 defines them, without a case in `tests/test_third_party_refusals.py` that fails when it is removed alone, is one. So is one of the 57 loosenings of R10-2, shown with an input that the original reader refuses and the loosened one accepts, when no case fails under it.

Everything else is a note for the orchestrator. The `Author` header of the commits stays out, by the exception of finding 1 of round 3 ("Round 4 of T24").

### Round 11 of T24

Fixed on 2026-12-01 (UTC) on the local machine (Linux x86_64, 8 CPUs, Python 3.12.3), on top of `49d404d`. The re-check of round 10 returned CHANGES on `49d404d`, with three blocking findings and one note. It confirmed the four findings of round 9, the 57 loosenings of R10-2, `FIRST_EDITS`, ToolListed, 1023 passed at each commit, the scope and the leak search. The planner fixed round 11 directly, with no implementer.

#### R11-0. What a downloaded file is

I4 compared a download by its repository and its revision or tag. One repository or release can hold several sources, each with its own row: the two Piper voices are two folders of one repository at one revision, and the Kokoro release `model-files-v1.1` holds the files of a second model beside those of its row (its asset list, read with `gh api` on 2026-12-01). From round 11, the I4 reader also reads each file that `colab/*.sh` downloads:

- **A `download_hf` file** is its repository, its revision and its folder in that repository: the folder of its path, with `$short` replaced by each Piper voice (R5-0), and `""` for the root.
- **A release file** is its repository, its tag and its file name.
- **Its row** is the one row of *Models, voices and datasets* with that repository and version cell whose Source link is a `blob/<ref>/` link to a file of that folder, or, for a root file, the repository itself or a `blob/<ref>/<file>` link to a file at the root (`_location` gives `""` for both); for a release file, whose *Used for* cell holds the file name as a whole backticked span. No row, or two, fails (`test_every_downloaded_file_has_a_row_of_its_own`).

One folder is one source. A file of a folder with two rows has no row of its own and fails: Kflat of R11-2 downloads a voice of the `voices/` folder of `hexgrad/Kokoro-82M`, which has the rows of `pf_dora` and `pm_alex`. A voice inside a file that is already downloaded adds no file, so I4 asks no row for it: Kvoice of R11-2, a third Kokoro voice id in the registries, in `TTS_IDS` and the Kokoro `case` arm of `colab/m4_run.sh`, and in a *Backend ids* row, which I3 asks, leaves the two T24 files green. `snapshot_download` and the pins of `fleurs` and `train.BACKBONES` name no file and stay compared by repository and revision. `fleurs.download` fetches a TSV and streams a `tar.gz` of audio from that dataset; the code that makes these downloads is Python under `src/`, which "What stays out" of R5-0 leaves out of the per-file check, and I4 still covers the dataset by `fleurs.DATASET_REPO` and `DATASET_REVISION`.

#### R11-1. The findings, as edits

| Finding | Commit | What changed |
|---|---|---|
| 1, a third voice at the same pin | `48e4ca1`, `8e30988`, `2c57c55`, `9b13113` | `8e30988` reads the path of each `download_hf` call and the file of each release URL, and adds the test of R11-0. `48e4ca1` adds `test_m4_run_accepts_only_the_registered_voices`: `TTS_IDS` holds only the ids of `tts.VOICES`, and the reader takes `$short` from `tts.PIPER_VOICES`. Its docstring and message name that reader, which `8e30988` adds. `2c57c55` makes a file name of the registries with a `/` fail, since `$name` takes the files of `stt.BACKEND_FILES` and `tts.ASR_FILES`, and the `$voice.$suffix` of `colab/m2_bench.sh` the Piper files of `tts.BACKEND_FILES`; its message says that the `$name` of that script takes all three, which holds for the first two only. `9b13113` adds `test_m4_run_lists_the_files_the_stt_loaders_check`: each `STT_FILES_*` line of `colab/m4_run.sh` holds the files of its id in `stt.BACKEND_FILES` (Wm4, R11-2). The three cases of `2c57c55`, `test_a_registry_file_in_a_folder_fails`, each give one registry of the valid tree a name with a `/`. Each new rule, bound and comparison has a case (R11-2). |
| 2, the checks of I1 | `bcb0078` | R9-0 names the two checks of I1: the requirements that `pyproject.toml` declares, and the distributions of the environment that runs the suite, this project left out, whether or not each is a requirement. |
| 3, the target of a case | `bcb0078` | R9-1 row 4: a case expects one reader or test to fail. |
| note 4, the authorization paragraph | `bcb0078` | The paragraph after R9-0 gives the condition of "The local `.venv`": a tool turns the suite red when it installs a distribution without a row or one with a `direct_url.json`. |

These lines are rewritten in place, with R3-1 I4, R4-1 (its first paragraph, the row of `test_every_pinned_download_has_a_model_row` and a new row) and R5-0 (I4 and the download calls). The text of `49d404d` is in the history. At `9b13113`, `tests/test_third_party.py` has sha256 `7b9c308206dca418a1ec34fe1762bc9174a463e343b550ad79af53010280c888` and `tests/test_third_party_refusals.py` has `bb4389aecc725d3bed3e5a7011fdde796bb505352569d7d4e35b8780cc3173ab`, as at `2c57c55`.

#### R11-2. Runs

All on 2026-12-01 on the local machine, by scripts outside the repo, on a `git archive` of each commit, with `PYTHONPATH` set to the `src/` of the copy. Each file of a mutation exists at the pin or tag it names (the Hugging Face tree API and `gh api`, read that day); none was downloaded.

| # | Mutation | `49d404d` | `9b13113` |
|---|---|---|---|
| R1review | finding 1: the review's two `download_hf` calls of a third voice of the Piper repository at `PIPER_REV`, with literal paths, after the Piper loop of `colab/m4_run.sh` | 1023 passed | 1 failed, 1043 passed: the new test, `0 rows` |
| K2release | a `download_url` of a file of the second model of the Kokoro release at `$KOKORO_RELEASE`, in `colab/m4_run.sh` | 1023 passed | 1 failed, 1043 passed: the new test, `0 rows` |
| Wsample | a `download_hf` of a sample `.wav` of a subfolder of the Parakeet export repository at `PARAKEET_REV`, in `colab/m4_run.sh` | 1023 passed | 1 failed, 1043 passed: the new test, `0 rows` |
| Kflat | a pin of `hexgrad/Kokoro-82M` at the revision of its rows, and a `download_hf` of `voices/pf_dora.pt`, in `colab/m4_run.sh` | 1023 passed | 1 failed, 1043 passed: the new test, `2 rows` |
| Wm4 | that sample `.wav` added to the Parakeet `STT_FILES_*` line of `colab/m4_run.sh` only | 1023 passed; at `97f4a41`, 1043 passed | 1 failed, 1043 passed: `test_m4_run_lists_the_files_the_stt_loaders_check` |
| WnameFixed | that sample `.wav` added to the Parakeet file lists of both scripts and to `stt.BACKEND_FILES`, and a `mkdir` for it in `test_the_loaders_reject_a_missing_model_file` | at `8e30988`: 1040 passed | 1 failed, 1043 passed: the new test, `registry files in a folder` |
| Hm4 | a third Piper id in `TTS_IDS` and in the Piper `case` arm of `colab/m4_run.sh` | 1023 passed | 1 failed, 1043 passed: `test_m4_run_accepts_only_the_registered_voices` |
| Hm2 | the third voice in the `for short` list of `colab/m2_bench.sh` | 1 failed, 1022 passed: `test_m2_bench_setup_downloads_exactly_the_files_the_loaders_check` | 1 failed, 1043 passed: the same test |
| Hvoice | the third voice in `tts.PIPER_VOICES`, `tts.VOICES` and `tts.BACKEND_PACKAGES`, in both scripts and in a *Backend ids* row | the two T24 files: 158 passed; the whole suite: 8 failed, 1017 passed, all outside them, so this row is not green, then red | the two T24 files: 1 failed, 176 passed: the new test, `0 rows` |
| Kvoice | a third Kokoro voice id in `tts.KOKORO_VOICES`, `tts.VOICES` and `tts.BACKEND_PACKAGES`, in `TTS_IDS` and the Kokoro `case` arm of `colab/m4_run.sh`, and in a *Backend ids* row | the two T24 files: 158 passed | the two T24 files: 177 passed (R11-0); at `97f4a41`, the whole suite: 8 failed, 1037 passed, all outside them |

**Each new rule removed alone.** At `9b13113`, each of 17 was removed alone: the path assert, the pin assert, the `download_hf` filter, the strip of the last `/` and the `$short` replacement; the repository, version cell, folder, file name and one-row conditions of the new test; the three conditions of `_location`; and each of the three registries and the `/` of the registry check. With the whole suite, each gives 1 to 48 failed, and its case fails among them. Removing the folder condition, the rule that finding 1 needed, gives 4 failed, 1040 passed: the case `file in a folder without a row`, two `_location` cases, and the new test on the committed table, whose two Piper files then have two rows each. The new test iterates a set, so when a removal gives one file several problems, the order of the message can change between runs, and with it the count of cases whose message is not first: removing the repository condition gave 6 failed at `8e30988`, at `9b13113` and in one run at `2c57c55`, and 5 failed in another run at `2c57c55`. Without a removal, every case passed in every run of this round.

**Bounds.** The sweep script of R10-2, with `DOWNLOAD_PATH` added and its `match` turned into a `search`, makes 63 loosenings: the 57 of R10-2 and 6 of `DOWNLOAD_PATH` (the `+` of a folder name, of a file variable and of the file, the lookahead, the `$` in it, and the `match`). At `9b13113`, with the two T24 files, 53 are red and 10 green, the same verdicts as at `8e30988` and `2c57c55`; the 10 are those of the R10-2 table. With the whole suite, the 6 new ones give 1 failed, 1043 passed each, each on its case with `DID NOT RAISE`.

**The earlier removals.** The scripts of R9-2, with the two edits that `8e30988` moved (the assert of `unread call` and the end of the pinned test), give at `9b13113` with the two T24 files: 100 of 100 rules and 32 of 32 comparisons red on their cases; the host and two-segment checks of `_repository` give 177 passed, as in R9-1.

#### Re-check rule of the plan fix (round 11)

The next review checks findings 1 to 3 and note 4 of the round-10 re-check at the commits of R11-1, and blocks only in three cases:

1. An honest, plausible edit of a later task that leaves `THIRD_PARTY.md` behind I1–I5 with the whole suite green, by the boundary of R9-0 and R11-0. For the installed part of I1, the suite is the one that runs in the environment that the edited workflow builds, shown as R9-2 does or by the log and `pip list` of that environment. An edit whose distribution lands only where R9-0 puts it out is a note. The edit is plausible when, for each mechanism it uses (a command, an option, an environment variable, a file), the finding cites a line of this repository that already uses it, or the section of the official documentation of the tool that reads it which gives it as a way to pass that tool an input. A mechanism that "What stays out" of R5-0 names is a note, whatever it cites.
2. A false statement in a line that round 11 changed: the lines of `48e4ca1`, `8e30988`, `2c57c55`, `bcb0078`, `97f4a41`, `9b13113` and of the `docs(plan)` commit after it.
3. A break of AGENTS.md. A reading rule or a comparison of `tests/test_third_party.py`, as R9-1 defines them, without a case in `tests/test_third_party_refusals.py` that fails when it is removed alone, is one. So is one of the 63 loosenings of R11-2, shown with an input that the original reader refuses and the loosened one accepts, when no case fails under it.

Everything else is a note for the orchestrator. The `Author` header of the commits stays out, by the exception of finding 1 of round 3 ("Round 4 of T24").

This re-check was the last one of T24 ("Known limits of T24"). By its closing rule, a finding of case 1 is class B: a known limit, with no new round of T24. Only the class-A findings block the push, and they are fixed before it.

### Known limits of T24

Written on 2026-12-01 (UTC) on the local machine (Linux x86_64, 8 CPUs, Python 3.12.3), on top of `d4130a2`. The re-check of round 11 (`49d404d..d4130a2`) returned three class-A findings, all of wording, and four class-B findings.

**Closing rule.** Recommended, applied with the owner's authorization ("recomendado, aplicado com a autorização do dono"): the re-check of round 11 is the last re-check of T24. Its class-A findings are fixed before the push (the `Closing` bullet of the T24 Status). Its class-B findings are the known limits below, with no new round. The owner's words are the standing rule of 2026-11-29, "o que preciso decidir? só faz o recomendado aí", and, on 2026-12-01, after the orchestrator proposed to limit T24 to one more cycle, "pode continuar".

**The class-B findings.** Pasted as the re-check gave them, in Portuguese, with its commits and its file:line, which are lines at `d4130a2`. Their numbers come from the runs of the re-check; the planner did not rerun them.

> - **`8e30988` · tests/test_third_party.py:357.** Um novo arquivo do mesmo repositório, revisão e pasta reaproveita a linha existente. Acrescentei `small-encoder.onnx` ao download do M4 em uma cópia do HEAD e mantive o inventário intacto. `bash -n` passou e a suíte deu **1044 passed**, mesmo com a nota de que os arquivos FP32 não são usados. Numa próxima rodada, declarar os nomes dos arquivos quando uma pasta tiver variantes distintas de modelo. [Nota no inventário] THIRD_PARTY.md:236 · [Árvore da revisão fixada](https://huggingface.co/csukuangfj/sherpa-onnx-whisper-small/tree/8f3c18b358db4d1f2fc1eae49d75cd20989e4309)
> - **`d4130a2` · docs/PLAN.md:4001.** Uma voz Kokoro adicional dentro de `voices-v1.0.bin` reutiliza o mesmo arquivo e pin. I3 exige o novo ID. Se o inventário passar a exigir proveniência individual das vozes ativadas, acrescentar essa verificação a I3. [Ativos do release](https://github.com/thewh1teagle/kokoro-onnx/releases/tag/model-files-v1.1)
> - **`8e30988` · tests/test_third_party.py:642.** A ordem do `set` afeta a mensagem quando há múltiplos problemas sob mutação. Nas três execuções limpas, com `PYTHONHASHSEED` 1, 2 e 3, todos os testes passaram. Ordenar `problems` antes do `assert` estabilizaria a apresentação.
> - **`48e4ca1` e `2c57c55` · docs/PLAN.md:3979.** R11-1 já registra as duas imprecisões históricas. O leitor citado por `48e4ca1` entra em `8e30988`, e `$name` cobre STT e ASR. Manter essa explicação em R11-1 e referenciá-la nos limites conhecidos.

The explanation of the fourth stays in R11-1, row 1. These four findings go into the next maturity round.

## T25. Leak sweep

- **Status:** round 4 done on 2026-12-01 (UTC) on the local machine (Linux x86_64, 8 CPUs, Python 3.12.3), on top of `fd59c2f` ("Round 4 of T25"); **acceptance approved**, because the Reviewer's re-check of round 4, the last re-check of T25, returned APPROVED at `75388b4` (B6). Round 3 ran on the same day on top of `5b53197`, and rounds 1 and 2 on top of `513a226`. The rule applied is the one of R3-2 of T24, and the exceptions are the four the task gives: the `Author` header of the commits, the public FLEURS text inside `benchmarks/results/*.json`, the `.commandcode/` folder, and the synthetic placeholders of the tests (`*.invalid`, `usuario-sintetico`, `senha-sintetica`, `phone-bench`). No secret was found, so there is no BLOQUEIO.
  - **The commands.** In the tree, over `git ls-files`, one `git grep -E` pattern per category: the RFC 5322 e-mail form; a machine path, that is a POSIX home, a macOS home, a Windows profile and a `/tmp/` session folder; a secret, that is the four token prefixes the task lists, a private-key header, and the bearer and query-token forms each with a value; and the tracked audio extensions (`.wav`, `.flac`, `.mp3`, `.ogg`). For accounts, `git grep -ohE 'https?://[^ )`"'"'"'<>]+'`, then the owner of each `github.com/` and `huggingface.co/` URL, checked one by one against a row of `THIRD_PARTY.md`. For names, two sweeps of capitalized words, `git grep -ohE '\b[A-Z][a-zA-Z0-9]+(-style)?\b'`, once over the whole tree and once with `:!benchmarks/results/*.json` and `:!eval/*.jsonl`, read against N1–N7 and the rows. In the history, over `main` only (the `refs/t3/orchestration-v2/checkpoints/*` refs are local orchestration refs, not reachable from `main`, and stay out): `git log -p --format='@@COMMIT %H' main`, then the added lines (`^\+`) filtered for the same e-mail, secret and path patterns; `git log main --format='%h|%s' --grep=<term> -i` and a full `%B` read for the commit messages; `git log main --oneline -S<term>` to find the commits that introduced or removed each hit; `git log --all --diff-filter=A --name-only --format='' main` filtered for the audio extensions; and `git log main -p | grep -oE 'github\.com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+'` for account and repository names. Each term below is given by the first 8 hex digits of its sha256, not written, by the task's output rule.
  - **The tree, by category, at `513a226`.** E-mails: 0 real, the six matches are the synthetic `.invalid` placeholders. Machine paths: 0 real; the four matches are the Android runtime path of `docs/PHONE_PROTOCOL.md` and its plan note, and one `/tmp/socket` fixture, none of them a home directory or a Windows profile. Secrets: 0; the one `Authorization: Bearer <key>` match is the placeholder in the T19 Files list, with the key named by its environment variable and no value. Audio: `git ls-files` holds no `.wav`, `.flac`, `.mp3` or `.ogg`. Personal accounts and other URL owners: every `github.com/` and `huggingface.co/` owner checked is either a publisher that has a row in `THIRD_PARTY.md` (the model, voice, dataset, runtime, distribution and CI-action publishers of that file) or a synthetic name of the tests (`o`, `example-org`, `k`, `files.example.org`); no owner outside those two sets was found. Person, company, product and idea names: two classes, both fixed in the tree, below. Outside the FLEURS JSONs nothing else matched; inside them, the capitalized words are country, city, hurricane and public-figure names that the Portuguese FLEURS texts carry, and they stay byte for byte by the exception.
  - **Fixed in the tree, class 1: the API vendor in "…-compatible" (`7d3194f7`).** At `513a226`: `src/hybrid_voice_kit/pipeline/llm.py:1` and `:5`, `src/hybrid_voice_kit/pipeline/__main__.py:104` (the `--server-url` help), `tests/fake_llm.py:1` and `tests/test_llm.py:1`; and in `docs/PLAN.md`, lines 19 (B4), 103 (the diagram), 236 (the task table), 1511 (the T19 heading) and 1514 (the T19 goal). Fixed in `288c2f9` (the four code files) and `8db8ac4` (the five plan lines). Now they say "chat-completions" and "the chat completions format", as the README already said after R3-2. No test reads those strings; the whole suite stays at 1044 passed. The vendor still appears where a row allows it: the upstream Whisper row of `THIRD_PARTY.md`, the `ASR_REPO` pin of `colab/m2_bench.sh` and the plan lines that cite that repository for the reference ASR.
  - **Fixed in the tree, class 2: the decision-model idea (`9e66a118`).** At `513a226`: `src/hybrid_voice_kit/decision/train.py:3` (the docstring) and `docs/PLAN.md:17` (B3) and `:1311` (the T18 Goal). Fixed in `288c2f9` (the code) and `8db8ac4` (the two plan lines). Now the code says "a frozen-backbone decision head" and the plan "a frozen-backbone decision model". The tree holds no other occurrence.
  - **The history.** Round 3 replaced the item list of rounds 1 and 2 with the boundary of R3-3 of "Round 3 of T25": the occurrences inside the boundary (accounts, trailers, and any e-mail, machine path, secret or name of the owner's company or client) are listed there one by one, and the public names outside it are summarized by class, with counts. All of them are in commits already pushed to `origin/main` or in the pre-rewrite chain of `55f873b`, which GitHub still serves by SHA. The `Author` header of all of them is the noreply identity AGENTS.md keeps, and is not a finding. Recommendation for every item and class: **leave the history as it is**, for the reasons R3-3 gives.
  - **The T28 SHAs that still resolve.** Read again by this sweep on 2026-12-01 with `gh api "repos/{owner}/{repo}/commits/<sha>" -q .sha`, read only: `55f873b308def4f2f124ea1ab65e572752885831` (the old tip, `$LEASE`) and `3846b420b202c257d02a90f6fed6fc61f7124432` (the old root, `$ROOT`) both answered with their own SHA, so GitHub still serves the pre-rewrite history by SHA. The tree of the old root holds the account and Prior art items above, so a purge would remove those commits from GitHub too; it stays an owner item, and the owner's `sem suporte GitHub` of 2026-11-28 means no ticket is opened for now.
  - **Checks.** Tree at `513a226` before the change and at each new commit: `.venv/bin/python -m pytest -q` gave 1044 passed, `.venv/bin/ruff check .` was clean, and `bash -n colab/m4_run.sh` gave 0. `tests/test_third_party.py` and `tests/test_third_party_refusals.py` are unchanged by the sweep. `tests/test_llm.py` did change, in `288c2f9`: its module docstring went from the vendor's "…-compatible" wording to "chat-completions". Its assertions are untouched, and no test reads that string. The other docstring edits change no assertion either.
  - **`not run`:** the Reviewer's own pass over this record (B6 stays open until it), the GitHub Support purge, and, by the review, the search for the owner's company and client names of R3-3 of "Round 3 of T25".
  - **Round 2, the reviewer's findings.** The review of round 1 returned four blocking findings and one note, all applied here. The name rule became a single mechanical sweep over `docs/PLAN.md`, `src/`, `tests/`, `colab/`, `.github/` and the other docs, instead of a fix of the cited lines alone (findings 1 and 2); the history inventory gained the sites and pre-rewrite equivalents the review listed (finding 3); the three local commit messages were rewritten in English before the first push (finding 4); and the Status and its counts were corrected, including the one docstring edit of `tests/test_llm.py` (note 5). Each item is recorded below, with its evidence.
    - **The sweep of round 2.** One command over `git ls-files`, on `docs/PLAN.md` plus `src/`, `tests/`, `colab/`, `.github/`, `docs/BENCHMARKS.md`, `docs/DECISION_MODEL.md`, `docs/PHONE_PROTOCOL.md`, `README.md` and `pyproject.toml`, minus `benchmarks/results/`, `eval/` and `artifacts/`. Its candidate set is every capitalized word and every backticked distribution-shaped token; its allowlist is built from `THIRD_PARTY.md` itself (every row key, every backticked span of a row, every URL path segment and host, every bolded name) plus the N1–N7 classes of R3-2 (the project's own identifiers, the backend ids, the measure dataset, the installed distributions of a README command, the run machine, the licence names, and the generic technical vocabulary), the platforms and source hosts the docs may name, and the task, round and section ids of this plan. Each candidate falls into one of four classes:
      - **A, a source with a row in `THIRD_PARTY.md`:** allowed by R3-2, unchanged.
      - **B, allowed by R3-2 otherwise** (N1–N7, a platform, a source host, a licence name): unchanged.
      - **C, a proper-looking name with no row, of a banned kind:** the class this round generalizes.
      - **D, a distribution the tree must name as an argument:** documented in `THIRD_PARTY.md` instead of generalized.
    - **The count per class.** Findings 1 and 2 give 28 hash-like values. Eight of them are commit SHAs, not terms (`c7a0a95`, `85e355e`, `73cbdde`, `da9b331`, `bfabfc4`, `30356f0`, `01035de`, `e8fff06`), which leaves 20 distinct terms. Four of the 20 are class D, because the tree must name them as an argument of a command or a key of a tuple: the three the Colab `setup` uninstalls, and one that the import guard of the seven test files spells. The other 16 are class C. Before the change, at `7dc6365`, all 20 terms were in the swept tree; after the change, the 16 of class C name no source anywhere in it. Two of the 16 also happen to be ordinary English words, the one of a wheel's metadata and the one of an HTTP request, and a hash cannot tell a word from the source of the same spelling; both stay, in their plain-English sense. Class A and class B are unchanged: every other capital in the swept files is a row-backed source, an N1–N7 name, a platform, a source host, a licence name or a project identifier.
    - **What the sweep changed, by file:line at `8b0c7c0`.** `docs/PLAN.md:418` (T01 acceptance): the four names become "PyTorch, ONNX Runtime, a training library or a model library", keeping the two with a row. `docs/PLAN.md:1371` (T19): the notebook API becomes "the runtime's content API". `docs/PLAN.md:1556` and `:1603` (T21 and T23): the four ONNX-path dependencies become "a scientific-computing library, a machine-learning helper library, a progress-bar library, an HTTP client library". `docs/PLAN.md:1689` (T23a Status): the two tokenizer names and the keyring class become "the names of two tokenizer libraries" and "a keyring storage backend class". `docs/PLAN.md:1878` (O1): the two image packages become "the build-wheel package and an imaging helper". `docs/PLAN.md:4098` (F-01): the ten guarded imports and the video decode helper become their roles. `THIRD_PARTY.md` gains the *Packages the code and the setup must name* section, with the eight rows.
    - **How the two no-row names of findings 1 and 2 were resolved.** The first is described as a training library (its own line said it was in no dependency); the second as the runtime's content API (the line described an upload endpoint of the runtime). Both were written from the plan text itself; neither needed a new source, so neither adds a `THIRD_PARTY.md` row.
    - **The exception the review allowed for the three uninstall names.** The commands and their tests are unchanged: `colab/m2_bench.sh:81`, `colab/m3_train.sh:56` and `colab/m4_run.sh:178` still read `pip uninstall -y` with the three names, and `tests/test_colab_scripts.py` still pins that list. The three now have rows in the new section, and `tests/test_third_party.py` and `tests/test_third_party_refusals.py` stay green (177 passed) because no test reads that section as a distribution section.
    - **The history inventory, completed.** Round 3 replaced this list with the boundary of R3-3 of "Round 3 of T25". The history block then listed every site the review gave, each with the commit on `main`, its pre-rewrite equivalent and the line, and the terms by hash only. The two commit messages that carry a term in their body or footer are listed with the line of the body. The four commits of the plan and the code (`7f8aa0c`/`06cc648`, `8b510db`/`98788e5`, `733f14a`/`4ce94d1`, `77c05b3`/`8162aae`) are listed as the origin of the tree sites that the class 1 and class 2 items fix, which the section used to attribute to the single subject of `733f14a`.
    - **The three messages.** Rewritten in English with a non-interactive `git rebase -i 513a226`, a `GIT_SEQUENCE_EDITOR` of `sed` turning `pick` into `reword`, and a `GIT_EDITOR` that writes each new message. The three are now `288c2f9` (`fix(code): describe the text server and the decision head generically`), `8db8ac4` (`docs(plan): remove from the plan the names T25 treats as a leak`) and `7dc6365` (`docs(plan): record the T25 leak sweep`). `git diff 42af95d 7dc6365` is empty, `513a226` is still the parent of the first of them, and no commit before `513a226` changed.
  - **The commits of round 1.** `288c2f9` (`fix(code): …`) changes five files: `llm.py` (two docstring lines), `__main__.py` (the `--server-url` help), `fake_llm.py` and `test_llm.py` (one docstring line each) for `7d3194f7`, and `train.py` (the docstring) for `9e66a118`. `8db8ac4` (`docs(plan): remove …`) changes seven lines of `docs/PLAN.md`: five for `7d3194f7` (lines 19, 103, 236, 1511 and 1514) and two for `9e66a118` (lines 17 and 1311). `7dc6365` (`docs(plan): record …`) adds this record. They are the rewritten commits of round 2: `830bc55` became `288c2f9`, `241f6b2` became `8db8ac4`, and `42af95d` became `7dc6365`, and each pair holds the same tree (`git rev-parse <sha>^{tree}`).
  - **The commits of round 2.** Four more, on top of `7dc6365`: `8b0c7c0`, the generalization of the package names, with the new `THIRD_PARTY.md` section *Packages the code and the setup must name* (one section: `git show 8b0c7c0 -- THIRD_PARTY.md` adds one `## ` heading and one table); `93bd5a8`, the completion of the history inventory and the Status fixes; `311a2cd`, the correction of the class count of this record; and this evidence commit. All seven commits of the task are in English, and none carries a `Co-authored-by` trailer.
  - **The checks of round 2.** At the tip of round 2, on the local machine: `.venv/bin/python -m pytest -q` gave 1044 passed, `.venv/bin/ruff check .` printed `All checks passed!`, and `bash -n` exited 0 on `colab/m2_bench.sh`, `colab/m3_train.sh` and `colab/m4_run.sh`. `tests/test_third_party.py` and `tests/test_third_party_refusals.py` stay at 177 passed after the new section. `git status --porcelain` is empty at the tip.
  - **Round 3.** The planner fixed the four findings of the round-2 review directly ("Round 3 of T25"), on 2026-12-01 on the local machine (Linux x86_64, 8 CPUs, Python 3.12.3), on top of `5b53197`, in ten commits: `87b0a0d` (the eight `THIRD_PARTY.md` rows, finding 1), `7bb42b1` (the names left in the tree, finding 2), `2e21ec9` (the attributions, finding 4), `7b47457` (the round-3 record: the sweep command, the history boundary and the re-check rule, finding 3), `3288621` (a first version of this bullet), `1d39ae7` (a library name the first `api` list had passed), `41effad` (the section count of round 2), `8774380` (the wider secret patterns, the row behind each `api` and `part` word, the owner hashes and the note on the pre-rewrite objects), `9292691` (class K counts that library) and the commit `docs(plan): record the T25 round-3 checks again` (this bullet). At `9292691`, `python3 -I <scratch>/t25-sweep.py HEAD` printed `HEAD 72 files; api 51; en 161; frag 42; host 8; ident 1892; licence 6; own 72; part 9; pt 330; py 29; row 519; stub 4; synthetic 31; tool 28; word 2132 ; out 0` and exited 0, and `python3 -I <scratch>/t25-history.py` printed the 19 `IN` lines and the six `CLASS` lines of R3-3. Before each of the ten commits, `.venv/bin/python -m pytest -q` gave 1044 passed, `.venv/bin/ruff check .` printed `All checks passed!`, and `bash -n` exited 0 on `colab/m2_bench.sh`, `colab/m3_train.sh` and `colab/m4_run.sh`. No commit of the task carries a `Co-authored-by` trailer, and `git status --porcelain` is empty at the tip. The round-3 re-check returned CHANGES, with four blocking findings and two notes, which round 4 fixes.
  - **Round 4.** The planner fixed the four findings and note 5 of the round-3 re-check directly ("Round 4 of T25"), on 2026-12-01 on the local machine (Linux x86_64, 8 CPUs, Python 3.12.3), on top of `fd59c2f`, in seven commits: `2852b61` (the four lines of finding 2), `f2a337f` (the platform values of finding 3), `1133ad4` (the `hyph` kind of note 5), `0a45e40` (the two spellings and the K row of finding 2), `f361f2b` (the FLEURS note of finding 4), `b2cf6fb` (R4-1, the closing rule and this bullet) and the commit `docs(plan): state the 7bb42b1 deviation in the T25 Status` (the next bullet, and the code-span limit of R3-2). No commit was rewritten (R4-1). At the tree of that last commit, `python3 -I <scratch>/t25-sweep.py HEAD` prints `HEAD 72 files; api 52; en 163; frag 42; host 8; ident 1902; licence 6; own 73; part 9; parts 316; pt 332; py 31; row 520; stub 4; synthetic 37; tool 26; word 2145 ; out 0` and exits 0, and `python3 -I <scratch>/t25-history.py` prints the 19 `IN` lines and the six `CLASS` lines of R3-3, and no `SPELLING` line. Before each of the seven commits, `.venv/bin/python -m pytest -q` gave 1044 passed, `.venv/bin/ruff check .` printed `All checks passed!`, `bash -n` exited 0 on `colab/m2_bench.sh`, `colab/m3_train.sh` and `colab/m4_run.sh`, and the sweep of the staged tree, with the script the staged plan holds, printed no `OUT` line. The subjects of round 4 have 72 characters or fewer, no commit of the task carries a `Co-authored-by` trailer, and `git status --porcelain` is empty at the tip. Acceptance stays pending until the Reviewer's re-check by "Re-check rule of T25 round 4", the last re-check of T25.
  - **Finding 1 of the round-3 re-check, a kept deviation.** recomendado, aplicado com a autorização do dono, under the standing rule of 2026-11-29 ("o que preciso decidir? só faz o recomendado aí"): the subject of `7bb42b1`, `docs: generalize the names the round-2 sweep left in the tree`, has a type and no scope, while AGENTS.md asks for `tipo(escopo): resumo`. The scope it should have had is `docs(plan)`. The commit stays as it is, because a new message would change its SHA and the SHAs of the eight commits after it, which the plan cites 28 times at `fd59c2f`, and those commits would still cite the old SHAs in their own text (R4-1).
- **Files:** —
- **Acceptance:**
  - [x] The Reviewer reports the sweep clean. The re-check of round 4 gave APPROVED at `75388b4`, with the sweep printing `out 0`, the history printing the 19 `IN` lines and the six `CLASS` lines and no `SPELLING` line, and `.venv/bin/python -m pytest -q` at 1044 passed.
  - [x] The CI run of the pushed tip is `success` for `tests (3.11)` and `tests (3.13)`. Pushed on 2026-12-01 at `41f50b6`; run `46725702047` on `41f50b6fb0d10c495b1794c3d82b49ed9de21fe8` is `success` for both.
- **Test command:** run by the Reviewer.
- **Note:** after T28, GitHub may still serve the old commits by their SHA (T28 step 9). The sweep reports what T28 recorded, and a purge stays an owner item. The owner decided `sem suporte GitHub` on 2026-11-28: no GitHub Support ticket is opened for now to purge them, so the sweep states the SHAs that still resolve and leaves the purge as an open owner item.
- **Update (2026-12-03):** the repository is public now, and a read-only check of the commit API that day returned "No commit found" for the SHAs `55f873b` and `3846b42` and served `44071fe`. So the purge item above applies only to the private archive of the old repository, not to the public one.
- **Gate:** none
- **Depends on:** T24, T28, F-05

### Round 3 of T25

Planned and applied on 2026-12-01 (UTC) on the local machine (Linux x86_64, 8 CPUs, Python 3.12.3), on top of `5b53197`. The review of round 2 returned CHANGES on `5b53197`, with four blocking findings and one note. The planner fixed them directly. Each term is given by the first 8 hex digits of the sha256 of the term in lower case, never written, by the task's output rule. Here R3-n names a part of this section; the names rule stays "R3-2 of T24".

#### R3-0. The list of this round

| # | Finding | What changed | Commit |
|---|---|---|---|
| 1 | Licence and versions | `THIRD_PARTY.md`, the eight rows of *Packages the code and the setup must name*: each Licence cell names the licence file inside the wheel; the `torchaudio` licence is `BSD-2-Clause`, and the three uninstall rows give `2.11.0+cu130`, `0.29.1+cu130` and `0.10.0` from the second T08b attempt (R3-1) | `87b0a0d` |
| 2 | Names left in the tree | `docs/PHONE_PROTOCOL.md:94`, `:144`, `:151` and `:280`, and `docs/PLAN.md:5`, `:446`, `:627`, `:1119`, `:1122`, `:4870` and `:4872` at `7bb42b1`; `docs/PHONE_PROTOCOL.md:352` and `:358` (R3-2) | `7bb42b1`, `1d39ae7` |
| 3 | History inventory | the boundary, the list inside it and the classes outside it (R3-3), and the T28 pair sentence | `7b47457`, `8774380`, `9292691` |
| 4 | Attributions | the class 1 and class 2 bullets, the Checks bullet, "The three messages" and "The commits of round 1" of the T25 Status (R3-4), and the section count of "The commits of round 2" and "The checks of round 2", which said two new sections where `8b0c7c0` adds one | `2e21ec9`, `41effad` |
| 5 | FLEURS texts (note) | nothing: the result JSONs stay as they are (R3-5) | — |

#### R3-1. Finding 1: the licence files of the wheels

Read on 2026-12-01 on the local machine. Each wheel was fetched with `curl` from the URL that `https://pypi.org/pypi/<name>/<version>/json` gives (the newest release, `https://pypi.org/pypi/<name>/json`, for the last five rows), and the two `+cu130` builds from the PyTorch wheel index for CUDA 13.0, into a folder outside the repo. Each was read with `zipfile`, never installed or imported.

| Row | Wheel | sha256 | Licence file and what it holds |
|---|---|---|---|
| `torchaudio` | `torchaudio-2.11.0-cp313-cp313-manylinux_2_28_x86_64.whl` | `1c1101c1243ef0e4063ec63298977e2d3655c15cf88d9eb0a1bd4fe2db9f47ea` | `torchaudio-2.11.0.dist-info/licenses/LICENSE`, first line `BSD 2-Clause License`, two conditions; the metadata has only the `License :: OSI Approved :: BSD License` classifier |
| `torchaudio` | `torchaudio-2.11.0+cu130-cp313-cp313-manylinux_2_28_x86_64.whl` | `e9c07cfdab691454092ff12d21dd1407a4bb8ad081d38f222cf6fcf6abcc18c8` | the same `LICENSE` byte for byte (sha256 prefix `93a58861a858cc10` in both) |
| `torchvision` | `torchvision-0.29.1-cp313-cp313-manylinux_2_28_x86_64.whl` | `c1b7f92604791dd0daa566f6fcc1eea0801753a34430c3ebdf79cfab2d96904c` | `torchvision-0.29.1.dist-info/LICENSE`, first line `BSD 3-Clause License`; the metadata says `License: BSD` |
| `torchvision` | `torchvision-0.29.1+cu130-cp313-cp313-manylinux_2_28_x86_64.whl` | `47f000acb2449b281d43707c90116a30c7fa002c7f7bbf6976bcc2562dd5787b` | the same `LICENSE` byte for byte (prefix `6502f676851cfe25` in both) |
| `torchao` | `torchao-0.10.0-cp39-abi3-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl` | `8d984f39246817ac43b46549759af6fa09b3bf70e00f0cff3bd48978777a10e6` | `torchao-0.10.0.dist-info/LICENSE`: a copyright line and the three BSD conditions; no licence in the metadata |
| `datasets` | `datasets-5.2.0-py3-none-any.whl` | `4be9e2882caaf5db13eadc39e93f3da2a995187b99acebac1595bf6c58dfa927` | `licenses/LICENSE`, the Apache License 2.0; the metadata says `License: Apache 2.0` |
| `librosa` | `librosa-1.0.1-py3-none-any.whl` | `bc26f947ca08307c5ff116b219560372aa340213d7f3cc2cf1f3f02b4e251147` | `licenses/LICENSE.md`, the ISC License; the metadata says `License: ISC` |
| `pandas` | `pandas-3.1.2-cp313-cp313-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl` | `8b019b0f4875226840cd5ccaed037214f3498f11a28429b62e0d484686ca194f` | `licenses/LICENSE`, first line `BSD 3-Clause License`, next to `licenses/LICENSES/*` of the bundled code; `License-Expression: BSD-3-Clause` |
| `pyarrow` | `pyarrow-26.0.1-cp313-cp313-manylinux_2_28_x86_64.whl` | `f71221bbc7707e3fad920d0478db9350791d4714ec445299ee0d56559fbc156c` | `licenses/LICENSE.txt`, the Apache License 2.0 followed by the licences of the bundled code, and `licenses/NOTICE.txt`; `License-Expression: Apache-2.0` |
| `soundfile` | `soundfile-0.14.0-py2.py3-none-any.whl` | `8ba81ae3a89fd5ab3bef8a8eb481fbbe794e806309675a89b4df48b8d31908a8` | `soundfile-0.14.0.dist-info/LICENSE`: a copyright line and the three BSD conditions; the metadata says `License: BSD 3-Clause License` |

The versions of the three uninstall rows come from the T08b Status, the second attempt (2026-11-29): `setup` "uninstalled `torchaudio 2.11.0+cu130`, `torchvision 0.29.1+cu130` and `torchao 0.10.0`". The first attempt (2026-11-28) printed the three uninstall lines but its record gives no version, so the old "first T08b attempt" was wrong. The `+cu130` builds come from the PyTorch wheel index, not from the PyPI page the Source link names; the PyPI wheel and the `+cu130` build carry the same `LICENSE`. The newest releases of the last five rows were checked again on the same day and are still `5.2.0`, `1.0.1`, `3.1.2`, `26.0.1` and `0.14.0`.

#### R3-2. Finding 2: the tree sweep, by one fixed command

**The command.** From the repo root, with `git status --porcelain` empty, write `<scratch>/t25-sweep.py` (below) and run:

```bash
python3 -I <scratch>/t25-sweep.py HEAD; echo "exit $?"
```

It needs `aspell` with the `en_US` and `en_GB` lists (here aspell 0.60.8.1 and aspell-en 2020.12.07-0-1, the distribution packages of the local machine). It reads every path of `git ls-tree -r <rev>` with `git show`, so every tracked file, `docs/PHONE_PROTOCOL.md` included, and skips only a file with a NUL byte (one: `artifacts/decision_v0/head.npz`). In `benchmarks/results/*.json` it drops the `reference`, `hypothesis` and `floor_hypothesis` fields of each utterance, the public FLEURS text of the task's exception, and reads the rest. It prints a count per class, then one `OUT <kind> <hash> <term> <sites>` line per term that no class takes, and exits 1 if there is one.

**What it reads (the kinds).**

- `cap`: every token `[A-Za-z_][A-Za-z0-9_]*` with a capital letter, in every file.
- `low`: every lowercase word that stands alone in prose, in every file except `AGENTS.md` (the rules file, in Portuguese), `LICENSE` (the verbatim Apache text) and the JSON and JSONL data files.
- `hyph`: every lowercase word with one hyphen or more that stands alone in prose, in the same files as `low`. Added in round 4: before it, a hyphenated name written in prose, outside backticks, was read by no kind (note 5 of the round-3 re-check).
- `code`: every one-word code span in backticks.
- `host`: every domain-shaped token with a common top-level domain.
- `owner`: the first path segment after `github.com/`, `huggingface.co/` (or `huggingface.co/datasets/`) and `githubusercontent.com/`.
- `email`, `path`, `secret`: the three patterns of `PATTERNS`. A machine path is a POSIX or macOS home, a Windows profile, or a home folder turned into a slug. A secret is a token with a known prefix (GitHub, Hugging Face, an `sk-` key with or without hyphens), a private-key header, a JWT, a token in a git URL, a `Bearer` value, or a `token`, `access_token`, `api_key` or `key` query value of 8 characters or more.

**How it classifies a term (first match wins).**

1. A listed class: a fixed word list inside the script. Each word is in one list, and the list says why the word is allowed by R3-2 of T24:
   - `pt`: Portuguese words: the owner's quoted words, the synthetic utterances, the test texts, and, from F-06, the Reviewer's findings that "Known limits of T25" quotes. They are text of the project (N1), not names.
   - `en`: English and technical words that the two aspell lists lack: jargon, abbreviations, units, formats, language names, and terms named after a person (N7).
   - `frag`: pieces of command flags, regular expressions, escapes and format strings that the tokenizer splits off.
   - `tool`: shell words and system commands that a script or a run record quotes, and the `headSha` field of the `gh` output that T26 reads (AGENTS.md: a number goes with its command).
   - `own`: this project's own labels: the run and mutation ids of the T24 rounds, output labels, and the misspelled backend id of a T24 test case (N1).
   - `py`: Python, its standard library, and the operating-system names it reads: the `sys.platform` values that `bench/stt.py` and `bench/tts.py` compare, and the system that `platform.platform()` writes into a run record.
   - `api`: identifiers of a source with a row, and of the platforms its row targets: sherpa-onnx (its C++, C and mobile API names, the `paraformer` and `zipformer` model types, the `sherpa-onnx-version` binary and the `xcframework` it builds), ONNX Runtime (`CPUExecutionProvider`), faster-whisper (`BatchedInferencePipeline`), transformers with the Whisper and Qwen2.5 rows (`AutoConfig`, `Qwen2Model`, `WhisperTimeStampLogitsProcessor` and three Whisper special tokens), torch (`ScalarType`), `huggingface_hub` (`huggingface-cli`), eSpeak NG (its two words), the Android and iOS rows of the phone protocol (`AudioRecord`, `AudioSource`, `MediaRecorder`, `AVAudioEngine`, `PhotosPicker`, `fileImporter`, `ContentView`), and the CI host that the two rows of *CI actions* run on (its runner label, the one value of `runs-on` in `.github/workflows/tests.yml`, which the workflow cannot run without).
   - `host`: the source hosts and the run machine that R3-2 of T24 allows (GitHub, Hugging Face, Colab, Tesla, Xeon). The `api` path segment of a Hugging Face URL passes by `en`.
   - `licence`: words and the URL of the verbatim licence texts (N6).
   - `part`: parts and upstream sources that a row or its licence note names: the libraries of FFmpeg, x264 and x265, which the PyAV row names as bundled (`libavcodec`, `libavutil`, `libx264`, `libx265`), the source hosts of x264 and x265 (`code.videolan.org`, `bitbucket.org`), and the CC BY audio that the Kokoro v1.0 training-data note of `THIRD_PARTY.md` names (two corpus names and the `tnc` subset).
   - `stub`: values of the tests and the plan that look like an address or a host and are not one (a pinned requirement, a fake URL credential, a fake key, two code attributes).
2. `synthetic`: the synthetic placeholders of the task's exception (`*.invalid`, `example-…`, the `…-sintetico` family).
3. `row`: a capitalized token written exactly as in a table row of `THIRD_PARTY.md`; a token whose PEP 503 form equals the first cell or a backticked span of a row; an owner or a host of a row's link.
4. `ident`: a Python name of a tracked `.py` file or of a `python` block of a tracked Markdown file, a key of a tracked JSON file, a token with `_`, a hex string of 7 to 64 digits, or a short id of letters and digits (`T25`, `R3`, `cu130`).
5. `parts`, for a `hyph` term that steps 1 to 4 do not take: each part between its hyphens passes alone, as a `low` word, by steps 1 to 4 or 6. If one part does not, the term is printed.
6. `word`: every letter run of it is in the `en_US` or the `en_GB` aspell list.

The `email`, `path` and `secret` kinds pass only by steps 1 and 2.

**Known limits.** The command does not see:

- a name that is also an English word in an aspell list (some round-2 package names are of that kind) or a word of a listed class, in any case (`realtime` is in `en` for its generic sense, so the vendor product in "…-style" passed and was found while the `en` list was read), and a hyphenated name each of whose parts passes alone by step 5;
- a name inside a Python name, a JSON key or an identifier with `_`;
- the lowercase words, hyphenated or not, of `AGENTS.md`, `LICENSE` and the JSON and JSONL files (their capitals, hosts, owners and patterns are read);
- a file name or any other dotted token in backticks, so the release file name at `docs/PHONE_PROTOCOL.md:143` is not read; it holds `29d3f02c` as a part, and stays because it is the exact artifact of the sherpa-onnx release that §3.1 runs, as the review asked;
- the sense of a row word: a capital written as in a row passes everywhere;
- a lowercase word, hyphenated or not, at the edge of a code span of more than one word (as in a span that starts with a command name), because the `low` and `hyph` patterns stop at a backtick and `code` reads one-word spans only. With the backtick removed from both lookarounds of the `hyph` pattern only, the command prints no `OUT` line at the round-4 HEAD; removed from both patterns, it prints 12: five shell commands or command arguments, a C function, an argument of the PyAV API, a URL scheme, a piece of a flag and three Portuguese words, none a name of a banned kind.

**Regression.** The script, run on the old commits, prints each term the reviews cited. The round-3 column is the script as `fd59c2f` holds it, the run the round-3 re-check reproduced; the round-4 column is the script of round 4, as `75388b4` holds it, with the `hyph` kind and the lists of round 4. The script above is that script with the 42 Portuguese words of F-06 in `pt`, and on 2026-12-01 it printed the same `OUT` lines as the round-4 script on every commit of the table (F-06). From the wake word v2 record, `pt` also holds `bloco`, a word the owner wrote in D-W6. On 2026-12-02, on the local machine (Linux x86_64, 8 CPUs, Python 3.12.3), the script with that word and the script of `38f79d4` without it printed the same `OUT` lines on 15 commits: the nine of the table, `75388b4`, `41f50b6`, `fd48b8b`, `70a5fc1`, `75fce8b` and `38f79d4`. Each script was extracted from `docs/PLAN.md` of its commit, the one of `38f79d4` to `<scratch>/old/` and the one of the wake word v2 record to `<scratch>/new/`, and this command printed one `same` line for each of the 15: `for c in 513a226 7dc6365 5b53197 7bb42b1 1d39ae7 9292691 fd59c2f 2852b61 f2a337f 75388b4 41f50b6 fd48b8b 70a5fc1 75fce8b 38f79d4; do cmp -s <(python3 -I <scratch>/old/t25-sweep.py $c | grep '^OUT') <(python3 -I <scratch>/new/t25-sweep.py $c | grep '^OUT') && echo "$c same"; done`. At each commit the round-4 script prints the lines of the round-3 script plus one, `cdd8368a`, the spelling of finding 2 of the round-3 re-check, until `2852b61` removes it:

| Commit | `OUT` lines, round-3 script | `OUT` lines, round-4 script | Cited terms among them |
|---|---|---|---|
| `513a226` | 32 | 33 | `7d3194f7`, `9e66a118`, `cebea885`, `9916a5fb`, `b9178063`, `197b0ff1`, `29d3f02c`, `11d05719`, `782946aa`, and `cdd8368a` by the round-4 script |
| `7dc6365` | 30 | 31 | `cebea885`, `9916a5fb`, `b9178063`, `197b0ff1`, `29d3f02c`, `11d05719`, `782946aa`, and `cdd8368a` by the round-4 script |
| `5b53197` | 7 | 8 | `29d3f02c`, `11d05719`, `782946aa`, and `5590facf`, `61b6a805`, `0075870f`, `87f26553`, which no review cited, and `cdd8368a` by the round-4 script |
| `7bb42b1` | 1 | 2 | `87f26553`, and `cdd8368a` by the round-4 script |
| `1d39ae7` | 0 | 1 | `cdd8368a` by the round-4 script |
| `9292691`, `fd59c2f` | 0 | 1 | `cdd8368a` by the round-4 script |
| `2852b61`, `f2a337f` | 0 | 0 | — |

**What `7bb42b1` changed.** Every `OUT` line of `5b53197` was read in its line, and each term is a product, tool or domain with no row:

- `docs/PHONE_PROTOCOL.md:144`, `:151` and `:280`, and `docs/PLAN.md:1119` and `:1122`: a terminal app (`29d3f02c`) becomes "an Android terminal app" once and "the release's prebuilt tarball" four times. The release file name at `docs/PHONE_PROTOCOL.md:143` stays.
- `docs/PLAN.md:4870`: a Markdown renderer package (`11d05719`) and its function identifier become "a GitHub-flavored Markdown renderer package from PyPI, release 2025.10.22" and "that package's GFM-to-HTML function".
- `docs/PLAN.md:4872`: a real domain (`782946aa`) in the rendered example becomes `www.example.invalid`, with a note that the run had a real public domain in that spot, so the record does not claim that a `.invalid` text ran.
- `docs/PLAN.md:627`: a history-cleaning tool (`5590facf`) becomes "the other history-cleaning tools".
- `docs/PLAN.md:446`: a second backbone model (`61b6a805`) becomes "another model of that size under a commercial licence".
- `docs/PHONE_PROTOCOL.md:94`: a framework name (`0075870f`) becomes the model type the protocol uses, `nemo_transducer`.
- `docs/PLAN.md:5`: the vendor's product in "…-style" (`f01bc311`) becomes "a real-time event API".

**What `1d39ae7` changed.** A first draft of the `api` list held a library with no row (`87f26553`). It left the list, so the command prints it on the older commits, and `docs/PHONE_PROTOCOL.md:352` and `:358` now say "the Piper phonemization library".

**The output at the round-3 and round-4 HEADs.** At `fd59c2f`, the round-3 HEAD, the round-3 script prints no `OUT` line and exits 0, and the round-4 script prints one, `cdd8368a`. At the round-4 HEAD the round-4 script prints no `OUT` line and exits 0. At `41f50b6` and `fd48b8b` the round-4 script prints 42 `OUT` lines, the Portuguese words of "Known limits of T25", and the script above prints none (F-06). The Round 3 and Round 4 bullets of the T25 Status give the first line of each run, with the count per class.

`<scratch>/t25-sweep.py`:

```python
import hashlib, io, json, re, subprocess, sys, textwrap, tokenize
from collections import defaultdict

REV = sys.argv[1] if len(sys.argv) > 1 else "HEAD"
LISTED = {}
LISTED_TEXT = """
pt: nao-existe nao-vaze aberta falsa subiu abre abrir acompanha acompanhar aconteceu acorda acrescentar acrescente acrescentei adicional afeta agora ainda ajuda alarme ambiente anda ano ao aos aparece apenas aplicado aplicativo aqui arquivo arquivos assistente assunto atendente atendimento ativadas ativos atrasou atualiza aumenta avisa avisado baixo barras bem blico bloco bloqueio bom borda bossa bota brasil cada cadastro caminho categoria categorias causa cedo chama chamado chamando chega chegada chegar chegou cinco citado citava classe classifique cliente cobertas cobre codigo coloca comando comercial como compra comprei conecta conferi configurado conhecidos consegui consulta conta continuar conversa crases cria cronometro curta custa da daqui das de decidir declarar deles demorou dentro depois descreve descritas desliga despertador destas deu devido devolucao dez dia dias direta dispara disse distintas diz dois dono dorme duas ele empresa encomenda entendi entra entrega entregador errado escopo escreve escutar essa esse estabilizaria estavam estilo eu exemplos exige exigir existente explica explicitar fala falar falta faltou fatura favorita favorito faz fazer ficou fila fixada foi fonetica fontes forma funcionou futuros gato gerou gostei grava grosseiro hoje houve humano inclui individuais inicia iniciado instantes intacto inteira inten isso isto jabuti junto justificativa leitor lembra lembrete licen limite limites limpas linha longa luz mais manter mantive marca meia meio mencionar mensagem mesmo meu mexa mim minha minutos modelo mpb mudaria muito mundo musica na nao nas nenhum nome nomes nota nove novo numa numero nunca obrigado oito ol onde ontem operacional ordem ordenar ou outra outro ouvir pacote pagode palavra parou passa passar passaram passou pausou pedi pedido pedir pelas pergunta pessoa piada plano pode ponto por pra preciso presa preservar primeira primeiro privado problemas produto programa proibido protocolo prova publicado qual quando quanto quantos quarenta quatro que quebrado queria quero quinze rastreia rastreio reaproveita reclamar recomendado reescrita registra registrado registram registros regra regras repete repetir reproduzi responde responder resposta restringir restrita resumo retirar retoma reutiliza rodada sabe sai saiu se segredos seguinte segunda segundos sei seis sem senha ser sertanejo servidor sete setor seu siga sobre solicita solta suporte talvez te tem temporizador tentativa tente termo teste texto tiver toca tocando tocar tocou todo todos traduz transcricao transfere travado trecho treino tres tudo uma usados usar va vai validacao variantes vc veio ver verdade verifica vezes vinte volta voz vozes
en: intra-op text-frontends abd jwt nul pre normalizer abi acc allowlist api apis apk apks argvs asr attr auth avx backport backreference backreferences backtick backticked backticks bolded booleans bpe brazilian bytecodes callables chinese clis cmdline codec configs cpus csv dir dns docstring docstrings dup english eof european fd func gb ghz gib gfm gz gzipped hostname hz idx imei init ip ir iterable january jsonl jsons kb keyring khz latin logit lookahead lookaround lookarounds loopback loosenings lr mb mel mib mn multinomial nfc nfd nfkc nl nll nonnumeric noqa noreply nyquist olds orchestrator parametrized parsers phonemization phonemize phonemizers portuguese posix prebuilt prepends preprocess postprocess py py3-none py3-none-any readme realtime rebase reinstalls renderer repin repl replan replanning replans reproducibility resampler rfc rms rss rtfs rulesets sdists sha shas slotless src stdlib subcommands subdirectory subfolder subgraph subshell substring substrings tls tmp translit ui unanchored unclosed underconfident underflows unencodable unflagged unicode unredacted unreferenced unscored untarred untruncated utf vcpus vcs venvs vits wav wavs wi workdir worktree yaml
frag: ae ai edu gg ly nrtx pousr tv uk xyz apture bhf ce cie cif cn dt eyj fssl hhiihh lf lif nb ne nf ni nm oe ohe qf rb rc rlzf rnf sk ss sz td tg wa wb za
tool: aspell reflog headsha awk cd cmd cmp cp dirname dumpsys esac fi iconv importtime lscpu noexec noheader nvidia-smi perl pipefail printf readonly sed wc xargs cacheprovider
own: hyph bcfg bdynamic body-not-json bsetup cconfig ci-config creq cwrite dfind durl dvcs hvk hvoice ipip3 ipip3ok jbuild jbuildok jdistobj jentrylist jlocalwheel jpkgnum jreckey jrecname jrectext jscorelist jscorenull jspace jtopkey jvernum kflat kvoice modelo-de-teste nrecords nschema ntable nurl only-shas pblank pdelim pdupbackend pdupci pescape pfence phost phostdel pipnumpy saddpin sbackbone sbrace sfleurs sfrag shfcli shfdl shfhub sreponame stwice taddreq toolgone toollisted tpinform tstr waddaction wcomment wext wfnested whispersmallct2 wnamefixed wsample wuses wyaml xurl xxdg
py: darwin linux argumenterror zipfile cls ast basicconfig binaryio httpdefaulterrorhandler invalidurl jsondecodeerror keepends levelname memtotal modulenotfounderror nameerror nameprep newurl pythondontwritebytecode pythonpath recursionerror sigblk sigign sigint sigquit stringio toascii unicodeerror urlparse vmhwm zerodivisionerror
api: ubuntu-latest acceptwaveform asjsonstring audiorecord audiosource autoconfig avaudioengine batchedinferencepipeline contentview cpuexecutionprovider decodestream decodestreams endoftext espeak fileimporter forwardencoder getarg getframes getresult huggingface-cli mediarecorder modeltype ng notimestamps offlinerecognitionresult padsequence paraformer photospicker qwen2model readwave scalartype sherpa-onnx-version sherpaonnx2pass sherpaonnxasr sherpaonnxlangid sherpaonnxofflinemodelconfig sherpaonnxofflinerecognizer sherpaonnxofflinetransducermodelconfig sherpaonnxofflinettswrapper sherpaonnxonlinemodelconfig sherpaonnxonlinerecognizerconfig sherpaonnxsimulatestreamingasr sherpaonnxspokenlanguageidentificationwrapper sherpaonnxsubtitle sherpaonnxttslexicon sherpaonnxttsphonemize sherpaonnxviewmodel startoftranscript subtitleviewmodel whispertimestamplogitsprocessor xcframework zipformer
host: githubusercontent githubusercontent.com colab.dev github huggingface raw.githubusercontent.com tesla xeon
licence: eula licensor merchantability nc sa www.apache.org
part: bitbucket.org code.videolan.org koniwa libavcodec libavutil libx264 libx265 siwis tnc
stub: args.test logger.info o packaging@24.0 senha-falsa@127.0.0.1 sk-test-nao-vaze-esta-chave
"""
for line in LISTED_TEXT.strip().splitlines():
    name, words = line.split(":", 1)
    LISTED[name.strip()] = set(words.split())

def unknown_words(words, lang):
    out = subprocess.run(["aspell", "-l", lang, "list"], input="\n".join(words), capture_output=True, text=True, check=True).stdout
    return set(out.split())

def git(*args):
    return subprocess.run(["git", *args], capture_output=True, check=True).stdout

texts = {}
for path in git("ls-tree", "-r", "-z", "--name-only", REV).decode().split("\0")[:-1]:
    raw = git("show", f"{REV}:{path}")
    if b"\0" in raw:
        continue
    text = raw.decode("utf-8")
    if path.startswith("benchmarks/results/") and path.endswith(".json"):
        data = json.loads(text)
        for utt in data.get("utterances") or []:
            for key in ("reference", "hypothesis", "floor_hypothesis"):
                utt.pop(key, None)
        text = json.dumps(data, ensure_ascii=False, indent=1)
    texts[path] = re.sub(r"\\[nrtx]", " ", text)

ident = set()
for path, text in texts.items():
    blocks = [text] if path.endswith(".py") else re.findall(r"```python\n(.*?)\n *```", text, re.S) if path.endswith(".md") else []
    for block in blocks:
        try:
            ident.update(t.string.lower() for t in tokenize.generate_tokens(io.StringIO(textwrap.dedent(block)).readline) if t.type == tokenize.NAME)
        except (tokenize.TokenError, IndentationError, SyntaxError):
            pass
    if path.endswith((".json", ".jsonl")):
        ident.update(k.lower() for k in re.findall(r'"([^"\n]+)"\s*:', text))
row_text = "\n".join(l for l in texts["THIRD_PARTY.md"].splitlines() if l.startswith("|"))
row_words = set(re.findall(r"[A-Za-z][A-Za-z0-9]*", row_text))
cells = re.findall(r"`([^`]+)`", row_text) + [l.split("|")[1].strip(" `") for l in row_text.splitlines()]
row_cells = {re.sub(r"[-_.\s]+", "-", c.lower()) for c in cells}
owners_ok = {o.lower() for o in re.findall(r"(?:github\.com|huggingface\.co(?:/datasets)?|githubusercontent\.com)/([\w.-]+)", row_text)}
hosts_ok = {h.lower() for h in re.findall(r"https?://([\w.-]+)", row_text)}

NO_LOW = {"AGENTS.md", "LICENSE"}
TLD = r"(?:com|org|net|io|ai|dev|app|co|me|info|edu|gov|cloud|br|uk|invalid|example|test|xyz|gg|tv|ly)"
SYNTH = re.compile(r"sintetic|\.invalid$|^example[-.]|^files\.example\.org$|^example\.org$")
HEXID = re.compile(r"[0-9a-f]{7,64}|[a-z]{1,3}\d+[a-z0-9]*")
PATTERNS = {
    "email": r"[\w.+-]+@[\w-]+(?:\.[\w-]+)*\.[A-Za-z]{2,}\b",
    "path": r"/home/\w[\w.-]*|/Users/\w[\w.-]*|[A-Za-z]:\\Users\\|-home-\w+-",
    "secret": r"gh[pousr]_\w{20,}|github_pat_\w+|hf_[A-Za-z0-9]{30,}|sk-[\w-]{20,}|-----BEGIN [A-Z ]*PRIVATE KEY-----|eyJ[\w-]{10,}\.[\w-]{10,}"
              r"|x-access-token:\w|Bearer\s+[\w.~+/=-]{16,}|[?&](?:token|access_token|api_key|key)=[^&\s\"'<>`]{8,}",
}

def classify(kind, term):
    low = term.lower()
    for name, words in LISTED.items():
        if low in words:
            return name
    if SYNTH.search(low):
        return "synthetic"
    if kind in PATTERNS:
        return None
    if kind == "owner":
        return "row" if low in owners_ok else None
    if kind == "host":
        return "row" if low in hosts_ok or any(h.endswith("." + low) or low.endswith("." + h) for h in hosts_ok) else None
    if term in row_words or re.sub(r"[-_.]+", "-", low) in row_cells:
        return "row"
    if low in ident or "_" in low or HEXID.fullmatch(low):
        return "ident"
    if kind == "hyph":
        return "parts" if all(classify("low", p) for p in low.split("-")) else None
    if not NOT_ENGLISH.intersection(re.findall(r"[a-z]+", low)):
        return "word"
    return None

found = defaultdict(set)
for path, text in texts.items():
    for no, line in enumerate(text.splitlines(), 1):
        for m in re.finditer(r"[A-Za-z_][A-Za-z0-9_]*", line):
            if re.search(r"[A-Z]", m.group(0)):
                found[("cap", m.group(0))].add(f"{path}:{no}")
        for m in re.finditer(r"(?<![\w.\-/`@])[a-z]+(?![\w\-/`@]|\.\w)", line if path not in NO_LOW and not path.endswith((".json", ".jsonl")) else ""):
            found[("low", m.group(0))].add(f"{path}:{no}")
        for m in re.finditer(r"(?<![\w.\-/`@])[a-z][a-z0-9]*(?:-[a-z0-9]+)+(?![\w\-/`@]|\.\w)", line if path not in NO_LOW and not path.endswith((".json", ".jsonl")) else ""):
            found[("hyph", m.group(0))].add(f"{path}:{no}")
        for m in re.finditer(r"`([a-z][a-z0-9]*(?:[-_][a-z0-9]+)*)`", line):
            found[("code", m.group(1))].add(f"{path}:{no}")
        for m in re.finditer(r"(?<![\w@.-])(?:[A-Za-z0-9-]+\.)+" + TLD + r"\b(?![\w-])", line):
            found[("host", m.group(0))].add(f"{path}:{no}")
        for m in re.finditer(r"(?:github\.com|huggingface\.co(?:/datasets)?|githubusercontent\.com)/([\w.-]+)", line):
            if m.group(1) != "datasets":
                found[("owner", m.group(1))].add(f"{path}:{no}")
        for kind, pat in PATTERNS.items():
            for m in re.finditer(pat, line):
                found[(kind, m.group(0))].add(f"{path}:{no}")

lows = sorted({t.lower() for _, t in found})
NOT_ENGLISH = unknown_words(lows, "en_US") & unknown_words(lows, "en_GB")
counts, out = defaultdict(set), []
for (kind, term), sites in sorted(found.items()):
    cls = classify(kind, term)
    if cls:
        counts[cls].add(term.lower())
    else:
        h = hashlib.sha256(term.lower().encode()).hexdigest()[:8]
        out.append(f"OUT {kind} {h} {term} {' '.join(sorted(sites)[:4])}")
print(REV, len(texts), "files;", "; ".join(f"{c} {len(t)}" for c, t in sorted(counts.items())), f"; out {len(out)}")
print("\n".join(out))
sys.exit(1 if out else 0)
```

#### R3-3. Finding 3: the boundary of the history inventory

recomendado, aplicado com a autorização do dono: the boundary below is the recommended one, applied under the authorization of 2026-11-29 ("o que preciso decidir? só faz o recomendado aí"). The recommendation for every item and class is the same as in rounds 1 and 2: **leave the history as it is**. A force-push would rewrite every later SHA and every Colab run record, and the pre-rewrite chain can only be purged by GitHub Support, which the owner put off (`sem suporte GitHub`, 2026-11-28).

**The ref set.** Every commit of `main` and of the pre-rewrite chain of `55f873b` (94 commits not reachable from `main`, which GitHub still serves by SHA, T28 step 9). One occurrence is one added line of a commit's diff, at its line number in that commit's tree, or one line of a commit message. The command needs `55f873b` and its chain in the local object store. No branch points at them since T28; on 2026-12-01 the local orchestration refs `refs/t3/orchestration-v2/checkpoints/*` and the reflog still reach them. If a clean-up removes them, a fetch of that SHA from GitHub is the way to try to get them back (`not run`).

**Inside the boundary: listed one by one.** An e-mail address, a machine path, a secret, an account (the owner of a `github.com/`, `huggingface.co/` or `githubusercontent.com/` URL that no row of `THIRD_PARTY.md` links at HEAD: a person's or a company's account), and a trailer or footer line of a commit message, which is where a person is named. The owner's company and client names are inside too.

**Outside the boundary: summarized by class.** The name of a public third-party vendor, brand, product, project, package, tool, idea or domain. Each class gives its terms by hash, the added lines and the messages in the ref set that hold one, the lines of the tree at the tip of `main` that hold one, and the commit where that count last dropped to 0. Outside the boundary the list is not exhaustive: a public name that no class lists is not a blocking finding.

**Not findings.** The `Author` and `Committer` headers (the noreply identity AGENTS.md keeps), and the synthetic placeholders.

**The command.** Write `<scratch>/t25-history.py` (below) and run `python3 -I <scratch>/t25-history.py` from the repo root. It prints one `IN <commit> <site> <category> <hash>` line per occurrence inside the boundary, then one `CLASS` line per class. From round 4 it then prints one `SPELLING <hash>` line per word, or span of two or three words, of the ref set that spells a class term another way (the same letters once spaces, `-`, `_`, `.` and `+` are dropped) and that is neither a class term nor a key of `SPELLINGS`. At the round-4 HEAD it prints none; with `SPELLINGS` emptied, it prints `cdd8368a` and `285fd258`, and class K goes back to 50 added lines and two messages.

**Inside the boundary, all 19 occurrences.** The `IN` lines of the run at the round-3 HEAD, grouped:

| Category and hash | Commit, site | Pre-rewrite pair | Last in the tree |
|---|---|---|---|
| account, the owner's own (`96def1ad`), with the name of the owner's external M1 repository (`88914d09`) in the same links | `0605551:README.md:18` and `:60`; `3d6d0f9:README.md:82` | `3846b42:README.md:18` and `:60`; also `3846b42` message line 9 | removed from the tree by `b642ed9` |
| account, three persons with a third-party implementation (`84b1c88b`, `77e078ec`, `75c97a53`) | `0605551:README.md:103` | `3846b42:README.md:103` | removed by `55bd30a` |
| account, an organization with a third-party implementation (`67e5a302`) | `0605551:README.md:103` | `3846b42:README.md:103` | removed by `55bd30a` |
| account, a person with a mobile runtime wrapper (`2a5d9baa`) | `0605551:README.md:104` | `3846b42:README.md:104` | removed by `55bd30a` |
| account, a company, in the old ONNX Runtime link (`9fbf261b`) | `72cbb49:THIRD_PARTY.md:64` | `647452c:THIRD_PARTY.md:64` | removed by `1f01fe2` (pair `6c9e803`) |
| trailer: the footer, which names a person, the owner (`8319626b`, the name; `96def1ad`, the account), and a coding assistant product (`a625159d`); `efd01d96` is the whole line | — | `3846b42` message line 9 | never in a tree; `3846b42` is the only commit with a trailer or footer |

Nothing else: 0 e-mail addresses (the matches are the synthetic placeholders), 0 machine paths, 0 secrets, 0 trailers on `main`. The owner's company and client names: 0 hits, by a word-bounded search of the ref set with a list the planner holds outside the repo, so the review cannot rerun that part (`not run` by the review).

**The T28 pairs.** At each site cited in this record, a commit of `main` and its pre-rewrite pair hold the same text. Their trees are not all equal: `0605551` and `3846b42` have the same tree, but `git diff` lists `docs/PLAN.md` for `7f8aa0c`/`06cc648` and `8b510db`/`98788e5`, and `docs/PLAN.md` and `tests/test_llm.py` for `733f14a`/`4ce94d1` and `77c05b3`/`8162aae`, where one sample question differs. The round-1 sentence "the two hold the same tree at the same lines" was false, and round 3 replaced it.

**Outside the boundary, by class.** The `CLASS` lines of the same run:

| Class | Terms | Added lines | Messages | Tree at `main` | Last drop to 0 |
|---|---|---|---|---|---|
| V. Vendors of hosted voice and text APIs, and their products (`7d3194f7`, `e853b4e1`, `10820941`, `f01bc311`, `ae1d9037`) | 5 | 48 | `733f14a`:1 (the subject) and `789f2bb`:7, with their pairs `4ce94d1` and `5597392` | 9 | — : `7d3194f7` stays where a row allows it (the upstream Whisper rows, the `ASR_REPO` pin of `colab/m2_bench.sh` and the plan lines that cite that repository); its "…-compatible" sense left the tree in `288c2f9` and `8db8ac4`, and `f01bc311` in `7bb42b1` |
| B. Consumer brands and products (`7764735c`, `d74d4887`, `a625159d`) | 3 | 4 | `3846b42`:9 (the footer) | 0 | `7b6bf42` |
| P. Public projects, services, frameworks and research groups (`6aee0e67`, `0316d96c`, `25bf6a1d`, `795076e2`, `4236d626`, `fce41cf0`, `e2e4466a`, `9d3508a8`, `40309695`, `32bd894b`, `2ff9738f`, `29f0134a`) | 12 | 22 | — | 0 | `55bd30a` |
| I. The decision-model idea (`eeccefa4`, `9e66a118`) | 2 | 15 | `0605551`:5, `55bd30a`:8, and the pair `3846b42`:5 | 0 | `8db8ac4` |
| K. Package, tool and model names with no row (`9916a5fb`, `a9fb40cf`, `b86cf6d2`, `1ffb5a15`, `a81ffb25`, `7cbd0f5b`, `197b0ff1`, `b9178063`, `a48a1021`, `cebea885`, `da1b470d`, `101fb7fc`, `123250de`, `0e17be51`, `20e2f64f`, `17779b11`, `901cc93e`, `dc4f2e5d`, `3bd2b237`, `29d3f02c`, `11d05719`, `5590facf`, `61b6a805`, `87f26553`) | 24 | 58 | `0a7e3be`, `7253d19`, `a481c39`, `c65d58d`, and the pair `85786ac` and `d9b8c5c` | 1 | — : the 1 line is the release file name of R3-2; the prose left the tree in `8b0c7c0`, `a449fdd`, `7bb42b1`, `1d39ae7` and `2852b61` |
| D. A real domain in an example (`782946aa`) | 1 | 1 | — | 0 | `7bb42b1` |

**The two spellings of round 4.** `cdd8368a` is the hyphenated spelling of `11d05719`, the same renderer package, so `SPELLINGS` counts it as that term and class K keeps 24 terms. It adds 8 added lines (50 to 58), the messages of `0a7e3be`, `7253d19`, `a481c39` and `c65d58d` (all on `main` after the T28 rewrite, so with no pre-rewrite pair, and all pushed), and the four tree lines that `2852b61` removed: the round-3 run gave 1 line in the tree, the round-3 re-check 5 with the alias, and the round-4 run 1 again. `285fd258` is the repository path form of `0316d96c`, in a link at `0605551:README.md:95` and its pair `3846b42:README.md:95`. It changes no count of class P, because that line already holds a P term. The round-3 sentence that only the release file name was left in the tree was false while the four lines held `cdd8368a`; it is true from `2852b61`.

`0075870f` is not a class term: it is also part of the `nemo_transducer` identifier and of a dataset path in the Parakeet training-data note, so a count would mix the allowed uses with the one prose site that `7bb42b1` changed.

`<scratch>/t25-history.py`:

```python
import hashlib, re, subprocess

REFS = ["main", "55f873b"]  # main, and the pre-rewrite chain that GitHub still serves by SHA (T28 step 9)
CHECKS = {
    "email": r"[\w.+-]+@[\w-]+(?:\.[\w-]+)*\.[A-Za-z]{2,}\b",
    "path": r"/home/\w[\w.-]*|/Users/\w[\w.-]*|[A-Za-z]:\\Users\\|-home-\w+-",
    "secret": r"gh[pousr]_\w{20,}|github_pat_\w+|hf_[A-Za-z0-9]{30,}|sk-[\w-]{20,}|-----BEGIN [A-Z ]*PRIVATE KEY-----|eyJ[\w-]{10,}\.[\w-]{10,}"
              r"|x-access-token:\w|Bearer\s+[\w.~+/=-]{16,}|[?&](?:token|access_token|api_key|key)=[^&\s\"'<>`]{8,}",
    "account": r"(?:github\.com|huggingface\.co(?:/datasets)?|githubusercontent\.com)/([\w.-]+)",
    "trailer": r"(?i)^\s*(?:co-authored-by|signed-off-by|committed by|assisted by)\b.*",
}
CLASSES = {
    "V": "7d3194f7 e853b4e1 10820941 f01bc311 ae1d9037",
    "B": "7764735c d74d4887 a625159d",
    "P": "6aee0e67 0316d96c 25bf6a1d 795076e2 4236d626 fce41cf0 e2e4466a 9d3508a8 40309695 32bd894b 2ff9738f 29f0134a",
    "I": "eeccefa4 9e66a118",
    "K": "9916a5fb a9fb40cf b86cf6d2 1ffb5a15 a81ffb25 7cbd0f5b 197b0ff1 b9178063 a48a1021 cebea885 da1b470d 101fb7fc "
         "123250de 0e17be51 20e2f64f 17779b11 901cc93e dc4f2e5d 3bd2b237 29d3f02c 11d05719 5590facf 61b6a805 87f26553",
    "D": "782946aa",
}
OF = {h: c for c, hs in CLASSES.items() for h in hs.split()}
SPELLINGS = {"cdd8368a": "11d05719", "285fd258": "0316d96c"}  # another spelling of a class term counts as that term
OF.update({h: OF[t] for h, t in SPELLINGS.items()})
SYNTH = re.compile(r"sintetic|\.invalid\b|example|falsa|nao-vaze")

def git(*args):
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout

def h8(term):
    return hashlib.sha256(term.lower().encode()).hexdigest()[:8]

rows = "\n".join(l for l in git("show", "HEAD:THIRD_PARTY.md").splitlines() if l.startswith("|"))
OWNERS_OK = {o.lower() for o in re.findall(CHECKS["account"], rows)} | {"datasets", "api", "o", "k"}

def inside(text, message):
    for kind, pat in CHECKS.items():
        for m in re.finditer(pat, text) if message or kind != "trailer" else ():
            term = m.group(m.lastindex or 0)
            if not SYNTH.search(m.group(0)) and not (kind == "account" and term.lower() in OWNERS_OK):
                yield kind, h8(term)

seen = set()

def outside(text):
    toks = re.findall(r"[a-z0-9][a-z0-9._+-]*[a-z0-9]|[a-z0-9]", text.lower())
    grams = set(toks) | {p for t in toks for p in re.split(r"[._+-]", t)}
    grams |= {" ".join(toks[i:i + n]) for n in (2, 3) for i in range(len(toks) - n + 1)}
    seen.update(grams)
    return {OF[h8(g)] for g in grams if h8(g) in OF}

found, added, messages, dropped = set(), {}, {}, {}
level, on_main = dict.fromkeys(CLASSES, 0), set(git("rev-list", "main").split())
for commit in git("rev-list", "--reverse", "--topo-order", *REFS).split():
    for no, line in enumerate(git("log", "-1", "--format=%B", commit).splitlines(), 1):
        found.update((commit[:7], f"message:{no}", kind, h) for kind, h in inside(line, True))
        for c in outside(line):
            messages.setdefault(c, set()).add(commit[:7])
    path, before = None, dict(level)
    for line in git("show", "--format=", "--no-color", "-U0", commit).splitlines():
        if line.startswith(("+++", "---")):
            path = line[6:] if line.startswith("+++ b/") else path if line.startswith("---") else None
        elif line.startswith("@@ "):
            new = int(re.search(r"\+(\d+)", line).group(1))
        elif line[:1] in "+-":
            if line[0] == "+":
                found.update((commit[:7], f"{path}:{new}", kind, h) for kind, h in inside(line[1:], False))
                new += 1
            for c in outside(line[1:]):
                added[c] = added.get(c, 0) + (line[0] == "+")
                level[c] += (1 if line[0] == "+" else -1) if commit in on_main else 0
    dropped.update({c: commit[:7] for c in CLASSES if commit in on_main and before[c] > 0 and level[c] == 0})
for row in sorted(found, key=lambda r: (r[3], r[2], r[0], r[1])):
    print("IN", *row)
for c, hs in CLASSES.items():
    print("CLASS", c, f"terms {len(hs.split())}", f"added-lines {added.get(c, 0)}", f"messages {','.join(sorted(messages.get(c, ()))) or '-'}",
          f"tree-at-main {level[c]}", f"last-drop-to-0 {dropped.get(c, '-')}")
spelled = {re.sub(r"[\s._+-]+", "", g) for g in seen if h8(g) in OF}
for g in sorted(seen):
    if h8(g) not in OF and re.sub(r"[\s._+-]+", "", g) in spelled:
        print("SPELLING", h8(g))
```

#### R3-4. Finding 4: the attributions

| Before round 2 | After round 2 | Subject | What it changed |
|---|---|---|---|
| `830bc55` | `288c2f9` | `fix(code): describe the text server and the decision head generically` | five files: `llm.py` (lines 1 and 5), `__main__.py:104` (the `--server-url` help), `fake_llm.py:1` and `test_llm.py:1` (docstrings only) for `7d3194f7`, and `train.py:3` for `9e66a118` |
| `241f6b2` | `8db8ac4` | `docs(plan): remove from the plan the names T25 treats as a leak` | seven lines of `docs/PLAN.md`: 19, 103, 236, 1511 and 1514 for `7d3194f7`, and 17 and 1311 for `9e66a118` |
| `42af95d` | `7dc6365` | `docs(plan): record the T25 leak sweep` | adds the T25 record |

Each pair has the same tree, and `830bc55` has the parent `513a226`, as `288c2f9` does. The three old SHAs were never pushed and no branch points at them; on 2026-12-01 the reflog of the round-2 rewording still keeps them, and `git cat-file -t` gives `commit` for each. The checks of this table need them in the local object store. `2e21ec9` corrects the five places of the T25 Status that credited the code to `8db8ac4` and the plan lines to `7dc6365`. The pre-rewrite line of the `--server-url` help is `77c05b3:src/hybrid_voice_kit/pipeline/__main__.py:60`, the same text in `8162aae`.

#### R3-5. Note 5: the FLEURS texts

No change. The review found the two terms it named (`f5827e63` and `02c59200`) only in the `reference`, `hypothesis` and `floor_hypothesis` fields of seven JSONs of `benchmarks/results/` (STT from `17bf4f5`, TTS from `50d6d5e`). Round 3 named the first two fields only; the third holds both terms too, for example at `benchmarks/results/tts-kokoro-pt-pf_dora.json:399` (`f5827e63`) and `:867` (`02c59200`). Counted again in round 4, on 2026-12-01 on the local machine, by a Python script outside the repo that parses each tracked JSON and hashes each word of each string field, and each substring for `02c59200`: both terms are in the `reference` and `hypothesis` fields of the three STT and four TTS JSONs, and in the `floor_hypothesis` field of the four TTS JSONs, the only ones with that field; neither is in any other field or any other tracked file. `f5827e63` is a whole word; `02c59200` is only part of a longer word, never a whole word. R3-2 does not read the three fields, by the task's exception.

#### Re-check rule of T25 round 3

Replaced by "Re-check rule of T25 round 4". The review of round 3 checked four things:

1. **The list of this round** (R3-0), with the evidence of R3-1 to R3-4.
2. **The boundary** (R3-3): `python3 -I <scratch>/t25-history.py` prints the 19 `IN` lines of the table and the six `CLASS` lines.
3. **The sweep command** (R3-2): `python3 -I <scratch>/t25-sweep.py HEAD` exits 0 with no `OUT` line at the round-3 HEAD, and each word of its listed classes is allowed by the reason its class gives.
4. **Regressions in the lines round 3 changed**: the eight rows of `THIRD_PARTY.md`, the lines of R3-2 "What `7bb42b1` changed", the T25 Status, and this section.

A new finding blocks only if it is one of these:

- a leak in the tree that the written command prints as `OUT`, or a word of a listed class that its reason does not cover;
- a secret;
- an occurrence inside the boundary that R3-3 lacks;
- a false line in `THIRD_PARTY.md`;
- a break of AGENTS.md.

The `Author` header stays out, because the noreply e-mail is the identity AGENTS.md keeps. Any other finding, such as a public name outside the boundary, a name that a known limit of R3-2 hides, or wording, is recorded as a note and does not block.

### Round 4 of T25

Planned and applied on 2026-12-01 (UTC) on the local machine (Linux x86_64, 8 CPUs, Python 3.12.3), on top of `fd59c2f`. The re-check of round 3 (`5b53197..fd59c2f`) returned CHANGES, with four blocking findings and two notes. It confirmed the sweep command (`out 0` at `fd59c2f`, and 32, 30, 7, 1 and 0 `OUT` lines on the old commits of R3-2), the 19 `IN` lines and the six `CLASS` lines of R3-3, the eight rows of `THIRD_PARTY.md`, which the reviewer read in the wheels, the T28 SHAs, that the tree holds no secret and no new personal data, that no occurrence inside the boundary is missing, and 1044 passed. The planner fixed round 4 directly. Each term is given by the first 8 hex digits of its sha256, as in round 3.

#### R4-0. The list of this round

| # | Finding | What changed | Commit |
|---|---|---|---|
| 1 | `7bb42b1` has no scope in its subject | no commit is rewritten; R4-1 and the T25 Status record the deviation, the reason and the scope it should have had | `b2cf6fb`, and the commit `docs(plan): state the 7bb42b1 deviation in the T25 Status` |
| 2 | Class K counts too few lines of the renderer package | `docs/PLAN.md:1442`, `:1444`, `:5370` and `:5374` at `fd59c2f` describe the renderer by its role, and each quoted line stays equal to the line it quotes; `SPELLINGS` of the history script counts `cdd8368a` as `11d05719`, so the K row gives 24 terms, 58 added lines, six messages and 1 tree line (R3-3) | `2852b61`, `0a45e40` |
| 3 | The `tool` reason does not cover `26ce1a15` | `26ce1a15` moves to `py`. `caf90169` moves with it, an addition of the planner: it is the other platform value, the system that `platform.platform()` writes into each run record (`src/hybrid_voice_kit/runinfo.py:34`) and that the run lines of this plan give for the local machine, and no shell word either. The `py` reason names both sites; `tool` goes from 28 to 26 terms and `py` from 29 to 31 | `f2a337f` |
| 4 | The FLEURS note omits a field | R3-5 names `floor_hypothesis`, gives a site of each term in it, and records the recount | `f361f2b` |
| 5, note | The tokenizer misses a hyphenated name in prose | the `hyph` kind and the `parts` step of R3-2, with five compounds in the lists whose reasons cover them; the history script prints a `SPELLING` line for a spelling of a class term that `SPELLINGS` lacks (R3-3) | `1133ad4`, `0a45e40` |
| 6, note | Two subjects of round 3 have more than 72 characters | nothing: AGENTS.md sets no limit; the subjects of round 4 have 72 characters or fewer | — |

The compound of note 5 that needed a decision is the runner label of `.github/workflows/tests.yml:13` (`dada4403`), an operating-system name with no row. recomendado, aplicado com a autorização do dono: it joins the `api` list, whose reason now names the CI host that the two rows of *CI actions* run on, because the workflow cannot run without that value and `THIRD_PARTY.md` says that those actions run on the CI host. The other four compounds are jargon (`en`) and Portuguese test texts (`pt`).

#### R4-1. Finding 1: the subject of `7bb42b1`

recomendado, aplicado com a autorização do dono: keep the commit and record the deviation here (option b of the round-4 brief), under the standing rule of 2026-11-29, "o que preciso decidir? só faz o recomendado aí".

- **The deviation.** The subject of `7bb42b1` is `docs: generalize the names the round-2 sweep left in the tree`. It has a type and no scope, while AGENTS.md asks for `tipo(escopo): resumo`.
- **The scope it should have had.** `docs(plan)`, the scope of the other T25 commits, which the round-3 re-check accepts for this commit even though it also changes `docs/PHONE_PROTOCOL.md`: `docs(plan): generalize the names the round-2 sweep left in the tree`.
- **Why the commit stays.** It is not pushed, but a new message changes its SHA and the SHAs of the eight commits after it, `2e21ec9` to `fd59c2f`. At `fd59c2f` the plan cites eight of those nine SHAs 28 times: in the T25 Status, R3-0, R3-2 (the regression table, "What `7bb42b1` changed" and "What `1d39ae7` changed"), R3-3, R3-4 and the round-3 re-check rule. The commits after it would still cite the old SHAs in their own text, so the history would cite commits that `main` no longer holds, and the re-check would have to verify every SHA again. The closing rule below puts this kind of finding in class B.

#### Re-check rule of T25 round 4

This rule replaces "Re-check rule of T25 round 3", its blocking list included. recomendado, aplicado com a autorização do dono: **the next re-check is the last one of T25**, by the same closing rule that T24 used ("Known limits of T24"), under the standing rule of 2026-11-29, "o que preciso decidir? só faz o recomendado aí".

The re-check checks:

1. **The list of this round** (R4-0) at its commits, with R4-1.
2. **The boundary** (R3-3): `python3 -I <scratch>/t25-history.py` prints the 19 `IN` lines and the six `CLASS` lines of the tables, and no `SPELLING` line.
3. **The sweep command** (R3-2): `python3 -I <scratch>/t25-sweep.py HEAD` exits 0 with no `OUT` line at the round-4 HEAD, and each word of its listed classes is allowed by the reason its class gives.
4. **Regressions in the lines round 4 changed.**

Each finding falls into one of two classes:

- **A, fixed before the push:**
  - a real leak in the tree: personal data, a name of the owner's company or client, a secret, or a name that R3-2 of T24 does not allow;
  - an occurrence inside the boundary of R3-3 that the record lacks;
  - a false line in `THIRD_PARTY.md`;
  - a break of AGENTS.md that can be fixed without changing the recorded SHAs.
- **B, a known limit in the plan, with no new round:**
  - an imprecise count or wording in the record;
  - a gap of the sweep;
  - a public name missing from the summary by class;
  - a commit-message deviation that only a rewrite of recorded SHAs fixes.

The class-A findings are fixed before the push, and the class-B findings are written as "Known limits of T25". T25 has no round 5. The `Author` header stays out, because the noreply e-mail is the identity AGENTS.md keeps.

### Known limits of T25

The final re-check of T25 (`fd59c2f..75388b4`) returned APPROVED, and by the closing rule of round 4 the class-B findings below become known limits that go into the next maturity round, with no new round of T25.

> - **Assunto de `7bb42b1` — B, registrado.** `b2cf6fb` e `75388b4` registram o escopo devido, `docs(plan)`. Conferi a razão para preservar o commit. A reescrita mudaria nove SHAs e o plano já citava oito deles 28 vezes em `fd59c2f`.
> - **FLEURS, `f5827e63` e `02c59200` — B residual** em `docs/PLAN.md:4464`. Explicitar que `f5827e63` aparece como palavra inteira e também como substring. `02c59200` aparece apenas como substring.
> - **Rótulo do runner, `dada4403` — B de documentação.** O valor de `.github/workflows/tests.yml:13` (`3bdd2c1`) é necessário ao workflow. Em `docs/PLAN.md:4142` e `:4500` (`1133ad4`, `b2cf6fb`), manter a justificativa de `api` restrita ao rótulo operacional do host de CI.
> - **Borda de trecho em crases — B, já registrado** em `docs/PLAN.md:4162` (`75388b4`). Reproduzi zero `OUT` ao retirar as crases apenas da regra `hyph` e 12 ao retirá-las também da regra `low`. As 12 saídas estavam cobertas pelas categorias descritas no plano.
> - **B de redação** em `docs/PLAN.md:4050` (`7b47457`). Restringir a afirmação de que tudo já foi publicado aos 19 registros individuais. A classe K também conta uma linha local de `7b47457:docs/PLAN.md:4194`, hash `87f26553`.
> - **B** em `docs/PLAN.md:4121` (`7b47457`): `OUT` inclui o termo literal. Registrar o limite e usar apenas categoria, hash e local em diagnósticos futuros.

F-06 adds the Portuguese words of this quote to the `pt` list of R3-2, each with its reason. The quote stays as the Reviewer wrote it, because none of its words is a name.

## T26. Final check of B1–B6

- **Status:** done on 2026-12-01 (UTC) on the local machine (Linux x86_64, 8 CPUs, Python 3.12.3), on top of `478084ceb8ed535ec0ca78aee7fda68c1f10c70d`, which `git rev-parse origin/main` gives too, with a clean tree before the check. All four boxes pass, each B1–B6 item has its evidence, and no `F-xx` task is opened: the check found nothing to fix. The first attempt of T26 stopped with a BLOQUEIO, because the sweep of R3-2 of T25 printed `out 42` at that HEAD, the Portuguese words of "Known limits of T25"; F-06 fixed the sweep and was pushed at `75e02c8` with a green CI, and this run repeats every box against the tip that holds it. The review of `f6da0b1` returned CHANGES; three rounds of correction of the record followed, and the final re-check of the review returned APPROVED at `c4f252e`. Pushed on 2026-12-01 at `c4f252e`; run `46756668692` on `c4f252e95606242725f0cf35f6503fd89c636918` is `success` for both `tests (3.11)` and `tests (3.13)`.
  - **Box 1.** A new venv outside the repo, made with `python3 -m venv` and `pip install -e '.[dev]'`, holds `hybrid-voice-kit 0.1.0`, `numpy 2.5.5`, `pytest 9.2.0`, `ruff 0.17.6` and their four transitive packages. `pip config list` printed nothing, because the old `pip.conf` that forced a requirements file is renamed to `.bak` on this machine, so the venv needed no workaround.
    - `<scratch>/t26-venv/bin/python -m pytest -q -p no:cacheprovider`, with `HOME=<scratch>/fakehome` and `PYTHONDONTWRITEBYTECODE=1`, printed `1044 passed in 29.61s` and exited 0.
    - `<scratch>/t26-venv/bin/ruff check .` printed `All checks passed!` and exited 0.
    - `bash -n` exited 0 on `colab/m2_bench.sh`, `colab/m3_train.sh` and `colab/m4_run.sh`.
  - **Box 2.** `gh run list --workflow tests.yml --branch main -L 1 --json headSha,conclusion` printed one run, with `conclusion` `success` and `headSha` `478084ceb8ed535ec0ca78aee7fda68c1f10c70d`. That `headSha` equals the `git rev-parse origin/main` above. The run id of that entry is in the table of Box 3.
  - **Box 3.** Each item of the definition of done, with its file or report:

    | Criterion | Evidence | Result |
    |---|---|---|
    | B1, Python project | `pyproject.toml`, `src/` and `tests/` are tracked; 1044 passed in the fresh venv; run `46749164081` is `success` on `origin/main` | PASS |
    | B2, M2 benchmark | `docs/BENCHMARKS.md` §1 gives the Colab Tesla T4 session at `8e0b223`, and §2–§3 give WER, CER, RTF, latency, load and peak RSS for the three STT ids and the four voices; `docs/PHONE_PROTOCOL.md` gives the two-phone procedure on the same models | PASS |
    | B3, M3 v0 decision model | `docs/DECISION_MODEL.md` gives the Colab T4 run of 2026-11-28 with accuracy 0.8101, ECE 0.1383 before and 0.1641 after scaling, and 77 of 179 turns to the server (43.0%) | PASS |
    | B4, M4 reference pipeline | `tests/test_pipeline_e2e.py` holds 32 test functions and 64 cases, all green, among them `test_an_open_question_goes_to_the_server_once_and_writes_a_wav` with the fake server and `test_the_log_has_a_stage_line_per_stage_and_the_total` | PASS |
    | B5, honest docs | `README.md` states M2 `partial`, M3 `done` and M4 `partial`, with the phone and wake-word stages `not run`; `THIRD_PARTY.md` holds 121 data rows, in 135 lines that start with `\|` | PASS |
    | B6, leak sweep | `python3 -I <scratch>/t25-sweep.py HEAD` printed `out 0` and exited 0; `python3 -I <scratch>/t25-history.py` printed 19 `IN` lines, 6 `CLASS` lines and 0 `SPELLING` lines; the T25 Status records the Reviewer's re-check of round 4 as APPROVED at `75388b4` | PASS |

    - **The commands behind B4 and B5.** Run on 2026-12-01 (UTC) on the same machine. The three `grep` runs had no special `HOME`; the `pytest` run had `HOME` set to a new folder under `<scratch>`:
      - `grep -c '^def test_' tests/test_pipeline_e2e.py` printed `32`;
      - `.venv/bin/python -m pytest -p no:cacheprovider -q tests/test_pipeline_e2e.py`, with `HOME` set to a new folder under `<scratch>` and `PYTHONDONTWRITEBYTECODE=1`, printed `64 passed in 7.38s` and exited 0;
      - `grep -c '^|' THIRD_PARTY.md` printed `135`, and `grep -c '^|---' THIRD_PARTY.md` printed the 7 delimiters that follow the 7 header lines, so the table holds 121 data rows; the 135 is the whole set of lines that start with `|`, and the earlier wording of this row read it as the data rows alone.
    - Both scripts were extracted from this file at HEAD, in the blocks of R3-2 and R3-3 of T25, and run with `-I`.
    - The first sweep run was made when `HEAD` was the base. `python3 -I <scratch>/t25-sweep.py 478084ceb8ed535ec0ca78aee7fda68c1f10c70d` printed `478084ceb8ed535ec0ca78aee7fda68c1f10c70d 72 files; api 52; en 163; frag 42; host 8; ident 1927; licence 6; own 73; part 9; parts 320; pt 374; py 31; row 520; stub 4; synthetic 37; tool 26; word 2176 ; out 0` and exited 0. At that moment `HEAD` and the SHA gave the same counts, and only the first column said which revision the command received.
    - The second sweep run was made on the tree prepared for the commit `f6da0b1`, which is `dc6d41506bcf095d5fb700ff693de7958c29c752` by `git rev-parse f6da0b1^{tree}`. `python3 -I <scratch>/t25-sweep.py dc6d41506bcf095d5fb700ff693de7958c29c752` printed `dc6d41506bcf095d5fb700ff693de7958c29c752 72 files; api 52; en 163; frag 42; host 8; ident 1929; licence 6; own 73; part 9; parts 322; pt 374; py 31; row 520; stub 4; synthetic 37; tool 26; word 2179 ; out 0` and exited 0. The two runs differ in `ident`, `parts` and `word`, which rise by two, two and three, because that commit adds the T26 record to this section.
    - Both commands were also run on the tree prepared for this correction, with each script extracted again from `docs/PLAN.md` at that tree. `python3 -I <scratch>/t25-sweep.py "$(git write-tree)"` printed the SHA of the prepared tree as its first field, then `72 files; api 52; en 163; frag 42; host 8; ident 1931; licence 6; own 73; part 9; parts 322; pt 374; py 31; row 520; stub 4; synthetic 37; tool 26; word 2181 ; out 0`, and exited 0, and `python3 -I <scratch>/f06-accents.py "$(git write-tree)"` printed the same SHA as its first field, then `forms 121 capital 14 lower 107 combining 0`, and exited 0. The base run is the one that has no T26 record in its tree.
    - The history classes are V 5 terms, B 3, P 12, I 2, K 24 and D 1, as R3-3 records them.
  - **Box 4.** Before the commit, `git status --porcelain` printed nothing and `git rev-parse HEAD` and `git rev-parse origin/main` both printed `478084ceb8ed535ec0ca78aee7fda68c1f10c70d`.
  - **The record.** This Status and the four boxes are the only change. No other file is edited, no `F-xx` task is opened, and the commit is `docs(plan): record the T26 final check`.
  - **The correction of round 1.** The review of `f6da0b1` returned CHANGES on two blocking findings of this Status: the B5 row gave the lines that start with `|` as the data rows, and the sweep bullet said the two runs printed the same line. This commit fixes both here, with numbers of its own runs of 2026-12-01 (UTC) on the same machine, and it changes no other file, no code and no test. The note of that review, on the logger of the e2e test, is not part of this round.
- **Goal:** each item of the definition of done has its evidence (all).
- **Files:** — (fixes go to their own `F-xx` tasks)
- **Acceptance:**
  - [x] `.venv/bin/python -m pytest -q` and `.venv/bin/ruff check .` are green on a fresh venv. Run in `<scratch>/t26-venv`: 1044 passed, and `All checks passed!`.
  - [x] `gh run list --workflow tests.yml --branch main -L 1 --json headSha,conclusion` shows `success`, and `headSha` equals `git rev-parse origin/main`. Run `46749164081`, `success`, `headSha` `478084c`.
  - [x] B2–B6 each point to their file or report: `BENCHMARKS.md`, `PHONE_PROTOCOL.md`, `DECISION_MODEL.md`, the e2e test, the README, `THIRD_PARTY.md`, the Reviewer's report. See the table of Box 3.
  - [x] `git status` is clean, and `main` equals `origin/main`. Both were `478084c` before the commit, with an empty `git status --porcelain`.
- **Test command:** the commands above.
- **Gate:** none
- **Depends on:** T25, F-06

## T29. Wake manifest, warm-up and `--wake-dir`

- **Status:** done on 2026-12-02 (UTC) on the local machine (Linux x86_64, 8 CPUs, Python 3.12.3). It needs nothing from outside this repository, and no download ran anywhere. The review returned APPROVED at `ab4be5c`, after 1 round of correction, in `7ed156f`, `27af71a`, `11b3e1d`, `7ea5f84` and `ab4be5c`, and all eight acceptance boxes pass. On 2026-12-02, `.venv/bin/python -m pytest -p no:cacheprovider`, with `HOME` set to a new folder under `<scratch>` and `PYTHONDONTWRITEBYTECODE=1`, printed `1112 passed in 28.40s`, `.venv/bin/ruff check --no-cache .` printed `All checks passed!`, and `.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_wake_vad.py tests/test_pipeline_real.py` printed `188 passed in 1.22s`. Pushed on 2026-12-02 at `ab4be5c`; run `46787892141` on `ab4be5c8ce1c4a7dea9c241fb44f3e336ad95265` is `success` for both `tests (3.11)` and `tests (3.13)`.
- **Goal:** the real wake stage reads its three files and its operating point from one folder in a generic format, so the function defaults (threshold 0.5, patience 1) can no longer reach a real run (wake word v2).
- **The contract.** A wake folder holds a head in the openWakeWord format, its two feature models and `wake.json`. Any producer may write one; the trainer repo is one of them, and this repository never names it. `wake.json` is one JSON object with exactly these keys:

  | Key | Value | Refused |
  |---|---|---|
  | `format` | `"openwakeword-onnx/1"` | any other value |
  | `sample_rate` | `16000` | any other value |
  | `block_samples` | `1280` | any other value |
  | `head`, `melspec`, `embedding` | a file name inside the folder | an empty name, a name with a path separator or `..`, a file that is not there |
  | `threshold` | a number in [0, 1], from the head's validation | a bool, NaN, a value outside [0, 1] |
  | `patience` | an integer of 1 or more, in 80 ms blocks | a bool, a fraction, a value below 1 |
  | `warmup_blocks` | an integer of 0 or more: blocks that are scored, to fill the model's buffers, and never counted | a bool, a fraction, a negative value |
  | `phrase` | the text a synthetic turn says before its request (T30) | an empty value or one that is not a string |
  | `sha256` | one 64-digit hex digest for each of the three file names | a missing, extra or wrong digest |

  A missing key and an unknown key are refused too. Each error names its key or its file.
- **The notes of T23.** Two of the four notes for a run with a real wake word land here: the operating point comes from `wake.json`, and `model.reset` runs only when the model was fed since the last reset. The reset of about 4 s inside the `stage=wake` timer and the 400 ms of zeros after a reset are not reproduced: the notes, added in `73cbdde` on 2026-11-28, give no command, machine or run, and T21 ran no model (T21 Status). The install note is T31's.
- **Two parameters, not one.** The warm-up is `warmup_blocks` of `wake.json`: its producer sets it, and `wake_stage` scores that many blocks of a turn without counting them (here). The lead-in is the silence that `make_turns` writes before the phrase of a synthetic turn, at least `warmup_blocks × 80 ms + 0.5 s` (T30): it lives in the turn audio, not in the stage, and the manifest holds no value for it.
- **Files:**
  - `src/hybrid_voice_kit/pipeline/wake_vad.py`:
    - a new `read_wake_manifest(folder)`, which returns a frozen dataclass with the three paths, the threshold, the patience, the warm-up, the phrase and the three digests, and checks each file against its digest; standard library only, so the import guard of `tests/test_wake_vad.py:526` stays green;
    - `wake_stage` (`:85-124`) takes `warmup_blocks=0`: the first `warmup_blocks` blocks of a turn are scored and never counted;
    - `openwakeword_scorer` (`:156-197`): `score.reset` calls `model.reset` only when `score` ran since the last reset;
    - `--wake-dir` replaces the three flag names (`:46-49`); the error of `_require_file` (`:144-153`) names the key and the folder;
    - the two docstrings that point at D2 (`:25-27` and `:171-172`) point at D-W1.
  - `src/hybrid_voice_kit/pipeline/real.py`: `wake_stages` (`:281-312`) and `build_stages` (`:316-364`) take `wake_dir` in place of the three paths, read the manifest and give its threshold, patience and warm-up to `wake_stage`; with `wake="real"` and no folder, the error names `--wake-dir`; the docstrings at `:21-24`, `:54-58` and `:296-299` point at D-W1.
  - `src/hybrid_voice_kit/pipeline/__main__.py`: `--wake-dir` replaces `--wake-head`, `--wake-melspec-model` and `--wake-embedding-model` (`:137-143`), with its path through `:162-190`, `:216-262` and `:317-321`.
  - `tests/test_wake_vad.py` and `tests/test_pipeline_real.py`.
- **Tests that change:**
  - `tests/test_wake_vad.py:253-271` (`test_a_missing_wake_model_file_names_the_flag_to_set`): rewritten for the manifest; a missing file names its key and the folder.
  - `tests/test_wake_vad.py:273` (`test_every_wake_flag_is_named_in_the_module`): one flag, `--wake-dir`.
  - `tests/test_wake_vad.py:377-396` (`test_a_wake_model_flag_left_unset_names_itself`): an unset `--wake-dir` names itself, on the path of `real.wake_stages`.
  - `tests/test_wake_vad.py:437` (`test_the_scorer_exposes_the_model_reset`): extended with the reset rule above.
  - `tests/test_wake_vad.py:519` (`test_the_wake_defaults_are_one_block_at_a_threshold_of_one_half`): rewritten to pin that the real path never uses the defaults. The defaults of `wake_stage` stay, for the rule tests.
  - `tests/test_pipeline_real.py:49`, `:77-100` (`_record_wake`), `:158-184` (`_wake_files` and `_real_flags`), `:302-335` (`test_the_real_wake_pair_shares_one_signal`) and `:654-747` (`_cli_run` and `test_the_cli_maps_every_real_flag_to_the_loader_it_names`): the three paths become one folder with a synthetic `wake.json`; `:846` (`test_the_parser_defaults_the_wake_backend_to_real_and_the_threads_to_one`) also checks that `wake_dir` defaults to `None`.
  - `tests/test_wake_vad.py:346` (`test_the_scorer_builds_the_model_from_the_three_paths_and_the_threads`) does not change: the scorer still takes three paths.
- **Acceptance:**
  - [x] `read_wake_manifest` accepts a valid synthetic folder (three small files that the test writes, with their digests) and returns its values.
  - [x] Each refusal of the contract table, a missing key and an unknown key fail with an error that names the key or the file, one test case each.
  - [x] With a score of 1.0 from block 0, `wake_stage` with patience `p` and warm-up `w` fires on the block of index `w + p - 1`, and `signal.offset` is `(w + p) × 1280`, capped at the length of the audio. With `w = 0` every existing test of `wake_stage` passes unchanged.
  - [x] With a fake `openwakeword`, the first `reset` of a new scorer does not call `model.reset`, and after one `score` call the next `reset` calls it once.
  - [x] With a fake `openwakeword`, `real.wake_stages(wake="real", wake_dir=...)` builds `wake_stage` with the manifest's threshold, patience and warm-up, set in the test to values other than 0.5, 1 and 0.
  - [x] The CLI with `--backends real --wake real` and no `--wake-dir` fails before any model load, with an error that names `--wake-dir`; `build_parser()` has no `--wake-head`, `--wake-melspec-model` or `--wake-embedding-model`.
  - [x] Importing `pipeline.wake_vad` and `pipeline.real` loads no heavy library.
  - [x] `.venv/bin/python -m pytest -q` is green and `.venv/bin/ruff check .` is clean.
- **Not in scope:** a streaming false-alarm counter; any download; `measure.py` and the report (T30); int8 or TFLite.
- **Test command:** `.venv/bin/python -m pytest -q tests/test_wake_vad.py tests/test_pipeline_real.py`
- **Gate:** none
- **Depends on:** —

## T30. Real-wake path of `measure` and the report

- **Status:** done on 2026-12-02 (UTC) on the local machine (Linux x86_64, 8 CPUs, Python 3.12.3). It starts after T29, because it reuses `read_wake_manifest` and the loop's `--wake-dir`; it needs nothing from outside this repository, and no download ran anywhere. The review returned APPROVED at `20dba96`, after 2 rounds of correction, and all seven acceptance boxes pass. Before the push the series was rewritten locally, which took from the patches a voice id outside the scope of T30 and left the final tree unchanged. On 2026-12-02, `.venv/bin/python -m pytest -p no:cacheprovider`, with `HOME` set to a new folder under `<scratch>` and `PYTHONDONTWRITEBYTECODE=1`, printed `1135 passed in 31.43s`, and `.venv/bin/ruff check --no-cache .` printed `All checks passed!`. The sweep of R3-2 of T25 on the staged tree printed `out 0`, and the accent scan of F-06 printed `combining 0`. Pushed on 2026-12-02 at `20dba96`; run `46795370684` on `20dba963952a64c45ac60c87280fba64723ab84c` is `success` for both `tests (3.11)` and `tests (3.13)`.
- **Goal:** `measure` can drive the loop with the real wake word, and its document says which head ran and at which operating point (wake word v2).
- **Files:**
  - `src/hybrid_voice_kit/pipeline/measure.py`:
    - `turns` and `run` (the parser at `:533-556`, `main` at `:512-531`) take `--wake real|stub`, default `stub`, and `--wake-dir`;
    - `make_turns` (`:327-367`) with a real wake reads the manifest through `read_wake_manifest` before it loads the voice, so a wrong digest stops it before any turn; it writes each turn as a lead-in of silence of at least `warmup_blocks × 80 ms + 0.5 s`, the manifest's `phrase`, 0.3 s of silence, the request, then the 0.5 s of silence of today; each turn of `turns.json` holds `"wake": "real"`, the phrase and `"voice"`, the voice id that said the turn (the `--tts` of `turns`);
    - `run` (`:390-495`) with a real wake gives each child `--backends real --wake real --wake-dir <folder>`, and refuses a turn written for the other wake mode (a turn without `wake` reads as `stub`), a real turn without `voice`, and real turns of more than one voice;
    - `--wake-dir` joins `_RESERVED_FLAGS` (`:124`);
    - the document of a real run holds `"wake": "real"`, `"wake_model"`: the three digests, each with its 64 hex digits, the threshold, the patience and the warm-up, read from the manifest, and `"turn_voice"`: the one `voice` of its turns, not the `--tts` of `run`, which is the reply voice;
    - `run_packages` (`:382-387`) adds `openwakeword` when the wake is real;
    - the docstrings at `:13-16` and `:63-64` point at D-W1.
  - `src/hybrid_voice_kit/bench/report.py`: `m4_note` (`:240-256`) for a real run names the first 12 hex digits of the head's digest, the threshold, the patience and the warm-up, and says that the run is latency and integration evidence, not accuracy. A new constant, `TRAINING_VOICE_PAIRS`, holds each pair of a head digest of 64 hex digits and a voice id that a T32a Status confirmed: T30 leaves it empty, and T32c fills it (D-W5). The note adds `the turn voice is a training voice of this head, so this run gives no recall` only when the document's `turn_voice` and the digest of its head in `wake_model` are one of these pairs. The manifest does not say which voices trained the head, so a document cannot confirm the pair by itself. For a stub run it gives the text of today. `load_m4` refuses a real document without `wake_model` (`M4_REQUIRED`, `:65`).
  - `tests/test_pipeline_measure.py` and `tests/test_bench_report.py`.
- **Tests that change:**
  - `tests/test_pipeline_measure.py:262` (the argv pins `--wake stub`) stays for the stub path; a new test pins `--wake real --wake-dir <folder>`.
  - `tests/test_pipeline_measure.py:268-273` (`test_run_refuses_to_override_the_backends_or_the_wake_flag`) adds `--wake-dir`, and `:275-293` (`test_run_refuses_every_spelling_of_the_reserved_flags`) adds `--wake-dir=x` and the unique prefix `--wake-d=x`.
  - `tests/test_pipeline_measure.py:296-302` (`test_run_refuses_an_ambiguous_reserved_prefix`): after T29, `--wak` matches two options, `--wake` and `--wake-dir`; the docstring says so, and the cases stay.
  - `tests/test_pipeline_measure.py:305-314` (`test_run_accepts_a_flag_that_is_not_reserved`): the `--wake-head` cases go, because T29 removes that option and T30 reserves `--wake-dir`; `--stt=x` stays, and the docstring changes.
  - `tests/test_pipeline_measure.py:480` (the document keys): a stub document keeps its five keys, and a real one adds `wake_model` and `turn_voice`.
  - `tests/test_bench_report.py:591` (the stub fixture), `:645` (`test_the_m4_note_names_the_stub_wake_word`) and `:657` stay; new cases cover the real note, the refusal and the three cases of the voice sentence.
  - New: `make_turns` with a real wake and a stub voice gives the lead-in, the phrase, the pause and the `voice` of each turn.
- **Acceptance:**
  - [x] Each item of "Files" has a test, and each new test was red before its change.
  - [x] For a synthetic real document, `m4_note` names the first 12 hex digits of the head's digest, the threshold, the patience and the warm-up, and says `latency and integration evidence, not accuracy`.
  - [x] With `TRAINING_VOICE_PAIRS` set in the test to one pair, the note says `the turn voice is a training voice of this head` for a real document whose head digest and `turn_voice` are that pair. It does not say it for another pair (the same digest with another voice, and another digest with the same voice), nor for a real document without `turn_voice`. With the empty constant of T30, no note says it.
  - [x] With a wrong digest in `wake.json`, `make_turns` with a real wake raises an error that names the file, and writes no turn.
  - [x] Without `--wake`, `measure turns` writes the same files as today, byte for byte, and every stub-path test passes unchanged.
  - [x] The committed `benchmarks/results/m4-run.json` renders §6 of `docs/BENCHMARKS.md` as today (`tests/test_bench_report.py` green with no change to the page).
  - [x] `.venv/bin/python -m pytest -q` is green and `.venv/bin/ruff check .` is clean.
- **Not in scope:** a new voice (D-W5); a change to the turn texts; a recall or false-alarm number; the script (T31).
- **Test command:** `.venv/bin/python -m pytest -q tests/test_pipeline_measure.py tests/test_bench_report.py`
- **Gate:** none
- **Depends on:** T29, D-W5

## T31. Feature-model fetch and their `THIRD_PARTY.md` rows

- **Status:** done on 2026-12-02 (UTC) on the local machine (Linux x86_64, 8 CPUs, Python 3.12.3). It starts after T30, because the script calls the `measure` flags of T30; it needs nothing from outside this repository, and no download ran anywhere. The review returned APPROVED at `5951f9b`, after 3 rounds of implementer correction and a 4th round the planner fixed directly, and all eight acceptance boxes pass. **Decision of round 4.** It is recorded as "recomendado, aplicado com a autorização do dono", that is, **recommended, applied with the owner's authorization** (owner, 2026-11-29: "o que preciso decidir? só faz o recomendado aí"). The owner did not choose it: a download stays whole by the atomic rename alone, so the destination holds either the old bytes or the whole body and never a prefix; a `tmp.*` left behind by a signal or a kill is inert, because no reader opens it and a new run does not touch it; and a signal ends the run by its own signal, with no clean-up. On 2026-12-02, `.venv/bin/python -m pytest -p no:cacheprovider`, with `HOME` set to a new folder under `<scratch>` and `PYTHONDONTWRITEBYTECODE=1`, printed `1167 passed in 34.30s`, and `.venv/bin/ruff check --no-cache .` printed `All checks passed!`. The sweep of R3-2 of T25 on the staged tree printed `out 0`, and the accent scan of F-06 printed `combining 0`. Pushed on 2026-12-02 at `5951f9b`; run `46845417008` on `5951f9ba3a897c16d2e3c95f3bed74a145753a92` is `success` for both `tests (3.11)` and `tests (3.13)`.
- **Goal:** the M4 script can run the real wake word on Colab: it installs the runtime, fetches the two feature models of D-W1 and assembles the wake folder outside git (wake word v2).
- **Files:**
  - `colab/m4_run.sh`:
    - `setup`, `smoke` and `full` take `--wake real|stub`, default `stub` (the argument loop at `:301-327`); another value exits 2. With `stub` the script does exactly what it does today;
    - beside the pins (`:35-52`): `WAKE_FEATURES_RELEASE="v0.5.1"`, in the `*_RELEASE` form that `tests/test_third_party.py:297-371` reads. The digests of the two files are the `sha256` entries of `wake.json`: no digest is pinned in the script, and nobody downloads the two files outside a Colab run to read one (D-W1);
    - `setup` (`:168-196`) with `--wake real`, after the extras: installs `openwakeword==0.6.0` with `--no-deps`, plus the packages of its ONNX path, read from the `Requires-Dist` of the `openwakeword` 0.6.0 wheel (T21 Status); adds `openwakeword.model` to the import check; downloads the two feature files of the release into `models/wake_v2/` with `download_url` (`:85-89`) and copies `head.onnx` and `wake.json` of `artifacts/wake_v2/` beside them; then runs `measure turns --wake real --wake-dir models/wake_v2`, which checks the three digests of `wake.json` before it makes any turn (T29, T30), so a mismatch stops `setup`;
    - `run_measure` (`:241-267`) passes `--wake real --wake-dir models/wake_v2` with `--wake real`;
    - the header (`:4-5`) points at D-W1.
  - `THIRD_PARTY.md`:
    - two rows in *Models, voices and datasets*, one per feature file: the openWakeWord repository as Source, the tag `v0.5.1` as version, in the form that `tests/test_third_party.py:628` and `:634` read, the file name in backticks in *Used for*, followed there by its SHA-256 as a pointer to the one source of the pins, the entry of that file in `sha256` of `artifacts/wake_v2/wake.json` (T32a writes the value), the licence facts as found (no licence per file; the CC BY-NC-SA 4.0 sentence of the upstream README), and "⚠️ measuring only, not shipped (owner, 2026-12-01, D-W1)";
    - the openWakeWord row (`:84`) and the "Wake word" note (`:276-285`) give the D-W1 outcome: the six pre-trained heads are not used, and the two feature models are for measuring only.
  - `tests/test_colab_scripts.py`.
- **Tests that change:** the existing `m4_run` tests of `tests/test_colab_scripts.py:995-1582` pass unchanged; the bad-argument list at `:1044-1053` gains a `--wake nope` case, and new tests join them.
- **Acceptance:**
  - [x] `tests/test_third_party.py:628` (`test_every_pinned_download_has_a_model_row`) and `:634` (`test_every_downloaded_file_has_a_row_of_its_own`) are green in the commit that adds the downloads.
  - [x] With stubbed tools, `setup --wake real` installs `openwakeword==0.6.0` with `--no-deps`, downloads the two files of the pinned tag, and runs `measure turns --wake real --wake-dir models/wake_v2`.
  - [x] With stubbed tools, a failing `measure turns` (the digest check of T30) stops `setup` with a non-zero exit, and nothing runs after it.
  - [x] With stubbed tools, `smoke` and `full` with `--wake real` pass `--wake real --wake-dir models/wake_v2`, and an unknown `--wake` value exits 2.
  - [x] Every existing `m4_run` test passes unchanged.
  - [x] `git check-ignore -q models/wake_v2/melspectrogram.onnx` exits 0 in this repository, so the clone on Colab stays clean, and no feature file is in `git ls-files`.
  - [x] A grep of the diff for the trainer repo's name, the owner's account and machine paths prints nothing.
  - [x] `bash -n colab/m4_run.sh` exits 0, `.venv/bin/python -m pytest -q` is green and `.venv/bin/ruff check .` is clean.
- **Not in scope:** the head (T32a); any Colab run; a change to the stub path.
- **Test command:** `.venv/bin/python -m pytest -q tests/test_colab_scripts.py tests/test_third_party.py`
- **Gate:** none
- **Depends on:** D-W1, T30

## T32. Real-wake M4 run on Colab

- **Goal:** the latency of the real wake word stage in the M4 loop, with the trainer repo's head, measured (wake word v2).
- **D-W5.** The turn voice is `kokoro-pt-pf_dora`, and the run is evidence of latency and integration only: no recall and no false-alarm rate comes from it. Whether that voice trained this head is read by T32a at the commit of the head.
- **Parts:** T31 is the script; T32a brings the head in, T32b runs it, and T32c brings the results in (principle 1).

### T32a. The wake word head into the repo

- **Status:** done (2026-12-14).
  - **Head artifact:** `artifacts/wake_v2/head.onnx`, size `856923` bytes (`stat -c %s`), SHA-256 `e8f8617353694b9b00bcf00a04b4d44ba53c45e7d0e3013c033cc4a078e3809d`, matching `artifacts/wake_v2/wake.json` (`"head": "head.onnx"`, `"melspec": "melspectrogram.onnx"` `ba2b0e0f8b7b875369a2c89cb13360ff53bac436f2895cced9f479fa65eb176f`, `"embedding": "embedding_model.onnx"` `70d164290c1d095d1d4ee149bc5e00543250a7316b59f31d056cff7bd3075c1f`; head filename normalized from the trainer's `<word>.onnx` to `head.onnx` in `wake.json` to match `colab/m4_run.sh` and `read_wake_manifest`, with unchanged head bytes and SHA-256 digests).
  - **D-W5 confirmation:** **`kokoro-pt-pf_dora` is a training voice of this head** (confirmed from the speaker split at the head's commit: `KOKORO["train"]` includes `"pf_dora"` and mixes containing `"pf_dora"`). T32c copies `("e8f8617353694b9b00bcf00a04b4d44ba53c45e7d0e3013c033cc4a078e3809d", "kokoro-pt-pf_dora")` into `TRAINING_VOICE_PAIRS` in `src/hybrid_voice_kit/bench/report.py`.
  - **Final run provenance (M1):** commit `bbaf5831235ac845d320854521fbfee7401d7aa4` (head trained at baseline commit `af6037396b8dd8f549bdf42f32d08573274effbf` on `2026-12-04T22:50:38Z` and reused unchanged as the final checkpoint), command `WW_CV=1 WW_CACHE=<local>/r0_cache WW_HEAD=<local>/r0_cache WW_TEST_CACHE=<local>/r0_cache WW_SAVE=<local>/save_t27_final bash colab/run_all.sh`, date `2026-12-14T10:26:24Z` (`10:25:59` → `12:24:24` UTC), machine Colab Tesla T4 GPU, Intel(R) Xeon(R) CPU @ 2.00GHz (`nproc: 2`, `avx: yes`), `12.7 GiB` RAM, Python `3.13.18`.
- **Files:** `artifacts/wake_v2/head.onnx` and `artifacts/wake_v2/wake.json`, copied unchanged; a row for the head in *Models, voices and datasets* of `THIRD_PARTY.md`; in the two feature rows of T31, the SHA-256 of each file, copied from `wake.json`; this Status.
- **Acceptance:**
  - [x] `sha256sum artifacts/wake_v2/head.onnx` equals the `head.onnx` digest of `wake.json`.
  - [x] `wake.json` names `melspectrogram.onnx` and `embedding_model.onnx` as `melspec` and `embedding`, the two files T31 fetches. Their digests in `wake.json` are the pins: the `setup` of T32b checks them on Colab and stops if the files of the release tag differ. No feature file is downloaded outside a Colab run to check them here (D-W1).
  - [x] The *Used for* cell of each feature row of T31 gives the 64 hex digits of its file's entry in `sha256` of `wake.json`, equal to it, and the version cell of each row stays the one of T31. The digests are the manifest's: the `setup` of T32b is the first to check them against the files of the release tag.
  - [x] `git check-ignore artifacts/wake_v2/head.onnx` prints nothing (on 2026-12-01 at `38f79d4` it exited 1: not ignored), and `git ls-files artifacts/wake_v2/` lists exactly the two files.
  - [x] The head's row lists the sources of its training as the trainer repo's licence table gives them at the commit of the head, each with its licence, so the row does not depend on another repository. Its *Commercial use* cell is "⚠️ measuring only, not shipped (D-W1)", never stronger than the rows of the two feature models. A source without a commercial licence is a BLOQUEIO.
  - [x] This Status gives the head's digest, all 64 hex digits of `sha256sum artifacts/wake_v2/head.onnx`, and says whether `kokoro-pt-pf_dora` is a training voice of that head, read from the split of speakers of the trainer repo at the commit of the head, as D-W5 read it at `480d65c`. That digest and that answer are the confirmation that T32c copies into `TRAINING_VOICE_PAIRS` of `report.py` (T30). If it is not a training voice, the statement of D-W5 does not hold for this head, and neither T32c nor T33 writes it.
  - [x] This Status gives the head's size in bytes (`stat -c %s`) and the commit, command, date and machine of the trainer repo's final run, with neither the name nor a link of that repository, as the M1 record does.
  - [x] A grep of the diff for the trainer repo's name, the owner's account and machine paths prints nothing.
  - [x] `.venv/bin/python -m pytest -q` is green and `.venv/bin/ruff check .` is clean.
- **Not in scope:** the head's numbers (T33); a head of an earlier run.
- **Test command:** `sha256sum artifacts/wake_v2/head.onnx`, and the checks above.
- **Gate:** none
- **Depends on:** D-W2, T31, the trainer repo's final head folder

### T32b. Real-wake M4 run on Colab

- **Status:** done (2026-12-14). Ran in a fresh Colab Tesla T4 standard runtime (`Intel(R) Xeon(R) CPU @ 2.00GHz`, 2 cores, `12,975 MB` RAM, Python `3.13.18`, `Linux-6.6.159+-x86_64-with-glibc2.39`), detached checkout at `e16c698038eb89b7d7820522e04d0a2ff1bb0c94` (CI run `49309424662` `success` on 3.11 and 3.13).
  - **Times & GPU spend:** started `2026-12-14T14:31:35Z`, smoke written `14:37:16Z`, full written `14:41:58Z`, finished `14:46:26Z` (`≈ 14.9 min ≈ 0.25 h` GPU time, under the `0.3 h` estimate); runtime deleted immediately after handover verification (`list_runtimes` empty).
  - **Exit & clean tree:** `setup`, `smoke` and `full` each exited `0`; `git status --porcelain` was empty before and after; `git_dirty` is `false` in both JSONs.
  - **Routes & zero wake stops:** smoke (`3` turns × `1` rep): turn 1 `local`, turns 2–3 `server`, `stages.wake.n - stages.vad.n = 3 - 3 = 0`. Full (`3` turns × `5` reps): turn 1 `local` (5/5), turn 2 `server` (5/5), turn 3 `server` (5/5), `stages.wake.n - stages.vad.n = 15 - 15 = 0`. Full stage latency (`p50 / p95` ms): `wake 235.247 / 448.461`, `vad 69.139 / 124.775`, `stt 592.875 / 918.398`, `decide 802.042 / 2268.518`, `server 35.693 / 66.347`, `tts 1802.169 / 2927.722`.
  - **Handover & leak checks:** cell log (`45,759 B`, sha256 `1deb53626a668e9fe78bec36cd6ba1d8e1b90502a27c6604ac3e2829f53395e8`), smoke JSON (`2,541 B`, sha256 `d2a2b87a0c058a462ed22ebd47fabf05ca823234cd8bbc67ffb7234031c87e4c`) and full JSON (`3,757 B`, sha256 `098d919726e7df5e207861b577f49ff10aa96d5aaa2a5cf23217f3856374c6cf`) stored in scratch outside the repo; `0` matches for `.wav`, `https?://`, `127.0.0.1`, `colab.dev`, or `eyJ`, and only benign package/warning hits for `token`/`secret` from pip freeze and Hugging Face Hub (no credential).
- **Who:** a GPU executor, in a new runtime session. It edits nothing in the repo (principle 1).
- **Before:** CI is `success` on `<SHA>`, the pushed tip that holds T31 and T32a, and the owner approved this Colab time (D-W6).
- **Colab, GPU runtime, from the root of a clone made as in T08b**, with the STT backend of T23b, so the stages compare:

  ```bash
  git checkout --detach <SHA> && git rev-parse HEAD
  git status --porcelain
  bash colab/m4_run.sh setup --stt parakeet-v3-int8 --tts kokoro-pt-pf_dora --wake real
  python -m pip list --format=freeze
  bash colab/m4_run.sh smoke --stt parakeet-v3-int8 --tts kokoro-pt-pf_dora --wake real
  bash colab/m4_run.sh full --stt parakeet-v3-int8 --tts kokoro-pt-pf_dora --wake real
  ```

- **Acceptance:**
  - [x] `setup`, `smoke` and `full` each exit 0, and `git status --porcelain` prints nothing before and after the run.
  - [x] The full run's `m4-run.json` holds `"wake": "real"` and `wake_model`, and its run record carries `<SHA>` with `git_dirty` false.
  - [x] Each repetition's route is recorded as it came out, in the smoke and the full JSON.
  - [x] No repetition stopped at the wake word. Such a repetition is a `stopped` route whose log has the `wake` stage alone, the first sequence of `ROUTE_STAGES` for that route (`src/hybrid_voice_kit/pipeline/measure.py:103-108`), so in each JSON their count is `stages.wake.n` minus `stages.vad.n` (`_stage_summary`, `:586-598`), with `stages.vad.n` read as 0 when `vad` is absent. If the count is above 0 in either JSON, or if `smoke` or `full` exits non-zero for any reason, the executor hands over the log, with only the JSONs that were written, for a fix task (principle 7) or returns a BLOQUEIO, and T32c does not start. A non-zero exit can leave no JSON to count: a child that exits non-zero, or a log that `check_measurement` refuses, stops `run` before it writes the document (`:451-460`), even after earlier turns reached the TTS stage, and so does a run in which no turn reached it (`:481-485`); `run_measure` returns that exit status (`colab/m4_run.sh:241-267`). Nobody changes the threshold in this repository.
  - [x] The log and the two JSONs have no match for `.wav`, `https?://`, `127.0.0.1`, `colab.dev` or `eyJ`, and no `token` or `secret` match beyond the kinds T23b lists.
  - [x] The hand-over holds the log, the smoke and full JSONs and the `pip list` lines, in the directory the orchestrator names.
- **Estimate:** ≈ 0.3 h, not measured: T23b used ≈ 0.17 h of GPU time (T23b Status), plus the install of `openwakeword` and two small downloads.
- **Gate:** GPU; the Colab time is DONO (D-W6)
- **Depends on:** T32a, D-W6

### T32c. Real-wake M4 results into the repo

- **Status:** done (2026-12-14). Replaced `benchmarks/results/m4-run.json` (`sha256 098d9197...4c6cf`), populated `TRAINING_VOICE_PAIRS` in `src/hybrid_voice_kit/bench/report.py` with `("e8f8617353694b9b00bcf00a04b4d44ba53c45e7d0e3013c033cc4a078e3809d", "kokoro-pt-pf_dora")`, re-rendered `docs/BENCHMARKS.md` §6, added the `t32b` manifest record (`83` distributions from T32b log lines `7–250` and freeze lines `306–1039`, `163` total entries in `benchmarks/results/installed.json`, verified against the T24 snippet), updated `THIRD_PARTY.md` and `tests/test_third_party.py` (`UNRECORDED_EXTRAS = ()`, `RECORDS = ("local-dev", "t23b", "t32b")`).
- **Files:**
  - `benchmarks/results/m4-run.json`: the full run's file of T32b, unchanged, in place of the stub run's;
  - `src/hybrid_voice_kit/bench/report.py`: `TRAINING_VOICE_PAIRS` (T30) gains the pair of the T32a Status, the head's 64-hex digest with `kokoro-pt-pf_dora`, only when that Status says the voice is a training voice of the head; otherwise it stays empty;
  - `docs/BENCHMARKS.md` §6: the block between the pipeline markers, rendered again with `python -m hybrid_voice_kit.bench.report` from the new file, because `tests/test_bench_report.py` compares the page with that render;
  - `benchmarks/results/installed.json`: a record `t32b` in `records`, beside `t23b`, built as "The manifest" of T24 built `t23b`:
    - its entries are the distributions that the `Collecting` and `Requirement already satisfied:` lines of the T32b log name, from its `+ bash colab/m4_run.sh setup` line to the last `Successfully installed` line of that `setup`, minus `hybrid-voice-kit`, plus `pip`, so `openwakeword` and each package of its ONNX path are in it;
    - each `version` is the one that the `python -m pip list --format=freeze` lines of T32b give;
    - `wheel` and `declared` follow the `wheel` and `declared` rules of T24. `wheel` is the `.whl` file of a `Downloading` line of the `setup` range whose name and version are the entry's (`tests/test_third_party.py:563-568` requires a wheel for every entry outside `local-dev` and compares them). An entry with no such line, `pip` and each `Requirement already satisfied:` distribution included, takes a wheel of its freeze version that PyPI lists. The order is the one of T24 with its tags spelled out and one step added before the last, for the CPython `<X>.<Y>` that `run.python` of the full JSON gives (`src/hybrid_voice_kit/runinfo.py:33`): python and abi tags both `cp<X><Y>`, on a manylinux x86_64 platform; else abi `abi3` with a `cp` python tag no newer than `cp<X><Y>`, on a manylinux x86_64 platform; else python `py3` and abi `none`, on a manylinux x86_64 platform; else `py3-none-any`, or a tag set that holds it, such as `py2.py3-none-any`. A step that matches more than one file takes the first by file name. `declared` comes from the PEP 658 metadata of that wheel on PyPI, read by the manifest's `rule`. If PyPI lists no wheel of that version at any step, or no PEP 658 metadata for the chosen wheel, nothing is guessed: T32c returns a BLOQUEIO that names the distribution and its version, and stays open;
    - its text in `records` gives, as the `t23b` text does, the sha256 of the cell log, the line ranges of the `setup` and of the freeze, the machine, the CPython, the git SHA and the date;
    - the entries stay sorted by name and record (`tests/test_third_party.py:550-551`);
  - `THIRD_PARTY.md`, for each `t32b` entry, by I2 of T24, and the intro of *Installed dependencies* (`:112-114`), which names the installs of T23b and of the local `.venv`, names the one of T32b too:
    - a distribution with no row gains one in *Installed dependencies*, with its version, its `declared` licence and the mark of "The marks (R3-D3)" of T24;
    - a row whose version cell does not state the `t32b` version gains the statement `<version> (T32b)` after `; `, and keeps each statement that another record still needs (`_states`, `tests/test_third_party.py:272-284`);
    - a row whose Licence cell does not quote the entry's `declared` value gains it (`:597`);
  - `tests/test_third_party.py`:
    - `UNRECORDED_EXTRAS` (`:60`) becomes empty, because T32b installed the one requirement of `wake`, and its docstring (`:61-65`) says so;
    - `RECORDS` (`:67`) gains `t32b`, which `test_the_manifest_is_well_formed` needs at `:545` (the keys of `records`) and `:558` (the record of each entry);
    - the docstring of `_states` (`:277-278`), which names `t23b`, names any record other than `local-dev`;
  - the T32b Status: machine, times, routes, GPU time and the leak checks.
- **Acceptance:**
  - [x] `sha256sum benchmarks/results/m4-run.json` equals the hand-over's full JSON.
  - [x] `tests/test_third_party.py:541` (`test_the_manifest_is_well_formed`), `:571` (`test_the_manifest_holds_every_recorded_requirement`), `:587` (`test_every_installed_distribution_has_its_row_version_and_licence`) and `:602` (`test_every_run_record_package_is_in_the_manifest`) are green with the new files, `openwakeword` 0.6.0 included.
  - [x] The snippet of "The manifest" of T24, with the line ranges of the T32b log, prints the `t32b` entries without `pip`, in their order and with their versions.
  - [x] `tests/test_bench_report.py` is green with §6 rendered again, and its note says the run is latency and integration evidence, not accuracy.
  - [x] The note of §6 says `the turn voice is a training voice of this head` if and only if the T32a Status confirmed the pair. Then `TRAINING_VOICE_PAIRS` holds that one pair, with the 64 hex digits of `sha256sum artifacts/wake_v2/head.onnx`, and the `turn_voice` of the new `m4-run.json` is `kokoro-pt-pf_dora`; otherwise the constant is empty.
  - [x] `.venv/bin/python -m pytest -q` is green and `.venv/bin/ruff check .` is clean.
- **Not in scope:** the README and the "Wake word head" subsection (T33); any accuracy claim.
- **Test command:** `.venv/bin/python -m pytest -q tests/test_third_party.py tests/test_bench_report.py`
- **Gate:** none
- **Depends on:** T32b

## T33. README, BENCHMARKS and the M1 record of the wake word v2

- **Status:** done (2026-12-14). Updated `README.md` (building blocks, M1/M4 milestones, M4 `wake`/`stt`/`tts` p50/p95 from `benchmarks/results/m4-run.json`, D-W1 outcome, and `Not run` list), `docs/BENCHMARKS.md` (§6 prose and new `Wake word head` subsection with M1 v2 final run metrics, command, commit, date, machine, and frozen target tiers without trainer repo name or link), `docs/MILESTONES.md` (M1 v2 head and T32b record), and `pt` in R3-2 of T25 (`jabuti` for the wake word phrase and `blico` for the ASCII split of `PÚBLICO` in `AGENTS.md:3`). Verified with `t25-sweep.py` (`out 0`), `f06-accents.py` (`combining 0`), full `pytest` (`1170 passed`), `ruff check .` clean, and leak grep (`0` hits).
- **Update (2026-12-03):** the M1 record that the Files list below tells this task to edit in `docs/PLAN.md` now lives in `docs/MILESTONES.md` (commit `de55e3b`); `docs/PLAN.md` keeps only the heading and a pointer. This task edits it there. The README line numbers in the Files list below are those of `44071fe`, before the README rewrite of 2026-12-03; the README has moved them since.
- **Goal:** the README and the docs give the real state of the wake word: the stage that ran in the loop, and the numbers of its head with their runs (B5 for the wake word v2).
- **Files:**
  - `README.md`: the building-blocks row (`:67`) becomes an Apache-2.0 runtime plus a head trained for this project (M1), with the status of D-W1; the three M4 rows of the measured table, `stt` and `tts` (`:104-105`) and a new `wake` row, give the p50 / p95 of the `stages` of the `benchmarks/results/m4-run.json` of T32c, all three from that one file, with the Colab date of T32b in the first of them and the link to §6; the bullet of "Not run in round 1" at `:178-180` drops the real wake stage and keeps "the wake word on real people"; the sentences at `:109-110` and `:189-191` give the D-W1 outcome; the M1 and M4 rows (`:82` and `:85`) say what ran;
  - `docs/BENCHMARKS.md`: the §6 prose outside the rendered block (`:200-205`) names the real wake word and, for the pair of D-W5 as T32a confirmed it, says that the turn voice is a training voice of the head, so the M4 run gives no recall; a new subsection, "Wake word head", gives recall with its interval, false alarms per hour with their interval and listening hours, the worst single voice, the size and the latency per block. Each number is copied from the trainer repo's results at the commit of the head and quoted with its command, commit, date and machine as that repository records them, with no name and no link, together with the tier it reached of the targets that repository froze before its runs, a missed tier included;
  - `docs/PLAN.md`: the M1 record gains the run of the second head, by its commit; this Status;
  - the `pt` list of R3-2 of T25: each Portuguese word of the new text, the wake word included, with its reason (gap 1 of F-06).
- **Acceptance:**
  - [x] Each M4 row of the README's measured table equals `p50_ms` / `p95_ms` of its stage in `benchmarks/results/m4-run.json`, and no number of the stub run is left in `README.md`.
  - [x] Each new number cites its run: command, commit, date and machine. Everything else is `not run`, the wake word on real people included, unless the trainer repo ran it (then counts only).
  - [x] A grep for the trainer repo's name, the owner's account and machine paths over `README.md`, `docs/BENCHMARKS.md`, `docs/PLAN.md` and `THIRD_PARTY.md` prints nothing.
  - [x] The sweep of R3-2 of T25 prints `out 0`, and the accent scan of F-06 prints `combining 0`, each new form read in its line.
  - [x] `.venv/bin/python -m pytest -q` is green and `.venv/bin/ruff check .` is clean; the CI run of the pushed tip is `success` for `tests (3.11)` and `tests (3.13)`.
- **Not in scope:** a phone claim; a recall claim from the M4 run (D-W5).
- **Test command:** `python3 -I <scratch>/t25-sweep.py HEAD; echo "exit $?"`, and the checks above.
- **Gate:** none
- **Depends on:** T32c

## F-01. Colab setup without stale torch extensions

- **Status:** done, in commit `01035de`, with the plan in `30356f0`. Ran on 2026-11-28 on the local machine:
  - `.venv/bin/python -m pytest -q tests/test_colab_scripts.py`: red before the script change (6 failed, 70 passed), green after it (76 passed).
  - `bash -n colab/m2_bench.sh` and `bash -n colab/m3_train.sh`: passed; `.venv/bin/python -m pytest -q`: 548 passed; `.venv/bin/ruff check .`: clean.
  - The two new `setup` steps ran only with the stub `pip` and `python` of `tests/test_colab_scripts.py`, never with the real ones. The `pip uninstall`, the model imports and the CUDA op on a runtime are therefore `not run`. The proof on Colab is the second T16b attempt, and it is `not run` until then.
  - The CI run of the box below is run `46148180469` of `tests.yml` on `b207137fc2cde74a393e4505b967cccdda9cbc59` (the pushed tip): `success` for both `tests (3.11)` and `tests (3.13)`, with `headSha` equal to `git rev-parse origin/main`; `gh run view 46148180469` lists no annotation.
- **Goal:** after `setup`, `transformers` imports and torch reaches the GPU on the runtime, for `colab/m3_train.sh` (T16b) and for `colab/m2_bench.sh` (T08b, T09b). This fixes the failure of the first T16b attempt (principle 7).
- **Facts.** The first T16b attempt ran on 2026-11-28 on a Colab T4 at `3beea88eecf7d7ec1da998a47737c2e34e1e28e6`. Its cell log has 278 lines, sha256 `ffe2cc76f8e7c7ea8c8aa61229f6bc9998dd32011895363e0c6a6e6254c33f3a`, and stays in the orchestrator's hand-over directory.
  - `setup` passed. `pip install -e '.[train]'` replaced the runtime's `torch 2.14.1+cu130` with `torch 2.15.0` (CUDA 13.2), and `transformers 5.22.1` with `5.24.1`. It kept the runtime's `torchaudio 2.11.0+cu130` and `torchvision 0.29.1+cu130`, because no extra names them. (Those two versions come from the executor's report; the log does not list them.)
  - `smoke` failed with rc=1 in `load_backbone` (`train.py:139`): `ModuleNotFoundError: Could not import module 'Qwen2Model'`. The cause is in the same traceback. `modeling_qwen2` imports `modeling_layers`, then `processing_utils`, then `audio_utils`, which runs `import torchaudio`. That import raised `RuntimeError: Detected that PyTorch and TorchAudio were compiled with different CUDA versions. PyTorch has CUDA version 13.2 whereas TorchAudio has CUDA version 13.0.` A direct import of `transformers.models.qwen2.modeling_qwen2`, run read-only by the executor after the failure, raises the same error.
  - `full` did not run, so there is no result file. GPU time was about 4.5 min ≈ 0.075 h.
  - `torch 2.15.0` (CUDA 13.2) on the T4 is `not run`: the attempt stopped at the import, before any CUDA call. The runtime's own torch was a CUDA 13.0 build.
- **Static evidence.** Checked on the local machine on 2026-11-28. `pip download transformers==5.24.1 --no-deps` gave 13,556,588 B, sha256 `505b39d3e45a3715f3acb81b858eb245ce1a462373b7f99e26f0dcd41ed4cd0f`. The wheel was unzipped and read, never installed or imported.
  - `audio_utils.py` imports `torchaudio` at module level under `is_torchaudio_available()`. `image_utils.py` imports `torchvision` under `is_torchvision_available()`. Both checks call `importlib.util.find_spec` on the package (`_is_package_available`), so a package that is not installed is never imported.
  - A walk with `ast` of the module-level imports covered two paths: from `transformers.models.qwen2.modeling_qwen2`, and from the `whisper` modules `modeling_whisper`, `processing_whisper`, `feature_extraction_whisper` and `tokenization_whisper` plus `transformers.pipelines`. Both paths have the same guarded imports: `torchaudio`, `torchvision`, `torchao` (in `integrations/torchao.py`), an optional speed-up backend, a quantisation helper, a kernel loader, an imaging library, a scientific-computing library, an audio file library, a resampling library, `jinja2` and a process utility. Only `torchaudio`, `torchvision` and `torchao` are built against torch. The speed-up backend is pure Python. The imaging library, the scientific-computing library, the audio file library and the resampling library are compiled, but not against torch. The log cannot tell whether the runtime has the kernel loader or the quantisation helper, or how they are built; the import check below covers them. The video decode library loads only through its own usability check, which catches a load failure and falls back.
  - `torchvision` and `torchao` are inferred, not seen. The run stopped at `audio_utils`, before `image_utils`, and the log does not say whether the runtime has `torchao`.
  - No package pinned in `bench`, `train` or `pipeline` requires `torchaudio`, `torchvision` or `torchao`. This was read from the PyPI JSON `requires_dist` on 2026-11-28. Checked packages: `ctranslate2`, `faster-whisper`, `kokoro-onnx`, `onnxruntime`, `piper-tts`, `sherpa-onnx` (and `sherpa-onnx-core`), `transformers`, `silero-vad` and `openwakeword`.
- **Who else is hit:**
  - T08b `stt` should not hit it, because `bench.stt` imports neither torch nor transformers.
  - T09b will hit it at its first `score`. `bench.tts.load_asr` runs `from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline`, and `modeling_whisper.py` imports `processing_utils` (line 43). That `score` comes after the full T08b run (≈ 73 min, A3). T09c needs the T08b SHA, so a fix made at that point would also force a T08b re-run.
  - `bench.tts` already avoids `torchaudio` for this ABI reason (`resample_to_16k`), but it did not plan for a stale copy on the runtime.
  - T23b is the same case: `[pipeline]` pins `torch==2.15.0`, and `pipeline.real` loads the backbone through `transformers`. T23a carries the rule (T23a Files).
- **Fix.** In both scripts, `setup` gets two steps right after `pip install -e '.[<extra>]'`, before anything else:
  1. `pip uninstall -y torchaudio torchvision torchao`, with a short comment. The comment says: the extra replaces the runtime's torch; these preinstalled packages are built against the old torch; `transformers` imports them when they are present; and no extra needs them. `pip uninstall -y` skips a package that is not installed and still exits 0. This was checked with `pip 24.0` in the local venv on 2026-11-28, where none of the three is installed.
  2. An import and CUDA check. It is one `python -c` line with no tab and no newline, because the stub log of the tests splits on both. It imports what the run imports, prints the versions, and runs one tiny op on the GPU:
     - `colab/m3_train.sh`: `python -c 'import torch, transformers, transformers.models.qwen2.modeling_qwen2; print("import check: torch", torch.__version__, "cuda", torch.version.cuda, "transformers", transformers.__version__); print("cuda check:", torch.cuda.get_device_name(0), torch.ones(1, device="cuda").add(1).item())'`. It runs before the dataset write.
     - `colab/m2_bench.sh`: the same line, with `transformers.models.whisper.modeling_whisper, transformers.models.whisper.processing_whisper, transformers.pipelines` in place of the qwen2 module. It runs before the first download.

  A direct import of a model module shows the real error. `AutoModel` hid it behind `Could not import module 'Qwen2Model'`. The CUDA op raises when the runtime has no GPU, and also when the new torch build cannot launch a kernel on the T4. Without the check, M3 would fall back to the CPU without a word (`load_backbone` takes CUDA only when it is up). M2 would fail at its first `score --asr-device 0`, after the full STT run. Both scripts already need a GPU runtime: the M2 `setup` ends with `nvidia-smi -L`.
- **Rejected options:**
  - Pin `torchaudio` and `torchvision` builds that match `torch==2.15.0`. That adds two unused dependencies, two `THIRD_PARTY.md` rows and more downloads, and the matching versions were not checked.
  - Drop the `torch` pin and use the runtime's torch. That changes three extras, and the torch version would then follow the Colab image from one session to the next (principle 3).
  - Install into a fresh venv on Colab. It isolates the run from every preinstalled package, but it changes every `python` call of both scripts and of their tests. Keep it as the next step if the import check finds another stale package.
- **Files:**
  - `colab/m3_train.sh` and `colab/m2_bench.sh`: the two steps above, in `setup`. Nothing else in the scripts changes.
  - `tests/test_colab_scripts.py`: extend it, and never overwrite it. The T16a and T08a tests stay, except for the five `setup` tests below, whose call lists or call picks change. The CUDA mismatch itself cannot run on this machine, because there is no torch here (principle 2). So the red test pins the missing step:
    - `test_the_dataset_argv_matches_the_real_parser` now picks the `python` call whose argv starts with `-m hybrid_voice_kit.decision.dataset`, not the first `python` call. The first one is now the `-c` check, so `args[2:]` would be empty.
    - `test_m3_train_setup_installs_then_writes_the_dataset` now expects these calls, in order: `pip install -e .[train]`, `pip uninstall -y torchaudio torchvision torchao`, `python -c` (its code names `transformers.models.qwen2.modeling_qwen2`), then `python` with the dataset argv.
    - `test_m2_bench_setup_installs_downloads_and_writes_the_sample`: `calls[1]` is the uninstall, and `calls[2]` is the check (its code names `modeling_whisper`, `processing_whisper` and `transformers.pipelines`). The `curl` set starts at `calls[3]`.
    - `test_m2_bench_setup_stops_when_a_download_fails`: the call names are `["pip", "pip", "python", "curl"]`, and the one `curl` is the `whisper-small-ct2` one.
    - `test_the_fleurs_argv_matches_the_real_parser` now picks the `python` call whose argv starts with `-m hybrid_voice_kit.bench.fleurs`, not the first `python` call, for the same reason as the dataset test.
    - `test_m3_train_setup_stops_when_pip_fails` and `test_m2_bench_setup_stops_when_pip_fails` stay as they are. The stub fails the first pip call, which is the install, so the list is still `["pip"]`. Run them again.
    - New, one test per script: `setup` with `PYTHON_EXIT=9` exits 9 after `["pip", "pip", "python"]`. That is before the dataset write in M3, and before any `curl` in M2.
    - New, one test over `SCRIPTS`: take each extra in the brackets of a script's `pip install -e '.[...]'`. If that extra names `torch` in `pyproject.toml` (read with `tomllib`), the script must hold `pip uninstall -y torchaudio torchvision torchao` on a later line. T23a's `colab/m4_run.sh` then inherits the rule.
  - `docs/PLAN.md`: the F-01 Status and boxes.
  - If T27 lands first, its `whisper-small-int8` downloads join the `curl` range, and the indices above stay the same.
- **Proof before the GPU:**
  - The stub tests prove that the scripts call the uninstall and then the check, and that `setup` stops when the check fails. They prove nothing about Colab.
  - The static evidence proves that, with the three packages absent, the module-level code of `transformers 5.24.1` on both paths does not import them.
  - On Colab, the check in `setup` is the real proof. On the old setup, the same import raised the `torchaudio` error (the executor's diagnosis). If anything else fails (another stale package, or CUDA under the new torch), `setup` stops within minutes and shows the real error, before the model download in M3 and before the downloads in M2.
  - The real import and the CUDA op on Colab stay `not run` until the second T16b attempt.
- **Not in scope:** any change to `pyproject.toml`, `train.py` or `bench/`. No Colab run: T16b covers it.
- **Acceptance:**
  - [x] The changed and new tests fail before the script change and pass after it (red, then green).
  - [x] `bash -n` passes on both scripts, `.venv/bin/python -m pytest -q` is green, and `.venv/bin/ruff check .` is clean.
  - [x] No new dependency, no change to `pyproject.toml`, and no machine path in the scripts.
  - [x] The CI run of the pushed tip is `success` for `tests (3.11)` and `tests (3.13)`.
  - [x] The F-01 Status says the proof on Colab is the second T16b attempt, and that it is `not run` until then.
- **Test command:** `.venv/bin/python -m pytest -q tests/test_colab_scripts.py`
- **Gate:** none
- **Depends on:** T08a (pushed), T16a

## F-02. Tokenizer config of the reference ASR

- **Status:** done, in commit `e74faef`, with the plan pasted in `aa14c66`. Ran on 2026-11-28 on the local machine (Linux x86_64, 8 CPUs):
  - `.venv/bin/python -m pytest -q tests/test_bench_tts.py::test_the_asr_files_include_the_tokenizer_config`: red before the `tts.py` change (`AssertionError`, `ASR_FILES` held five files), green after it.
  - `.venv/bin/python -m pytest -q tests/test_colab_scripts.py::test_m2_bench_setup_downloads_exactly_the_files_the_loaders_check`: red after the `tts.py` change alone (the extra item is `models/asr/whisper-large-v3/tokenizer_config.json`), green after the script change.
  - `.venv/bin/python -m pytest -q tests/test_bench_tts.py tests/test_colab_scripts.py`: 115 passed; `.venv/bin/python -m pytest -q`: 549 passed; `.venv/bin/ruff check .`: clean; `bash -n colab/m2_bench.sh`: passed.
  - `ASR_FILES` and the reference-ASR loop of `setup` name the same six files, and no other file of `openai/whisper-large-v3` is downloaded.
  - The repo `.venv` has no `transformers` (principle 2), so this implementation ran only the stub tests; the offline tokenizer check in Facts ran outside the repo venv, while the model load, `generate`, and the real Colab load (the `asr tokenizer:` line of the T08b block) stay `not run` until the M2 session.
  - The CI run of the box below is run `46150105358` of `tests.yml` on `e19ad66d99dfbf095f5593e9f472d2e556995aca` (the pushed tip): `success` for both `tests (3.11)` and `tests (3.13)`, with `headSha` equal to `git rev-parse origin/main`.
- **Goal:** the reference ASR of the T09b `score` phase loads the tokenizer that `openai/whisper-large-v3` publishes, so that no Whisper special token can land in a hypothesis and inflate the round-trip or floor WER (B2). This closes the gap that the T08a implementer raised and the T08a review confirmed, before the M2 session.
- **Facts.**
  - `bench.tts.ASR_FILES` (T07) has five files: `config.json`, `generation_config.json`, `model.safetensors`, `preprocessor_config.json` and `tokenizer.json`. `load_asr` checks them, then calls `AutoProcessor.from_pretrained(<dir>, local_files_only=True)`. `colab/m2_bench.sh setup` downloads exactly those five (T08a).
  - At the pinned revision `06f233fe06e710322aca913c1bc4249a0d71fce1`, the repo also has six more small files: `tokenizer_config.json` (282,843 B), `special_tokens_map.json` (2,072 B), `added_tokens.json` (34,648 B), `vocab.json` (1,036,558 B), `merges.txt` (493,869 B) and `normalizer.json` (52,666 B). The sizes come from `curl -s https://huggingface.co/api/models/openai/whisper-large-v3/tree/06f233fe06e710322aca913c1bc4249a0d71fce1`, run on the local machine on 2026-11-28.
  - **Run on the local machine on 2026-11-28 (Linux x86_64, 8 CPUs).**
    - Inputs: the ten small files, downloaded at the pinned revision into a scratch directory outside the repo. No weight file was downloaded.
    - Software: `transformers 5.24.1`, `tokenizers 0.23.3` and `torch 2.15.0+cpu`, from an install outside the repo venv that this task did not make. The repo venv has none of them (principle 2).
    - Method: each file set ran in its own process with `HF_HUB_OFFLINE=1`. The process called `AutoTokenizer.from_pretrained(<dir>, local_files_only=True)` and `AutoProcessor.from_pretrained(<dir>, local_files_only=True)`, then `tokenizer._decode_asr` on hand-made token ids. `transformers` imported torch on its own. No model was built and no weight was loaded.
    - The ids `[19812, 6801, 11, 50267, 9379, 7577, 30, 50364]` are ` Bom dia,`, then `<|pt|>`, then ` tudo bem?`, then `<|notimestamps|>`. The results per set:
      - **the four small files of `ASR_FILES`:** both loads pass. 1 special id, and `pad_token` is `None`. The ids decode to ` Bom dia,<|pt|> tudo bem?<|notimestamps|>`. With the four init tokens in front, `<|startoftranscript|><|pt|><|transcribe|><|notimestamps|>` decodes as text too;
      - **the same plus `tokenizer_config.json`:** 108 special ids, and `pad_token` is `<|endoftext|>`. The ids decode to ` Bom dia, tudo bem?`;
      - **all ten small files:** the same as the line above;
      - **the four files plus `special_tokens_map.json` alone:** also 108 special ids and clean text.

      Text tokens alone decode the same in every set; only the special tokens differ. In the last three sets, the processor's tokenizer is the same: the same sha256 of `backend_tokenizer.to_str()`, the same sorted `all_special_ids`, 51,866 tokens, and `pad_token_id` and `eos_token_id` both 50257.
  - **Why it matters.**
    - The ASR pipeline passes every Whisper output to `tokenization_whisper._decode_asr`. That function keeps as text every id below `<|notimestamps|>` + 1 that is not in `all_special_ids`.
    - `generate` strips the init tokens before that call (`generation_whisper._postprocess_outputs`). So a clean output decodes the same with five files.
    - But `suppress_tokens` in `generation_config.json` does not block 101 special tokens: the 100 language tokens and `<|notimestamps|>`. With five files, any of them that the model emits lands in `hypothesis` or `floor_hypothesis`. `normalize_ptbr` then turns it into an extra word (`pt`, `notimestamps`). The result is a wrong WER with exit 0, no error and no warning.
    - With `tokenizer_config.json` present, `_decode_asr` drops these tokens.
- **Decision:** add `tokenizer_config.json`, and nothing else.
  - It is the tokenizer's own config. It holds `added_tokens_decoder` (1,609 entries), the 107 `additional_special_tokens` and the `pad_token`.
  - `special_tokens_map.json` and `added_tokens.json` are read only when that config has no `added_tokens_decoder`: that is the legacy branch of `_from_pretrained` in `tokenization_utils_base.py`. `special_tokens_map.json` alone also gives 108, but only through that legacy branch.
  - `vocab.json` and `merges.txt` are not needed while `tokenizer.json` is there: without them, the tokenizer is the same as with all ten files (Facts).
  - `normalizer.json` is the English spelling normalizer. Only `decode(normalize=True)` uses it, and nothing here calls that.
  - So none of those five files is downloaded, and T08a's rule still holds: no download of a file that the loaders do not check.
  - **Not touching it** is rejected: the error is silent, and finding it after the session costs the whole M2 session again, because T09c needs the T08b SHA.
  - **An `F-xx` task, not an amendment:** T07 and T08a are done, and their boxes are checked against recorded SHAs and CI runs. As with F-01, the fix gets its own red test, its own commit and its own review.
- **Files:**
  - `src/hybrid_voice_kit/bench/tts.py`: add `"tokenizer_config.json"` to `ASR_FILES`, after `"tokenizer.json"`. Nothing else changes.
  - `colab/m2_bench.sh`: add `tokenizer_config.json` to the reference-ASR loop of `setup`, after `tokenizer.json`. Nothing else changes, and the F-01 steps stay as they are.
  - `tests/test_bench_tts.py`: add `test_the_asr_files_include_the_tokenizer_config`, next to `test_the_asr_files_include_the_generation_config`. It asserts `"tokenizer_config.json" in tts.ASR_FILES`. Its one-line docstring gives the reason: without that file the tokenizer has one special id, so a language or task token decodes as text.
  - `tests/test_colab_scripts.py`: no edit. `test_m2_bench_setup_downloads_exactly_the_files_the_loaders_check` compares the downloads with `ASR_FILES`. It turns red after the `tts.py` change, and green again after the script change.
  - `THIRD_PARTY.md`: no edit. Its row "Whisper large-v3 weights" records the repo and the revision, not a file list, and the new file is at that revision.
  - `docs/PLAN.md`: the F-02 Status and boxes. The graph, table, execution order, T08b, T09b and estimate lines come in with this section.
- **Proof before the GPU:**
  - **The tests.** The red-then-green tests prove that the loader checks the file and that `setup` downloads it. They prove nothing about `transformers`.
  - **The local run.** The run in Facts proves the tokenizer state for these exact files and this exact version, offline.
  - **On Colab, before any full run, two steps in the T08b block:**
    - right after `setup`, the `asr tokenizer:` line must print `108 True`. It takes seconds and does not use the GPU;
    - the T09b smoke runs right after the STT smoke. So the first real load of the model and its first `generate(language="portuguese")` on the GPU come about 12 min into the session instead of about 85 min. These times come from A1–A3 of the estimate and are not measured.
  - **Not run yet.** The model load, `generate` and the whole pipeline stay `not run` until that session.
- **Not in scope:** the other five small files; any change to `load_asr`, `score` or the pipeline call; a Colab run.
- **Acceptance:**
  - [x] `test_the_asr_files_include_the_tokenizer_config` fails before the `tts.py` change and passes after it. `test_m2_bench_setup_downloads_exactly_the_files_the_loaders_check` fails after the `tts.py` change alone and passes after the script change.
  - [x] `bash -n colab/m2_bench.sh` passes, `.venv/bin/python -m pytest -q` is green and `.venv/bin/ruff check .` is clean.
  - [x] `ASR_FILES` and the `setup` loop name the same six files, and no other file of `openai/whisper-large-v3` is downloaded.
  - [x] The CI run of the pushed tip is `success` for `tests (3.11)` and `tests (3.13)`.
  - [x] The F-02 Status says the real load on Colab is `not run` until the M2 session.
- **Test command:** `.venv/bin/python -m pytest -q tests/test_bench_tts.py tests/test_colab_scripts.py`
- **Gate:** none
- **Depends on:** T07, T08a, F-01 (pushed)

## F-03. Reference ASR on clips over 30 s

- **Status:** done, in commit `b007d5b`, with the plan pasted in `509280c`; the round-1 review fix is in this round. Ran on 2026-11-28 on the local machine (Linux x86_64, 8 CPUs):
  - `.venv/bin/python -m pytest -q tests/test_bench_tts.py -k test_a_clip_over_30_s_reaches_the_asr_with_the_timestamps_flag`: red before the `tts.py` change, on the two flagged cases only (`AssertionError`: the recorded kwargs had no `return_timestamps`), green after it (4 passed); the two unflagged cases passed before and after. The test is the one of the round-1 review, renamed from `..._in_long_form_mode` because it proves the flag, not the decoding mode.
  - **The round-1 review fix, run on 2026-11-28 on the local machine (Linux x86_64, 8 CPUs).** The review found that the call boundary (480,000 samples) and the long-form boundary (480,160 samples) are not the same, and that the module docstrings and this section called both "long-form mode". The two comments in `bench/tts.py` and the five Facts now say which boundary each number belongs to, and T09c and T10 ask for both counts and for `score_error`. No behaviour changed: the cut of the call stays at `ASR_SHORT_FORM_SAMPLES`.
  - `.venv/bin/python -m pytest -q`, the original run: 553 passed (549 before the four new cases); `.venv/bin/ruff check .`: clean. That number stays as the run wrote it.
  - **Round 2 of the review, 2026-11-28, on the local machine (Linux x86_64, 8 CPUs), at `068194a`.** With imports from a copy made by `git archive`, `.venv/bin/python -m pytest -q` gave 585 passed and `.venv/bin/ruff check --no-cache .` passed. The three regression tests of the round (`test_a_result_with_no_threshold_does_not_say_a_threshold_met_the_target`, `test_the_last_reliability_bin_is_closed_on_the_right` and `test_a_text_with_a_pipe_and_a_newline_does_not_break_the_table`) failed with the `045f300` code and passed with the `068194a` code. The 581 of the T27 Status is correct for its base `09e1ded`, which I reproduced at 581 passed, and the 553 above I reproduced at `6de4e0b`. At this round's tip, `.venv/bin/python -m pytest -q` gave 586 passed (the 585 plus the one new table test) and `.venv/bin/ruff check .` was clean.
  - **The wheel, read again on 2026-11-28.** `pip download transformers==5.24.1 --no-deps` into a directory outside the repo gave `transformers-5.24.1-py3-none-any.whl`, 13,555,588 B, sha256 `505b39d3e45a3715f3acb81b858eb245ce1a462373b7f99e26f0dcd41ed4cd0f`, the one of Facts. It was unzipped and read, never installed or imported, and the repo venv still has no `transformers`.
    - `pipelines/automatic_speech_recognition.py`: the untruncated branch is lines 499–507, the `generate_kwargs` unpack 333–334, `return_timestamps` sent to `_forward` and `postprocess` 375–376, the `_forward` assignment 555, and its hand-off to `generate` 556–557.
    - `models/whisper/generation_whisper.py`: `_set_return_timestamps` 1400–1413, the `ValueError` 1406–1410, `is_shortform` 661, `_retrieve_total_input_frames` 1339–1341, the `no_timestamps_token_id` check 1415.
    - `models/whisper/feature_extraction_whisper.py`: `hop_length` default 73, `n_samples` 91 and `nb_max_frames` 92, the last-frame drop at 128, the note at 336–339.
    - `models/whisper/tokenization_whisper.py`: `_decode_asr` 911, the `all_special_ids` guard 1003, the timestamp branch 1029, the join 1141.
    - Every line of Facts holds in this copy except the preprocess block, which is 499–507 and not 498–506: one line off, on the same wheel and the same sha256. This round also corrects the frame arithmetic: `samples // 160` frames, so 480,000 samples give 3,000 and 480,160 give 3,001, and `is_shortform` flips at 3,001.
  - The long-form decoding on the real model, and the count of synthesized clips over the two cuts, are `not run` until T09b. If no clip passes the flag cut (`> 480_000` at 16 kHz), the flagged path stays `not run`, and if none reaches the long-form cut (`>= 480_160`), so does the long-form one; T09c and T10 say so.
  - **Round 4, 2026-11-28, on the local machine (Linux x86_64, 8 CPUs), on top of `82e1656`.** R1–R4 of "Round 4 of F-03, T16c and T17" changed comments and docstrings only; the four cases of `test_a_clip_over_30_s_reaches_the_asr_with_the_timestamps_flag` passed before and after. `.venv/bin/python -m pytest -q` gave 590 passed, and `.venv/bin/ruff check .` was clean. The boundary command of Facts printed `1864 0`. The last-frame drop is line 128 of the wheel, in Facts and in the bullet above.
  - The CI box below is closed: run `46183896070` of `tests.yml` on `b3daa346d42417e86de5d98ebd823d6365a2566c` (the pushed tip, which holds F-03) is `success` for both `tests (3.11)` and `tests (3.13)`, with `headSha` equal to `git rev-parse origin/main`.
- **Goal:** a synthesized clip that reaches more than 3,000 mel frames gets a transcription from the reference ASR instead of a `score_error`, so every voice is scored on all its synthesized texts, the longest ones included (B2). Every clip of 30 s or less keeps the exact call of today, and so does every clip whose 16 kHz array is at most `ASR_SHORT_FORM_SAMPLES` samples.
- **Facts.**
  - **Read on the local machine on 2026-11-28 (Linux x86_64).** Source: the `transformers 5.24.1` wheel, sha256 `505b39d3e45a3715f3acb81b858eb245ce1a462373b7f99e26f0dcd41ed4cd0f` (the wheel of the F-01 static evidence), unzipped and read, never installed or imported.
    - `pipelines/automatic_speech_recognition.py`, `preprocess`: when the input has more samples than `feature_extractor.n_samples`, the features are built with `truncation=False, padding="longest"` (lines 499–507), so a clip over 30 s gives its real number of mel frames instead of being truncated to 3000. The extractor drops the last frame and keeps `samples // hop_length` of them (the numpy path at line 128, `log_spec = log_spec[:, :-1]`, and the same note at lines 336–339), with `hop_length` 160 (the default, line 73), so 480,000 samples give 3,000 frames and 480,160 samples give 3,001.
    - The same file, `_sanitize_parameters`: the `generate_kwargs={...}` dict of `transcribe` is unpacked into the forward parameters (lines 333–334), so `language` and `task` reach `generate`. A call-time `return_timestamps` goes to both `_forward` and `postprocess` (lines 375–376).
    - The same file, `_forward`: `return_timestamps = return_timestamps or getattr(self.model.generation_config, "return_timestamps", False)` (line 555). It reaches `generate` only when it is true (lines 556–557).
    - `models/whisper/generation_whisper.py`, `is_shortform` (line 661): the input is short-form when its total mel frames are at most `input_stride * max_source_positions`, which is 3,000. `_retrieve_total_input_frames` (lines 1339–1341) returns the feature width as the frame count. With the pinned extractor that puts the boundary between short and long form at 3,001 frames, so at 480,160 samples.
    - The same file, `_set_return_timestamps` (lines 1400–1413): with no call-time value it reads the generation config. When the input is not short-form and the value is `False`, it raises `ValueError: You have passed more than 3000 mel input features (> 30 seconds) ...`. With `True`, it runs the long-form decoding, in sequential 30 s windows with timestamp tokens. That decoding needs `no_timestamps_token_id` (line 1415).
    - The same file, `_retrieve_init_tokens` (1607–1619): with `return_timestamps` false the `<|notimestamps|>` prompt token is appended unless it is already the last init token (1607–1612); with it true the token is not appended, and it is removed when it is already the last one (1613–1619, the removal at 1619). And `_retrieve_logit_processors` (1790–1795): with `return_timestamps is True` it prepends `WhisperTimeStampLogitsProcessor`. Both read the flag itself, not the input length, so the flag changes the generation of a short-form clip too; the short-form band of 480,001 to 480,159 samples is exactly that case.
    - `models/whisper/tokenization_whisper.py`, `_decode_asr` (line 911), which `postprocess` calls: an id in `all_special_ids` is never text (line 1003), and an id at or above `<|notimestamps|>` + 1 is a timestamp (line 1029), never text. The returned text is the join of the chunk texts (line 1141), and each chunk text decodes only the regular tokens.
    - The pinned files of `openai/whisper-large-v3` at `06f233fe06e710322aca913c1bc4249a0d71fce1`, read from the copies of the F-02 local run: `preprocessor_config.json` has `n_samples` 480000 (`chunk_length` 30, `sampling_rate` 16000); `generation_config.json` has `return_timestamps: false` and `no_timestamps_token_id` 50364.
  - **So, today:** `load_asr.transcribe` never passes `return_timestamps`. A clip over 480,159 samples (30.0099 s) is decoded in long form, and with no flag that branch raises that `ValueError`. A clip from 480,001 to 480,159 samples is still short-form, so it decodes without the flag and does not raise. `score` catches the error, and the row gets a `score_error` and leaves both the round trip and the floor. It is counted in `failures`, so it is not silent. But the rows it drops are the longest texts, and each voice drops its own rows, so the voices are no longer scored on the same texts.
  - **How likely it is. Run on the local machine on 2026-11-28.** Inputs: `read_transcripts` and `pick_sample(ids, 200, 0)` of `bench.fleurs` at `e26c06f`, on a local copy of the FLEURS `pt_br` `test.tsv` of 563,257 B. No pinned hash exists for that file, but it gives back the three sample numbers of "Measured inputs": 2,510.4 s, longest 29.64 s, first 100 rows 1,273.1 s.
    - The 100 TTS texts: the longest has 347 characters (FLEURS clip 26.4 s), then 325 (24.84 s) and 262 (22.56 s).
    - A voice passes 30 s on the longest text when it speaks slower than 347 ÷ 30 ≈ 11.6 characters per second; on the second, slower than ≈ 10.8.
    - The FLEURS readers of those 100 clips read at a median of 11.5 characters per second, silences included (p5 7.5, p95 13.4).
    - The speed of the four voices is `not run`. So a clip over 30 s is possible, not shown.
    - The 5 smoke texts have at most 151 characters, but the 151-character limit of the first text does not fix how long the voice takes to say it: the duration of a synthesized smoke clip is `not run` until the T09b smoke writes its `audio_s`, and no character count stands in for it.
  - **The boundary.** The synth record keeps `audio_s` as a float and `sample_rate` as an int, so the 16 kHz count is `round(round(audio_s * sample_rate) * 16000 / sample_rate)`: the same round of the same resample, since `resample_to_16k` targets `round(size * 16000 / sample_rate)`. Checked on the local machine on 2026-11-28 (Linux x86_64, 8 CPUs) with the command at the end of this item, over every integer sample count from `ceil(29.99 × rate)` to `floor(30.02 × rate)`: 479,840–480,320 at 16 kHz, 661,280–661,941 at 22.05 kHz and 719,760–720,480 at 24 kHz, so 481 + 662 + 721 = 1,864 counts. It printed `1864 0`: the formula gives the size of `resample_to_16k` on every count. The message of commit `92f23bb` gives 28,572 counts for this check; this interval does not give that number, and this line replaces it. Three cuts follow, and none is a decimal cut on `audio_s`:
    - the call carries `return_timestamps=True` when the count is `> 480_000`; the first flagged counts are 480,001, 661,501 and 720,001 raw samples;
    - the input decodes in long form, in sequential 30 s windows, when the count is `>= 480_160`;
    - a decimal cut of `> 30.01` on `audio_s` misses real long-form rows: 661,720 samples at 22.05 kHz are `audio_s` 30.009977324263037 and resample to 480,160, and 720,240 samples at 24 kHz are exactly `audio_s` 30.01 and resample to 480,160. Both are decoded in long form and both fail `audio_s > 30.01`.
    So a reader gets the flag and the decode from `audio_s` and `sample_rate` together, never from `audio_s` alone. The check:

    ```bash
    .venv/bin/python -c 'import math, numpy; from hybrid_voice_kit.bench.tts import resample_to_16k; c = [(r, n) for r in (16000, 22050, 24000) for n in range(math.ceil(29.99 * r), math.floor(30.02 * r) + 1)]; print(len(c), sum(round(round(n / r * r) * 16000 / r) != resample_to_16k(numpy.zeros(n, dtype="float32"), r).size for r, n in c))'
    ```

- **Decision:** pass `return_timestamps=True` to the pipeline call only when the 16 kHz array has more than `ASR_SHORT_FORM_SAMPLES = 30 * ASR_SAMPLE_RATE` (480,000) samples.
  - The error fixes the upper boundary, not this one. `_set_return_timestamps` raises in two places: at lines 1404–1410 when the input is not short-form and the flag is false, which with the pinned `return_timestamps: false` is every call without the flag from 480,160 samples on; and at lines 1415–1421 when the flag is set and the generation config has no `no_timestamps_token_id`, which the pinned one has (50364). From 480,001 to 480,159 samples the input is still short-form, so the first raise does not apply with or without the flag, and the second does not apply to the pinned config. The cut stays at 480,000 because that is where the pipeline stops truncating (`n_samples`). The reading shows what the early flag changes in that band (the next bullet) and no more: whether that call returns a transcript is `not run`.
  - The cut of the call is not the cut of the decoding: the extractor's frame count is `samples // 160`, so 480,001 to 480,159 samples give 3,000 frames and `is_shortform` stays true; only from 480,160 samples does the input reach 3,001 frames and decode in sequential 30 s windows. The band is flagged and still decodes as short-form, but the flag is not neutral there: with the flag, `_retrieve_init_tokens` does not append the `<|notimestamps|>` prompt token and removes it when it is already the last one (`generation_whisper.py` 1607–1619), and `_retrieve_logit_processors` adds `WhisperTimeStampLogitsProcessor` (same file, 1790–1795). So the flag changes the generation of that band, and its transcript is `not run`, not assumed equal to the plain call.
  - A clip of 30 s or less gets the same call as today, so the floor (every FLEURS clip is at most 29.64 s) and every short clip do not change.
  - Known limit: a long-form row decodes its round trip with timestamps and its floor without. T09c and T10 name the count of the flagged rows and the count of the rows at `>= 480_160` samples, which is smaller by the flagged short-form band.
  - Rejected:
    - **accept the counted failures:** no code, but it drops the longest texts, one set per voice. A fix after the session costs the whole M2 session again, because T09c needs the T08b SHA;
    - **`return_timestamps=True` on every call:** it changes the decoding of every row and of the floor;
    - **`chunk_length_s=30`:** chunked decoding with stride merging changes the path of every row;
    - **setting `generation_config.return_timestamps = None` on the loaded model:** it reaches the same branch through a hidden change, and an explicit call argument is easier to test and to read;
    - **a per-row `long_form` field:** `audio_s` and `sample_rate` already give the mode by the same resample (Facts, the boundary), and the field would be redundant next to them.
- **Files:**
  - `src/hybrid_voice_kit/bench/tts.py`:
    - after `ASR_SAMPLE_RATE`, add `ASR_SHORT_FORM_SAMPLES = 30 * ASR_SAMPLE_RATE`, with a comment: the pinned `preprocessor_config.json` has `n_samples` 480000, past which the pipeline does not truncate and the call adds `return_timestamps=True`, while `generate` needs the flag only from 3,001 mel frames, 480,160 samples at the pinned `hop_length` of 160;
    - in `load_asr`, `transcribe` resamples first. If the array has more than `ASR_SHORT_FORM_SAMPLES` samples, it adds `return_timestamps=True` to the `recognizer(...)` call; otherwise the call stays exactly as it is;
    - one bullet in the "Measurements" list of the module docstring, and one sentence in the `load_asr` docstring, on the rule and on the gap between the cut of the call and the cut of the decoding;
    - nothing else changes: not `score`, not `_summarize_score`, not the result JSON.
  - `tests/test_bench_tts.py`: add `test_a_clip_over_30_s_reaches_the_asr_with_the_timestamps_flag`, parametrized over `(sample_rate, n_samples, flagged)`: `(16_000, 480_000, False)`, `(16_000, 480_001, True)`, `(24_000, 720_000, False)`, `(24_000, 720_001, True)`.
    - It builds its own fake `transformers` module, the same way as `test_the_reference_asr_loads_the_local_files_and_builds_the_pipeline`. That test stays unchanged.
    - The fake recognizer is `def recognizer(audio, **kwargs)`. It records the array size and the kwargs.
    - The test writes a wav of zeros with `tts._write_wav` at the rate, then calls `transcribe`.
    - It asserts the kwargs: `{"generate_kwargs": {"language": "portuguese", "task": "transcribe"}}` when `return_timestamps` is false, and the same plus `"return_timestamps": True` when it is true.
    - The 24 kHz cases pin that the rule reads the 16 kHz array, not the raw one. Its docstring gives the cut of the call (480,000 samples) and says that `generate` needs the flag only past 3,000 mel frames (480,160 samples).
  - `docs/PLAN.md`: the F-03 Status and boxes.
  - No change to `colab/m2_bench.sh`, `pyproject.toml`, `THIRD_PARTY.md` or `tests/test_colab_scripts.py`.
- **Proof before the GPU:**
  - **The test** proves which calls get `return_timestamps=True`, and where the 30 s line sits after the resample. It proves nothing about `transformers`.
  - **The source reading** (Facts) shows that `transformers 5.24.1` takes such a call into long-form decoding instead of raising, that `_decode_asr` keeps timestamp tokens and special ids out of the text, and that the flag also changes the prompt tokens and the logits processors of a short-form call. This was read, not run. The implementer reads those lines again in its own copy of the wheel (`pip download transformers==5.24.1 --no-deps`, the same sha256, unzipped, never installed) and writes the line numbers into the Status.
  - **The transcript of the flagged short-form band is `not run`.** The reading proves the flag reaches the generation of that band; it does not prove what comes out, because no run transcribed a clip of 480,001 to 480,159 samples with and without the flag. T09c and T10 report such a row as flagged and short-form, never as equal to the plain call.
  - **On Colab**, whether a smoke clip passes 30 s is `not run`: the 151-character limit of the smoke texts says nothing about how long the voice takes to say them (Facts). The evidence is the full T09b JSON, read by T09c: per voice and per mode, the rows with a `hypothesis` and the rows with a `score_error`, apart. A flagged row with a `hypothesis` shows that its flagged call returned a transcript. A flagged row with a `score_error` shows that a step of its `try` raised (the manifest lookup or one of its two calls), and the JSON does not say which, so it is not read as a failure of the flag. If no row passes the cut, the flagged path stays `not run`, and T09c and T10 say so.
  - **No extra probe in the T08b block.** A long-form call that raises shows in the T09b JSON as a `score_error`, which is today's state for those rows. A long-form transcript that is wrong without raising would not show there. A probe on joined FLEURS clips could catch that, but it would cost a second load of the reference ASR in the session, and it would measure FLEURS audio, not the voices. T09c and T10 name the long-form rows of each voice, so a reader can weigh them.
- **Not in scope:** a probe or a new step in `colab/m2_bench.sh`; any change to `score`, the floor or the JSON fields; a Colab run.
- **Acceptance:**
  - [x] The two flagged cases of the new test fail before the `tts.py` change and pass after it. The two unflagged cases pass before and after.
  - [x] `test_the_reference_asr_loads_the_local_files_and_builds_the_pipeline` is unchanged and green.
  - [x] `.venv/bin/python -m pytest -q` is green and `.venv/bin/ruff check .` is clean.
  - [x] No change to `colab/m2_bench.sh`, `pyproject.toml` or `THIRD_PARTY.md`, and no new dependency.
  - [x] The CI run of the pushed tip is `success` for `tests (3.11)` and `tests (3.13)`: run `46183896070` on `b3daa346d42417e86de5d98ebd823d6365a2566c`.
  - [x] The F-03 Status says the long-form decoding on the real model is `not run` until T09b, and stays `not run` if no synthesized clip reaches `>= 480_160` samples at 16 kHz.
  - [x] The cut of the call (480,000 samples) and the cut of the long-form decoding (480,160 samples) are stated apart, in `bench/tts.py` and in the Facts.
- **Test command:** `.venv/bin/python -m pytest -q tests/test_bench_tts.py`
- **Gate:** none
- **Depends on:** T07, F-02 (pushed; both edit `bench/tts.py` and `tests/test_bench_tts.py`)

## F-04. Whisper small CT2 audio without PyAV

- **Status:** done in code, and the real decode is `not run`. Ran on 2026-11-29 on the local machine (Linux x86_64, 8 CPUs), on top of `dc9a429`:
  - `.venv/bin/python -m pytest -q tests/test_bench_stt.py -k gets_the_samples_not_the_path`: red before the `stt.py` change (`TypeError: open() got an unexpected keyword argument 'metadata_errors'`, raised by the fake for the `str` path), green after it (1 passed).
  - `.venv/bin/python -m pytest -q`: 591 passed (590 before; the one new test). `.venv/bin/ruff check .`: clean.
  - `_load_whisper_small.transcribe` now runs `samples, _sample_rate = _read_wav_float32(path)` and `model.transcribe(samples, language="pt")`, with the same `WhisperModel` arguments as before. The fake records `("float32", [0.0, 0.5, -1.0], {"language": "pt"})`, matching the PyAV-free path of the other two ids. No change to `BACKEND_PACKAGES`, the other loaders or the JSON fields; no change to `pyproject.toml` or `colab/m2_bench.sh`; no new dependency.
  - **`not run`:** faster-whisper, CTranslate2, PyAV and the real decode. The repo `.venv` has none of them (principle 2), so the new test runs only against the fake `faster_whisper` module. The first real decode of `whisper-small-ct2` is the `0 failure(s)` line of its STT smoke in the second T08b attempt.
  - **PyAV licence:** the `THIRD_PARTY.md` row of Files is in. The answer from the owner came on 2026-11-29 (`PyAV ok no bench`, "Owner decisions"), so the benchmark may install and import PyAV to measure, and F-04 itself did not wait for the owner's answer: the change only removes PyAV calls, and the install and the import that faster-whisper forces stay.
  - **CI:** pushed on 2026-11-29; run `46208113349` of `tests.yml` on `e4f2168bc6e080e8a89f91c77358d4fcb8d1f7b3` is `success` for both `tests (3.11)` and `tests (3.13)`.
  - **Round 3 of the review.** The note came in on 2026-11-29 and is applied as written, to "What the smoke did not cover", item 1:
    > **Nota** · `e4f2168` · docs/PLAN.md:1865. O resumo do que faltou no primeiro smoke ainda descreve a segunda tentativa como a primeira execução do CT2 sem mencionar a condição. Acrescente “On a yes from the owner on PyAV” a essa previsão, em linha com a prova da F-04.
- **Goal:** `whisper-small-ct2` transcribes the FLEURS wav files whatever PyAV version pip picks, so the second T08b attempt scores all three STT ids (B2). This fixes the failure of the first T08b attempt (principle 7).
- **Facts.**
  - **The failure.** The first T08b attempt ran on 2026-11-28 on a Colab T4 at `570658b9c9fc46e10981d38cd03a6adc1642d25b`. In the STT smoke, `whisper-small-ct2` wrote `0/5 scored, 5 failure(s)` (log line 399). Every row of its smoke JSON has the `error` `TypeError: open() got an unexpected keyword argument 'metadata_errors'` and a `decode_s` of at most 0.000384 s, while the model load passed (`load_s` 3.602289). So the failure is in the audio input, before any decoding. `pip install -e '.[bench]'` installed `faster-whisper-1.2.1` and `av-19.0.2`. `av` is not pinned: it came from `av>=11`, a requirement of faster-whisper (log lines 81–82 and 274).
  - **Read on the local machine on 2026-11-29 (Linux x86_64, 8 CPUs).** The PyPI JSON of both packages came from `curl -sS https://pypi.org/pypi/<name>/json`. The files below came from the URLs it lists, and each one matched its PyPI sha256. They were unzipped or untarred into a scratch directory outside the repo and read, never installed or imported:
    - `faster_whisper-1.2.1-py3-none-any.whl`, 1,118,909 B, sha256 `79a66ad50688c0b794dd501dc340a736992a6342f7f95e5811be60b5224a26a7`;
    - `av-19.0.2-cp312-abi3-manylinux_2_28_x86_64.whl`, the file of log line 200, 34,990,159 B, sha256 `9c1da7aad0fa6c13b4a5c1e7985be0d13f8526a96284573acaf3d55ead6d3fe8`;
    - `av-18.1.1-cp311-abi3-manylinux_2_28_x86_64.whl`, 36,598,715 B, sha256 `99c8f12ad952f86376b80e3d3dbb792d76036018d3e25233c34d5f225faf55e1`;
    - the sdists `av-18.1.0.tar.gz` (`47bfc286e1bc9de7ab4681fc2b575cd2460a66919d31ffe1bd5aa54fae531a28`), `av-18.1.1.tar.gz` (`2e364c39521e10a1599c3cffad3f1039999fe727f56bd8545746beb311a060a2`), `av-19.0.0.tar.gz` (`f04d31a42570cb8ec8216569b94491e91848cdac2ac8e7591c6141fda6cc86ee`), `av-19.0.1.tar.gz` (`08674930eaf1af78a3ed8f93d3ba49383323b3a867e84349d9c399e36f7497da`) and `av-19.0.2.tar.gz` (`bebbc52598886480f4d861c575dc2b020785d6c04e1308680ddcc545e1b94c66`).
  - **faster-whisper 1.2.1.**
    - `WhisperModel.transcribe` (`transcribe.py` line 747) takes `audio: Union[str, BinaryIO, np.ndarray]`. When `audio` is not an `np.ndarray`, it calls `decode_audio(audio, sampling_rate=sampling_rate)` (lines 875–876), where `sampling_rate` is `self.feature_extractor.sampling_rate` (line 866), 16,000 Hz. `BatchedInferencePipeline.transcribe` does the same at lines 386–387; `bench.stt` does not use it.
    - `decode_audio` (`audio.py` line 19) opens the input with `av.open(input_file, mode="r", metadata_errors="ignore")` (line 46).
    - `av` appears only in `audio.py`: `import av` (line 15), and lines 37, 46, 87 and 92, all inside `decode_audio` and two of its helpers, `_ignore_invalid_frames` and `_group_frames`. So an array input makes no PyAV call. `__init__.py` imports `decode_audio`, so `import faster_whisper` still imports `av`. The model load of the smoke shows that this import works on `av` 19.0.2.
  - **PyAV.** In `av/container/core.py`, `def open(` takes `metadata_errors="strict"` in 18.1.0 and 18.1.1 (18.1.1: line 512). It does not take it in 19.0.0, 19.0.1 or 19.0.2. In 19.0.2 the parameters are `file, mode, format, options, container_options, buffer_size, timeout, io_open, hwaccel` (lines 479–489), so `metadata_encoding` and `stream_options` are gone too. The wheels agree: `grep -ac metadata_errors` on `av/container/core.abi3.so` gives 0 for 19.0.2 and 4 for 18.1.1, and `av/container/core.pyi` lists it only in 18.1.1. So faster-whisper 1.2.1 raises exactly the error of the log on any PyAV 19.
  - **Releases,** from the PyPI JSON on 2026-11-29:
    - `av` 18.1.0, 19.0.0 and 19.0.1 are yanked, for a double free when decoding audio with custom channel layouts;
    - `av` 19.0.2 (2026-10-21) is the latest, and 18.1.1 (2026-11-21) is the last release whose `open` takes `metadata_errors`;
    - `av` 19.x requires Python >= 3.12, and 18.x requires >= 3.11;
    - `faster-whisper` 1.2.1 (2025-10-31) is the latest faster-whisper, so no release fixes the call.
  - **Who else is hit.**
    - `bench.stt._load_whisper_small` passes `str(path)` to `model.transcribe`, so every row of `whisper-small-ct2` would fail in the full run too.
    - `pipeline.real.stt_stage` calls `bench_stt.load_backend` with the path of a 16 kHz mono 16-bit wav (`real.py` line 254), so T23b with `whisper-small-ct2` would fail the same way. A fix in the loader covers it.
    - `parakeet-v3-int8` and `whisper-small-int8` read the wav with `_read_wav_float32` and never touch PyAV. `bench.tts` does not use faster-whisper.
  - **Licence of PyAV. Read on the local machine on 2026-11-29 (Linux x86_64, 8 CPUs)** from the `av-19.0.2` wheel of Facts, unzipped, never installed:
    - `av-19.0.2.dist-info/METADATA` has `License-Expression: BSD-3-Clause`, and its `licenses/` folder holds only PyAV's own `LICENSE.txt`, `AUTHORS.py` and `AUTHORS.rst`;
    - `av.libs/` bundles 30 shared libraries: the 7 FFmpeg ones and 23 others, `libx264-d6533a8d.so.165` and `libx265-eebb7db1.so.217` among them. The configure line inside `libavutil` has `--enable-version3`, `--enable-libx264` and `--enable-libx265` and no `--enable-gpl`, and `libavcodec` holds the string `libavcodec license: LGPL version 3 or later`. The `av-18.1.1` wheel has the same three flags, the same licence string and the same two libraries;
    - the wheel states no licence for `libx264` or `libx265`. Upstream, read with `curl` on 2026-11-29 from the `master` branch, not from the bundled versions: the `COPYING` of x264 (`code.videolan.org/videolan/x264`) and of x265 (`bitbucket.org/multicoreware/x265_git`) is the GNU GPL version 2, and the headers of `x264.h` and `source/x265.h` say "either version 2 of the License, or (at your option) any later version", also available under a commercial licence.
    - So the benchmark installs and imports a package that bundles GPL-2.0-or-later libraries, and has done so since T08a, because faster-whisper requires `av>=11` and `import faster_whisper` imports `av`. When this was read on 2026-11-29, before F-04, `THIRD_PARTY.md` had no PyAV row; the F-04 Files adds it. The owner accepted GPL "only in the benchmark, for `piper-tts`, `espeak-ng`, `phonemizer` and `espeakng-loader`" ("Owner decisions of 2026-11-28"), and PyAV is not in that list. F-04 removes every PyAV call, but not the install or the import.
    - This is an owner question (principle 8, AGENTS.md: every source goes in `THIRD_PARTY.md`): may the benchmark install and import PyAV with those bundled libraries? On a yes, the second attempt runs as planned. On a no, `whisper-small-ct2` cannot run on faster-whisper 1.2.1, which requires `av`; dropping the id from T08, as order 8 does for a no to T27, is not enough on its own, because the `setup` of `colab/m2_bench.sh` runs `pip install -e '.[bench]'` and the `bench` extra lists `faster-whisper`, which pulls `av` before the smoke. A no therefore needs another change at another SHA with green CI: `whisper-small-ct2` out of `BACKENDS` and out of the downloads, and a `setup` that leaves `av` absent. Order 9b waited for the owner's answer and, on a no, would also have waited for the green tip of that change. The owner answered on 2026-11-29 (`PyAV ok no bench`, "Owner decisions"), so the yes path holds and that change is the alternative that was not taken. F-04 itself did not wait, because its change only removes PyAV calls.
  - **The probe. Run on the local machine on 2026-11-29 (Linux x86_64, 8 CPUs).** The test of Files was written to a scratch file outside the repo:
    - `.venv/bin/python -m pytest -q -p no:cacheprovider <file>`, on the repo code at `570658b`, failed with the fake's `TypeError: open() got an unexpected keyword argument 'metadata_errors'`;
    - in a copy of `570658b` made by `git archive`, with the change of Files and the copy's `src` on `PYTHONPATH`, the same test passed. `.venv/bin/python -m pytest -q` in that copy, with the test added, gave 591 passed; the repo gives 590.
- **Decision:** the `transcribe` of `_load_whisper_small` reads the wav with `_read_wav_float32(path)`, as the other two STT ids do, and passes the float32 samples to `model.transcribe(samples, language="pt")`. Then faster-whisper never calls `decode_audio`, and no PyAV call is left in the benchmark, whatever `av` pip installs.
  - `_read_wav_float32` already refuses a wav that is not 16 kHz mono 16-bit, and 16 kHz is the rate faster-whisper assumes for an array (line 866).
  - The three ids now read the audio the same way, inside the timed `transcribe` call, so `decode_s` holds the same wav read for all three.
  - The PyAV path would resample the same 16 kHz mono 16-bit samples to `s16` mono at 16 kHz and divide by 32768.0 (`audio.py` lines 37–41 and 66–69); `_read_wav_float32` divides the same `int16` samples by 32768.0. Whether PyAV's resampler leaves every sample as it is was not run. No number of `whisper-small-ct2` exists from the PyAV path, so nothing is compared.
  - Rejected:
    - **pin `av==18.1.1` in `bench`.** It keeps a decode path that no other backend uses, and it pins a package that the repo never calls. Its only local test would read the pin text in `pyproject.toml`, so it would not reproduce the failure. It does not change the licence question: the 18.1.1 wheel bundles the same libraries (Licence of PyAV);
    - **`av<19`:** the same, and the version floats;
    - **a newer faster-whisper:** 1.2.1 is the latest (Releases);
    - **a file object instead of a path:** it still goes to `decode_audio` (line 875);
    - **drop `whisper-small-ct2`:** it is a confirmed backend of T08.
- **What the smoke did not cover.** Read from the log and the smoke JSONs of the first attempt. Each item says what changes, or why nothing does:
  1. **The rest of the `whisper-small-ct2` path.** The feature extraction, the CTranslate2 decode and the tokenizer never ran on Colab, because the attempt failed before them. On a yes from the owner on PyAV, the STT smoke of the second attempt is their first real run, and a failure there stops the session before the full run, as this one did. No change; `not run` until then.
  2. **Packages without a pin.** Besides `av`, pip took `phonemizer 3.6.0`, `espeakng-loader 0.2.4`, `pathvalidate 3.3.1` and `dlinfo 2.0.0` from PyPI. It kept `numpy 2.4.6`, `huggingface-hub 1.33.0`, `tokenizers 0.23.3`, `safetensors 0.8.0`, `protobuf 6.33.6` and others from the Colab image (log lines 51–274). Every voice and the other two STT ids scored 5/5 with those versions, and a new release between the two sessions can still change one of them. They stay unpinned:
     - pinning these few would leave every other package of the image free to change, and freezing the whole Colab image is the fresh-venv option that F-01 keeps as its next step;
     - the smoke runs before every full run, and stops the session on a failure, as here, for about 10 min of GPU.

     `THIRD_PARTY.md` already has rows for the transitive runtime packages `phonemizer`, `espeakng-loader` and `numpy`; the other transitive packages are T24's audit, and PyAV is the Licence item above. What changes: the T08b block prints `python -m pip list --format=freeze` right after `setup`, and keeps the SHA that the checkout prints. The cell log then records every installed name and version of the run, because the run record names only the direct packages of each backend. `pip freeze --all` is not used: in the venv it prints an editable reference to the project itself instead of a name and a version. It is a plan line for the executor, so it has no test.
  3. **The `warnings` field.** No M2 JSON has one. `grep -rn warnings src/hybrid_voice_kit/bench/` finds nothing (2026-11-29), and none of the 7 smoke JSONs has the key. The T08b and T09b blocks print no `warnings`: only T16b does, for `decision_v0.json`, which always has the list. The first attempt's runner added a line of its own, `json.load(...).get("warnings")` over the M2 JSONs, which would print `None` for each file. That line sat after the full `stt`, in the stretch of the runner that the log shows as not run. With `["warnings"]` instead, it would raise `KeyError` right after the full `stt` and stop the runner before `git status` and `sha256sum`. What changes: one sentence in the T08b block and one in T09b say that the M2 JSONs have no `warnings` field and where the failures are. No code change.
  4. **Rows the smoke does not reach.** The smoke takes the first 5 rows, whose FLEURS clips last 8.82–13.86 s. The full `stt` also reaches the 29.64 s row (`12126840954183360354`), which `whisper-small-int8` cuts at 29.5 s (T27). A row that raises is written with its error and counted, and the run goes on (`bench.stt` and `bench.tts`), so no single row can stop the full `stt` or `tts`. T08c and T09c list the failures. No change.
  5. **Clips over 30 s in T09b.** On the 5 smoke texts the four voices spoke 15.5–19.5 characters per second (`len(reference) / audio_s`, computed from the smoke JSONs on the local machine on 2026-11-29). F-03 Facts put the 30 s line of the longest TTS text, 347 characters, at 11.6 characters per second. So at those speeds no synthesized clip reaches 30 s, and the flagged and long-form paths of F-03 would stay `not run`. The speed on the other 95 texts is `not run`. A long-form call that raises would be a `score_error` of its row (F-03). No change.
  6. **The `[transformers]` warnings of `score`** (log lines 408–409, 415–416, 422–423 and 429–430). One says that passing `generation_config` together with generation arguments is deprecated. The other says that `clean_up_tokenization_spaces=True` is ignored for the BPE tokenizer of Whisper. `transformers` is pinned at 5.24.1, so the full run behaves like the smoke. `normalize_ptbr` turns punctuation into separators before WER and CER, so a space before a punctuation mark changes neither. No change.
  7. **The audio folder of each voice.** The smoke and the full `tts` both write `out/tts/<id>/`. `synth` rewrites each wav it makes, and `score` reads only the rows that have an `audio_s` in the JSON of that run. So the full run never scores a smoke wav. No change.
  8. **The smoke JSONs of this attempt** are at `570658b`, so they close no box of the second attempt, which runs its own smoke at its own SHA. They stay out of `docs/BENCHMARKS.md`.
- **Files:**
  - `src/hybrid_voice_kit/bench/stt.py`, `_load_whisper_small`: `transcribe(path)` runs `samples, _sample_rate = _read_wav_float32(path)` and then `model.transcribe(samples, language="pt")`. A short docstring on the loader gives the reason: faster-whisper 1.2.1 decodes a path with `av.open(..., metadata_errors="ignore")`, PyAV 19 no longer takes that argument, and an array skips that decode. Nothing else changes: not `BACKEND_PACKAGES`, not the other loaders, not the JSON fields.
  - `tests/test_bench_stt.py`: add `_install_fake_faster_whisper` and `test_whisper_small_ct2_gets_the_samples_not_the_path`, next to the `whisper-small-int8` loader test.
    - The fake `WhisperModel(model_size_or_path, **kwargs)` records its arguments. Its `transcribe(audio, **kwargs)` raises `TypeError("open() got an unexpected keyword argument 'metadata_errors'")` for any input that is not an `np.ndarray`, as faster-whisper 1.2.1 does on PyAV 19. Otherwise it records the dtype, the samples and the kwargs, and returns two segments, `" bom "` and `"dia "`.
    - The test writes the model files as empty files and a wav of `[0, 16384, -32768]` with `write_pcm16_wav`, then loads the backend with `threads=2`.
    - It asserts that `WhisperModel` got `str(model_dir)` and `{"device": "cpu", "compute_type": "int8", "cpu_threads": 2, "local_files_only": True}`, that `transcribe` returns `"bom dia"`, and that the fake got `("float32", [0.0, 0.5, -1.0], {"language": "pt"})`.
    - `test_importing_bench_stt_loads_no_heavy_library` stays as it is.
  - `docs/PLAN.md`: the F-04 Status and boxes. The graph, the table, the execution order, the T08b and T09b lines and the estimate come in with this section.
  - `THIRD_PARTY.md`: a PyAV row in "Runtimes and phonemizers", after faster-whisper, in the shape of the `espeakng-loader` row: used for "audio decoding inside faster-whisper; installed and imported by STT `whisper-small-ct2`, not called after F-04 (Colab only)"; licence "BSD-3-Clause wrapper, bundling FFmpeg (LGPL-3.0-or-later build) and x264 and x265 (GPL-2.0-or-later upstream; the wheel states none)"; "⚠️ copyleft via the bundled x264 and x265"; source `https://github.com/PyAV-Org/PyAV`; version "19.0.2 (PyPI)"; date 2026-11-29. The owner's answer goes in "Owner decisions", not in the row, as for the other GPL rows.
  - No change to `pyproject.toml`, `colab/m2_bench.sh` or `docs/BENCHMARKS.md`.
- **Proof before the GPU:**
  - **The test** proves that the loader passes 16 kHz float32 samples, not a path, with the same model arguments as today. It proves nothing about faster-whisper or CTranslate2.
  - **The source reading** (Facts) proves that faster-whisper 1.2.1 calls PyAV only from `decode_audio`, which an array skips, and that every PyAV 19 release rejects the argument.
  - **On Colab,** the `whisper-small-ct2` line of the STT smoke of the second attempt, with `0 failure(s)`, is the first real decode. It stays `not run` until then. On a no from the owner on PyAV, order 9b would run the smoke without that id, so the first real decode of this path would stay `not run` (F-04 Facts, Licence of PyAV). The owner answered on 2026-11-29 (`PyAV ok no bench`, "Owner decisions"), so the yes path holds and the smoke keeps that id.
- **The second attempt.** After the F-04 push and green CI, and after the owner's answer on PyAV (Facts). That answer came on 2026-11-29 (`PyAV ok no bench`, "Owner decisions"), so the yes path holds; on a no, it would have waited only for the green tip of the change that order 9b requires. T08b runs again from the start in a new runtime: the bundle, `setup`, the checks, both smokes and the full `stt`. T09b follows in the same session (order 9b of "Execution order"). The estimate is ≈ 2.4 h of GPU, or ≈ 4.7 h if A3–A7 double ("Colab runtime estimate", "Spent").
- **Not in scope:** a pin of `av` or of any other transitive package; the owner's answer on PyAV, and rows for the other transitive packages (T24); a fresh venv on Colab; any change to `colab/m2_bench.sh`, the other loaders, `bench.tts` or the JSON fields; a Colab run.
- **Acceptance:**
  - [x] `test_whisper_small_ct2_gets_the_samples_not_the_path` fails before the `stt.py` change, with the `TypeError` of the fake, and passes after it.
  - [x] `.venv/bin/python -m pytest -q` is green and `.venv/bin/ruff check .` is clean.
  - [x] No change to `pyproject.toml` or `colab/m2_bench.sh`, and no new dependency.
  - [x] `THIRD_PARTY.md` has the PyAV row of Files.
  - [x] The CI run of the pushed tip is `success` for `tests (3.11)` and `tests (3.13)`: run `46208113349` on `e4f2168bc6e080e8a89f91c77358d4fcb8d1f7b3`.
  - [x] The F-04 Status says that the real decode of `whisper-small-ct2` is `not run` until the STT smoke of the second T08b attempt.
- **Test command:** `.venv/bin/python -m pytest -q tests/test_bench_stt.py`
- **Gate:** none
- **Depends on:** T06, T27 (both edit `bench/stt.py` and `tests/test_bench_stt.py`)

## F-05. Refusal of the loop's parser and the whole-log redaction

- **Status:** done, in commits `64b8420`, `b6d886b`, the two of round 1 of the review, `c6c9549` and `223b0cb`, the six of round 2, `68cf775`, `f3291f4`, `571e454`, `cb09287`, `6b11edf` and `374286f`, and the four of round 3, `975ea92`, `bcc0d6f`, `340af5d` and `662eca2`, on top of `da9b331` (T23c). Re-checked on 2026-11-29 on the local machine (Linux x86_64, 8 CPUs, Python 3.12.3), on `b6d886b0b8f52ec10b9990e8d6e5b8540a19c576`: the implementer reproduced every count of Facts 7 unchanged. Commit 1: `tests/test_pipeline_e2e.py tests/test_pipeline_measure.py` gave 28 failed, 146 passed before the code and 174 passed after it. Commit 2: 1 failed, 174 passed before its change and 175 passed after it. The whole suite gave 797 passed at `da9b331`, 825 after commit 1 and 826 after commit 2. Ruff was clean and `bash -n colab/m4_run.sh` passed at both commits. The four mutations on the tip, each on its own copy of `git archive HEAD` with `PYTHONPATH=<copy>/src`, `PYTHONDONTWRITEBYTECODE=1` and `-p no:cacheprovider`, gave 28 failed of the 29 new tests, 58 failed in the suite, 1 failed of the 29, and 30 failed in the suite (the fourth with `import argparse` back). T23c changed no code and no test, and the two test files are unchanged between `5df8b37` and `<plan>`, so these are the counts of Facts 7. Round 1 of the review, on `9b19950`, returned CHANGES with one blocking finding (the encoding error of the request, item 5) and one note (the weak test); its two commits add 4 passed, for 830 passed, and its own red, green and mutation counts are in "Round 1 of the review" below. Round 2, on `b309e56`, returned CHANGES with five blocking findings (three more errors of the HTTP stack that quote the request, item 6, and three statements of this section and of the docstrings); its commits add 20 passed, for 850 passed, and its facts, counts and mutations are in "Round 2 of the review" below. Round 3, on `822c9e3`, returned CHANGES with five blocking findings (an `LlmError` raised while its caller handled an exception kept that exception as its context, and four statements of this section and of the docstrings); its commits add 15 passed, for 865 passed, and its facts, counts and mutations are in "Round 3 of the review" below. The re-check of round 3 found one blocking statement, that the error of `ToASCII` holds the label it received; `863c2c2` corrects the two docstrings to say that it may hold the normalized label, after `nameprep`, while the error that `Codec.encode` delivers holds the whole original host, and the two passages of this section changed in `1689f93` and now in this Status update to say the same, with `.venv/bin/python -m pytest -q` at 865 passed. Nothing ran on Colab and no model ran.
- **Goal:** the loop's CLI writes no part of the server URL, in any form, and an error of `measure.run` quotes the CLI output only after redacting all of it (B4, B6). Three changes do it:
  - the loop's parser refuses a command line with its usage and one fixed line, as the measurement's parser has done since `29b11f6`;
  - the text client turns every exception of the HTTP stack into an `LlmError` with a fixed message and no chained exception, and refuses a redirect before urllib reads its `Location`, so no part of the URL, the key or the proxy URL, nor what a server reflects of them, leaves through a traceback;
  - `run` redacts the CLI output whole before it cuts the tail.

  This closes items 1–3, which "Round 4 of T23a" left to F-05 ("The loop's own CLI", and note 4 of "Re-check of the plan fix: the parser's refusal"). It also decides item 4, the spawn window. Rounds 1 and 2 of the review built the second change: items 5 and 6 below, which `64b8420` and `b6d886b` left open.
- **Where it comes from.** In T23a, the class "argparse quotes argv on stderr" was closed at its cause for the measurement's parser (`29b11f6`). The planner and the reviewer left four items, each reproduced with synthetic markers:
  1. the loop's CLI, `python -m hybrid_voice_kit.pipeline --server-=URL`, prints the URL when argparse refuses the word;
  2. a direct call of `measure.run` with the word `-h--URL` in `cli_args` lets the user and part of the password through, because `_redact_text` redacts the loop's output by case (`measure.py:669` at `29b11f6`). Through `main`, the values tried did not leak, and T23b does not take this path;
  3. `_tail` runs before the redaction, so a URL with a literal newline, printed with `%s`, leaves fragments in the error (`measure.py:457` at `f58337b`);
  4. the SIGTERM window between the spawn of a CLI and the wait in `communicate` (`measure.py:633` at `9f25728`), which "The spawn window" in "Round 4 of T23a" describes.
  5. **Round 1 of the review.** A server URL the HTTP stack cannot encode, `--server-url 'http://127.0.0.1:0/v1/<char>'` with a private-use character in the path, made the CLI exit 0 with `route=server_error` and write `UnicodeEncodeError: 'ascii' codec can't encode character '<char>'` to stderr. `http.client` encodes the request line as ASCII and raises before a socket is opened. The `object` of the exception is that line, `POST /v1/…/chat/completions HTTP/1.1` with no proxy, which holds the path of the URL and not its host (through an HTTP proxy, the line names the whole URL), and no traceback prints it. Its message, which the traceback that `core._to_server` logs does print, names the rejected character in its escaped form and its position in the line ("Round 2 of the review", fact 3). So the guarantee of this section, "writes no part of the server URL, in any form", was false on that path, and the docstring of `llm.py` ("neither the key nor any part of `base_url` can reach a log through it") with it. See item 5 of the Decision.
  6. **Round 2 of the review.** Three more errors of the HTTP stack reached stderr through the same traceback, each quoting a part of the request: the `ValueError` of a tunnel host with a control character (`https://host-sintetico%00.invalid/v1`, with `https_proxy` on a loopback listener); the one of an `http_proxy` with no authority, which quotes the proxy URL with its password; and the `ValueError` of a malformed `Location` that a loopback server filled with a segment of the request path, or with the bearer it received. A host label too long for IDNA raised `UnicodeError: label empty or too long`, with no text of the URL, but as a class the docstring did not allow. See item 6 of the Decision.
- **Facts.** The planner ran these on 2026-11-29 on the local machine (Linux x86_64, 8 CPUs, Python 3.12.3).
  - Each ran on a clean copy of `git archive 5df8b37`, with `PYTHONPATH=<copy>/src`, `PYTHONDONTWRITEBYTECODE=1` and, for pytest, `-p no:cacheprovider`. The CLI that `measure.run` starts inherits that `PYTHONPATH`, so it loads the copy too.
  - Every URL, user, password, host and path is a synthetic marker:
    - `<URL>` is `https://usuario-sintetico:senha'sintetica@host-sintetico.invalid/v1/caminho"sintetico`, with a single quote in the password and a double quote in the path;
    - `<NL>` is `https://usuario-sintetico:senha-sintetica`, then a newline, then `resto-sintetico@host-sintetico.invalid/v1/caminho-sintetico`.
  1. **The loop's parser.** The base command was `python -m hybrid_voice_kit.pipeline --in a.wav --out b.wav --server-model m`, with one more word that holds `<URL>`. Ten words were tried: `--server-=<URL>`, then, each after `--server-url x`: `--serverurl=<URL>`, `<URL>` alone, `--tau <URL>`, `--threads <URL>`, `--backends <URL>`, `--help=<URL>`, `-h--<URL>`, `-` followed by `<URL>` without its scheme, and `--server-url<URL>`. Each exited 2, and its last stderr line held the user, the password, the host and the path. Three of those lines:
     - `error: ambiguous option: --server-=https://usuario-sintetico:senha'sintetica@host-sintetico.invalid/v1/caminho"sintetico could match --server-url, --server-model`;
     - `error: argument --tau: invalid float value: 'https://usuario-sintetico:senha\'sintetica@host-sintetico.invalid/v1/caminho"sintetico'`;
     - `error: argument -h/--help: ignored explicit argument '--https://usuario-sintetico:senha\'sintetica@host-sintetico.invalid/v1/caminho"sintetico'`.
  2. **`run` with `-h--<URL>`.** `measure.run` ran with one turn, one repetition and no `runner`, so the real `_run_cli` started the real CLI. `cli_args` was `--stt a --tts b --server-model m --server-url x -h--<URL>`.
     - The CLI exited 2, and the `RuntimeError` ended with `argument -h/--help: ignored explicit argument '--https://usuario-sintetico:senha\'sintetica@<redacted>/<redacted>'`.
     - The host and the path were hidden; the user and the password were not. argparse wrote the suffix `--<URL>` with `repr`, which escapes the single quote because the suffix also holds a double quote. So neither the value nor its netloc matched.
     - The same call with `--serverurl=<URL>`, which argparse quotes with `%s`, gave `unrecognized arguments: --serverurl=<redacted>`.
  3. **`_tail` before the redaction.**
     - (a) The same call with `--serverurl=<NL>` in `cli_args` ended with `unrecognized arguments: --serverurl=https://usuario-sintetico:senha-sintetica | resto-sintetico@<redacted>/<redacted>`.
     - (b) A `runner` returned exit 2 and the log `ERROR refused <NL>`, with `cli_args` `--server-url <NL>`. The error was `ERROR refused https://usuario-sintetico:senha-sintetica | resto-sintetico@<redacted>/<redacted>`.
     - `_tail` cuts the text into lines and joins them with ` | `. So the value and its netloc are no longer whole when `_redact_text` runs, and only the host and the path match.
     - (a) also goes through the loop's parser, so fix 1 alone closes it. (b) comes from a `runner`, and only putting the redaction before the cut closes it.
  4. **What the loop still quotes after its parse.** The same `python -m hybrid_voice_kit.pipeline` command was run valid, except for `<URL>` as the value of one other flag. Each case below exited 2:
     - `--in` gave `[Errno 2] No such file or directory: 'https:/usuario-sintetico:senha\'sintetica@host-sintetico.invalid/v1/caminho"sintetico'`;
     - `--out` gave `--out: https:/usuario-sintetico:senha'sintetica@host-sintetico.invalid/v1 is not a directory`;
     - with `--backends real`: `--stt` gave `unknown STT backend '…'`, `--tts` gave `unknown voice '…'`, each quoting `<URL>` as `repr` writes it, and `--decision-dir` gave `--decision-dir: https:/usuario-sintetico:senha'sintetica@host-sintetico.invalid/v1/caminho"sintetico is not a directory`.

     `--server-model <URL>` exited 0, with no marker in the output. `grep -rn 'server_url\|base_url' src/hybrid_voice_kit/pipeline/*.py`, filtered to the lines that format, print or log, found only a docstring line of `llm.py`. So, once the parse succeeds, the loop quotes the values of `--in`, `--out`, `--stt`, `--tts` and `--decision-dir`, and never the `--server-url` value. It sometimes quotes them in a form of its own: a `Path` collapses `//`, and `--out` names only the parent.
  5. **The spawn window.**
     - (a) `subprocess.Popen` of `python -m hybrid_voice_kit.pipeline --help` returned after a median of 0.64 ms, at most 0.95 ms, over 20 runs. That time covers the fork, the exec and the read of the exec pipe.
     - (b) `measure._stop_on_signal` was installed for SIGTERM. `subprocess.Popen` was replaced by a subclass that starts a stand-in child, `python -c 'import time; time.sleep(30)'` (not the CLI), and then calls `signal.raise_signal(signal.SIGTERM)` at the end of its `__init__`. `measure._run_cli(["--help"])` raised `SystemExit(143)`, and the child was still alive afterwards. This hits the half of the window inside `Popen.__init__` ("Round 4 of T23a", Facts 4). In the other half, between `with Popen(...)` and its `try`, `__exit__` waits for the child instead of leaving it.
     - (c) The loop's CLI ran on the stub path: a request for the server, `--server-url` on a closed loopback port. It was started with both pipes, and their read ends were closed at once, as a dead parent leaves them. It exited 120 after 0.37 s and wrote its reply wav. So an orphan runs its one turn and ends by itself, and its reply lands in the audio directory of the run. With `--backends real` the turn also loads the models, ≈ 20 s at A7; that is `not run` here.
     - (d) `signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM})`, then a `subprocess.run` of `grep SigBlk /proc/self/status`: the child printed `0000000000004000` (SIGTERM) in place of `0000000000000000`. So a child inherits the blocked signal.
  6. **The other parsers.** `grep -rn 'ArgumentParser(' src` finds the loop's parser and seven in `bench/` and `decision/`. Their flags, from `grep -ohE '"--[a-z0-9-]+"'` over `bench/*.py` and `decision/*.py`, name ids, paths, counts and seeds. None is a URL, a token or a key.
  7. **The build.** A script applied Files to a copy. It checked that each string it replaced occurs exactly once, and it gave the same tree as Files. Each count below comes from `.venv/bin/python -m pytest -q -p no:cacheprovider`:
     - **Commit 1, red:** only `REFUSED` added to `__main__.py`, plus the tests of commit 1. `tests/test_pipeline_e2e.py tests/test_pipeline_measure.py` gave 28 failed, 146 passed. All 26 refused lines put a credential marker on stderr at `5df8b37`. The 27 new e2e tests failed on the comparison with the refusal, and the `run` test failed on `usuario-sintetico` in the error.
     - **Commit 1, green:** 174 passed. The whole suite gave 825 passed, and `ruff check . --no-cache` was clean.
     - **Commit 2, red:** 1 failed (`usuario-sintetico` in the error), 174 passed.
     - **Commit 2, green:** 175 passed. The whole suite gave 826 passed (797 at `5df8b37`, plus 29). Ruff was clean, and `bash -n colab/m4_run.sh` passed.
     - **Four versions of argparse.** The `argparse.py` of 3.11.14, 3.12.12 and 3.13.9 was read from `raw.githubusercontent.com` at its tag and put first on `PYTHONPATH`, so the CLI that `run` starts loads it too; the fourth was the stdlib one of 3.12.3. The red copy holds all 29 new tests and the `REFUSED` constant in `__main__.py`, and no fix. Under each version, the 29 new tests gave 29 failed on the red copy and 29 passed on the built copy, and the whole suite gave 826 passed on the built copy.
     - **Mutations, each on its own copy of the built tree:**
       - `build_parser` with `argparse.ArgumentParser` again: 28 of the 29 new tests failed; the one that passed is the test of commit 2;
       - `RefusingParser.error` writing `f"{self.prog}: error: {message}\n"`: 58 failed in the suite, the 28 plus the 30 refusal tests of T23a;
       - `_redact_text(_tail(log), cli_args)` again: 1 of the 29 failed, the test of commit 2;
       - in `measure.py`, `import argparse` back and `_build_parser` with `argparse.ArgumentParser`: 30 failed in the suite, the 30 refusal tests of T23a. Without the import, the same change gave 36 failed, from a `NameError`, so the import is part of this mutation.
- **Decision, item by item.**
  1. **Item 1, at the cause.** The class `_Parser` of `measure.py` moves to `__main__.py` as `RefusingParser`, together with `REFUSED`. The loop's `build_parser` builds one, and the measurement imports it from there.
     - It goes in `__main__.py` because `measure` already reads the loop's parser from it (`_loop_options`), and `__main__` imports nothing of `measure`. So there is no new module and no import cycle.
     - Its refusal is the usage and one fixed line. So nothing on stderr comes from `argv`, in any form, under any of the four `argparse.py` (Facts 7). The source reading of "Re-check of the plan fix: the parser's refusal", Facts 3, holds for this parser too, because it declares no deprecated argument.
     - The cost: a person who mistypes a flag of the loop gets the usage and `REFUSED`, not argparse's reason. The measurement made the same trade in T23a.
  2. **Item 2, closed by item 1.** It has no code of its own: the word reaches the loop's parser, which now writes only its usage and `REFUSED`. Its test runs `run` with the real CLI, and its mutation is item 1's. `_redact_text` stays. Its docstring drops the gap it named and says what it still covers (Facts 4).
  3. **Item 3, redact before the cut.** `run` raises with `_tail(_redact_text(log, cli_args))`. The whole output is redacted first, so a value that the CLI printed across lines is replaced whole, as it is or as `repr` writes it. The errors of `check_measurement` already go through `_redact_text` whole.
  4. **Item 4 stays as it is:** see "Item 4, the spawn window" below.
  5. **Item 5, catch the encoding error in the client.** `chat_completion` gains `except UnicodeEncodeError: raise LlmError("the request could not be encoded") from None`. The message is fixed and the cause is dropped, so neither the message of the exception, which names a character of the URL, nor its `object`, the request line, survives to the `logger.exception` of `core._to_server`.
     - **Why there, and what it covers.** The only exception class that escaped `chat_completion` with a part of the URL, over a fuzz of 10 URL shapes × 27 characters (private-use, emoji, non-Latin host, surrogate, control, space, percent, brackets and others), was `UnicodeEncodeError`, raised at `http/client.py`'s `request.encode('ascii')`. `ValueError` escaped only from `_completions_url`, whose messages are fixed, and the other `UnicodeError` was a label-too-long with no URL text. That fuzz varied only the URL. Round 2 found three errors outside it, from the proxy variables and from the `Location` of the answer (item 6 above), so the one catch did not close the class. Item 6 below replaces that claim, and the clause stays as one of the fixed messages of item 6.
     - `_completions_url` and `Request()` cannot raise with the URL: `Request()` (outside the `try`) raised for none of the validated shapes, and `_completions_url` already turns its only URL-bearing `ValueError` into a fixed sentence.
     - **The one that stays:** the traceback on stderr is still a traceback (`ERROR server stage failed ...`), and that is the loop's contract (a failed turn speaks the fallback and logs the error); only the URL is gone from it.
  6. **Item 6, one boundary in the client for the whole class.** A fix by exception type opened the next type three times: the parser's message in T23a, the `UnicodeEncodeError` in round 1, the tunnel, proxy and `Location` errors in round 2. Each fix assumed that the raise sites of `urllib` and `http.client` that quote the request can be listed. They cannot: the tunnel-host check is in 3.11.18, 3.13.18 and the distribution build of 3.12.3 on the local machine, and not in 3.11.14, 3.13.9 nor the upstream 3.12.3 ("Round 2 of the review", fact 4), so the list changes between patch releases, and even between two builds of one release. Two changes close the class by construction:
     - **The client lets no exception of the HTTP stack out.** In `chat_completion`, the build of the `Request`, the `open` and the `read` run in one `try`. The six clauses of known failures keep their fixed messages, and a last `except Exception` turns anything else into `LlmError("the request to the text server failed (<class>)")`, which names only the class of the exception. Every `LlmError` of the request is raised once its `except` clause is over, so the exception it replaces is not its context: the `HTTPError`, with its URL and its `Location`, or the `ValueError`, with the proxy URL, does not travel with it. That alone left the exception that the caller was handling as its context (finding 1 of round 3), so every raise of `llm.py` now goes through `_raise_alone`, which clears `__context__` ("Round 3 of the review"). `_completions_url` and `_validated_key` stay before the `try`, so their `ValueError` and `LlmError` keep their own messages; `_completions_url` also raises its fixed `ValueError` once its own clause is over, so the error of `urlsplit`, which quotes the netloc, is not its context (commit 10). The `encode` of the JSON body stays before the `try` too: the body holds the transcript, the model and the system prompt, never the URL nor the key.
     - **The redirect handler returns before urllib reads `Location`.** `http_error_302` of `HTTPRedirectHandler` parses `Location` with `urlparse` before it calls `redirect_request`, in every version read (fact 4). So `_NoRedirect` overrides `http_error_302` and rebinds `http_error_301`, `303`, `307` and `308` to it, because the base class binds them to its own method. The error falls through to `HTTPDefaultErrorHandler` with the original status. The catch-all alone would also hide the `Location` error, but as `(ValueError)` with no status; the handler keeps the status, and the tests pin it, so each change has its own red.
     - **Why the client, and not the core.** The client is the only code that holds the URL and the key and calls the HTTP stack, so every exception that can quote them is raised inside its `try`. The core cannot tell a secret from a useful message. A core that logged only the class of an unknown exception would also drop the fixed messages of the client (`HTTP 500`, the timeout), which are the diagnosis of a failed turn on Colab, and the traceback of a bug in any other stage. It would turn the contract "a failed turn speaks the fallback and logs the error" into "logs the class of the error", and it would close nothing that the client does not, since no other stage holds a secret. So the core keeps logging the traceback (fact 6), and its docstring now states the rule a stage must follow: a stage that holds a secret raises nothing that quotes it.
     - **The cost for debugging.** An unexpected exception of the HTTP stack loses its message. The log keeps its class, the frames of the `_raise_alone(failure)` line and of the `raise error` line of `_raise_alone` (round 3, fact 2), and the ERROR line with the transcript. Its message is exactly where the URL or the proxy password would be, so the trade is the one item 1 made for the parser's refusal. To see the message, a person repeats the call with the same environment and a synthetic URL.
     - **What it does not cover.** Through round 2, `_content` raised `from None` inside its clauses, so the `__context__` of its `LlmError` was the parse error, and a server that echoed the bearer and the path into a body that was not JSON left both in its `doc` (or, for a body whose bytes `json.loads` cannot decode, in the `object` of a `UnicodeDecodeError`; round 3, fact 2), in memory; `traceback.format_exception` did not print it, because `from None` suppresses the context (finding 2 of round 3). For the bearer: fact 2 of "Round 3 of the review" found it in that `doc` at `822c9e3`, where `test_the_key_never_appears_when_the_answer_echoes_it[bad_json]`, which reads the formatted traceback, passed. Round 3 sends those raises through `_raise_alone`, and that context is now `None` (round 3, fact 2). What stays, by the probes of round 3 on the local 3.12.3:
       - the traceback of an `LlmError` holds the frames it went through, and their locals still hold `base_url`, `url`, `key`, `headers` and `body` in `chat_completion`, and `body` in `_content` (round 3, fact 2). `traceback.format_exception`, which the client tests read with those frames, prints none of them;
       - two exceptions that `llm.py` does not raise itself keep the context Python gives them, the exception the caller is handling, and their traceback prints it (round 3, fact 3): the `RecursionError` that `json.loads` raises in `_content` for a body nested past the recursion limit, which neither the clause of `_content` nor those of the request catch (`_content` runs in the `else` of the `try`), and whose message holds no text of the body; and the `UnicodeEncodeError` that the `encode` of the body raises before the `try` for a transcript with a lone surrogate, whose message names the surrogate and its position, and whose `object` is the body, which holds no URL nor key, while the core logs the transcript anyway.
  - Rejected:
    - **redact the loop's stderr by the words of `argv`:** that is the redaction by case that never closed in T23a;
    - **`exit_on_error=False` and a catch of `argparse.ArgumentError`:** the exception carries argparse's message, which is built from `argv`. The caller would have to drop it, as `error` does now, and in more places;
    - **a new module for the class:** one more file for a class that `__main__.py` can hold;
    - **quote nothing of the CLI output in `run`:** a failing turn on Colab would then name no failure (principle 7);
    - **one more `except` clause for each type found:** the set changes between patch releases (item 6);
    - **log only the class of an unknown exception in the core:** see "Why the client, and not the core" in item 6.
- **What stays by case, and why it is out.** `_redact_text` is still a redaction by case. After F-05, on the real CLI, it covers only what the loop writes after its parse (Facts 4): the value of `--stt`, `--tts`, `--decision-dir` or another flag of `cli_args`, sometimes in a form of its own. A `runner`, the seam of the tests, may return any text, and that text gets the same redaction by case. This is out of F-05, for three reasons:
  - those values name a file or an id, and the message must name them so that a person can fix the command (`tests/test_pipeline_e2e.py` checks `entrada.txt`, `saida.wav`, `corrompido.wav` and `estereo.wav` in them);
  - the `--server-url` value is in none of them (Facts 4);
  - `run` adds `--in` and `--out` itself, after `cli_args`, so its own paths win. And `main` of the measurement passes `--stt` and `--tts` from its own flags, which the loop quotes whole with `repr`, a form that `_redact_text` hides.

  A URL in one of those messages is a URL given to the wrong flag. There, only the strings of six characters or more that `_hidden_strings` gives and that the message holds unchanged are hidden.
- **Item 4, the spawn window: stays as it is.** The `_run_cli` docstring keeps stating the limit, and "The spawn window" in "Round 4 of T23a" stays as written. Why:
  - **The window is small.** A T23b run spawns 18 CLIs (3 in the smoke, 15 in the full run). At most 0.95 ms each (Facts 5a), that is ≈ 17 ms per run, against ≈ 540 s of CLI time at A7 (18 × 30 s). So a cancel during the CLI phase lands in the window about 3 times in 100,000. On Colab this is `not run`.
  - **The harm is bounded.** One CLI outlives the measurement by one turn and ends by itself (Facts 5c). It writes its reply wav into `out/m4-audio/`. It holds what every CLI of the run holds, for one turn more: its argv with the server URL, and the environment of `_child_env`. In T23b that is the URL of the loopback fake, `http://127.0.0.1:<port>`, and no key. Against a real endpoint it is the same URL and key as every other CLI of that run, which writes neither to its output. No result is written, because a cancelled run writes no `m4-run.json`. No number changes.
  - **The fix costs more than the window.** `_run_cli` would have to leave `subprocess.run` for `Popen`, `communicate` and a kill of its own, with a pending-signal state in `_stop_on_signal`. That re-writes the stdlib kill-and-wait that R2 of T23a relies on. The three tests that patch `measure.subprocess.run` (`tests/test_pipeline_measure.py` lines 654, 682 and 730) would have to patch `Popen` instead. `pthread_sigmask` is not simpler, because the CLI would inherit the block (Facts 5d). That is about 1 h more and one more review round on the cancellation path, to close ≈ 17 ms per run.
  - **No run is waiting for it.** T23b runs now, from `5df8b37`, before F-05. Round 1 plans no other M4 run, except a re-run of T23b after a failure (principle 7).

  A later round that cancels long, unattended M4 runs can make it a task of its own, with Facts 5b as its red test.
- **Files:**
  - `src/hybrid_voice_kit/pipeline/__main__.py`:
    - in the module docstring, the paragraph that starts with `The exit status is 0` becomes:

      ```text
      The exit status is 0 when the turn ran, including a turn whose server stage
      failed: that turn speaks the fallback reply and logs ``route=server_error``.
      A command line the parser refuses is exit status 2 with the usage and one
      fixed line on stderr, neither taken from the command line
      (:class:`RefusingParser`). An unreadable input or an unusable output is exit
      status 2 with one line on stderr. Both are reported before the turn runs. The
      API key comes only from ``HVK_LLM_API_KEY``, read by
      :mod:`hybrid_voice_kit.pipeline.llm` at request time, and never reaches the
      log.
      ```

    - after `LOG_FORMAT = "%(levelname)s %(message)s"` and its blank line, add:

      ```python
      REFUSED = "the command line was refused; see the usage above, or --help"
      """The one line a refusal of :class:`RefusingParser` writes after the usage."""


      class RefusingParser(argparse.ArgumentParser):
          """An argparse parser whose refusal takes nothing from the command line.

          argparse builds the message of :meth:`error` from the word it refused, in
          the form its parsing left it: whole, after an ``=``, or after a one-letter
          flag (``-h--URL`` quotes ``--URL``), as it is or as :func:`repr` writes it.
          ``repr`` escapes a single quote only when the piece it quotes holds both
          quotes, so the form of a value depends on the text around it, and no
          redaction by the words of ``argv`` can know it. So :meth:`error` drops the
          message: it writes the usage, which argparse builds from the parser alone,
          and :data:`REFUSED`, then exits 2 as argparse does.

          The loop's parser and the parser of
          :mod:`hybrid_voice_kit.pipeline.measure` are of this class, and so are the
          two commands of the measurement, because ``add_subparsers`` builds them
          with the class of their parent. In the ``argparse.py`` of 3.11.14, 3.12.3,
          3.12.12 and 3.13.9, :meth:`error` is the only path to stderr of a parser
          that, like these, declares no deprecated argument (3.13 warns about
          those); the help goes to stdout.
          """

          def error(self, message):
              self.print_usage(sys.stderr)
              self.exit(2, f"{self.prog}: error: {REFUSED}\n")
      ```

    - in `build_parser`, `parser = RefusingParser(` in place of `parser = argparse.ArgumentParser(`.
  - `src/hybrid_voice_kit/pipeline/measure.py`:
    - remove `import argparse`, which has no other use (otherwise `ruff` reports `F401`), the `REFUSED` constant with its docstring, and the class `_Parser`;
    - after `from hybrid_voice_kit.pipeline import audio_io`, add `from hybrid_voice_kit.pipeline.__main__ import RefusingParser`;
    - in `_build_parser`, `parser = RefusingParser(` in place of `parser = _Parser(`;
    - in `run`, the raise of a non-zero exit uses `+ _tail(_redact_text(log, cli_args))` in place of `+ _redact_text(_tail(log), cli_args)` (commit 2). In its docstring, the end of the paragraph that starts with `The log is parsed as the CLI wrote it.` becomes:

      ```text
          ``cli_args``, which hides their values in it, whatever flag carried them.
          The whole output is redacted before its tail is cut, so a value the CLI
          printed across two lines is hidden as one.
      ```

    - in the docstring of `_redact_text`, the paragraph that starts with `It is a redaction by case, and it has a known gap` becomes:

      ```text
          It is a redaction by case, of what is left after the parsers: a refusal
          of the loop's parser, like one of the measurement's, takes nothing from
          ``argv`` (:class:`~hybrid_voice_kit.pipeline.__main__.RefusingParser`), and
          no message of the loop quotes the ``--server-url`` value. What the loop
          still quotes is the value of another flag, a path or an id, at times in a
          form of its own (a path with ``//`` collapsed, or only its parent), and
          there only the strings above that it holds are hidden.
      ```

    - nothing else changes: not `_hidden_strings`, `_hidden_values`, `_url_parts`, `_tail`, `_run_cli`, `_stop_on_signal` nor the run record.
  - `tests/test_pipeline_e2e.py`: after `test_a_bad_server_url_names_no_part_of_it_on_stderr`, add:

    ```python
    PLAIN_URL = "https://texto.private.invalid/v1/marcador-sintetico-de-segredo"

    HOSTILE_URL = (
        "https://usuario-sintetico:senha-sintetica'\\\n\x07resto-sintetico"
        '@texto.private.invalid/v1/marcador-sintetico-de-segredo"caminho'
    )
    """A synthetic URL with a backslash, a newline, a control character and both quotes."""

    LOOP_ARGV = ["--in", "entrada.wav", "--out", "saida.wav", "--server-model", MODEL]
    """Every required flag of the loop but the server URL, so each case fails on its URL word."""

    REFUSED_LOOP_LINES = {
        "ambiguous-prefix": lambda url: LOOP_ARGV + ["--server-=" + url],
        "unknown-flag-equals": lambda url: LOOP_ARGV + ["--server-url", "x", "--serverurl=" + url],
        "unknown-flag": lambda url: LOOP_ARGV + ["--server-url", "x", "--serverurl", url],
        "extra-word": lambda url: LOOP_ARGV + ["--server-url", "x", url],
        "invalid-float": lambda url: LOOP_ARGV + ["--server-url", "x", "--tau", url],
        "invalid-int-after-equals": lambda url: LOOP_ARGV + ["--server-url", "x", "--threads=" + url],
        "invalid-choice": lambda url: LOOP_ARGV + ["--server-url", "x", "--backends", url],
        "ignored-explicit-argument": lambda url: LOOP_ARGV + ["--server-url", "x", "--help=" + url],
        "suffix-of-h": lambda url: LOOP_ARGV + ["--server-url", "x", "-h--" + url],
        "single-dash": lambda url: LOOP_ARGV + ["--server-url", "x", "-" + url.split("://", 1)[1]],
        "double-dash": lambda url: LOOP_ARGV + ["--server-url", "x", "--" + url],
        "glued-to-the-flag": lambda url: LOOP_ARGV + ["--server-url", "x", "--server-url" + url],
        "after-double-dash": lambda url: LOOP_ARGV + ["--server-url", "x", "--", url],
    }
    """Command lines the loop's parser refuses, each on a word that holds the URL."""


    def _loop_refusal():
        """Return what a refusal of the loop's parser writes to stderr: its usage and one line."""
        parser = cli.build_parser()
        return parser.format_usage() + f"{parser.prog}: error: {cli.REFUSED}\n"


    def test_the_loop_parser_prints_none_of_the_message_argparse_built(capsys):
        """argparse builds the message of ``error`` from the words it refused, in forms of its own."""
        with pytest.raises(SystemExit) as info:
            cli.build_parser().error(f"argument --tau: invalid float value: {HOSTILE_URL!r}")

        captured = capsys.readouterr()
        assert info.value.code == 2
        assert captured.err == _loop_refusal()
        assert captured.out == ""


    @pytest.mark.parametrize("url", [PLAIN_URL, HOSTILE_URL], ids=["plain", "hostile"])
    @pytest.mark.parametrize("argv_of", REFUSED_LOOP_LINES.values(), ids=REFUSED_LOOP_LINES.keys())
    def test_a_refused_loop_command_line_is_reported_with_nothing_taken_from_it(capsys, argv_of, url):
        """The refusal is the usage and a fixed line, so no form of the URL can reach stderr."""
        with pytest.raises(SystemExit) as info:
            cli.main(argv_of(url))

        captured = capsys.readouterr()
        assert info.value.code == 2
        assert captured.err == _loop_refusal()
        assert captured.out == ""
    ```

  - `tests/test_pipeline_measure.py`:
    - add `from hybrid_voice_kit.pipeline import __main__ as cli` before `from hybrid_voice_kit.pipeline import audio_io, measure`. In `_refusal`, read `cli.REFUSED` in place of `measure.REFUSED`, which is gone;
    - after `test_a_refused_run_shows_the_usage_with_every_flag_of_run`, add this test (commit 1). It runs the real CLI in a subprocess, as `test_a_bad_server_url_leaks_no_host_to_the_result_or_the_error` already does:

      ```python
      def test_a_word_the_loop_parser_refuses_reaches_no_error_of_run(tmp_path):
          """The real CLI refuses ``-h--URL`` with its usage and a fixed line, so ``run`` quotes no part.

          argparse quotes the suffix ``--URL`` with :func:`repr`, which escapes the single quote of
          the URL because the suffix also holds a double quote: no string of the redaction matches it.
          """
          turns = [{"turn": 1, "text": "a", "expected_route": "local", "path": str(tmp_path / "t1.wav")}]
          cli_args = ["--stt", "a", "--tts", "b", "--server-url", "x", "--server-model", "m"]

          with pytest.raises(RuntimeError, match="exited 2") as info:
              measure.run(turns, 1, [*cli_args, "-h--" + HOSTILE_URL], tmp_path / "m4-run.json")

          for marker in CREDENTIAL_MARKERS:
              assert marker not in str(info.value)
          assert cli.REFUSED in str(info.value)
      ```

    - right after it, add this constant and test (commit 2):

      ```python
      NEWLINE_URL = (
          "https://usuario-sintetico:senha-sintetica\nresto-sintetico"
          "@texto.private.invalid/v1/marcador-sintetico-de-segredo"
      )
      """A synthetic URL with a newline in its password, which ``%s`` and an f-string print as it is."""


      def test_a_failed_turn_hides_a_value_the_cli_printed_across_two_lines(tmp_path):
          """The whole output is redacted before its tail is cut, so the two halves are hidden as one."""
          turns = [{"turn": 1, "text": "a", "expected_route": "local", "path": "t1.wav"}]
          log = f"ERROR refused {NEWLINE_URL}\n"

          with pytest.raises(RuntimeError, match="exited 2") as info:
              measure.run(
                  turns, 1, ["--server-url", NEWLINE_URL], tmp_path / "m4-run.json", runner=_logs([(2, log)])
              )

          for marker in CREDENTIAL_MARKERS:
              assert marker not in str(info.value)
          assert measure.REDACTED in str(info.value)
      ```

  - `docs/PLAN.md`: the F-05 Status and boxes.
  - Round 1 of the review added, beyond the list above:
    - `src/hybrid_voice_kit/pipeline/llm.py`:
      - in `chat_completion`, `except UnicodeEncodeError: raise LlmError("the request could not be encoded") from None`, after the `http.client.HTTPException` clause and before the `OSError` one;
      - in the module docstring, the sentence on the failure modes names the encoding error, and a sentence says why the client catches it instead of letting the loop log its traceback.
    - `tests/test_llm.py`: `UNENCODABLE_MARKER`, and `test_a_url_the_request_cannot_encode_raises_without_echoing_it` over three shapes of the unencodable character, which pins the fixed message, the absent cause and the absent marker in `str`, `repr` and the traceback.
    - `tests/test_pipeline_e2e.py`: `ENCODING_URL_MARKER`, `UNENCODABLE_CHARACTER` and `test_a_server_url_the_request_cannot_encode_writes_nothing_of_it`, which runs the CLI in a subprocess as the reviewer asks.
    - `tests/test_pipeline_measure.py`: the log of `test_a_failed_turn_hides_a_value_the_cli_printed_across_two_lines` becomes the seven-line log of the review's note below, and the comparison is the whole tail.
  - Round 2 of the review added:
    - `src/hybrid_voice_kit/pipeline/llm.py`: `_NoRedirect` overrides `http_error_302`, in place of `redirect_request`, and rebinds the four other statuses to it; in `chat_completion`, the `Request` inside the `try`, each clause assigning `failure`, a last `except Exception` clause, an `else` that returns `_content(body)`, and `raise failure` after the `try`; the paragraphs of the module docstring on failures and on redirects, and the `LlmError` docstring.
    - `src/hybrid_voice_kit/pipeline/core.py`: one sentence of the module docstring.
    - `tests/test_llm.py`: `REDIRECT_STATUSES`, so the redirect test also covers 307 and 308; `test_a_redirect_raises_its_status_without_reading_its_location`; `PROXY_URL`, `PROXY_MARKERS`, `LONG_LABEL`, `_RaisingOpener`, `HTTP_STACK_ERRORS` and `test_any_other_exception_of_the_request_leaves_as_an_llm_error_with_its_class_only`; `__context__ is None` in the tests of the status, the redirect, the malformed answer, the encoding error and the timeout; the encoding test also checks the escaped form of the character, and its docstring says what the exception holds.
    - `tests/test_pipeline_e2e.py`: an `env` parameter of `_run_cli`; `PATH_MARKER`, `BEARER`, `PROXY_URL`, `REQUEST_MARKERS`, `LLM_ERROR_LINE`, `_location_reflecting`, `_ClosingProxy`, the two proxy cases, `HTTP_STACK_CASES` and `test_a_request_the_http_stack_refuses_puts_nothing_of_it_on_stderr`; the round-1 encoding test also checks the escaped form, and its docstring says what the exception holds.
    - `tests/test_pipeline_measure.py`: the docstring of the seven-line test (finding 4 of round 2).
    - commit 9: in `tests/test_llm.py`, `OTHER_FAILURE` and the messages each case accepts, so the long-label case accepts the encoding message of 3.13 too; in `tests/test_pipeline_e2e.py`, the docstring of the tunnel case names the builds that check the tunnel host and marks what happens without the check as not run.
    - commit 10: in `llm.py`, `_completions_url` sets `parts = None` in its `except` clause and raises after it; in `tests/test_llm.py`, `NFKC_HOST_MARKER` and `test_a_base_url_that_urlsplit_refuses_keeps_nothing_of_its_error`.
    - commit 11: the docstrings of `llm.py` and `_NoRedirect` say that a malformed `Location` is quoted by its host between brackets, that the request line names the whole URL through an HTTP proxy, and that from 3.13 the IDNA codec raises `UnicodeEncodeError` too.
  - Round 3 of the review added:
    - commit 13: in `llm.py`, `_raise_alone`, and every raise of the module through it (`_raise_alone(failure)` after the `try`, the two of `_completions_url`, the one of `_validated_key` and the three of `_content`, two of which drop `from None`), `_NO_CONTENT`, a docstring of `_content`, the docstring of `_completions_url`, the comment above `_raise_alone(failure)`, and the paragraph of the module docstring on the context; in `tests/test_llm.py`, the imports of `http.client` and `urllib.error`, `CALLER_MARKER`, `STACK_MESSAGE`, three messages, `_open_raises`, `_server_answers`, `_calls_with`, `RAISE_SITES` and `test_an_error_raised_while_the_caller_handles_another_has_no_context`;
    - commit 14: in `tests/test_llm.py`, `_a_request_its_constructor_refuses`, as a fourth case of `HTTP_STACK_ERRORS`, and the docstring of that dict;
    - commit 15: the paragraph of the module docstring of `llm.py` on the IDNA codec, and the docstring of `_host_label_too_long`;
    - commit 16: the docstring of `_content`, which names the `object` of a `UnicodeDecodeError` next to the `doc` of a `JSONDecodeError`.
  - No change to `colab/`, `tests/test_colab_scripts.py`, `tests/fake_llm.py`, `pyproject.toml`, `real.py`, `bench/`, `decision/` or `docs/BENCHMARKS.md`.
  - Lines of earlier tasks that this changes: `measure.REFUSED` and `measure._Parser` are gone, and the tests read `cli.REFUSED`. The "Re-check rule of the plan fix" of T23a changed a box of "Acceptance of round 4 of T23a" to `grep -cF 'class _Parser(argparse.ArgumentParser)' src/hybrid_voice_kit/pipeline/measure.py` printing `1`. After F-05 that grep prints `0`, and `class RefusingParser(argparse.ArgumentParser)` is in `__main__.py` once instead. "Round 4 of T23a" stays as written, because it records the state at T23a.
- **Commits,** in order, on top of the `docs(plan)` commit that adds this section, called `<plan>` below. Each commit has its red step before its code and its green step after:
  1. `fix(pipeline): refuse a loop command line without quoting it`: the `__main__.py` and `measure.py` changes of item 1 (the docstring paragraph of `_redact_text` included), the e2e tests, the `cli` import, `_refusal`, and `test_a_word_the_loop_parser_refuses_reaches_no_error_of_run`. Red: add `REFUSED` to `__main__.py` and the tests first. `.venv/bin/python -m pytest -q tests/test_pipeline_e2e.py tests/test_pipeline_measure.py` gives 28 failed, 146 passed. Green: 174 passed.
  2. `fix(pipeline): redact the whole CLI output before cutting its tail`: `NEWLINE_URL` and `test_a_failed_turn_hides_a_value_the_cli_printed_across_two_lines` first, then the `run` change and its docstring. Red: 1 failed, 174 passed. Green: 175 passed.
  3. `docs(plan): record F-05 in its Status`.
  4. `fix(pipeline): turn a request the HTTP stack cannot encode into an LlmError` (round 1 of the review, finding 1): `UNENCODABLE_MARKER` and the client test in `tests/test_llm.py`, `ENCODING_URL_MARKER`, `UNENCODABLE_CHARACTER` and the subprocess test in `tests/test_pipeline_e2e.py`, then the `except UnicodeEncodeError` clause and the `llm.py` docstring. Red: 3 failed of the new client test and 1 of the new e2e test. Green: all 4 pass. One commit, because the message and the guarantee it restores are one change.
  5. `test(pipeline): compare the whole tail of a seven-line log` (round 1 of the review, finding 2): the seven-line log and the whole-tail comparison in `test_a_failed_turn_hides_a_value_the_cli_printed_across_two_lines`. Red: the test already passes on the tip, and the conditional mutant of the review's note below makes it fail; this commit has no product change.
  6. `fix(pipeline): refuse a redirect before urllib reads its Location` (round 2 of the review, finding 2): the two `Location` tests of `tests/test_llm.py` and the two `Location` cases of the CLI test first, then the handler and its docstring. Red: `tests/test_llm.py tests/test_pipeline_e2e.py` gave 12 failed, 99 passed. Green: 111 passed.
  7. `fix(pipeline): let no exception of the HTTP stack leave the client` (round 2, findings 1 and 3): the client test of the other exceptions, the `__context__` checks, the two proxy cases of the CLI test and the two encoding-test docstrings first, then the `try`, the clauses, `raise failure` and the docstrings of `llm.py` and `core.py`. Red: 22 failed, 94 passed. Green: 116 passed.
  8. `test(pipeline): say what each order leaves in the tail of the seven-line log` (round 2, finding 4): that docstring only.
  9. `test(pipeline): keep the tunnel and long-label cases true on 3.11 and 3.13`: after fact 4 read the sources of the CI versions, the long-label case accepts either fixed message, and the docstring of the tunnel case names the builds that check the tunnel host. 849 passed before and after: no count changes on 3.12.3.
  10. `fix(pipeline): keep the urlsplit error off a refused base_url`: the client test first, then `_completions_url`. Red: `tests/test_llm.py` gave 1 failed, 52 passed. Green: 53 passed, and 850 in the suite.
  11. `docs(pipeline): say what the urllib errors quote, as observed`: docstrings of `llm.py` only.
  12. `docs(plan): record round 2 of the F-05 review`: findings 3–5 in this section, item 6, "Round 2 of the review" and its re-check rule.
  13. `fix(pipeline): raise every client error with no context` (round 3, findings 1 and 2), `975ea92`: the client test of the caller's exception first, then `_raise_alone` and its seven call sites, and the docstrings. Red: 14 failed. Green: 14 passed.
  14. `test(pipeline): make the Request line fail inside the client's try` (round 3, finding 4), `bcc0d6f`: one case of `HTTP_STACK_ERRORS`. It passes on `975ea92`, and the mutation that moves the `Request` line above the `try` makes it fail; this commit has no product change.
  15. `docs(pipeline): say which IDNA error of 3.13 holds the whole host` (round 3, finding 3), `340af5d`: two docstrings.
  16. `docs(pipeline): say where the parse error of a body keeps it` (round 3, finding 2), `662eca2`: the docstring of `_content`.
  17. `docs(plan): record round 3 of the F-05 review`: this section only.

  The counts are those of `5df8b37` (Facts 7). If a commit between `5df8b37` and `<plan>` changes these two test files, every count moves by the same amount, and the differences stay the same: 28 tests that fail and then pass in commit 1, and 1 in commit 2. The whole suite gains 28 in commit 1 and 1 in commit 2: 825 and 826 on top of `5df8b37`. Round 1 of the review adds 4 passed in commit 4 (the three client cases and the one e2e case) and none in commit 5. Round 2 adds 14 in commit 6 (the 10 cases of the `Location` test, 307 and 308 of the redirect test, and the 2 `Location` cases of the CLI test), 5 in commit 7 (3 client cases and 2 CLI cases), 1 in commit 10, and none in commits 8, 9, 11 and 12. Round 3 adds 14 in commit 13, 1 in commit 14, and none in commits 15, 16 and 17. Each message gives the why. No push: the orchestrator orders it.
- **Proof:**
  - The e2e tests prove that every refusal of the loop's parser is exactly its usage and `REFUSED`, on 13 refused lines with a plain URL and with one that holds a backslash, a newline, a control character and both quotes, and on a direct call of `error`.
  - The `run` tests prove the two paths of items 2 and 3: the real CLI behind `run`, and a `runner` whose log splits a value across lines.
  - Round 1 of the review, finding 1: the CLI in a subprocess, on a synthetic URL whose path holds a private-use character, exits 0 with `route=server_error`, writes the reply wav, and puts neither the character, the path marker nor `UnicodeEncodeError` on stderr or stdout. The client test pins the fixed message, the absent `__cause__` and the absent marker for three unencodable characters, and a mutation that removes the clause makes its three cases fail and the e2e case fail.
  - Round 1 of the review, finding 2: the new log holds six entries on seven physical lines, and the entry with the URL spans the third and the fourth. Cut first, the five-line tail starts at the third line and keeps both halves, `https://usuario-sintetico:senha-sintetica | resto-sintetico@<redacted>/<redacted>`, because the redaction after the cut hides only their host and path. Redacted first, the value is one `<redacted>` on one line, and the tail is the five lines the test compares whole. The old log was one entry on two physical lines, so the mutant that cuts first only for logs of more than five lines never cut it: the old test passes under that mutant, and the new one fails ("Round 2 of the review", fact 5).
  - Round 2 of the review: the CLI in a subprocess, on the reviewer's four scenarios (the tunnel to a host with `%00` through a loopback proxy that closes each connection, an `http_proxy` with no authority, and a 302 whose `Location` holds the path segment or the bearer between brackets), exits 0 with `route=server_error`, writes the reply wav, prints one traceback, which ends with one `LlmError` line, and puts no marker of the path, the bearer, the tunnel host or the proxy URL on stderr or stdout. The `Location` cases also pin `the text server returned HTTP 302`, and the proxy case pins `(ValueError)`. The tunnel case pins only the class, because 3.11.14, 3.13.9 and the upstream 3.12.3 have no tunnel-host check, and there the `LlmError` has another message (not run).
  - Round 2 of the review: the client tests pin the status and its message for the five redirect statuses with each reflected value; the message that names only the class for a `ValueError` and a `TypeError`, and for a host label too long for IDNA either that message with `(UnicodeError)` or, from 3.13, the encoding message; and `__context__ is None` in the tests that enter the `HTTPError`, `TimeoutError`, `HTTPException`, `UnicodeEncodeError` and last clauses, and for a `base_url` that `urlsplit` refuses. No test of round 2 that checks `__context__` enters the `URLError` clause, the `OSError` clause, a clause of `_content` or the key check (round 3, fact 4). The `TypeError` case is the one that catches a last clause narrowed to `ValueError`, since `UnicodeError` is a `ValueError`.
  - Round 3 of the review: the client test of the caller's exception calls `chat_completion` inside an `except` clause whose error holds the path marker and the key, in 14 cases: the eight `except` bodies of the request (`HTTPError` from a loopback 500, then, raised by a stand-in for `open`, `TimeoutError`, `URLError` with a timeout as its reason and without, `HTTPException`, `UnicodeEncodeError`, `OSError` and a `TypeError` for the last clause), the key check, the three errors of `_content` (the body that is not JSON carries the bearer back), and the two refusals of `base_url`. Each pins its class and message, no `__cause__`, no `__context__`, and no marker in `str`, `repr` and the traceback. The trace of that test alone enters each of the eight bodies once (round 3, fact 4). The case `a-request-its-constructor-refuses` of `HTTP_STACK_ERRORS` makes the `Request` line raise, through a stand-in for `Request`.
  - The CI runs the suite on 3.11 and 3.13 only. The four `argparse.py` of Facts 7 ran only on the local machine.
  - Nothing here runs on Colab, and no model runs.
- **Not in scope:** item 4 (above); the by-case remainder of `_redact_text` (above); the six-character floor; the parsers of `bench/` and `decision/`, which take no URL, token or key (Facts 6); the run record (`redact_command_line`); the frames that the traceback of an `LlmError` holds, the `RecursionError` of a body nested past the recursion limit and the `UnicodeEncodeError` of the encode of the body (item 6, "What it does not cover"); any change to `colab/m4_run.sh`, the T23b block, or anything T23b reads; a Colab run; the push.
- **Acceptance:**
  - [x] Commit 1's 28 new tests fail before its code and pass after it. Commit 2's test fails before its change and passes after it. Any other count is a BLOQUEIO for the orchestrator, and nothing more is committed.
  - [x] Round 1 of the review: commit 4's new client test fails on 3 cases and its e2e test fails on 1 before the `except UnicodeEncodeError` clause, and all 4 pass after it. Commit 5's test passes on the tip and fails under the conditional mutant of the review's note below. The whole suite gives 830 passed on the round-1 tip: 826 at `9b19950`, plus the 4 of commit 4.
  - [x] Round 1 of the review: `grep -rnF 'UnicodeEncodeError' src/hybrid_voice_kit/pipeline/` lists only the `except` clause and the docstring line of `llm.py`, and no `raise` of it. At `822c9e3`, the tip of round 2, it listed four lines of `llm.py`, not the three this box said: the `except` clause, the lines of the module docstring on the encoding error and on the IDNA codec, and the docstring of `_validated_key` (finding 5 of round 3). At `340af5d` and at `662eca2`, the code tip of round 3, each on a clean copy of `git archive`, it lists the same four lines of `llm.py`: `41` (the encoding error) and `49` (the IDNA codec) of the module docstring, `190` (the `except` clause) and `276` (the docstring of `_validated_key`); still no `raise` of it. The `docs(plan)` commit of round 3 changes only `docs/PLAN.md`.
  - [x] The four mutations of Facts 7, each run on the tip as written there (the fourth with `import argparse` back) and then undone with `git checkout -- <file>`, give 28 failed of the 29 new tests, 58 failed in the suite, 1 failed of the 29, and 30 failed in the suite.
  - [x] `grep -rnF --include='*.py' 'argparse.ArgumentParser(' src/hybrid_voice_kit/pipeline/` prints nothing. `grep -cF 'class RefusingParser(argparse.ArgumentParser)' src/hybrid_voice_kit/pipeline/__main__.py` and `grep -cF '_tail(_redact_text(log, cli_args))' src/hybrid_voice_kit/pipeline/measure.py` print `1`. `grep -cE 'class _Parser|^REFUSED' src/hybrid_voice_kit/pipeline/measure.py` prints `0`.
  - [x] Each part of F-05 is checked over its own range. `git diff --stat da9b331..c5c2c8a` lists only `src/hybrid_voice_kit/pipeline/__main__.py`, `src/hybrid_voice_kit/pipeline/measure.py`, `tests/test_pipeline_e2e.py`, `tests/test_pipeline_measure.py` and `docs/PLAN.md`. Round 1, `git diff --stat 9b19950..b309e56`, lists `src/hybrid_voice_kit/pipeline/llm.py`, `tests/test_llm.py`, `tests/test_pipeline_e2e.py`, `tests/test_pipeline_measure.py` and `docs/PLAN.md`. Round 2, `git diff --stat b309e56..` on its tip, lists `src/hybrid_voice_kit/pipeline/core.py`, `src/hybrid_voice_kit/pipeline/llm.py`, `tests/test_llm.py`, `tests/test_pipeline_e2e.py`, `tests/test_pipeline_measure.py` and `docs/PLAN.md`. The whole range from `da9b331` lists those eight files and one more that is not of F-05: `docs/BENCHMARKS.md`, which `9b19950` (round 2 of T23c, approved) changed between `c5c2c8a` and `c6c9549`; in that range `docs/PLAN.md` also holds the one line of `0a032e3`, the other commit of that round. `git diff da9b331 -- colab tests/test_colab_scripts.py tests/fake_llm.py pyproject.toml` prints nothing. (`da9b331` stands for `<plan>`: T23c added the benchmark files between `f9c4295` and this task, and they are not part of these diffs.)
  - [x] `.venv/bin/python -m pytest -q` is green, with 29 more passed than at `<plan>`, 33 more after round 1 of the review (the 29 plus the 4 of commit 4), 53 more after round 2 (the 33 plus the 19 of commits 6 and 7 and the 1 of commit 10): 850 passed, and 68 more after round 3 (the 53 plus the 14 of commit 13 and the 1 of commit 14): 865 passed. `.venv/bin/ruff check .` is clean, and `bash -n colab/m4_run.sh` passes.
  - [x] Each commit has a blank line after its title, and `git log -1 --format=%B <sha> | grep -ciE 'co-authored'` prints `0` for each.
  - [x] Round 2 of the review: commit 6's new tests give 12 failed before the handler and pass after it, and commit 7's give 22 failed before its code and pass after it. The seven mutations of "Round 2 of the review", on `374286f`, give the counts written there. `grep -cF 'except Exception as error:' src/hybrid_voice_kit/pipeline/llm.py` prints `1`, and `grep -cF 'def redirect_request' src/hybrid_voice_kit/pipeline/llm.py` prints `0`. `grep -cF 'raise failure' src/hybrid_voice_kit/pipeline/llm.py` printed `1` at `374286f`; commit 13 replaced that line, and at `662eca2` it prints `0` and `grep -cF '_raise_alone(failure)'` prints `1`. Commit 10's test gives 1 failed before its change and passes after it, and the suite gives 850 passed.
  - [x] Round 3 of the review: commit 13's new test gives 14 failed before its code and 14 passed after it, and the four mutations of "Round 3 of the review" give the counts written there. On `662eca2`, `grep -nE '^\s*raise\b' src/hybrid_voice_kit/pipeline/llm.py` lists only the two lines of `_raise_alone`, `raise error` and `raise`, and `grep -cF 'from None' src/hybrid_voice_kit/pipeline/llm.py` prints `0`.
  - [x] The CI run of the pushed tip is `success` for `tests (3.11)` and `tests (3.13)`. Pushed on 2026-11-29 at `7a1469e`; run `46319719758` on `7a1469e5ab50bbbb039f2395f668439515841dd5` is `success` for both.
- **Round 1 of the review, its findings and its proof.** 2026-11-29, on the local machine (Linux x86_64, 8 CPUs, Python 3.12.3), on `9b19950`, which holds `64b8420`, `b6d886b`, `c5c2c8a` and the approved round 2 of T23c (`0a032e3`, `9b19950`). The review returned CHANGES with one blocking finding and one note; both are fixed, and nothing else.
  1. **Blocking: the encoding error, item 5 above.** The reviewer ran the CLI with a synthetic WAV, the stub backends, `--tau 2` and `--server-url $'http://127.0.0.1:0/v1/<char>'`: exit 0, `route=server_error`, and `UnicodeEncodeError: 'ascii' codec can't encode character '<char>'` on stderr, with the character from the URL path. I reproduced it at `9b19950` with the private-use character `U+E001`. A fuzz over 10 URL shapes × 27 characters found `UnicodeEncodeError` as the only class that escaped `chat_completion` with a part of the URL (round 2 found three more outside the URL: item 6); `ValueError` escaped only from `_completions_url`, with fixed messages, and `Request()` raised for no validated shape. The fix is one clause in `chat_completion` and two docstring sentences.
     - Red: the new client test gave 3 failed, the new e2e test 1 failed. Green: 4 passed.
     - Mutation, on a copy of the working tree with `PYTHONPATH=<copy>/src`, `PYTHONDONTWRITEBYTECODE=1` and `-p no:cacheprovider`: the `except UnicodeEncodeError` clause removed gives 3 failed of the client test and 1 failed of the e2e test.
  2. **Note: the weak test, commit 5.** A mutant that cuts before redacting, but only for logs of more than five lines, passed all 175 tests of the two files. The old log was one entry on two physical lines, the URL broken by its newline, so that mutant never cut it. The extended log holds six entries on seven lines, with the entry of the URL on the third and the fourth. Cut first, the five-line tail starts at the third line and keeps both halves, with only their host and path redacted; redacted first, the value is one `<redacted>`, and the tail is the five lines that the test compares whole. (Round 2 of the review corrected this note, which had the two orders the other way round.)
     - Mutation, the reviewer's conditional mutant, on its own copy: the old one-line test passes (1 passed), the new test fails on `usuario-sintetico` in the error. So the new test is the one that catches the mutant the old one missed.
- **Round 1 of the review, the counts on the tip.** Commit 4: `tests/test_llm.py tests/test_pipeline_e2e.py` gave 3 failed of the client test and 1 of the e2e test before the clause, and 4 passed after it; the whole suite gave 830 passed (826 at `9b19950`, plus the 4 of commit 4). Commit 5 changes a test only: 830 passed. Ruff was clean and `bash -n colab/m4_run.sh` passed at both commits, also on a clean copy of `git archive HEAD`.
- **Round 2 of the review, its findings.** 2026-11-29, on the local machine (Linux x86_64, 8 CPUs, Python 3.12.3), on `b309e56`. The review returned CHANGES with five blocking findings, and found the two of round 1 fixed. The planner fixed all five itself, in `68cf775`, `f3291f4`, `571e454`, `cb09287`, `6b11edf` and `374286f`, and in the `docs(plan)` commit right after `374286f`.
  1. **Blocking: the proxy errors quote the URL** (`llm.py:131` of `c6c9549`). Item 6 of "Where it comes from"; closed by the client boundary of item 6 of the Decision, commit 7.
  2. **Blocking: a malformed `Location` quotes the request** (`llm.py:53` and `PLAN.md:2139` of `c6c9549`). Closed by the handler of item 6, commit 6. Item 5 of the Decision now says where its claim stopped holding, and item 6 replaces it.
  3. **Blocking: the description of the encoding error exceeds what was observed** (`llm.py:16`, `tests/test_pipeline_e2e.py:395`, `PLAN.md:2088`). The `llm.py` docstring now lists the treatment as the code has it. That docstring, the two test docstrings and item 5 of "Where it comes from" say what fact 3 shows: with no proxy, the `object` holds the request line with the path and not the host, and the message names the character in its escaped form. Commit 11 adds that through an HTTP proxy the line names the whole URL. The CLI test and the client test now also check that escaped form (commit 7).
  4. **Blocking: the plan inverts the result of the mutation** (`PLAN.md:2366` and `PLAN.md:2384` of `b309e56`). Fact 5. The Proof bullet, note 2 of round 1 and the docstring of the test (commit 8) now describe it as it runs.
  5. **Blocking: the diff of the whole task lists one more file** (`PLAN.md:2376` of `b309e56`). The diff box of Acceptance now checks each part over its own range and names `docs/BENCHMARKS.md` as the one file of `9b19950` in the whole range.
- **Round 2 of the review, the facts.** The planner ran these on 2026-11-29 on the local machine, with synthetic markers only (`usuario-sintetico`, `senha-sintetica`, `host-sintetico`, `proxy-sintetico`, `marcador-sintetico-de-caminho`, the bearer `sk-test-marcador-sintetico-de-bearer`, `porta-sintetica`), every server and proxy on loopback, and `.invalid` hosts that no request reached.
  1. **The probe at `b309e56`.** A script, run with `python -I` and `PYTHONDONTWRITEBYTECODE=1` with the `src` of a clean copy of `git archive b309e56` put first on `sys.path`, called `chat_completion`, then `core.run_turn` with `llm.server_stage` and a DEBUG handler on `hybrid_voice_kit`, for 19 shapes of the URL, of the proxy variables and of the answer. It looked for the markers in `str`, `repr` and the formatted traceback of the exception, and in the log.
     - Four put a marker in the exception and in the log. The tunnel to `https://host-sintetico%00.invalid/v1`, with `https_proxy` on a loopback listener that accepts and closes: `ValueError: Tunnel host can't contain control characters 'host-sintetico\x00.invalid'`. `http_proxy=http:/usuario-sintetico:senha-sintetica@proxy-sintetico.invalid:3128`: `ValueError: proxy URL with no authority: '…'`, with the user, the password and the host. A loopback server answering 302 with `Location: http://[<value>]/`, where the value is the path segment or the bearer it received: `ValueError: '<value>' does not appear to be an IPv4 or IPv6 address`.
     - Three left as another class, with no marker: a host label of 64 characters, in the URL or in the proxy (`UnicodeError: label empty or too long`), and `Location: //[<value>` (`ValueError: Invalid IPv6 URL`).
     - Twelve were already an `LlmError` with a fixed message: a proxy with an unclosed IPv6 bracket, a nonnumeric port, a port out of range or a control character in its host; a nonnumeric tunnel port; a `Location` with a `javascript:` scheme or with a control character in its path, which urllib answers with an `HTTPError` of the 302; a port out of range or nonnumeric in the URL; and a control character, a space or a private-use character in the path.
  2. **The same probe on the code of `f3291f4`:** all 19 are an `LlmError`, with no marker. The two proxy shapes of the first bullet give `the request to the text server failed (ValueError)`, its two `Location` shapes and `//[` give `the text server returned HTTP 302`, and the two long labels give `(UnicodeError)`.
  3. **The encoding error, without the client.** `urllib.request.build_opener().open` of a POST to `http://127.0.0.1:<closed port>/v1/marcador-sintetico-de-encoding<U+E001>/chat/completions` raised `UnicodeEncodeError`. Its `object` was `'POST /v1/marcador-sintetico-de-encoding\ue001/chat/completions HTTP/1.1'`: the path, and neither the host nor the port. Its `str` was `'ascii' codec can't encode character '\ue001' in position 39: ordinal not in range(128)`. The formatted traceback held neither the path marker, nor the raw character, nor `127.0.0.1:<port>`; its last line was that message, with the character in its escaped form.
  4. **The raise sites change between patch releases.** `Lib/http/client.py` and `Lib/urllib/request.py` of 3.11.14, 3.11.18, 3.12.3, 3.13.9 and 3.13.18 were read from `raw.githubusercontent.com` at their tags, and those of 3.12.3 also from the local stdlib, which the distribution builds. `grep -c 'Tunnel host'` in `http/client.py` prints `1` in 3.11.18, 3.13.18 and the local 3.12.3, where the check runs in `_tunnel`, once the connection to the proxy is open, and `0` in 3.11.14, 3.13.9 and the upstream tag v3.12.3: the local build has it as a backport. The message of `f3291f4` names 3.12.3 in that local sense, and commit 9 corrects the docstring of the tunnel case that did the same. `proxy URL with no authority: %r` is in the `request.py` of all six, and in the four tags other than v3.12.3 and in the local 3.12.3 `http_error_302` of `HTTPRedirectHandler` calls `urlparse(newurl)` before `redirect_request`. `Lib/encodings/idna.py` of 3.11.14, 3.11.18, 3.13.9 and 3.13.18, read the same way, raises `UnicodeError("label empty or too long")` for a label of more than 63 characters in 3.11 and the local 3.12.3, and a `UnicodeEncodeError` in 3.13. Round 3 corrected the end of this sentence, which gave that error the label as its `object` on every path (finding 3 of round 3; fact 5 of "Round 3 of the review"): for an ASCII host name, the path of the long-label case, `Codec.encode` raises it itself with the whole name as its `object`; for a name that is not ASCII, `Codec.encode` calls `ToASCII` label by label and raises a new one over the whole name in place of its error. The error that `Codec.encode` delivers therefore has the whole name as its `object` on both paths, while the error of `ToASCII` may hold the normalized label, after `nameprep`, rather than the label it received. The CI run of `5df8b37` (run 46301392982) set up CPython 3.11.18 and 3.13.18.
  5. **The tail of the seven-line log.** Under the reviewer's conditional mutant (cut first for logs of more than five non-empty lines, redact first otherwise), on its own copy of `571e454`, `_redact_text(_tail(log), …)` gave `ERROR refused https://usuario-sintetico:senha-sintetica | resto-sintetico@<redacted>/<redacted> | INFO stage=stt ms=3.0 | INFO stage=decide ms=4.0 | INFO stage=tts ms=5.0`, and `_tail(_redact_text(log, …))` gave `INFO stage=vad ms=2.0 | ERROR refused <redacted> | INFO stage=stt ms=3.0 | INFO stage=decide ms=4.0 | INFO stage=tts ms=5.0`. The test failed under it (1 failed, 115 passed in `tests/test_pipeline_measure.py`), and the test of `223b0cb^`, whose log is one entry on two physical lines, passed (1 passed).
  6. **What the core logs.** `core._to_server` calls `logger.exception("server stage failed for the transcript %r", transcript)`: an ERROR line with the transcript, then the traceback of the exception as the stage raised it, with its chain unless the chain is suppressed. At `b309e56`, the markers of fact 1 reached the log through the last line of that traceback, the message of the exception.
- **Round 2 of the review, the counts and the mutations.** Each count comes from `.venv/bin/python -m pytest -q -p no:cacheprovider`.
  - Commit 6: `tests/test_llm.py tests/test_pipeline_e2e.py` gave 12 failed, 99 passed with the code of `b309e56`: the 10 new client cases, on the `ValueError`, and the 2 `Location` cases of the CLI test, on the marker. After the handler: 111 passed, and 844 in the suite (830 plus 14).
  - Commit 7: 22 failed, 94 passed with the code of `68cf775`: the 3 cases of the new client test, the 2 proxy cases of the CLI test on the marker, and 17 checks of `__context__ is None` in the tests of the status, the redirect, the malformed answer, the encoding error and the timeout, which passed before. After the code: 116 passed, and 849 in the suite.
  - Commit 8 changes a test docstring, and commit 9 a docstring and the messages that one case accepts: 849 passed at each. Commit 10: `tests/test_llm.py` gave 1 failed, 52 passed before the change of `_completions_url`, on `__context__ is None`, and 53 passed after it; 850 in the suite. Commits 11 and 12 change docstrings and the plan: 850 passed.
  - Every count of this round is of the local 3.12.3. Nothing ran on 3.11 or 3.13: the push is the first run of these tests there, and commit 9 rests on a reading of their sources (fact 4).
  - The mutations ran each on its own copy of `git archive 374286f`, the code of the tip, with `PYTHONPATH=<copy>/src`, `PYTHONDONTWRITEBYTECODE=1` and `-p no:cacheprovider`. Each count is the same in `tests/test_llm.py tests/test_pipeline_e2e.py` and in the suite:
    - `_NoRedirect` with `redirect_request` returning `None` again: 12 failed. These are the 10 client cases, on the status, since the catch-all now gives `(ValueError)`, and the 2 `Location` cases of the CLI test, on the logged message.
    - only `http_error_302` overridden, without the line that rebinds the four others: 10 failed. These are the 8 `Location` cases of 301, 303, 307 and 308, and `test_a_redirect_is_not_followed` for 301 and 303, whose POST the base class follows to the target.
    - the `except Exception` clause removed: 5 failed, the 3 client cases and the 2 proxy cases of the CLI test;
    - that clause narrowed to `except ValueError`: 1 failed, the `TypeError` case;
    - that clause raising `LlmError(...) from None` in place of assigning `failure`: 3 failed, the 3 client cases, on `__context__ is None`;
    - the `except UnicodeEncodeError` clause of round 1 removed: 4 failed, the 3 cases of the round-1 client test and its CLI test, since the encoding error now gets the message of the last clause;
    - `_completions_url` raising its fixed `ValueError` `from None` inside its clause again: 1 failed, the test of commit 10.

    On 3.13, by the source of `encodings/idna.py`, the long-label case would pass under the removed catch-all, since the clause of the encoding error answers it there (not run).
  - Through round 2, no test made the `Request` line raise: for a URL that `_completions_url` accepts, `Request()` raised for no shape of the round-1 fuzz. This bullet said that no test covered that line, which was wrong: the tests ran it 42 times and none made it raise (finding 4 of round 3; fact 4 of "Round 3 of the review"). It is inside the `try` so that the boundary needs no list of what it raises. Round 3 adds the test that makes it raise (commit 14).
  - Ruff was clean and `bash -n colab/m4_run.sh` passed at each commit.
- **Round 3 of the review, its findings.** 2026-11-29, on the local machine (Linux x86_64, 8 CPUs, Python 3.12.3), on `822c9e3`. The review passed the proxy and redirect cases through the CLI and found 0 cases with a marker in the matrix of 19 shapes, and returned CHANGES with five blocking findings, one of code. The planner fixed all five itself, in `975ea92`, `bcc0d6f`, `340af5d` and `662eca2`, and in the `docs(plan)` commit right after `662eca2`.
  1. **Blocking: the caller's exception rode along** (`llm.py:193`, `core.py:26` and `PLAN.md:2144` of `822c9e3`). `chat_completion`, called inside an `except` clause of its caller, with the fake answering 500, raised an `LlmError` whose `__context__` was the caller's exception, and its traceback printed that exception's marker (fact 1). Raising after the `except` clause of the client kept off only the exception that the `LlmError` replaces. Commit 13 sends every raise of `llm.py` through `_raise_alone`, which raises the error, clears `__context__` and goes on with a bare `raise`. With it, the sentence of `core.py:26` ("no chained exception") holds for every exception that `llm.py` raises, so that file is unchanged.
  2. **Blocking: the plan said that none of three exceptions retains the URL or the key** (`PLAN.md:2148` of `822c9e3`). A 200 whose body is not JSON and reflects the path and the bearer kept both in `LlmError.__context__.doc`, while stderr stayed clean. Decision: cut it in code. The helper of finding 1 does it in `_content` too, in the same commit, and `__context__` is now `None` there (fact 2). The frames of the traceback still hold the URL, the key and the body in their locals (fact 2), so "What it does not cover" in item 6 now records that, and the suppression in the traceback through round 2. Commit 16 came from the planner's own check of the docstring of `_content` after the first draft of this section: a body whose bytes `json.loads` cannot decode keeps the body in the `object` of a `UnicodeDecodeError`, not in a `doc` (fact 2).
  3. **Blocking: the IDNA error of 3.13 holds the whole host on the path of the test** (`tests/test_llm.py:378`, `llm.py:46` and `PLAN.md:2428` of `822c9e3`). Fact 5. Commit 15 rewrites both docstrings, and fact 4 of round 2 now says it. The class the test accepts is unchanged.
  4. **Blocking: the plan said that no test covers the `Request` line, and that the tests check `__context__` for every clause** (`PLAN.md:2446` and `PLAN.md:2393` of `822c9e3`). Fact 4. Decision: add the test that makes the line raise (commit 14). It is one case of an existing table, and the mutation that moves the line above the `try` fails it. The Proof bullet of round 2 now lists the clauses that its tests check, and the Proof bullet of round 3 lists the 14 cases of the new test.
  5. **Blocking: the grep of the encoding error lists four lines, not three** (`PLAN.md:2400` of `822c9e3`). Fact 6. The box now lists the lines at `822c9e3`, and those at `340af5d` and at `662eca2`.
- **Round 3 of the review, the facts.** The planner ran these on 2026-11-29 on the local machine (Linux x86_64, 8 CPUs, Python 3.12.3), with synthetic markers only (`marcador-sintetico-do-chamador`, `marcador-sintetico-de-caminho`, the bearers `sk-test-nao-vaze-esta-chave` and `sk-test-marcador-sintetico-de-bearer`) and every server on loopback. Each script ran with `python -I` and `PYTHONDONTWRITEBYTECODE=1`, over the `src` and `tests` of a clean copy of `git archive <sha>`.
  1. **The caller's exception.** `chat_completion` was called inside an `except` clause that handled `RuntimeError("marcador-sintetico-do-chamador")`, with the fake answering 500. At `822c9e3`, the `LlmError` (`the text server returned HTTP 500`) had that `RuntimeError` as its `__context__`, and `traceback.format_exception` printed the marker. At `340af5d`, `__context__` was `None` and the marker was not printed.
  2. **What an `LlmError` holds.** `HVK_LLM_API_KEY` was set to a bearer, the path of `base_url` held the path marker, and the fake answered 200 with a body that is not JSON and echoes the `Authorization` header. At `822c9e3`, the `__context__` of the `LlmError` was the `JSONDecodeError`, with `__suppress_context__` true, and its `doc` held the bearer. At `340af5d`, `__context__` was `None`. At both, the frames of its traceback held a marker in these locals: `base_url`, `body`, `headers`, `key` and `url` of `chat_completion`, and `body` of `_content`. A stand-in `open` answering a body that starts with the byte `0xff` and holds the path marker and a bearer gave, at `822c9e3`, an `LlmError` whose `__context__` was a `UnicodeDecodeError` with that body as its `object`, and no `doc`; at `340af5d` and at `662eca2`, `__context__` was `None`. At `340af5d`, an `LlmError` of the last clause (a stand-in `open` raising `TypeError`) ended its traceback with the frames of `_raise_alone(failure)` in `chat_completion` and of `raise error` in `_raise_alone`.
  3. **Exceptions that `llm.py` does not raise, at `340af5d`.** Each call ran inside an `except` clause that handled a `RuntimeError` with a marker. A transcript with the lone surrogate `\ud800` left `chat_completion` as a `UnicodeEncodeError` raised on the line that encodes the body. A stand-in `open` that answered 200000 `[` left it as `RecursionError: maximum recursion depth exceeded while decoding a JSON array from a unicode string`. Each had the caller's `RuntimeError` as its `__context__`, and `traceback.format_exception` printed the marker.
  4. **What the tests of `tests/test_llm.py` run.** `python -m trace --count` over `pytest -q -p no:cacheprovider tests/test_llm.py`, on clean copies:
     - at `822c9e3`, the whole file (53 passed). The `Request` line ran 42 times, and a copy with a counter around that line counted 42 returns and 0 raises. The bodies of the `except` clauses ran: `HTTPError` 21, `TimeoutError` 1, `URLError` 1 (its other branch, for a timeout, 0), `HTTPException` 1, `UnicodeEncodeError` 3, `OSError` 0 and the last clause 3;
     - at `822c9e3`, only the 21 tests that check `__context__` (`-k "http_error_raises or redirect_raises or malformed or urlsplit_refuses or cannot_encode or any_other_exception or timeout_raises"`): `HTTPError` 12, `TimeoutError` 1, `HTTPException` 1, `UnicodeEncodeError` 3, the last clause 3 and the `except ValueError` of `_completions_url` 1. Both branches of `URLError`, `OSError`, the raise of `_validated_key` and the three raises of `_content` ran 0 times;
     - at `340af5d`, only the new test (`-k caller_handles`, 14 passed): each of the eight bodies once, the clause of a body that is not JSON once, the clause of a body with no choice once, and the `except` of `_raise_alone` 14 times. The whole file (68 passed) ran the `Request` line 54 times.

     The message of commit 14 (`bcc0d6f`) gives the 42 runs of `822c9e3`, the tip of round 2, and not a count at its parent `975ea92`, where the new test of commit 13 runs that line too.
  5. **The IDNA codec, by its source.** `Lib/encodings/idna.py` was read from `raw.githubusercontent.com` at the tags v3.11.14, v3.11.18, v3.13.9 and v3.13.18. `diff` prints nothing between the two 3.11 files, nor between the two 3.13 files. In 3.13:
     - the ASCII path of `Codec.encode` raises `UnicodeEncodeError("idna", input, offset, offset+len(label), "label too long")`, with the whole name, `input`, as its `object`;
     - For a non-ASCII label, `ToASCII(label)` applies `nameprep` before its size check, so it may raise `UnicodeEncodeError("idna", label, 0, len(label), "label too long")` with the normalized label as its `object`, not the one it received: for `"Ａ" * 64`, the `object` is `"a" * 64`;
     - for a name that is not ASCII, `Codec.encode` calls `ToASCII` label by label, catches its error and raises `UnicodeEncodeError("idna", input, ...)` in its place, so the error it delivers has the whole original name as its `object`.

     The host of the long-label case is ASCII, so on 3.13 the `object` of its error would be the whole host, the label of 64 `a` and `.invalid` (not run). In 3.11 and in the local 3.12.3, the ASCII path raises `UnicodeError("label empty or too long")` for a label before the last.
  6. **The grep of the encoding error.** `grep -rnF 'UnicodeEncodeError' src/hybrid_voice_kit/pipeline/` on a clean copy gave `llm.py:40`, `:47`, `:184` and `:252` at `822c9e3`, and `llm.py:41`, `:49`, `:190` and `:276` at `340af5d` and at `662eca2`. No other file is listed.
- **Round 3 of the review, the counts and the mutations.** Each count comes from `.venv/bin/python -m pytest -q -p no:cacheprovider` on the local 3.12.3.
  - Commit 13: the new test gave 14 failed with the code of `822c9e3`, all on `__context__ is None`: 12 on the caller's `RuntimeError`, 1 on the `JSONDecodeError` of the body that is not JSON, and 1 on the `IndexError` of the body with no choice. After the code: 14 passed, 67 in `tests/test_llm.py`, and 864 in the suite.
  - Commit 14: 68 passed in `tests/test_llm.py` and 865 in the suite. Commits 15 and 16 change docstrings only: 865 passed at each.
  - The mutations ran each on its own copy of `git archive` of the commit named, with `PYTHONPATH=<copy>/src`, `PYTHONDONTWRITEBYTECODE=1` and `-p no:cacheprovider`. Each count is the same in `tests/test_llm.py` and in the suite:
    - on `975ea92`, the line `error.__context__ = None` of `_raise_alone` removed: 14 failed, every case of the new test;
    - on `975ea92`, `raise failure` in place of `_raise_alone(failure)`: 8 failed, the cases of the eight `except` bodies;
    - on `975ea92`, the raise of a body that is not JSON back to `raise LlmError(...) from None`: 1 failed, `body-not-json`;
    - on `bcc0d6f`, the `Request` line moved above the `try`: 1 failed, `a-request-its-constructor-refuses`.

    On `975ea92`, `raise error` in place of the bare `raise` of `_raise_alone` gave 0 failed, so no test tells those two apart.
  - Nothing ran on 3.11 or 3.13: the push is the first run of these tests there.
  - Ruff was clean and `bash -n colab/m4_run.sh` passed at each commit.
- **Re-check rule of the plan fix.** Round 3 of the review blocked on five findings: the caller's exception as the context of an `LlmError` (`llm.py:193`, `core.py:26` and `PLAN.md:2144` of `822c9e3`); the sentence that none of three exceptions retains the URL or the key (`PLAN.md:2148`); the `object` of the IDNA error of 3.13 (`tests/test_llm.py:378`, `llm.py:46` and `PLAN.md:2428`); the `Request` line and the clauses whose context the tests check (`PLAN.md:2446` and `PLAN.md:2393`); and the lines of the grep of the encoding error (`PLAN.md:2400`). The planner fixed all five itself, in `975ea92`, `bcc0d6f`, `340af5d` and `662eca2`, and the `docs(plan)` commit right after `662eca2` records them in this section. Commit 16 came from the planner's own check of the docstring of `_content`, after the first draft of this section. The reviewer reads only these five commits, against those five findings. A finding blocks only in three cases:
  - one of the five is still open. For finding 1 this includes any exception that `llm.py` raises with a `__context__`, called inside an `except` clause of its caller or not, and any marker of the caller's exception in its traceback. The transcript, which the core logs on purpose, is not a marker;
  - a line these commits change has a bug: wrong behaviour, or a test that does not check what its name says;
  - a statement these commits add is false.

  Anything else is a note for the orchestrator: what "What it does not cover" in item 6 lists, among them the frames of a traceback and the two exceptions that `llm.py` does not raise itself; the by-case remainder of `_redact_text`, which stays where "What stays by case, and why it is out" leaves it; and the spawn window, item 4.
- **Test command:** `.venv/bin/python -m pytest -q tests/test_pipeline_e2e.py tests/test_pipeline_measure.py tests/test_llm.py`, then `.venv/bin/python -m pytest -q`, `.venv/bin/ruff check .` and `bash -n colab/m4_run.sh`.
- **Gate:** none
- **Effort:** 1 h, plus the review. The code is one move and two small changes, and the tests are already built (Facts 7).
- **Depends on:** T23a (the code it changes); T23b (its executor reads the local checkout until it hands over)

## F-06. Portuguese words of the T25 review in the sweep list

- **Status:** applied on 2026-12-01 (UTC) on the local machine (Linux x86_64, 8 CPUs, Python 3.12.3), on top of `fd48b8b`, by the planner, in three commits: `70a5fc1` (the `pt` list of R3-2 of T25 and its reason), `75fce8b` (this section and its rows) and `56fb69d` (the scan of gap 2 below), and, after round 1 of the review, in two more: `dc9b6d8` and `7973eaf` (the round-1 bullets below), and, after round 2, in two more: `05e187b` and the commit `docs(plan): trim the F-06 round-2 record to its measured runs` (the round-2 bullets below). recomendado, aplicado com a autorização do dono: open F-06 and fix the sweep, so that B6 stays true at the tip, under the standing rule of 2026-11-29 ("o que preciso decidir? só faz o recomendado aí"). The other option was to close T26 with the red sweep written down. Round 1 of the review and its re-check, round 2, returned CHANGES; the final re-check of the review returned APPROVED at `75e02c8`. Pushed on 2026-12-01 at `75e02c8`; run `46748291404` on `75e02c8ec98865b8b7dd6fed2935e1b3b10f0734` is `success` for both `tests (3.11)` and `tests (3.13)`.
  - **The sweep at the tip.** `python3 -I <scratch>/t25-sweep.py HEAD`, with the script that R3-2 of T25 holds at the tip, prints `HEAD 72 files; api 52; en 163; frag 42; host 8; ident 1927; licence 6; own 73; part 9; parts 320; pt 374; py 31; row 520; stub 4; synthetic 37; tool 26; word 2176 ; out 0` and exits 0, as it did at `05e187b`. At `7973eaf` it printed `ident 1925`, `parts 319` and `word 2175`, and at `56fb69d` `ident 1920`, `parts 317` and `word 2170`, the other counts the same.
  - **The sequence.** The same command on the commits that R3-2 of T25 records, and on the commits after it. The round-4 script is the script of R3-2 at `75388b4`, which is the same at `41f50b6` and `fd48b8b`; the F-06 script is the one of `70a5fc1`, which adds the 42 words to `pt` and changes nothing else. The counts of the nine recorded commits do not change:

    | Commit | `OUT` lines, round-4 script | `OUT` lines, F-06 script |
    |---|---|---|
    | `513a226` | 33 | 33 |
    | `7dc6365` | 31 | 31 |
    | `5b53197` | 8 | 8 |
    | `7bb42b1` | 2 | 2 |
    | `1d39ae7`, `9292691`, `fd59c2f` | 1 | 1 |
    | `2852b61`, `f2a337f` | 0 | 0 |
    | `75388b4` | 0 | 0 |
    | `41f50b6`, `fd48b8b` | 42 | 0 |
    | `70a5fc1`, `75fce8b` | 48 | 0 |
    | the tip of F-06 | 48 | 0 |

    From `70a5fc1` the round-4 script prints six more lines than the 42: the six `cap` words of the quote, which the `pt` line of the script now writes in lower case, as `low` terms.

  - **The history.** `python3 -I <scratch>/t25-history.py` (R3-3 of T25) prints the 19 `IN` lines and the six `CLASS` lines, and no `SPELLING` line, at `70a5fc1`, at `75fce8b`, at `56fb69d` and at the tip of F-06.
  - **Checks.** Before each of the seven commits: `.venv/bin/python -m pytest -q` gave 1044 passed, `.venv/bin/ruff check .` printed `All checks passed!`, `bash -n` exited 0 on `colab/m2_bench.sh`, `colab/m3_train.sh` and `colab/m4_run.sh`, and the sweep of the staged tree, with the script the staged plan holds, printed no `OUT` line. Before the sixth and the seventh, `python3 -I <scratch>/f06-accents.py "$(git write-tree)"` on the staged tree printed `forms 121 capital 14 lower 107 combining 0`. No commit carries a `Co-authored-by` trailer.
  - **Round 1 of the review.** The review of `fd48b8b..56fb69d` returned CHANGES on 2026-12-01, with three blocking findings and one note. It found `out 0` at `56fb69d`, no name and no personal data among the 42 words and the 122 accented forms, the quote byte for byte, and 1044 passed. The planner fixed the three findings directly, in `dc9b6d8`, by rewriting sentences and adding the scan script with its subsection; the script of R3-2 is unchanged. The planner's own check of `dc9b6d8` then added the control probe of fact 1 and tightened the wording of these bullets, of gap 2 and of the bullet of the 42 lines, in `7973eaf`.
    1. **Blocking: the coverage of an accented word** (`docs/PLAN.md:5336` of `56fb69d`, from `75fce8b`). Gap 2 said that `cap` reads at most the part before the first accented letter. In a copy, the review's run printed a `cap` term after the first accented letter, and an `email` term that holds an accented letter. `dc9b6d8` rewrote gap 2 and the bullet of the 42 lines on that point; round 2 of the review found those sentences wrong too, and round 2 below replaces them with measured runs.
    2. **Blocking: the count of the accented forms, and its command** (`docs/PLAN.md:5336` of `56fb69d`). The review counted 122 forms, 14 with a capital and 108 without: the full-width letter of `docs/PLAN.md:5279` is a capital too. Gap 2 now gives those counts and their command (fact 2), and the script is below the table of the 42 lines. By the split of that script, `re.findall(r"[\w-]+", line)`, the ninth form of the list in the bullet of the 42 lines is the hyphenated word of the quote, so the list now gives it with its hyphen and its pronoun.
    3. **Blocking: new Portuguese text was said to turn the sweep red** (`docs/PLAN.md:5335` of `56fb69d`, from `75fce8b`). In a copy, the review added a Portuguese sentence of words that the lists already hold, and the sweep stayed at `out 0`. Gap 1 now says that new text can turn it red, by fact 1.
    4. **Note: the FLEURS exception.** The review found its terms 5 and 6 (`f5827e63` and `02c59200`) only in the public FLEURS text fields at `56fb69d`. The planner did not count them again (`not run`). The exception stays, with no change.
  - **Round 1 of the review, the facts.** The planner ran these on 2026-12-01 on the local machine (Linux x86_64, 8 CPUs, Python 3.12.3), each with `HOME` set to a new folder under `<scratch>`.
    1. **The sweep on probes.** A throwaway repository held the files of `git archive 56fb69d` in one commit, where the sweep of R3-2, as `56fb69d` holds it, printed `out 0`. Each probe was a commit on top of that one that appended lines to `docs/PLAN.md`, and the same sweep ran on that commit. In the last three probes the terms are made-up letter runs. The results:
       - one line of six words that `pt` holds: `out 0`, exit 0;
       - one line with a common Portuguese word that `pt` and the two aspell lists lack: `OUT low 14d00206`, exit 1;
       - ten lines, whose accented letter is U+00E0, one code point: exit 1, `out 7`. A lowercase word with the accented letter between two runs, and two hyphenated words with it in one part: no line. Three words, each with one capital run, before the accented letter, between two of them and after the second: three `OUT cap` lines, `955fcb5b`, `835d1c7b` and `1e5fe3be`. An address, a home path, an `sk-` key long enough for the `secret` pattern and a `github.com/` owner, each holding the accented letter: `OUT email 6edd1adf`, `OUT path bbea520b`, `OUT secret 2ac98c3a` and `OUT owner 7d8f016c`, each with the accented letter in its term. A one-word code span and a host, each holding the accented letter: no line;
       - one word with the combining grave accent U+0300 on a plain letter in its middle: two `OUT low` lines, `1b2c51a2` for the run up to that letter and `707f215b` for the run after the accent;
       - the control: three lines with the shapes of the ten-line probe whose terms printed no line, with plain runs in place of the accented words (two bare runs, two hyphenated words, a one-word code span and a host): `out 6`, exit 1, with `OUT low 7de35da7` and `2429605b`, `OUT hyph 6ec4cfd4` and `daeab71b`, `OUT code 2429605b` and `OUT host 4f41f7cb`.
    2. **The accent scan.** `python3 -I <scratch>/f06-accents.py <rev>` printed `75fce8b forms 122 capital 14 lower 108 combining 0` and `56fb69d forms 122 capital 14 lower 108 combining 0`, with the same 122 forms at both. On the staged tree of round 1 it printed `forms 121 capital 14 lower 107 combining 0`: the one form fewer is the form without the hyphen, which only the list of the 42-lines bullet held. `combining` counts the characters of the loaded text for which `unicodedata.combining` is not 0. The 33 sites of the 14 forms with a capital, each read in its line at `56fb69d`, are in the rules file and its quotes in this plan, test texts and the plan lines that give their example, the prompt of the decision model, the quotes of reviews, the list of the 42-lines bullet, and the example of F-05.
  - **Round 2 of the review.** The re-check of `56fb69d..7973eaf` returned CHANGES on 2026-12-01, with three blocking findings. It passed the Unicode count, the regression, the sweep (`out 0`), the history, the tests and the leak search.
    1. **Blocking: "at most in part"** (`docs/PLAN.md:5345` and `:5349` of `7973eaf`). A probe of the review printed a whole accented word as an `owner` term, `c2102490`.
    2. **Blocking: the `cap` sentence of gap 2** (`docs/PLAN.md:5349` of `7973eaf`). On an ASCII run that starts with digits, a probe of the review printed a `cap` term of its last four characters only, `1cb5c035`.
    3. **Blocking: the code point of the last three probes** (`docs/PLAN.md:5336` of `7973eaf`). U+00E0 is the accented letter of the ten-line probe only: the next probe uses U+0300, and the control is ASCII.
    The planner did not detail those sentences again: in the cause, the bullet of the 42 lines, gap 1, gap 2 and finding 1 of round 1, it put the runs below and one general sentence, at the start of gap 2, in place of the prose on what the sweep reads, and it dropped the inference that closed the control of fact 1 of round 1. The second commit of round 2 dropped one more sentence of the cause on what the sweep prints, and gives `combining` as the code of the scan computes it. Fact 1 of round 1 now gives U+00E0 for the ten-line probe only. The two probes of the review were not run again: `not run`.
  - **Round 2 of the review, the facts.** The planner ran these on 2026-12-01 on the local machine (Linux x86_64, 8 CPUs, Python 3.12.3), each with `HOME` set to a new folder under `<scratch>`.
    1. **The probes of gap 2.** A throwaway repository held the files of `git archive 7973eaf` in one commit, where the sweep of R3-2, as `7973eaf` holds it, printed `out 0`, and `f06-accents.py` printed `forms 121 capital 14 lower 107 combining 0`. Each probe was a commit on top of that one that appended one line to `docs/PLAN.md`, a made-up word:
       - a lowercase word with U+00E0 between two runs: the sweep printed `out 0`, exit 0, and the scan printed `forms 122 capital 14 lower 108 combining 0`, its one new form being that word, `e6f87046`;
       - the control, the same word without U+00E0: `OUT low d4b01980`, `out 1`, exit 1;
       - the same word in decomposed form, the plain letter followed by U+0300: the scan printed `forms 121 capital 14 lower 107 combining 1`, so no new form, and the sweep printed `out 2`, exit 1, with `OUT low b4c3a186` and `0097015b`.
    2. **The cause.** The round-4 script printed 42 `OUT` lines at `41f50b6` and at `fd48b8b`, the same kinds and hashes at both (6 `cap`, 36 `low`), all on `docs/PLAN.md:4541` to `:4546` at `fd48b8b`, and `out 0` at `75388b4`. At `7973eaf` it printed 48: the 42, and six `low` lines on `docs/PLAN.md:4205`, the `pt` line of the script, with the hashes of the six `cap` terms.
    3. **The scan.** `python3 -I <scratch>/f06-accents.py <rev>` printed the counts of fact 2 of round 1 at `75fce8b` and at `56fb69d`, with the same forms at both, and `7973eaf forms 121 capital 14 lower 107 combining 0`. On `docs/PLAN.md:4541` to `:4546` of `fd48b8b`, the split of the scan, `re.findall(r"[\w-]+", line)`, gives 13 distinct tokens that are not ASCII.
- **Goal:** the sweep of R3-2 of T25 prints `out 0` at the tip that T26 checks, so B6 stays true there.
- **Cause.** `41f50b6` (`docs(plan): close T25 with its known limits`) came after the final T25 re-check, which approved `75388b4`. It added "Known limits of T25": the class-B findings of that re-check, quoted as the Reviewer wrote them, in Portuguese. The `pt` list held the Portuguese words of the tree at round 4, and no sweep run of `41f50b6` is recorded. The round-4 script prints 42 `OUT` lines at `41f50b6` and at `fd48b8b` (6 `cap`, 36 `low`), all on `docs/PLAN.md:4541` to `:4546` at `fd48b8b`, the six lines of the quote, and none at `75388b4` (fact 2 of round 2).
- **The 42 lines, classified** (table below). The rule is R3-2 of T24: no name of a company, product, client, person or account, and no e-mail or machine path. The class is the `pt` reason of R3-2 of T25: a Portuguese word of the text of the project (N1), not a name. Each term was read in its line, and the six lines were read whole, because of gap 2 below: the quote holds 13 forms outside ASCII, by fact 3 of round 2 (razão, já, também, Rótulo and rótulo, documentação, é, necessário, retirá-las, saídas, redação, afirmação and diagnósticos), all common Portuguese words. The other words of the quote are SHAs, hashes, `docs/PLAN.md` lines, Portuguese words that `pt` already held or that an English aspell list also holds (para, valor, registrar, local and zero, for example), English technical words (commit, hash, host, runner, substring, workflow), the FLEURS dataset (N3), CI, `api`, the `hyph`, `low` and `OUT` labels of the sweep, and the class letters. **Result: 42 Portuguese words, 0 names.** No term is a leak, so the quote stays byte for byte, with no `[generalized]` note.
- **Fix.** The 42 words join the `pt` list of the script of R3-2 of T25, in lower case: the script compares a term in lower case, so the six capitals pass too. The `pt` reason now names the Reviewer's findings that "Known limits of T25" quotes. The Regression and output notes of R3-2 point here. `70a5fc1` changes those four lines in place and moves no line; the five rows that this commit adds above T25 move its lines down by five, so the table below gives the lines at `fd48b8b`.
- **The cause, and the gaps left.** The fix of the cause that the task proposed reads the Portuguese words the way R3-2 reads the English ones, from an aspell list for `pt_BR`. Checked on 2026-12-01 on the local machine: the dictionary list of `aspell` holds English dictionaries only (`en`, `en_US`, `en_GB`, `en_CA`, `en_AU` and their variants), the list of system packages holds one aspell dictionary, the English one, and one other spelling dictionary, for US English, and `/usr/share/dict` holds no word list. So `pt` stays a fixed list, and two gaps stay:
  1. New text that enters a tracked file, such as a quoted review or an owner quote, can turn the sweep red again, or leave it at `out 0`: in fact 1 of round 1, a line with a common Portuguese word that `pt` and the two aspell lists lack printed `OUT low 14d00206`, and a line of six words that `pt` holds printed `out 0`. The guard is the practice of round 4 of T25, applied to every commit that adds text to a tracked file: run the sweep on the staged tree, with the script that the staged plan holds, and add each Portuguese word to `pt` in that same commit, with its reason.
  2. The sweep does not guarantee an `OUT` line for a word that holds a letter outside ASCII. In fact 1 of round 2, a made-up lowercase word with U+00E0 left it at `out 0`, and the same word without that letter printed one `OUT low` line; fact 1 of round 1 gives what it printed on the other probes. So the whole tree was scanned with `<scratch>/f06-accents.py` ("The accent scan of F-06", below), on 2026-12-01 on the local machine. `python3 -I <scratch>/f06-accents.py 75fce8b` printed `75fce8b forms 122 capital 14 lower 108 combining 0`, and the same command printed the same counts, with the same forms, at `56fb69d`. The 14 with a capital are 13 Portuguese words and the full-width letter of an example in F-05 (`docs/PLAN.md:5279`), and each of their 33 sites was read in its line. At both commits, all 122 forms are common Portuguese words, except a fake key of a test (`tests/test_llm.py:192`), which starts with the `sk-` of the `stub` list, the letter tau, which the decision report uses for its threshold, and that full-width letter. **No name.** The guard, from `05e187b` on: before each commit that changes the text of a tracked file, run `python3 -I <scratch>/f06-accents.py "$(git write-tree)"` on the staged tree, read in its line each form that the last run did not list, and stop if `combining` is not 0 (fact 1 of round 2).
  An aspell step for `pt_BR` is the upgrade path once the machine has that dictionary, with its version in the command as R3-2 gives for English; it is `not run`.
- **Files:** `docs/PLAN.md` only: in R3-2 of T25, the `pt` line, the `pt` reason, the Regression note and the output note, each changed in place; one line under "Known limits of T25"; this section; the F-06 node and its two edges in the graph; its row in the task table; T26's "Depends on" in the table and in T26; and order 16a of "Execution order".
- **Not in scope:** the rounds and the Status of T25, which stays closed; the text of the quote; a new dictionary on the machine; the history.
- **Acceptance:**
  - [x] Each of the 42 `OUT` lines of `fd48b8b` is classified, with its reason: 42 Portuguese words, 0 names.
  - [x] The sweep of R3-2 of T25 prints `out 0` and exits 0 at the tip of F-06.
  - [x] On the nine commits of the R3-2 table, the F-06 script prints the `OUT` counts of the round-4 column; it prints 0 at `75388b4`, `41f50b6` and `fd48b8b`.
  - [x] Before each commit, `.venv/bin/python -m pytest -q` gave 1044 passed, `.venv/bin/ruff check .` was clean, and `bash -n` exited 0 on the three scripts of `colab/`.
  - [x] The Reviewer approves F-06, and the CI run of the pushed tip is `success` for `tests (3.11)` and `tests (3.13)`. The re-check of the review gave APPROVED at `75e02c8`. Pushed on 2026-12-01 at `75e02c8`; run `46748291404` on `75e02c8ec98865b8b7dd6fed2935e1b3b10f0734` is `success` for both.
- **Test command:** `python3 -I <scratch>/t25-sweep.py HEAD; echo "exit $?"` (R3-2 of T25).
- **Gate:** none
- **Depends on:** T25

### The 42 lines of F-06

The terms as the sweep printed them at `fd48b8b`, with the first 8 hex digits of the sha256 of the term in lower case, as the sweep gives it, and the lines of `docs/PLAN.md` at `fd48b8b`. The six `cap` terms start a sentence of the quote.

| # | Kind | Hash | Term | Lines | Reason |
|---|---|---|---|---|---|
| 1 | `cap` | `fe475564` | Assunto | 4541 | Portuguese word: noun, "subject" |
| 2 | `cap` | `41ef81fe` | Borda | 4544 | Portuguese word: noun, "edge" |
| 3 | `cap` | `6502919d` | Conferi | 4541 | Portuguese word: verb, "I checked" |
| 4 | `cap` | `7819960a` | Explicitar | 4542 | Portuguese word: verb, "to make explicit" |
| 5 | `cap` | `a76e14b3` | Reproduzi | 4544 | Portuguese word: verb, "I reproduced" |
| 6 | `cap` | `d6eca155` | Restringir | 4545 | Portuguese word: verb, "to restrict" |
| 7 | `low` | `a3791eb5` | aos | 4545 | Portuguese word: preposition and article, "to the" |
| 8 | `low` | `edc9d860` | aparece | 4542 | Portuguese word: verb, "appears" |
| 9 | `low` | `5f593cb7` | apenas | 4542, 4544, 4546 | Portuguese word: adverb, "only" |
| 10 | `low` | `01da6a6c` | categoria | 4546 | Portuguese word: noun, "category" |
| 11 | `low` | `31ebc679` | categorias | 4544 | Portuguese word: noun, "categories" |
| 12 | `low` | `c1904d9c` | citava | 4541 | Portuguese word: verb, "used to cite" |
| 13 | `low` | `26dcc255` | classe | 4545 | Portuguese word: noun, "class" |
| 14 | `low` | `76b29b86` | cobertas | 4544 | Portuguese word: participle, "covered" |
| 15 | `low` | `8bac887b` | crases | 4544 | Portuguese word: noun, "backticks" |
| 16 | `low` | `f60b8c05` | deles | 4541 | Portuguese word: preposition and pronoun, "of them" |
| 17 | `low` | `8be5648c` | descritas | 4544 | Portuguese word: participle, "described" |
| 18 | `low` | `c9ca65d6` | devido | 4541 | Portuguese word: adjective, "due" |
| 19 | `low` | `15db6e41` | estavam | 4544 | Portuguese word: verb, "were" |
| 20 | `low` | `fc099ede` | futuros | 4546 | Portuguese word: adjective, "future" |
| 21 | `low` | `455a26a1` | inclui | 4546 | Portuguese word: verb, "includes" |
| 22 | `low` | `31396b9c` | individuais | 4545 | Portuguese word: adjective, "individual" |
| 23 | `low` | `5153e206` | inteira | 4542 | Portuguese word: adjective, "whole" |
| 24 | `low` | `7e1cd313` | justificativa | 4543 | Portuguese word: noun, "reason" |
| 25 | `low` | `eb46b0bc` | limite | 4546 | Portuguese word: noun, "limit" |
| 26 | `low` | `58481525` | mudaria | 4541 | Portuguese word: verb, "would change" |
| 27 | `low` | `464513c7` | operacional | 4543 | Portuguese word: adjective, "operational" |
| 28 | `low` | `645932c2` | pelas | 4544 | Portuguese word: preposition and article, "by the" |
| 29 | `low` | `2f546219` | plano | 4541, 4544 | Portuguese word: noun, "plan" |
| 30 | `low` | `79895291` | preservar | 4541 | Portuguese word: verb, "to keep" |
| 31 | `low` | `feb5d195` | publicado | 4545 | Portuguese word: participle, "published" |
| 32 | `low` | `841227f0` | reescrita | 4541 | Portuguese word: noun, "rewrite" |
| 33 | `low` | `75393f6d` | registrado | 4541, 4544 | Portuguese word: participle, "recorded" |
| 34 | `low` | `1b645099` | registram | 4541 | Portuguese word: verb, "record" |
| 35 | `low` | `dc65a571` | registros | 4545 | Portuguese word: noun, "records" |
| 36 | `low` | `f28a96eb` | regra | 4544 | Portuguese word: noun, "rule" |
| 37 | `low` | `3b83bbc5` | restrita | 4543 | Portuguese word: participle, "restricted" |
| 38 | `low` | `9f1671b3` | retirar | 4544 | Portuguese word: verb, "to remove" |
| 39 | `low` | `b86cf3df` | termo | 4546 | Portuguese word: noun, "term" |
| 40 | `low` | `4c0c5e01` | trecho | 4544 | Portuguese word: noun, "passage" |
| 41 | `low` | `11b62529` | usar | 4546 | Portuguese word: verb, "to use" |
| 42 | `low` | `699ca7fd` | vezes | 4541 | Portuguese word: noun, "times" |

### The accent scan of F-06

The scan of gap 2, added in round 1 of the review. From the repo root, run `python3 -I <scratch>/f06-accents.py <rev>`, where `<rev>` is a commit or a tree, such as `"$(git write-tree)"` for the staged tree. It prints the counts, then one line per form with up to three of its sites.

`<scratch>/f06-accents.py`:

```python
import json, re, subprocess, sys, unicodedata

REV = sys.argv[1] if len(sys.argv) > 1 else "HEAD"

def git(*args):
    return subprocess.run(["git", *args], capture_output=True, check=True).stdout

forms, combining = {}, 0
for path in git("ls-tree", "-r", "-z", "--name-only", REV).decode().split("\0")[:-1]:
    raw = git("show", f"{REV}:{path}")
    if b"\0" in raw:
        continue
    text = raw.decode("utf-8")
    if path.startswith("benchmarks/results/") and path.endswith(".json"):
        data = json.loads(text)
        for utt in data.get("utterances") or []:
            for key in ("reference", "hypothesis", "floor_hypothesis"):
                utt.pop(key, None)
        text = json.dumps(data, ensure_ascii=False, indent=1)
    text = re.sub(r"\\[nrtx]", " ", text)
    combining += sum(1 for c in text if unicodedata.combining(c))
    for no, line in enumerate(text.splitlines(), 1):
        for word in re.findall(r"[\w-]+", line):
            if not word.isascii():
                forms.setdefault(word, set()).add(f"{path}:{no}")
upper = sorted(w for w in forms if any(c.isupper() for c in w))
print(REV, "forms", len(forms), "capital", len(upper), "lower", len(forms) - len(upper), "combining", combining)
for w in sorted(forms):
    print("CAP" if w in upper else "low", w, " ".join(sorted(forms[w])[:3]))
```

## Round 4 of F-03, T16c and T17

- **Why.** The round-3 review (2026-11-28, on `0e9e170`) returned CHANGES with 7 findings: six on text and one on `decision/report.py`. The review found the measured code right in all three rounds: at `0e9e170`, 586 passed, `benchmarks/results/decision_v0.json` and `artifacts/decision_v0/` were unchanged, and the block of `docs/DECISION_MODEL.md` equalled the output of `report.py`. This round is the replan: one closed list, then a final review by the rule below.
- **Base:** `98815ea`. The two plan commits of this round fixed in place the plan text that is not a Status: the execution order, the "Spent" paragraph of the estimate, the T08b and T09b hand-over, the T09c and T10 boxes, the T16c and T17 reading rules, the T17 limits, and the F-03 Facts, Decision, Files and proof. What is left is R1–R9, for the implementer.

| Finding of round 3 | Decision | Where |
|---|---|---|
| 1, a predicted mode read as a finished decoding | in | fixed in place: T09c and T10 boxes, F-03 proof; the T10 example now says both values fail `> 30.01` |
| 2, the cell escape inside backticks | in, a code bug | R5 (code and test), R9 (T17 Status) |
| 3, the flag called required past 480,000 | in | fixed in place: F-03 Facts, Decision and Files; R1–R4 (comments and a test docstring), R8 (F-03 Status) |
| 4, the smoke evidence of the hand-over | in, before M2 | fixed in place: the T08b and T09b hand-over, the smoke stop rule of T08b, the "Spent" paragraph |
| 5, the 28,572 of `92f23bb` | in, as a plan record | fixed in place: F-03 Facts, the boundary. The commit message stays as it is |
| 6, T16c and T17 against the report | in | fixed in place: T16c and T17; R6 (report docstring), R7 (`docs/DECISION_MODEL.md`) |
| 7, orders 5–7 shown as pending | in | fixed in place: execution order |

No finding becomes a new task, and none stays out.

- **Facts of round 4.** Run by the planner on 2026-11-28 on the local machine (Linux x86_64, 8 CPUs):
  - the boundary command of F-03 Facts printed `1864 0`;
  - the `transformers 5.24.1` wheel, sha256 `505b39d3e45a3715f3acb81b858eb245ce1a462373b7f99e26f0dcd41ed4cd0f`, downloaded with `pip download --no-deps` outside the repo, unzipped and read, never installed or imported. `models/whisper/feature_extraction_whisper.py` line 128 is `log_spec = log_spec[:, :-1]`. In `models/whisper/generation_whisper.py`: 1607–1612 append `<|notimestamps|>` when the flag is false and it is not already the last init token; 1613–1619 remove it when the flag is true and it is the last one; 1790–1795 add `WhisperTimeStampLogitsProcessor` when the flag is true; 1404–1410 and 1415–1421 are the two raises of `_set_return_timestamps`; 1423 stores the flag in the generation config;
  - the worst-errors cell, rendered with a GitHub-flavored Markdown renderer package from PyPI, release 2025.10.22, in a venv outside the repo. It is not a dependency of this repo, and no test uses it. Each text went into one row under the five-column header, through that package's GFM-to-HTML function, and its first `<td>` was read back with the tags stripped and `html.unescape`:
    - the `_cell` of `5773d0d`, pipes escaped alone: `antes \| depois` shows as `antes | depois`, in five cells. The backslash is lost, and the row does not split;
    - the `_cell` of `98815ea`, backslashes doubled and then pipes escaped: one and two backslashes before a pipe show as written, but ``codigo `a\b` aqui`` shows two backslashes in its code span, and `a *b* _c_ ~d~ [e](f) <g> &amp; h|i ! # :smile: www.example.invalid` loses its emphasis, link and tag characters (the run had a real public domain in the last spot; this record shows a stand-in);
    - the `_cell` of R5: those eight texts (the two above, one and two backslashes before a pipe, a lone backslash, two backslashes and a pipe, and the two newline texts of the test of `5773d0d`) show as written, each in five cells;
  - the ten `worst_errors` texts of the committed JSON hold no ASCII punctuation: a `python3 -c` over `benchmarks/results/decision_v0.json` with `string.punctuation` printed `[]`. So R5 does not change the rendered block.

### The corrections, R1–R9

- **R1.** `src/hybrid_voice_kit/bench/tts.py`, module docstring, the last bullet of `Measurements:` (from `- a clip whose 16 kHz array` to the end of that bullet). Replace the whole bullet with:

    ```text
    - a clip whose 16 kHz array is longer than ``ASR_SHORT_FORM_SAMPLES`` (30 s,
      480,000 samples) is sent with ``return_timestamps=True``. The cut sits where
      the pipeline stops truncating: past it the input reaches ``generate``
      untruncated. A shorter clip, the floor included, keeps the plain call. That
      is the boundary of the call, not of the decoding: ``generate`` needs the
      flag only from 3,001 mel frames, which the pinned extractor reaches at
      480,160 samples, and raises without it there. A clip of 480,001 to 480,159
      samples still decodes in short form and carries the flag anyway. The flag
      is not neutral there: ``generate`` then leaves ``<|notimestamps|>`` out of
      the prompt and adds a timestamp logits processor, so whether that band
      transcribes as it would without the flag is `not run`.
    ```

- **R2.** The same file, the three comment lines right above `ASR_SHORT_FORM_SAMPLES = 30 * ASR_SAMPLE_RATE`. Replace them with:

    ```text
    # The pinned preprocessor_config.json has n_samples 480000: past it the pipeline
    # does not truncate, and the call adds return_timestamps=True. generate needs the
    # flag only from 3001 mel frames, which is 480160 samples at hop_length 160.
    ```

- **R3.** The same file, the docstring of `load_asr`, its last paragraph (from `A clip whose 16 kHz array is longer than 30 s` to the end of the docstring). Replace it with:

    ```text
        A clip whose 16 kHz array is longer than 30 s (480,000 samples) is sent
        with ``return_timestamps=True``; a shorter one keeps the plain call. That is
        the boundary of the call, not of the decoding: ``generate`` needs the flag
        only from 3,001 mel frames, which the pinned extractor reaches at 480,160
        samples, so a clip of 480,001 to 480,159 samples carries the flag without
        needing it. There the flag still changes the generation: ``<|notimestamps|>``
        is left out of the prompt and ``WhisperTimeStampLogitsProcessor`` is added,
        so the transcript of that band is `not run`, not assumed equal to the plain
        call.
    ```

- **R4.** `tests/test_bench_tts.py`, the whole docstring of `test_a_clip_over_30_s_reaches_the_asr_with_the_timestamps_flag`. Replace it with:

    ```text
        """The cut of the call is 480,000 samples: past it, the call carries the flag.

        ``generate`` needs the flag only past 3,000 mel frames, which the pinned
        extractor reaches at 480,160 samples, so a clip of 480,001 to 480,159
        samples carries the flag without needing it, and the flag still changes the
        generation there. The test proves which calls carry the flag, and nothing
        about the decoding mode or the transcript of that band, which is `not run`.
        """
    ```

- **R5.** The worst-errors cell, in one `fix(decision)` commit, red before and green after:
  - `src/hybrid_voice_kit/decision/report.py`: add `import string` after `import json`, and replace the whole `_cell` function with:

    ```python
    def _cell(text):
        """Return ``text`` as one markdown table cell that shows the text as it is.

        The lines are joined with a space, and every ASCII punctuation character is
        written as a numeric character reference (``|`` as ``&#124;``), so no pipe
        splits the row and no punctuation character is read as markup.
        """
        line = " ".join(str(text).splitlines())
        return "".join(f"&#{ord(char)};" if char in string.punctuation else char for char in line)
    ```

  - `tests/test_decision_report.py`: add `import html`, `import re` and `import string` to the imports, in sorted order. Delete the helper `_cells` and the two tests `test_a_text_with_a_pipe_and_a_newline_does_not_break_the_table` and `test_a_literal_backslash_before_a_pipe_survives_the_cell`, and put this test where they were:

    ```python
    @pytest.mark.parametrize(
        "text",
        [
            "qual | a minha\nencomenda",
            "linha\r\nseguinte | com pipe",
            "antes \\| depois",
            "duas \\\\| barras",
            "codigo `a\\b` aqui",
            "a *b* _c_ ~d~ [e](f) <g> &amp; h",
        ],
    )
    def test_a_worst_error_text_reaches_the_page_as_literal_text(fixture_document, text):
        """Every ASCII punctuation mark is a character reference: no pipe splits the row."""
        fixture_document["test"]["worst_errors"][0]["text"] = text

        lines = report.worst_errors_table(fixture_document).splitlines()
        cells = lines[2].strip().strip("|").split("|")

        assert len(lines) == len(fixture_document["test"]["worst_errors"]) + 2
        assert len(cells) == 5
        assert not any(char in string.punctuation for char in re.sub(r"&#\d+;", "", cells[0]))
        assert html.unescape(cells[0].strip()) == " ".join(text.splitlines())
    ```

- **R6.** `src/hybrid_voice_kit/decision/report.py`, module docstring, its last sentence (the one after the `python -m hybrid_voice_kit.decision.report` block). Replace it with:

    ```text
    The routing rule and the confusion note are always rendered, the routing rule
    as the fallback alone when τ is :data:`~hybrid_voice_kit.decision.metrics.NO_THRESHOLD`.
    The temperature, ECE and precision notes are each rendered only when their own
    condition holds, independently of one another, and the precision note also
    needs a τ other than that sentinel.
    ```

- **R7.** `docs/DECISION_MODEL.md`, outside the generated block:
  - section 6, the paragraph `**The ECE rose.**`: its first two lines become

    ```text
    **The ECE rose.** `ece_after` is above `ece_before`: on this test the
    temperature fitted on validation raised the ECE. T is below 1, and a T below 1
    ```

  - section 7, the bullet `**Validation and test come from different writers.**`: its last two lines become

    ```text
      hand-written. On this test, the ECE rose after temperature scaling, and the
      phone precision is below the target.
    ```

- **R8.** `docs/PLAN.md`, the F-03 Status:
  - in the bullet `**The wheel, read again on 2026-11-28.**`, the `feature_extraction_whisper.py` line: `the last-frame drop at 129` becomes `the last-frame drop at 128`;
  - a new bullet right before `The CI box below stays open`, with the implementer's own numbers in place of `<n>` and the last round-4 plan commit in place of `<plan>`:

    ```text
      - **Round 4, 2026-11-28, on the local machine (Linux x86_64, 8 CPUs), on top of `<plan>`.** R1–R4 of "Round 4 of F-03, T16c and T17" changed comments and docstrings only; the four cases of `test_a_clip_over_30_s_reaches_the_asr_with_the_timestamps_flag` passed before and after. `.venv/bin/python -m pytest -q` gave <n> passed, and `.venv/bin/ruff check .` was clean. The boundary command of Facts printed `1864 0`. The last-frame drop is line 128 of the wheel, in Facts and in the bullet above.
    ```

- **R9.** `docs/PLAN.md`, the T17 Status:
  - in the round-2 paragraph, the sentence that starts with the renderer's name and `reads` becomes: `In the GitHub-flavored Markdown renderer, a text with a literal backslash before a pipe kept its five cells but lost the backslash on the page (Round 4 Facts).`
  - a new paragraph after the round-2 paragraph, with the implementer's own number in place of `<n>`:

    ```text
      The round-3 review found that doubling the backslashes put two backslashes in a code span. Round 4 (R5 of "Round 4 of F-03, T16c and T17"), on the local machine on 2026-11-28 (Linux x86_64, 8 CPUs): `_cell` now writes every ASCII punctuation character as a numeric character reference. `test_a_worst_error_text_reaches_the_page_as_literal_text` replaces the table tests of `5773d0d` and `0a7e3be`; it failed on its six cases with the `_cell` of `98815ea` and passed after the change. The ten committed texts hold no ASCII punctuation, so the rendered block of `docs/DECISION_MODEL.md` did not change, and its equality tests stayed green. `.venv/bin/python -m pytest -q tests/test_decision_report.py` gave <n> passed. The GitHub-flavored Markdown rendering is the one of Round 4 Facts; no test of the repo renders Markdown.
    ```

### Acceptance of round 4

- [ ] R1–R9 are applied as written, and `git show --stat` on each commit of this round lists no file but `src/hybrid_voice_kit/bench/tts.py`, `src/hybrid_voice_kit/decision/report.py`, `tests/test_bench_tts.py`, `tests/test_decision_report.py`, `docs/DECISION_MODEL.md` and `docs/PLAN.md`.
- [ ] `test_a_worst_error_text_reaches_the_page_as_literal_text` fails on its six cases with the `_cell` of `98815ea` and passes after R5.
- [ ] These three print nothing: `grep -nF -e 'needs return_timestamps' -e 'raises without the' -e 'removes the' -e 'drops the' -e 'needs the flag.' src/hybrid_voice_kit/bench/tts.py tests/test_bench_tts.py`, `grep -nF 'no note at all' src/hybrid_voice_kit/decision/report.py` and `grep -nF 'not hold' docs/DECISION_MODEL.md`.
- [ ] `.venv/bin/python -m pytest -q` is green and `.venv/bin/ruff check .` is clean.
- [ ] `test_the_doc_holds_the_rendered_block_of_the_committed_json` and `test_the_tables_in_the_doc_equal_the_report_output` pass, and `git diff 98815ea -- benchmarks/results/decision_v0.json artifacts/decision_v0/` prints nothing.
- [ ] The boundary command of F-03 Facts prints `1864 0`.
- [ ] Four commits, each with a blank line after its title and no `Co-authored-by`: `docs(bench)` for R1–R4, `fix(decision)` for R5, `docs(decision)` for R6 and R7, `docs(plan)` for R8 and R9. No push.

- **Not in scope:** the open CI boxes of F-03 and T27, which close after the push; T27 and its review; any change to `transcribe`, `score`, `colab/m2_bench.sh` or the JSON fields, including a field that names which call raised; a Markdown renderer as a dependency or in a test; a rewrite of any commit, the message of `92f23bb` included; a Colab run.
- **Test command:** `.venv/bin/python -m pytest -q tests/test_bench_tts.py tests/test_decision_report.py`, then `.venv/bin/python -m pytest -q` and `.venv/bin/ruff check .`
- **Gate:** none
- **Review rule of the final round.** The reviewer reads the commits of this round: the two `docs(plan)` commits that wrote this section and the four commits of R1–R9. A T27 commit in the same range belongs to the T27 review. A finding blocks only when it shows one of these: a box of "Acceptance of round 4" that is not met; a bug in code, which is wrong behaviour or a test that does not check what its name says; a false statement in a line that a commit of this round changes. Anything else, such as a true sentence that could be shorter, a line this round did not change, or a new idea, goes in the review report as a note for the orchestrator and does not block. The open CI boxes are outside this rule: they close after the push.
- **Before the push and M2:**
  - in place before the M2 session: the T08b and T09b hand-over and the smoke stop rule (finding 4), because the smoke JSONs are gone once the runtime closes. The plan commits of this round put them in;
  - what gates the push: the approval of this round and of the T27 review (each edit is reviewed before its push, "Execution order"), then green CI on the pushed tip, which M2 needs (T08b, "Before the session");
  - what changes nothing that M2 runs: R1–R9. R1–R4 are comments and docstrings, R5–R7 and R9 touch M3 files and their Status, and R8 is a Status. This round lands them before the push so that one push carries them.
- **Re-check rule of the plan fix.** The final review (`98815ea..c65d58d`) blocked on two lines of this plan: the last sentence of the T08b hand-over, and the parenthesis about the red test in the round-2 paragraph of the T17 Status. The `docs(plan)` commit right after `c65d58d` fixes them and adds this bullet. The reviewer reads only the lines of that commit, against those two findings: the T08b line against `stt.py` and `tts.py`, the T17 line against `git show 5773d0d` and `git show 0a7e3be`. A finding blocks only when a line of that commit is false against that source or leaves its finding open. Anything else is a note for the orchestrator.

## Round 4 of T27

- **Why.** The round-3 review of T27 (2026-11-28, on `98815ea`) returned CHANGES with three blocking findings and two notes: four on text and one on a test. It found no bug in the backend or in the Colab script of T27, and it found the three owner decisions recorded with the meaning the owner gave. This round is the replan: one closed list, then a final review by the rule below.
- **Base.** Before pasting this section, the implementer runs `BASE=$(git rev-parse HEAD)` and keeps the value: it is the tip this round starts from. This section goes at the end of `docs/PLAN.md`, after "Round 4 of F-03, T16c and T17", in one `docs(plan)` commit, called `<plan>` below. Then R1–R5, in order.

| Finding of round 3 | Decision | Why | Where |
|---|---|---|---|
| 1, the encoder tensor stated as at most 2950 frames | in | the runtime copies at most 2950 frames of the audio into a tensor of up to 3000 frames (Facts) | R2 |
| 2, the whole-file note of §7, and "changes no column" in §4 | in | `rtf_p50` and `rtf_p95` come from the per-file RTFs, and the cut can change the time that `decode_s` measures. So the notes define only `audio_s`, `decode_s` and `rtf`, and make no claim about the other columns | R1 (§4), R2 (§7) |
| 3, the extension put in the `sherpa-onnx-core` wheel | in | the extension is in the `sherpa-onnx` wheel, and the library is in the `sherpa-onnx-core` wheel (Facts) | R3 |
| note, the T27 Status points to a CI box that T27 does not have | in | the T27 Acceptance has no CI box; CI is checked by order 8 of "Execution order" and by T08b "Before the session" | R5 |
| note, the fake stream decodes without `accept_waveform` | in, red before green | a loader without that call passed the test of `82e1656` (Facts) | R4 (test), R5 (Status) |

No finding of round 3 becomes a new task, and none stays out. The planner also searched the snapshot for the same claims in other places. These four hits stay out, and this round changes none of their lines:

- `docs/BENCHMARKS.md`, Limits: "`audio_s`, `decode_s` and `rtf` also use the whole file (§7)". It speaks only of those three columns, which is the form that finding 2 asks for, and §7 stays true for it after R2.
- `bench/stt.py`, the docstring of `_load_whisper_small_int8`: "cuts any wav of 29.5 s or more to its first 29.5 s". This is true of the audio frames the runtime keeps, and the docstring says nothing about the tensor.
- The round-2 bullet of the T27 Status and `docs/BENCHMARKS.md`: "the `sherpa-onnx==2.0.3` cp313 Linux wheels". The plural is loose, because the `sherpa-onnx-core` wheel is `py3-none` (Facts below), but `docs/BENCHMARKS.md` names each wheel file in the next lines. It goes to the orchestrator as a note.
- The T27 "Files" bullet for `docs/PHONE_PROTOCOL.md`: "the timing columns stated to use the whole wav". R1 moves that statement from §4 to §7, and §7 still makes it after R2, so the bullet stays true.

- **Facts of round 4 of T27.** The planner ran these on 2026-11-28 on the local machine (Linux x86_64, 8 CPUs):
  - The upstream source at tag `v2.0.3` (`38016c6e0622e90bf417c35e8b47e0eb805af417`, from `git ls-remote`), read with `curl` from `raw.githubusercontent.com`:
    - `sherpa-onnx/csrc/offline-recognizer-whisper-impl.h`, in `DecodeStream` (85), which `DecodeStreams` calls for each stream (71–74). 121 sets `max_num_frames = 3000`. 126–127 take the frames from `s->GetFrames()`. 130–135 log "Only waves less than 30 seconds are supported. We process only the first 30 seconds and discard the remaining data" and set `num_frames` to `max_num_frames - 50`, which is 2950, when it is 2950 or more. 144–148 set the tail padding to 1000 frames, unless `tail_paddings` is above 0. 150–151 compute `actual_frames = std::min(num_frames + tail_padding_frames, max_num_frames)`. 159 copies the `num_frames` frames into the tensor. 161–162 fill the rest of it with zeros. 167 passes it, transposed at 164, to `ForwardEncoder`. So the encoder tensor holds at most 2950 frames from the audio and at most 3000 frames in all, whatever the tail padding. With the default padding, a wav of 2950 frames or more gives exactly 3000 frames, 50 of them zeros.
    - `sherpa-onnx/csrc/offline-whisper-model-config.h` 45 sets `tail_paddings = -1`. In the `sherpa-onnx` wheel, `sherpa_onnx/offline_recognizer.py` 1254 has the `from_whisper` default `tail_paddings: int = -1`, and the file equals the one at the tag. Neither `_load_whisper_small_int8` nor the §3.1 flags of `docs/PHONE_PROTOCOL.md` set it.
    - `sherpa-onnx/csrc/sherpa-onnx-offline.cc`: `begin` at 158, `ReadWave` at 168, `AcceptWaveform` at 179, `DecodeStreams` at 185, `end` at 187, and the `Elapsed seconds` line at 207. So the cut, which runs inside `DecodeStreams`, is inside the timed span.
  - The two Linux x86_64 wheels, downloaded with `pip download --no-deps --only-binary=:all: --python-version 3.13` and the manylinux x86_64 `--platform` tags into a directory outside the repo, unzipped, and read. They were not installed or imported. Each sha256 equals the digest in the PyPI JSON:
    - `sherpa_onnx-2.0.3-cp313-cp313-manylinux2014_x86_64.manylinux_2_17_x86_64.whl`, sha256 `fd9ae354b544781399efb3302d5a822627b8be3971ea7671198af490dbb38408`. It holds the extension `sherpa_onnx/lib/_sherpa_onnx.cpython-313-x86_64-linux-gnu.so`, and no `libonnxruntime.so`. `readelf -d` lists `libonnxruntime.so` as `NEEDED`, and `readelf -V` lists it at `VERS_1.28.2`. Its `METADATA` has `Requires-Dist: sherpa-onnx-core==2.0.3`.
    - `sherpa_onnx_core-2.0.3-py3-none-manylinux2014_x86_64.whl`, sha256 `3c4e54ed9ac03ef8cc9b7340dc18a1203017bdd0e4ecc9923562560006d881e0`. It holds `sherpa_onnx/lib/libonnxruntime.so`, `libsherpa-onnx-c-api.so` and `libsherpa-onnx-cxx-api.so`, and no Python extension. `readelf -V` shows that `libonnxruntime.so` defines `VERS_1.28.2`, and `strings` shows `1.28.2`.
    - `https://pypi.org/project/sherpa-onnx-core/2.0.3/` answered HTTP 200.
  - R4 was tried on a copy of `82e1656` outside the repo, with `PYTHONPATH` set to the `src/` of the copy:
    - with R4 applied, `tests/test_bench_stt.py` gave 25 passed;
    - with R4 applied and the `stream.accept_waveform(sample_rate, samples)` line of `_load_whisper_small_int8` deleted, it gave 1 failed, 24 passed, on `test_whisper_small_int8_loads_portuguese_on_the_cpu` with `AssertionError: decode_stream was called before accept_waveform`;
    - with the test of `82e1656` and that line deleted, it gave 25 passed. This is the gap the note found;
    - with R4 applied and `bench/stt.py` unchanged, the whole suite gave 586 passed, and `ruff check .` was clean. `ruff format --check` already fails on `tests/test_bench_stt.py` at `82e1656`, so it is not a gate.

### The corrections, R1–R5

- **R1.** `docs/PHONE_PROTOCOL.md`, §4, the end of the paragraph that starts `The 29.5 s cut applies to`. The sentence on the other two STT ids goes too: the paragraph already opens by naming `whisper-small-int8`. Replace these lines:

    ```text
    sample loses audio to the cut. The cut is on the **input of
    the recognizer**, and it changes no column of this protocol: `audio_s` is the sum
    of the wav headers, `decode_s` is the tool's own timing for the whole file and
    `rtf` is `decode_s` ÷ `audio_s`, so all three use the whole wav even when the
    recognizer heard only its first 29.5 s (§7). This protocol scores no transcript,
    so nothing here is trimmed to 29.5 s either. The other two STT ids have no such
    cut.
    ```

  with:

    ```text
    sample loses audio to the cut. The cut is on the **input of the recognizer**,
    not on the file; §7 says how it bears on `audio_s`, `decode_s` and `rtf`.
    ```

- **R2.** `docs/PHONE_PROTOCOL.md`, §7, the paragraph right after the metrics table. Replace it:

    ```text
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
    ```

  with:

    ```text
    `audio_s`, `decode_s` and `rtf` are defined on the whole file, for every
    backend. `audio_s` is the sum of the wav headers. `decode_s` is the CLI's own
    `Elapsed seconds`: the timer starts before the `ReadWave` of the file and stops
    when `DecodeStreams` returns, so it spans reading the wav and the processing up
    to the return of the recognition. `rtf` is `decode_s` ÷ `audio_s`. For
    `whisper-small-int8` the runtime keeps at most the first 2950 feature frames of
    the wav (§4) and pads them with zero frames, so the tensor that
    `ForwardEncoder` receives holds at most 2950 frames from the audio and at most
    3000 frames in all. The cut shortens what the model hears, not the file:
    `audio_s` keeps the whole duration from the wav header, and `decode_s` times
    the processing the runtime actually does, the cut of the features included.
    ```

- **R3.** `THIRD_PARTY.md`, "Runtimes and phonemizers", the whole `ONNX Runtime` row. Replace:

    ```text
    | ONNX Runtime | sherpa-onnx, kokoro-onnx, Piper | MIT | ✅ | https://pypi.org/project/onnxruntime/1.32.0/ and https://pypi.org/project/sherpa-onnx/2.0.3/ | 1.32.0 (PyPI `onnxruntime`); 1.28.2 in the Linux `sherpa-onnx-core` wheel of 2.0.3, which ships `sherpa_onnx/lib/libonnxruntime.so` and whose extension requires `VERS_1.28.2`; 1.28.2 for `onnxruntime-android`, which `build-android-arm64-v8a.sh` downloads for an own phone build | 2026-11-28 |
    ```

  with:

    ```text
    | ONNX Runtime | sherpa-onnx, kokoro-onnx, Piper | MIT | ✅ | https://pypi.org/project/onnxruntime/1.32.0/ and https://pypi.org/project/sherpa-onnx-core/2.0.3/ | 1.32.0 (PyPI `onnxruntime`); 1.28.2 in `sherpa_onnx/lib/libonnxruntime.so` of the Linux x86_64 `sherpa-onnx-core` 2.0.3 wheel (`sherpa_onnx_core-2.0.3-py3-none-manylinux2014_x86_64.whl`), which the CPython 3.13 extension of the Linux x86_64 `sherpa-onnx` 2.0.3 wheel (`sherpa_onnx-2.0.3-cp313-cp313-manylinux2014_x86_64.manylinux_2_17_x86_64.whl`) requires as `VERS_1.28.2`; 1.28.2 for `onnxruntime-android`, which `build-android-arm64-v8a.sh` downloads for an own phone build | 2026-11-28 |
    ```

- **R4.** `tests/test_bench_stt.py`, in one `test(bench)` commit, red before green. Only the test file is committed.
  1. Replace this block, from `class FakeStream:` to the `create_stream` return of `_install_fake_sherpa_onnx`:

     ```python
     class FakeStream:
         def __init__(self, text):
             self._text = text
             self.accepted = None
             self.result = None

         def accept_waveform(self, sample_rate, samples):
             self.accepted = (sample_rate, len(samples))

         def decode(self):
             self.result = type("Result", (), {"text": self._text})()


     def _install_fake_sherpa_onnx(monkeypatch, text="bom dia"):
         """A fake ``sherpa_onnx`` that records ``from_whisper`` and decodes a stub."""
         calls = {}
         module = types.ModuleType("sherpa_onnx")

         def from_whisper(**kwargs):
             calls["from_whisper"] = kwargs

             class Recognizer:
                 def create_stream(self):
                     return FakeStream(text)
     ```

     with:

     ```python
     class FakeStream:
         def __init__(self, text, calls):
             self._text = text
             self._calls = calls
             self.accepted = None
             self.result = None

         def accept_waveform(self, sample_rate, samples):
             self.accepted = (sample_rate, samples.tolist())
             self._calls["accept_waveform"] = self.accepted

         def decode(self):
             if self.accepted is None:
                 raise AssertionError("decode_stream was called before accept_waveform")
             self.result = type("Result", (), {"text": self._text})()


     def _install_fake_sherpa_onnx(monkeypatch, text="bom dia"):
         """A fake ``sherpa_onnx`` that records ``from_whisper`` and the waveform it gets.

         A stream decodes its stub text only after ``accept_waveform``.
         """
         calls = {}
         module = types.ModuleType("sherpa_onnx")

         def from_whisper(**kwargs):
             calls["from_whisper"] = kwargs

             class Recognizer:
                 def create_stream(self):
                     return FakeStream(text, calls)
     ```

  2. In `test_whisper_small_int8_loads_portuguese_on_the_cpu`, right after its last line, `assert transcribe(audio) == "bom dia"`, add:

     ```python
         assert calls["accept_waveform"] == (16000, [0.0, 0.5, -1.0])
     ```

  3. Run `.venv/bin/python -m pytest -q tests/test_bench_stt.py`: 25 passed.
  4. Red: in `src/hybrid_voice_kit/bench/stt.py`, delete only the line `        stream.accept_waveform(sample_rate, samples)` inside `_load_whisper_small_int8`, and leave the same line of `_load_parakeet_v3`. Run the same command: 1 failed, 24 passed, and the failure is `test_whisper_small_int8_loads_portuguese_on_the_cpu` with `AssertionError: decode_stream was called before accept_waveform`.
  5. Green: `git checkout -- src/hybrid_voice_kit/bench/stt.py`, then `git diff --exit-code -- src/hybrid_voice_kit/bench/stt.py` prints nothing. Run the same command: 25 passed.
  6. Any other count in steps 3–5 is a BLOQUEIO for the orchestrator, and nothing is committed.

- **R5.** `docs/PLAN.md`, the T27 Status. The F-03 Status has the same CI line, so this R replaces only the one followed by the T27 `**Goal:**` line. Replace these two lines:

    ```text
      - The CI box below stays open: this tip is not pushed yet.
    - **Goal:** a third STT backend, `whisper-small-int8`, that also has a phone path, so the phone protocol covers a Whisper model and not only Parakeet (B2, D3-A).
    ```

  with these, writing the date of the implementer's run in place of `<date>`, the output of `nproc` in place of `<cpus>`, the short SHA of the commit that added this section in place of `<plan>`, and the count of the full suite in place of `<n>`:

    ```text
      - **Round 4, <date>, on the local machine (Linux x86_64, <cpus> CPUs), on top of `<plan>`.** R1–R3 of "Round 4 of T27" changed docs only: the cut notes of `docs/PHONE_PROTOCOL.md` §4 and §7, and the ONNX Runtime row of `THIRD_PARTY.md`. R4 made the fake stream of `tests/test_bench_stt.py` refuse to decode before `accept_waveform`, and `test_whisper_small_int8_loads_portuguese_on_the_cpu` now checks the sample rate and the samples it gets. With the `accept_waveform` line of `_load_whisper_small_int8` deleted, `tests/test_bench_stt.py` gave 1 failed, 24 passed; with `bench/stt.py` as committed, it gave 25 passed. `.venv/bin/python -m pytest -q` gave <n> passed, and `.venv/bin/ruff check .` was clean. `not run`: any real decode, on Colab or on a phone.
      - **CI:** `not run` on this tip, which is not pushed. T27 has no CI box of its own. CI is checked by order 8 of "Execution order", which ends with green CI, and by the "Before the session" line of T08b, which needs `success` on a SHA of `origin/main` that holds T27.
    - **Goal:** a third STT backend, `whisper-small-int8`, that also has a phone path, so the phone protocol covers a Whisper model and not only Parakeet (B2, D3-A).
    ```

### Acceptance of round 4 of T27

- [ ] This section and R1–R5 are applied as written. `git log --format=%s $BASE..HEAD` lists five commits. From the oldest: `docs(plan)` for this section, `docs(phone)` for R1 and R2, `docs(bench)` for R3, `test(bench)` for R4, and `docs(plan)` for R5. Each has a blank line after its title and no `Co-authored-by`. No push.
- [ ] `git diff --stat $BASE` lists only `docs/PLAN.md`, `docs/PHONE_PROTOCOL.md`, `THIRD_PARTY.md` and `tests/test_bench_stt.py`, and `git diff $BASE -- src colab benchmarks artifacts pyproject.toml` prints nothing.
- [ ] R4 steps 3–5 gave 25 passed, then 1 failed, 24 passed on `test_whisper_small_int8_loads_portuguese_on_the_cpu`, then 25 passed.
- [ ] These four print nothing:
  - `grep -nF -e 'changes no column' -e 'no other column above' -e 'the encoder receives at most 2950' -e 'No cell is trimmed' -e 'nothing here is trimmed' docs/PHONE_PROTOCOL.md`
  - `grep -nF -e 'whose extension requires' -e 'https://pypi.org/project/sherpa-onnx/2.0.3/' THIRD_PARTY.md`
  - `grep -nF 'len(samples)' tests/test_bench_stt.py`
  - `awk '/^## T27\./,/^## T28\./' docs/PLAN.md | grep -nF -e 'The CI box below stays open' -e '<date>' -e '<cpus>' -e '<plan>' -e '<n>'`
- [ ] These three print `1`: `grep -cF '3000 frames in all' docs/PHONE_PROTOCOL.md`, `grep -cF 'https://pypi.org/project/sherpa-onnx-core/2.0.3/' THIRD_PARTY.md` and `awk '/^## T27\./,/^## T28\./' docs/PLAN.md | grep -cF 'T27 has no CI box of its own'`.
- [ ] The three check lines of the T11 test command, run with `f=docs/PHONE_PROTOCOL.md` (the `grep -nE`, the `for s in` loop and the `grep -qF '1.28.2' THIRD_PARTY.md` line), print nothing.
- [ ] `.venv/bin/python -m pytest -q` is green and `.venv/bin/ruff check .` is clean.

- **Not in scope:** any change to `src/`, `colab/m2_bench.sh` or `docs/BENCHMARKS.md`; the section "Round 4 of F-03, T16c and T17"; the four sweep items above; `--whisper-tail-paddings` as a protocol flag; a model download, a real decode or a Colab run; the CI of the pushed tip, which runs after the push; a rewrite of any commit.
- **Test command:** `.venv/bin/python -m pytest -q tests/test_bench_stt.py`, then `.venv/bin/python -m pytest -q`, `.venv/bin/ruff check .` and the T11 check.
- **Gate:** none
- **Review rule of the final round.** The reviewer reads the commits of `$BASE..HEAD`: the `docs(plan)` commit that adds this section and the four commits of R1–R5. A finding blocks only when it shows one of these: a box of "Acceptance of round 4 of T27" that is not met; a bug in code, which is wrong behaviour or a test that does not check what its name says; a false statement in a line that a commit of this round changes. Anything else goes in the review report as a note for the orchestrator and does not block: a true sentence that could be shorter, a line this round did not change, or a new idea. The CI of the pushed tip is outside this rule, because it runs after the push.
- **Before the push and M2:**
  - What gates the push: the approval of this round, by the rule above, and of "Round 4 of F-03, T16c and T17" ("Execution order": each edit is reviewed before its push). The T27 commits and the F-03, T16c and T17 commits are interleaved on the local `main`, so one push carries both, and only the orchestrator orders it.
  - What M2 needs from T27: the backend, the `STT_IDS` entry and the three downloads of `colab/m2_bench.sh`, and the revision row of `THIRD_PARTY.md`, all from `ad10647`. They are committed, and the round-3 review found no bug in the backend or in the Colab script. T08b "Before the session" then needs green CI on a SHA of `origin/main` that holds them.
  - What changes nothing that M2 runs: R1–R5. R1–R3 and R5 are docs, R4 is a test, and the second box proves that no file M2 runs changes. If this round stalls, the orchestrator may move R1–R5 after M2 without changing an M2 number; that is the orchestrator's call, because the push waits for the T27 review.

## Round 4 of T23a

- **Why.** The round-3 review of T23a (2026-11-29, on `9c50902`) returned CHANGES with five blocking findings and one note: two on the server URL (the parser's messages and a DEBUG log), one on cancellation, one on a redaction that broke a valid measurement, one on a test, and the note on two plan lines. At `9c50902` it found 749 passed and `ruff` and `bash -n` clean, and, with the loop's CLI at its default INFO level, a refused connection gave `server_error` with no URL, host or token in the output. Each round found new cases, often in the code the round before had just written, and the same three causes sit under all of them: a diagnostic redacted by flag misses every spelling the parser cannot attribute to that flag; the measurement process has no cancellation path of its own; a test that looks for a substring accepts any line that holds it. This round removes the three causes, in one closed list, and then a final review follows the rule below.
- **Base.** This section and the in-place fix of finding 6 (the T23a Files and Acceptance) come in one `docs(plan)` commit, called `<plan>` below. Before R1, the implementer runs `BASE=$(git rev-parse HEAD)` on `<plan>` and keeps the value. Then R1–R6, in order. Each R is committed once its green step passes; then its red step runs on the committed tree, and `git checkout -- <file>` brings the committed file back. `<plan>` is `ab26192`, and R1 is `c307ca9`. R2 as first written failed `ruff check .` (Facts 7), so the implementer stopped after R1, and one more commit, `docs(plan): fix the R2 test of round 4 of T23a so ruff passes`, called `<fix>` below, changes this section and nothing else. The implementer resumes at R2 on top of `<fix>`, with `BASE=$(git rev-parse ab26192)` if the kept value is lost.

| Finding of round 3 | Decision | Why | Where |
|---|---|---|---|
| 1, an ambiguous option prints the URL | in, as a rule | When argparse refuses a word, nothing tells which word is the URL: it quotes `--server-=URL` as an ambiguous prefix, `--serverurl=URL` as an unknown flag and `--reps URL` as a bad number (Facts 1). So the parser's stderr hides every value of the command line, whatever flag carried it | R3 (the rule, `_redact_text`), R4 (the parser) |
| 2, the DEBUG log carries the URL | in | It is the only log call of `llm.py`, and the only log call of `pipeline/` that holds the URL (Facts 2). `llm.py` then writes no log record at all | R1 |
| 3, the CLI outlives a cancelled run | in, at its cause | The shell already stops the measurement with SIGTERM and waits for it. The measurement is the process that owns the CLI, and the default action of SIGTERM ends it without the kill and wait that `subprocess.run` does on an exception (Facts 3 and 4). So the measurement turns SIGTERM into an exception; `colab/m4_run.sh` does not change | R2 |
| 4, the redaction breaks a valid measurement | in | The log is parsed as the CLI wrote it, and only the text an error quotes is redacted, in `run`, so an injected `runner` goes through the same place (Facts 5) | R3 |
| 5, the T23b test accepts an `echo` | in, as a rule | The test looked for substrings in lines. It now splits each line of the cell as the shell does, drops the comments, and compares the whole list with the commands T23b runs (Facts 6) | R5 |
| note 6, Files and Acceptance say the key is always removed | in | Since `3a2a952`, `_child_env` drops the key only when `HVK_FAKE_SERVER` is set | fixed in place by `<plan>` |

No finding of round 3 stays out, and none becomes a task. The planner also searched for the same three causes in other places. These hits stay out, and this round changes none of their lines:

- **The loop's own CLI.** `python -m hybrid_voice_kit.pipeline --server-=URL` quotes the URL too (Facts 1). Proposed to the orchestrator as a new task, F-05, after T23b. It does not gate T23b, because T23b never runs that CLI by hand: `measure` builds the CLI's argv with `--server-url` and the URL as two words; an ambiguous `--server-` in `cli_args` is refused by `_check_reserved` before any CLI runs, with a message that names only the flag; and an unknown flag the CLI quotes reaches the user only through the error of R3, which hides its value by case, so not in every form ("Re-check of the plan fix: the parser's refusal" below). Cost of F-05: the refusal of `_Parser` for the loop's parser, with the class moved to a module both import, which ends that class of leak at its cause, as it did for the measurement's parser; the whole log redacted before `_tail` in the errors of `run` (note 4 of that re-check); and one test for each, in `tests/test_pipeline_e2e.py` and `tests/test_pipeline_measure.py`; about half an hour, plus its review.
- **The spawn window.** A SIGTERM in the instant between the fork of a CLI and the moment `subprocess.run` waits for it in `communicate` is not covered: there the exception leaves `Popen.__init__` or the `with` block of `run` without a kill (Facts 4), so the CLI is left running or, in the second case, waited for until it ends. The window is the exec of one process and a few bytecodes, once per repetition. Closing it needs a pending-signal flag around the spawn, or a process group killed as a whole; R2 states the limit in the `_run_cli` docstring instead.
- **The six-character floor.** `_hidden_values` keeps the floor that `_secret_values` had in round 2: no http or https URL is shorter than eight characters, so a URL is always hidden, but a netloc, host or path part of five characters or fewer, quoted alone, is not. No message of the loop or of `llm.py` quotes a host alone since round 2 (finding 2 of round 2).
- **Other substring tests.** `tests/test_colab_scripts.py` is the only test that reads `docs/PLAN.md` (`grep -n 'PLAN.md' tests/*.py`), so no other cell test has the weakness of finding 5.
- **The run record.** `redact_command_line`, which writes `<redacted>` in the `command` of the JSON, keeps its round-2 rule (the four spellings the parser takes for `--server-url`, approved). A record is written only after a parse that succeeded, so an ambiguous or unknown spelling never reaches it, and the record must keep the ids, paths and counts that R3 hides from a diagnostic.

- **Facts of round 4 of T23a.** The planner ran these on 2026-11-29 on the local machine (Linux x86_64, 8 CPUs, Python 3.12.3), each on a clean copy of `git archive 9c50902` (the rebuild of Fact 7 on one of `c307ca9`), with `PYTHONPATH=<copy>/src` and `PYTHONDONTWRITEBYTECODE=1`. Every URL, host, path and key below is a synthetic marker.
  1. **The parser.** `python -m hybrid_voice_kit.pipeline.measure run --turns t.json --result r.json --stt a --tts b --server-model m '--server-=http://usuario-sintetico:senha-sintetica@host-sintetico.invalid/v1'` exited 2, and its last stderr line was `python -m hybrid_voice_kit.pipeline.measure run: error: ambiguous option: --server-=http://usuario-sintetico:senha-sintetica@host-sintetico.invalid/v1 could match --server-url, --server-model`. With `--server-url http://x.invalid/v1` and `'--serverurl=http://host-sintetico-2.invalid/v1'`, the top-level parser printed `error: unrecognized arguments: --serverurl=http://host-sintetico-2.invalid/v1`; with `--reps 'http://host-sintetico-3.invalid/v1'`, `error: argument --reps: invalid int value: 'http://host-sintetico-3.invalid/v1'`. The loop's CLI, `python -m hybrid_voice_kit.pipeline --in a.wav --out b.wav --server-model m '--server-=http://host-sintetico.invalid/v1'`, printed the same kind of ambiguous-option line with the URL and exited 2. In argparse, `error()`, `exit()` and `_print_message` read `_sys.stderr` when they are called: `/usr/lib/python3.12/argparse.py` 2652, 2663 and 2675, and the 3.13 branch of `Lib/argparse.py` (read from `raw.githubusercontent.com`) 2660, 2672, 2684 and 2690 (its `_warning`). So `contextlib.redirect_stderr` holds all of it in 3.12 and 3.13.
  2. **The DEBUG log.** `llm.chat_completion('oi', base_url=f'http://127.0.0.1:{port}/marcador-de-caminho/v1', model='m')`, on a loopback port bound and closed just before, under `logging.basicConfig(level=logging.DEBUG)`, logged `DEBUG hybrid_voice_kit.pipeline.llm POST http://127.0.0.1:<port>/marcador-de-caminho/v1/chat/completions model=m` and then raised `the text server could not be reached`. `grep -n 'logger\.\(debug\|info\|warning\|error\|exception\|critical\|log\)(' src/hybrid_voice_kit/pipeline/*.py` printed four lines: `llm.py:127` (that call), `core.py:137` (`logger.exception` with the transcript; the `LlmError` it logs has a fixed message and no context, `from None`), and `core.py:188` and `core.py:189`, the `stage=` and `route=` lines.
  3. **The cancellation.** A turns manifest whose one wav is a FIFO makes the real CLI block in `read_wav` with no model: `/proc/<cli>/wchan` read `wait_for_partner`. Started directly, `measure run` on that manifest, sent SIGTERM, returned -15, and its CLI was still alive afterwards, under a new parent. With a SIGTERM handler that raises `SystemExit(143)` added to `main` of that copy, it returned 143 and the CLI was gone when it returned. Through the shell, in a temporary clone with `colab/m4_run.sh` of `9c50902` and a stub `python` that runs the fake server loop and `exec`s the real interpreter for `measure`: SIGINT and SIGTERM, each sent to the shell during `smoke`, exited 130 and 143; the measurement and the fake were gone, and the CLI was alive in both cases. With the handler added to `main` and the same script, all three were gone in both cases. R2 installs that handler at the process entry instead of in `main`, and its own test proves that version (Facts 7). `bash -c 'sleep 30 & grep SigIgn /proc/$!/status; kill $!'` printed `SigIgn: 0000000000000006` (a tab after the colon): a background job of a non-interactive bash starts with SIGINT and SIGQUIT ignored, so the INT trap of the script, which sends SIGTERM, is what reaches the measurement. `python -X importtime -c 'import hybrid_voice_kit.pipeline.__main__'` gave a cumulative 222–241 ms over three runs, so the CLI opens its FIFO at least that long after its exec.
  4. **`subprocess.run` on an exception.** In `/usr/lib/python3.12/subprocess.py` (3.12.3), `run` (506) holds `except:  # Including KeyboardInterrupt, communicate handled that.` at 565, then `process.kill()` and `raise`; `Popen.__exit__` (1092) ends with `self.wait()` at 1118 for every exception but `KeyboardInterrupt`. The 3.13 branch (`cf31c2454b81`, read from `raw.githubusercontent.com`) has the same lines at 572 and 1132. A `SystemExit` raised by the handler while `communicate` waits is such an exception, so the CLI is killed and reaped before it propagates. Before that wait there is no kill: `_execute_child` forks (3.12: `self.pid = _fork_exec(` at 1885) and then reads the exec pipe (1908; 3.13: 1945), and `Popen.__init__` catches an exception there with `except:` (3.12: 1035; 3.13: 1049), closes the pipes and re-raises (1062; 3.13: 1076) without killing the child; and `run` enters `with Popen(...)` (3.12: 548; 3.13: 555) one line before its `try` (549; 556), where `__exit__` would wait without a kill. That is the spawn window above.
  5. **The broken measurement.** `measure._redact_text(<a server log>, ['--server-url', 'http://server:8000/v1'])` turned `INFO stage=server ms=1.0` into `INFO stage=<redacted> ms=1.0` and the route line into `INFO route=<redacted> total_ms=6.0`; `parse_log` then had no route, and `check_measurement` raised `the log has no measurement`.
  6. **The T23b test.** With the test of `9c50902`, the `pip list` line of the cell changed to `echo "python -m pip list --format=freeze"`, to `python -m pip list --format=freeze > /dev/null` and to `python -m pip list --format=freeze || true` gave 1 passed each time.
  7. **The R list, built.** A first build applied R1–R5 to a scratch copy of `9c50902` and gave 750, 754, 762, 768 and 768 passed after R1, R2, R3, R4 and R5, but it reported `ruff check .` clean after each, and that was false for R2: its test kept the FIFO fd in a `writer` it never read, and `ruff check .` gave `F841` (``Local variable `writer` is assigned to but never used``) at `tests/test_colab_scripts.py:1470:13`. That stopped the implementer after R1, which is `c307ca9`. R2 now closes that fd in the `finally` of its test, after every check. The rebuild ran on 2026-11-29 on the same machine, on a copy of `git archive c307ca9` with its own git history and this corrected section in its `docs/PLAN.md`. A script took each code block of R2–R5 from the text of this section and applied them in order; the same script, given the R2 of `ab26192`, reproduced that `F841` at the same line. With `PYTHONPATH=<copy>/src` and `PYTHONDONTWRITEBYTECODE=1`, `.venv/bin/ruff check . --no-cache`, `.venv/bin/python -m pytest -q -p no:cacheprovider` and `bash -n colab/m4_run.sh` ran on `c307ca9` and after each R: ruff printed `All checks passed!` each time, pytest gave 750 passed on `c307ca9` and 754, 762, 768 and 768 passed after R2, R3, R4 and R5, and `bash -n` passed each time. Every red and green count in R1–R5 below is the one that copy gave, at the state the R leaves (R1's on `c307ca9`). After each red step of R2, no CLI process was left. The R2 test sends its signal only once the CLI holds its FIFO open for reading, which it does after its imports, so the test never signals inside the spawn window.

### The corrections, R1–R6

- **The rule of diagnostics (R1, R3, R4).** The secret is the `--server-url` value; the key lives only in the environment and keeps its round-2 handling. `llm.py` logs nothing. In `measure`, the two texts that may quote a command line are the messages of its own parser and the CLI output or log that an error of `run` quotes. Both go through `_redact_text`, which hides every value of six characters or more of the word list it is given, whatever flag carried it, plus its netloc, host and path when they have six characters or more. The parser's stderr is redacted with the whole `argv` of the measurement; an error of `run` is redacted with `cli_args`, so the `--in` and `--out` paths that `run` adds itself stay visible there. The measurement never goes through it. A diagnostic then shows `<redacted>` where it quoted an id or the model name too; that is the cost of not having to know which word is the URL.

- **R1.** `src/hybrid_voice_kit/pipeline/llm.py` and `tests/test_llm.py`, one commit `fix(pipeline): keep the server URL out of the text client's log`.
  1. In the module docstring of `llm.py`, right after the paragraph on the API key, the one that ends with `explicitly.`, add this paragraph, with one blank line on each side:

     ```text
     The module writes no log record at all, so neither the key nor any part of
     ``base_url`` can reach a log through it, at any level.
     ```

  2. In `llm.py`, delete the line `import logging`, the line `logger = logging.getLogger(__name__)` together with the blank line after it, and the line `    logger.debug("POST %s model=%s", url, model)` of `chat_completion`. Nothing else in the file changes.
  3. In `tests/test_llm.py`, add `import socket` between `import logging` and `import time`. Then, right after the last line of `test_the_key_never_appears_in_the_log_of_a_failed_turn` (`    assert SECRET not in repr(result)`), add two blank lines and:

     ```python
     URL_MARKER = "marcador-sintetico-de-caminho"
     """A synthetic path segment of a private endpoint; never a real host or path."""


     def test_a_refused_connection_logs_no_part_of_the_url(no_key, caplog):
         """A DEBUG handler sees every record of a failed turn, and none holds the URL."""
         with socket.socket() as probe:
             probe.bind(("127.0.0.1", 0))
             port = probe.getsockname()[1]
         base_url = f"http://127.0.0.1:{port}/{URL_MARKER}/v1"

         with caplog.at_level(logging.DEBUG, logger="hybrid_voice_kit"):
             result = core.run_turn(None, _stages(llm.server_stage(base_url, MODEL)), tau=0.5)

         assert result.route == core.SERVER_ERROR_ROUTE
         assert caplog.records, "the failed turn logged nothing, so the check saw nothing"
         assert URL_MARKER not in caplog.text
         assert f"127.0.0.1:{port}" not in caplog.text
     ```

  4. Green: `.venv/bin/python -m pytest -q tests/test_llm.py`: 34 passed. `.venv/bin/python -m pytest -q`: 750 passed. `.venv/bin/ruff check .`: clean. Commit.
  5. Red: `git show 9c50902:src/hybrid_voice_kit/pipeline/llm.py > src/hybrid_voice_kit/pipeline/llm.py`, then `.venv/bin/python -m pytest -q tests/test_llm.py -k refused_connection`: 1 failed, with `marcador-sintetico-de-caminho` in `caplog.text`.
  6. `git checkout -- src/hybrid_voice_kit/pipeline/llm.py`, then the same command: 1 passed.

- **R2.** `src/hybrid_voice_kit/pipeline/measure.py` and `tests/test_colab_scripts.py`, one commit `fix(pipeline): reap the CLI of a turn when the measurement is cancelled`.
  1. In `measure.py`, add `import signal` between `import shlex` and `import subprocess`.
  2. In the docstring of `_run_cli`, right after the paragraph that ends `headers it receives in memory.`, add this paragraph, with one blank line on each side:

     ```text
         A SIGTERM to this process ends the child too: :func:`_stop_on_signal` turns
         it into :class:`SystemExit`, and while :func:`subprocess.run` waits for the
         CLI in ``communicate``, it kills and reaps the CLI on any exception before
         re-raising it, so this process exits after its CLI. A SIGTERM in the
         instant between the fork of the CLI and that wait is not covered: the CLI
         is then not killed.
     ```

  3. Replace the last two lines of `measure.py`:

     ```python
     if __name__ == "__main__":
         main()
     ```

     with:

     ```python
     def _stop_on_signal(signum, _frame):
         """Raise :class:`SystemExit` with ``128 + signum`` for the signal received.

         The default action of SIGTERM ends this process at once, and the CLI of the
         turn then runs on with no parent to wait for it. Raised as an exception
         while :func:`subprocess.run` waits for a CLI, it makes that call kill and
         reap the CLI first. The process then exits with 143, the status the shell
         reports for SIGTERM.
         """
         raise SystemExit(128 + signum)


     if __name__ == "__main__":
         # Only the process entry installs the handler: the tests call main()
         # in-process, and the test runner's own SIGTERM handling stays as it is.
         signal.signal(signal.SIGTERM, _stop_on_signal)
         main()
     ```

  4. In `tests/test_colab_scripts.py`, add `import errno` and `import json` between `import contextlib` and `import os`, and `import sys` between `import subprocess` and `import time`.
  5. In the same file, replace the first lines of `_running_m4`:

     ```python
     @contextlib.contextmanager
     def _running_m4(repo, bin_dir, argv, stub):
         """Start the script with an interrupting stub, and yield its ``Popen``."""
         stub.write_text(INTERRUPT_STUB, encoding="utf-8")
     ```

     with:

     ```python
     @contextlib.contextmanager
     def _running_m4(repo, bin_dir, argv, stub, text=INTERRUPT_STUB):
         """Start the script with an interrupting stub, and yield its ``Popen``."""
         stub.write_text(text, encoding="utf-8")
     ```

     and, in the same function, add the line `    env["REAL_PYTHON"] = sys.executable` right after `    env["STUB_LOG"] = str(repo / "stub.log")`.
  6. Right before the two decorator lines of `test_m4_run_reaps_the_fake_server_it_started` (`@pytest.mark.skipif(BASH is None, reason="bash is not installed")` and `@pytest.mark.parametrize("python_exit", [0, 9])`), add this, followed by two blank lines:

     ```python
     CANCEL_STUB = """#!/bin/sh
     name=${0##*/}
     if [ "$name" = python ]; then
       case " $* " in
         *" tests/fake_llm.py "*)
           echo $$ > "$STUB_LOG.server.pid"
           prev=""
           for arg in "$@"; do
             if [ "$prev" = "--ready-file" ]; then
               printf 'http://127.0.0.1:9999\\n' > "$arg"
             fi
             prev="$arg"
           done
           while :; do sleep 0.2; done
           ;;
         *" hybrid_voice_kit.pipeline.measure "*)
           echo $$ > "$STUB_LOG.measure.pid"
           exec "$REAL_PYTHON" "$@"
           ;;
       esac
     fi
     exit 0
     """
     """The fake server of INTERRUPT_STUB, and the real ``measure`` in place of its stub.

     ``exec`` keeps the pid, so the pid file names the measurement process itself.
     """


     def _cli_child(parent, timeout=30.0):
         """Wait until ``parent`` runs the loop's CLI as a child, and return its pid.

         The child is found in ``/proc`` by its parent pid and its command line, so
         the test waits on the process and not on a fixed delay.
         """
         deadline = time.monotonic() + timeout
         while time.monotonic() < deadline:
             if not _alive(parent):
                 raise AssertionError(f"process {parent} ended before it started the CLI")
             for entry in Path("/proc").iterdir():
                 if not entry.name.isdigit():
                     continue
                 try:
                     stat = (entry / "stat").read_text(encoding="utf-8")
                     words = (entry / "cmdline").read_bytes().split(b"\0")
                 except OSError:
                     continue
                 if int(stat.rsplit(")", 1)[1].split()[1]) == parent and (
                     b"hybrid_voice_kit.pipeline" in words
                 ):
                     return int(entry.name)
             time.sleep(0.05)
         raise AssertionError(f"process {parent} never started the CLI")


     def _fifo_writer(path, timeout=30.0):
         """Return a write fd of the FIFO ``path`` once a process holds it for reading.

         ``O_NONBLOCK`` makes the open fail with ``ENXIO`` until the CLI has opened
         the FIFO, which it does only after its imports, so by then its parent waits
         for it in ``communicate``. The caller writes nothing and closes the fd only
         in its ``finally``, so the CLI stays blocked in its read until a signal
         stops it.
         """
         deadline = time.monotonic() + timeout
         while time.monotonic() < deadline:
             try:
                 return os.open(path, os.O_WRONLY | os.O_NONBLOCK)
             except OSError as error:
                 if error.errno != errno.ENXIO:
                     raise
             time.sleep(0.05)
         raise AssertionError(f"no process opened {path} for reading")


     @pytest.mark.skipif(BASH is None, reason="bash is not installed")
     @pytest.mark.skipif(not Path("/proc/self/stat").is_file(), reason="needs /proc")
     @pytest.mark.parametrize("subcommand", ["smoke", "full"])
     @pytest.mark.parametrize("signal_name,status", [("SIGINT", 130), ("SIGTERM", 143)])
     def test_m4_run_cancellation_ends_the_measurement_its_cli_and_the_server(
         m4_clone, subcommand, signal_name, status
     ):
         """A signal to the script ends all three processes before the script exits.

         The measurement is the real ``measure`` module and its child is the real
         CLI, whose turn is a FIFO: the CLI blocks reading the wav, with no model,
         until something stops it. The signal goes out only once the CLI holds the
         FIFO open. Each pid is checked right after the script
         returns, with no grace period, because the script must have waited for all
         three.
         """
         repo, bin_dir = m4_clone
         turns_dir = repo / "out" / "turns"
         fifo = turns_dir / "turn-1.wav"
         os.mkfifo(fifo)
         turn = {"turn": 1, "text": "a", "expected_route": "local", "path": "out/turns/turn-1.wav"}
         (turns_dir / "turns.json").write_text(json.dumps([turn]), encoding="utf-8")
         argv = [subcommand, "--stt", M4_STT, "--tts", M4_TTS]
         cli_pid = None
         writer = None
         try:
             with _running_m4(repo, bin_dir, argv, bin_dir / "python", CANCEL_STUB) as process:
                 measure_pid = _wait_for(repo / "stub.log.measure.pid")
                 server_pid = _wait_for(repo / "stub.log.server.pid")
                 cli_pid = _cli_child(measure_pid)
                 writer = _fifo_writer(fifo)
                 process.send_signal(getattr(signal, signal_name))
                 try:
                     _stdout, stderr = process.communicate(timeout=30)
                 except subprocess.TimeoutExpired:
                     raise AssertionError("the script did not end after the signal") from None

                 assert process.returncode == status, stderr
                 assert not _alive(measure_pid), "the measurement outlived the script"
                 assert not _alive(cli_pid), "the CLI of the measurement outlived the script"
                 assert not _alive(server_pid), "the fake text server outlived the script"
         finally:
             # A CLI that outlived the script would block on the FIFO forever.
             if cli_pid is not None and _alive(cli_pid):
                 with contextlib.suppress(ProcessLookupError):
                     os.kill(cli_pid, signal.SIGKILL)
             # Closed only here, after every check: an EOF would end the CLI on its own.
             if writer is not None:
                 os.close(writer)
     ```

  7. Green: `.venv/bin/python -m pytest -q tests/test_colab_scripts.py -k cancellation_ends`: 4 passed; `tests/test_colab_scripts.py`: 118 passed. `.venv/bin/python -m pytest -q`: 754 passed. `.venv/bin/ruff check .`: clean. Commit.
  8. Red: `sed -i '/^    signal.signal(signal.SIGTERM, _stop_on_signal)$/d' src/hybrid_voice_kit/pipeline/measure.py`, then `.venv/bin/python -m pytest -q tests/test_colab_scripts.py -k cancellation_ends`: 4 failed, each with `AssertionError: the CLI of the measurement outlived the script`. Then `ps -eo cmd | grep -c '[h]ybrid_voice_kit.pipeline --backends'` prints `0`: the `finally` of the test killed each CLI it left.
  9. `git checkout -- src/hybrid_voice_kit/pipeline/measure.py`, then the same `-k cancellation_ends` command: 4 passed.

- **R3.** `src/hybrid_voice_kit/pipeline/measure.py` and `tests/test_pipeline_measure.py`, one commit `fix(pipeline): parse the CLI log raw and redact every value in its errors`.
  1. In `measure.py`, replace the docstring line under `REDACTED = "<redacted>"`:

     ```python
     """What the run record keeps of a value that may be a secret."""
     ```

     with:

     ```python
     """What the run record and the diagnostics show in place of a value that may be a secret."""
     ```

  2. In `_check_reserved`, replace:

     ```python
             option = _resolve_option(arg.split("=", 1)[0], options)
             if option in _RESERVED_FLAGS:
                 raise ValueError(
                     f"{option} is reserved: it is set by this measurement and must not be "
                     f"passed in cli_args (got {arg!r})"
                 )
     ```

     with:

     ```python
             name = arg.split("=", 1)[0]
             option = _resolve_option(name, options)
             if option in _RESERVED_FLAGS:
                 raise ValueError(
                     f"{option} is reserved: it is set by this measurement and must not be "
                     f"passed in cli_args (got {name!r})"
                 )
     ```

  3. In the docstring of `run`, right after the paragraph that ends `nothing of the loop, even though every process exited zero.`, add this paragraph, with one blank line on each side:

     ```text
         The log is parsed as the CLI wrote it. An error that quotes the CLI output,
         or what the log measured, goes through :func:`_redact_text` with
         ``cli_args``, so no URL the caller passed shows in it, whatever flag
         carried it.
     ```

  4. In the body of `run`, replace:

     ```python
                         + _tail(log)
                     )
                 parsed = check_measurement(parse_log(log), turn)
     ```

     with:

     ```python
                         + _redact_text(_tail(log), cli_args)
                     )
                 try:
                     parsed = check_measurement(parse_log(log), turn)
                 except RuntimeError as error:
                     raise RuntimeError(_redact_text(str(error), cli_args)) from None
     ```

  5. In the docstring of `_run_cli`, replace its last paragraph:

     ```text
         The child's own output is scrubbed of the server URL before it is returned:
         the CLI prints the message of the error it catches, and a URL the parser
         refuses used to carry its host there. :func:`_redact_text` removes every
         spelling of the URL the parent was given, so the error the caller reports
         carries no part of the endpoint.
     ```

     with:

     ```text
         The output comes back as the CLI wrote it: :func:`run` parses the
         measurement from it, and quotes it in an error only through
         :func:`_redact_text`. Redacting it here changed the measurement itself: a
         server at ``http://server:8000/v1`` turned ``stage=server`` and
         ``route=server`` into ``<redacted>``, and the turn was refused.
     ```

  6. The last line of `_run_cli`:

     ```python
         return completed.returncode, _redact_text(completed.stderr + completed.stdout, argv)
     ```

     becomes:

     ```python
         return completed.returncode, completed.stderr + completed.stdout
     ```

  7. Replace the whole functions `_redact_text` and `_secret_values`, from `def _redact_text(text, argv):` to the `return sorted(...)` line of `_secret_values`, with:

     ```python
     def _redact_text(text, argv):
         """Return ``text`` with the values of ``argv`` replaced by :data:`REDACTED`.

         This is the one rule for every diagnostic that quotes text this module did
         not write: the messages of its own parser, and the CLI output or log that
         an error of :func:`run` quotes. Such a text gives no way to tell which word
         is the server URL: argparse quotes ``--server-=URL`` as an ambiguous
         prefix, ``--serverurl=URL`` as an unknown flag and ``--reps URL`` as a bad
         number. So every value of six characters or more is hidden
         (:func:`_hidden_values`), whatever flag it came with, and so are its
         netloc, host and path when they have six characters or more, because the
         CLI may quote only part of a URL it refused.

         The measurement never goes through here: :func:`run` parses the log as the
         CLI wrote it.
         """
         values = _hidden_values(argv)
         for value in values:
             text = text.replace(value, REDACTED)
         for value in values:
             text = _redact_parts(text, value)
         return text


     def _hidden_values(argv):
         """Return the values of ``argv`` that a diagnostic hides, longest first.

         A value is a word that does not start with ``-``, or the part after ``=``
         of a word that does. Values shorter than six characters stay: no http or
         https URL is that short, and replacing words of a few letters would garble
         the message. Longer values go first, so a URL is replaced before a shorter
         value inside it.
         """
         values = []
         for word in argv:
             if word.startswith("-"):
                 _name, separator, value = word.partition("=")
                 if separator:
                     values.append(value)
             else:
                 values.append(word)
         return sorted({value for value in values if len(value) >= 6}, key=len, reverse=True)
     ```

  8. In `tests/test_pipeline_measure.py`, the first line of `test_the_scrubber_leaves_a_command_without_the_flag_alone`:

     ```python
     def test_the_scrubber_leaves_a_command_without_the_flag_alone():
     ```

     becomes these two lines:

     ```python
     def test_the_scrubber_leaves_a_text_that_quotes_no_value_alone():
         """A text that holds no value of the command line comes back unchanged."""
     ```

  9. Right before the decorator `@pytest.mark.parametrize("flag", ["--server-url", "--server-url=", "--server-u", "--server-u="])` of `test_a_bad_server_url_leaks_no_host_to_the_result_or_the_error`, add this, followed by two blank lines:

     ```python
     def test_a_host_named_like_a_stage_leaves_the_measurement_as_the_cli_logged_it(
         tmp_path, monkeypatch
     ):
         """The log is parsed as the CLI wrote it, so a host named ``server`` changes nothing."""

         class Completed:
             returncode = 0
             stdout = ""
             stderr = _server_log()

         monkeypatch.setattr(measure.subprocess, "run", lambda argv, **kwargs: Completed())
         turns = [{"turn": 1, "text": "a", "expected_route": "server", "path": "t1.wav"}]

         document = measure.run(
             turns, 1, ["--server-url", "http://server:8000/v1"], tmp_path / "m4-run.json"
         )

         assert document["turns"][0]["repetitions"][0]["route"] == "server"
         assert document["stages"]["server"]["n"] == 1


     @pytest.mark.parametrize(
         "cli_args",
         [
             ["--server-url", SECRET_URL],
             ["--server-url=" + SECRET_URL],
             ["--server-u", SECRET_URL],
             ["--serverurl=" + SECRET_URL],
             ["--stt", SECRET_URL],
         ],
     )
     def test_a_failed_turn_quotes_the_cli_output_with_every_value_hidden(tmp_path, cli_args):
         """Whatever flag carried it, no value of ``cli_args`` reaches the error."""
         turns = [{"turn": 1, "text": "a", "expected_route": "local", "path": "t1.wav"}]
         log = f"python -m hybrid_voice_kit.pipeline: refused {SECRET_URL}\n"

         with pytest.raises(RuntimeError, match="exited 2") as info:
             measure.run(turns, 1, cli_args, tmp_path / "m4-run.json", runner=_logs([(2, log)]))

         for marker in SECRET_MARKERS:
             assert marker not in str(info.value)
         assert measure.REDACTED in str(info.value)


     def test_a_refused_measurement_quotes_no_value_of_the_command_line(tmp_path):
         """The error names the route the log gave, and that word may be the host."""
         turns = [{"turn": 1, "text": "a", "expected_route": "local", "path": "t1.wav"}]
         log = _stage_log(wake=1.0, vad=2.0) + "INFO route=hostsintetico total_ms=3.0\n"

         with pytest.raises(RuntimeError, match="no known route") as info:
             measure.run(
                 turns,
                 1,
                 ["--server-url", "http://hostsintetico:8000/v1"],
                 tmp_path / "m4-run.json",
                 runner=_logs([(0, log)]),
             )

         assert "hostsintetico" not in str(info.value)


     def test_a_reserved_flag_is_named_without_its_value(tmp_path):
         turns = [{"turn": 1, "text": "a", "expected_route": "local", "path": "t1.wav"}]

         with pytest.raises(ValueError, match="--wake is reserved") as info:
             measure.run(
                 turns, 1, ["--wake=" + SECRET_URL], tmp_path / "m4-run.json", runner=_logs([])
             )

         for marker in SECRET_MARKERS:
             assert marker not in str(info.value)
     ```

  10. Green: `.venv/bin/python -m pytest -q tests/test_pipeline_measure.py -k 'named_like_a_stage or every_value_hidden or refused_measurement_quotes or named_without_its_value'`: 8 passed; `tests/test_pipeline_measure.py`: 80 passed. `.venv/bin/python -m pytest -q`: 762 passed. `.venv/bin/ruff check .`: clean. Commit.
  11. Red, five mutations of `src/hybrid_voice_kit/pipeline/measure.py`, one at a time. Each one is followed by its test command, then by `git checkout -- src/hybrid_voice_kit/pipeline/measure.py`:
      - the redaction back in `_run_cli`: `sed -i 's/^    return completed.returncode, completed.stderr + completed.stdout$/    return completed.returncode, _redact_text(completed.stderr + completed.stdout, argv)/' src/hybrid_voice_kit/pipeline/measure.py`; `-k named_like_a_stage`: 1 failed (finding 4);
      - the tail unredacted: `sed -i 's/^                    + _redact_text(_tail(log), cli_args)$/                    + _tail(log)/' src/hybrid_voice_kit/pipeline/measure.py`; `-k every_value_hidden`: 5 failed;
      - the refused measurement unredacted: `sed -i 's/^                raise RuntimeError(_redact_text(str(error), cli_args)) from None$/                raise/' src/hybrid_voice_kit/pipeline/measure.py`; `-k refused_measurement_quotes`: 1 failed;
      - the value back in the reserved-flag error: `sed -i 's/(got {name!r})/(got {arg!r})/' src/hybrid_voice_kit/pipeline/measure.py`; `-k named_without_its_value`: 1 failed;
      - a redaction by flag instead of the rule: `sed -i 's/^    values = \[\]$/    return [argv[i + 1] for i, w in enumerate(argv[:-1]) if w == "--server-url"]/' src/hybrid_voice_kit/pipeline/measure.py`; `-k every_value_hidden`: 4 failed, 1 passed (only the `--server-url URL` case passes).
  12. After the last `git checkout`, the `-k 'named_like_a_stage or every_value_hidden or refused_measurement_quotes or named_without_its_value'` command of step 10: 8 passed.

- **R4.** `src/hybrid_voice_kit/pipeline/measure.py` and `tests/test_pipeline_measure.py`, one commit `fix(pipeline): hide every value in the measurement's parser messages`.
  1. In `measure.py`, add `import contextlib` and `import io` between `import argparse` and `import json`.
  2. Replace the first three lines of `main`:

     ```python
     def main(argv=None):
         parser = _build_parser()
         args = parser.parse_args(argv)
     ```

     with:

     ```python
     def main(argv=None):
         argv = sys.argv[1:] if argv is None else [str(arg) for arg in argv]
         args = _parse(argv)
     ```

  3. Right before `def _build_parser():`, add this function, followed by two blank lines:

     ```python
     def _parse(argv):
         """Return the parsed ``argv``; a refused one is reported with its values hidden.

         On a bad command line argparse writes its usage and its error to stderr and
         exits 2, and the error quotes the word it refused: ``--server-=URL`` as an
         ambiguous prefix, ``--serverurl=URL`` as an unknown flag, ``--reps URL`` as
         a bad number. None of them resolves to ``--server-url``, so a redaction by
         flag would let the URL through. Whatever the parser writes to stderr is
         held here and written only after :func:`_redact_text` has hidden the values
         of ``argv`` in it. The help goes to stdout and quotes no value.
         """
         held = io.StringIO()
         try:
             with contextlib.redirect_stderr(held):
                 return _build_parser().parse_args(argv)
         finally:
             sys.stderr.write(_redact_text(held.getvalue(), argv))
     ```

  4. In `tests/test_pipeline_measure.py`, right before `def test_the_wake_extra_holds_openwakeword_and_the_pipeline_extra_does_not():`, add this, followed by two blank lines:

     ```python
     RUN_ARGV = [
         "run",
         "--turns",
         "out/turns/turns.json",
         "--result",
         "out/results/m4-run.json",
         "--stt",
         "parakeet-v3-int8",
         "--tts",
         "kokoro-pt-pf_dora",
         "--server-model",
         "modelo-de-teste",
     ]
     """Every flag of ``run`` but the server URL, so each case below fails on its URL word."""


     @pytest.mark.parametrize(
         "words",
         [
             ["--server-=" + SECRET_URL],
             ["--server-url", "x", "--serverurl=" + SECRET_URL],
             ["--server-url", "x", "--serverurl", SECRET_URL],
             ["--server-url", "x", SECRET_URL],
             ["--server-url", "x", "--reps", SECRET_URL],
             ["--server-url", "x", "--reps=" + SECRET_URL],
         ],
     )
     def test_a_refused_command_line_is_reported_with_every_value_hidden(capsys, words):
         """argparse quotes the word it refuses, and it cannot tell which one is the URL."""
         with pytest.raises(SystemExit) as info:
             measure.main(RUN_ARGV + words)

         captured = capsys.readouterr()
         assert info.value.code == 2
         assert "error:" in captured.err
         assert measure.REDACTED in captured.err
         for marker in SECRET_MARKERS:
             assert marker not in captured.err
             assert marker not in captured.out
     ```

  5. Green: `.venv/bin/python -m pytest -q tests/test_pipeline_measure.py -k refused_command_line`: 6 passed; `tests/test_pipeline_measure.py`: 86 passed. `.venv/bin/python -m pytest -q`: 768 passed. `.venv/bin/ruff check .`: clean. Commit.
  6. Red: `sed -i 's/^        with contextlib.redirect_stderr(held):$/        with contextlib.nullcontext():/' src/hybrid_voice_kit/pipeline/measure.py`, then `.venv/bin/python -m pytest -q tests/test_pipeline_measure.py -k refused_command_line`: 6 failed.
  7. `git checkout -- src/hybrid_voice_kit/pipeline/measure.py`, then the same command: 6 passed.

- **R5.** `tests/test_colab_scripts.py` only, one commit `test(colab): compare the whole T23b cell with the commands it runs`.
  1. Add `import shlex` between `import re` and `import shutil`.
  2. Delete the function `_is_comment` (its three lines) and the two blank lines after it. R5 removes its only use.
  3. Replace the whole function `test_the_t23b_cell_records_every_installed_package_between_setup_and_smoke`, which keeps its decorator line above it:

     ```python
     def test_the_t23b_cell_records_every_installed_package_between_setup_and_smoke():
         """T23b's hand-over needs the versions it ran, and the cell is where T08b has it.

         Only the lines bash would run count: a commented command is not a command,
         so it does not satisfy this test.
         """
         plan = (ROOT / "docs" / "PLAN.md").read_text(encoding="utf-8")
         section = plan[plan.index("### T23b."):plan.index("### T23c.")]
         cell = section[section.index("```bash"):section.index("```\n\n", section.index("```bash"))]

         lines = [line.strip() for line in cell.splitlines() if not _is_comment(line)]
         freeze = [line for line in lines if "pip list --format=freeze" in line]
         assert len(freeze) == 1, cell
         index = lines.index(freeze[0])
         setup = next(i for i, line in enumerate(lines) if "m4_run.sh setup" in line)
         smoke = next(i for i, line in enumerate(lines) if "m4_run.sh smoke" in line)
         assert setup < index < smoke, "pip list must run after setup and before smoke"
     ```

     with:

     ```python
     def test_the_t23b_cell_records_every_installed_package_between_setup_and_smoke():
         """T23b's hand-over needs the versions it ran, and the cell is where T08b has it.

         Each line of the cell is split into words the way the shell splits it, with
         its comment dropped, and the whole list is compared, in order, with the
         commands T23b runs. A commented, echoed, redirected, ``|| true`` or moved
         ``pip list`` changes that list, so none of them satisfies this test.
         """
         plan = (ROOT / "docs" / "PLAN.md").read_text(encoding="utf-8")
         section = plan[plan.index("### T23b."):plan.index("### T23c.")]
         start = section.index("```bash") + len("```bash")
         cell = section[start:section.index("```", start)]
         commands = [shlex.split(line, comments=True) for line in cell.splitlines()]

         assert [words for words in commands if words] == [
             ["git", "checkout", "--detach", "<SHA>", "&&", "git", "rev-parse", "HEAD"],
             ["git", "status", "--porcelain"],
             ["bash", "colab/m4_run.sh", "setup", "--stt", "<id>", "--tts", "<id>"],
             ["python", "-m", "pip", "list", "--format=freeze"],
             ["bash", "colab/m4_run.sh", "smoke", "--stt", "<id>", "--tts", "<id>"],
             ["bash", "colab/m4_run.sh", "full", "--stt", "<id>", "--tts", "<id>"],
         ]
     ```

  4. Green: `.venv/bin/python -m pytest -q tests/test_colab_scripts.py -k t23b`: 1 passed; `tests/test_colab_scripts.py`: 118 passed. `.venv/bin/python -m pytest -q`: 768 passed. `.venv/bin/ruff check .`: clean. Commit.
  5. Red, five mutations of the `pip list` line of the T23b cell, one at a time. Each one is followed by `.venv/bin/python -m pytest -q tests/test_colab_scripts.py -k t23b`, which gives 1 failed, then by `git checkout -- docs/PLAN.md`. With `P='^  python -m pip list --format=freeze\( *# every installed name and version, for the record\)$'`:
      - commented: `sed -i "s@$P@  # python -m pip list --format=freeze\1@" docs/PLAN.md`;
      - echoed: `sed -i "s@$P@  echo \"python -m pip list --format=freeze\"\1@" docs/PLAN.md`;
      - redirected: `sed -i "s@$P@  python -m pip list --format=freeze > /dev/null\1@" docs/PLAN.md`;
      - `|| true`: `sed -i "s@$P@  python -m pip list --format=freeze || true\1@" docs/PLAN.md`;
      - moved after the smoke: `sed -i -e '/^  python -m pip list --format=freeze *# every installed name and version, for the record$/{h;d}' -e '/^  bash colab\/m4_run.sh smoke --stt <id> --tts <id>$/G' docs/PLAN.md`.
  6. After the last `git checkout`, the same command: 1 passed.

- **R6.** `docs/PLAN.md`, the T23a Status, one commit `docs(plan): record round 4 of the T23a review in the Status`. Right after the first bullet of the Status, the one that reports `749 passed`, add this bullet. Write the date of the implementer's run in place of `<date>`, the output of `nproc` in place of `<cpus>`, the output of `.venv/bin/python -c 'import platform; print(platform.python_version())'` in place of `<python>`, and the short SHA of `$BASE` in place of `<plan>`:

     ```text
       - **Round 4 of the review, <date>, on the local machine (Linux x86_64, <cpus> CPUs, Python <python>), on top of `<plan>`.** The round-3 review returned CHANGES on `9c50902`; "Round 4 of T23a" is the replan, and R1–R5 apply it. R1: `llm.py` writes no log record; `test_a_refused_connection_logs_no_part_of_the_url` failed with the `llm.py` of `9c50902`. R2: a SIGTERM to the measurement process is `SystemExit(143)`, so `subprocess.run`, while it waits for the CLI, kills and reaps it before the process exits; `test_m4_run_cancellation_ends_the_measurement_its_cli_and_the_server` runs the real `measure` and the real CLI on a FIFO turn, and gave 4 failed without the handler and 4 passed with it. R3: `run` parses the log as the CLI wrote it and hides every value of six characters or more of `cli_args` in the errors it raises; each of the five mutations of R3 made the new test it targets fail. R4: the stderr of the measurement's parser goes through the same redaction; `test_a_refused_command_line_is_reported_with_every_value_hidden` gave 6 failed without it. R5: the T23b cell is compared whole; a commented, echoed, redirected, `|| true` or moved `pip list` gave 1 failed each. `.venv/bin/python -m pytest -q` gave 768 passed, `.venv/bin/ruff check .` was clean, and `bash -n colab/m4_run.sh` passed. `not run`: every model, and a cancellation on Colab.
     ```

### Acceptance of round 4 of T23a

- [ ] `git log --format=%s $BASE~1..HEAD` lists eight commits. From the oldest: `<plan>`, a `docs(plan)` commit; the title of R1; `<fix>`, a `docs(plan)` commit; then the titles of R2, R3, R4, R5 and R6, as written above. Each commit has a blank line after its title and no `Co-authored-by` (`git log -1 --format=%B <sha> | grep -ciE 'co-authored'` prints `0` for each). No push.
- [ ] `git diff --stat $BASE` lists only `src/hybrid_voice_kit/pipeline/llm.py`, `src/hybrid_voice_kit/pipeline/measure.py`, `tests/test_llm.py`, `tests/test_pipeline_measure.py`, `tests/test_colab_scripts.py` and `docs/PLAN.md`, and `git diff $BASE -- colab pyproject.toml benchmarks artifacts docs/BENCHMARKS.md tests/fake_llm.py` prints nothing.
- [ ] Every green, red and green-again count of R1–R5 is the one its R gives. Any other count is a BLOQUEIO for the orchestrator, and nothing more is committed.
- [ ] These print nothing: `grep -n 'logger\|logging' src/hybrid_voice_kit/pipeline/llm.py`; `grep -rn --include='*.py' '_secret_values\|_is_comment' src tests`; `grep -nF -e '(got {arg!r})' -e '_redact_text(completed' src/hybrid_voice_kit/pipeline/measure.py`; `awk '/^### T23a\./,/^### T23b\./' docs/PLAN.md | grep -nF -e '<date>' -e '<cpus>' -e '<python>' -e '<plan>'`.
- [ ] These print `1`: `grep -cF 'signal.signal(signal.SIGTERM, _stop_on_signal)' src/hybrid_voice_kit/pipeline/measure.py`, `grep -cF 'contextlib.redirect_stderr(held)' src/hybrid_voice_kit/pipeline/measure.py` and `awk '/^### T23a\./,/^### T23b\./' docs/PLAN.md | grep -cF 'Round 4 of the review'`.
- [ ] `ps -eo cmd | grep -c '[h]ybrid_voice_kit.pipeline --backends'` prints `0` at the end.
- [ ] `.venv/bin/python -m pytest -q` gives 768 passed, `.venv/bin/ruff check .` is clean and `bash -n colab/m4_run.sh` passes.

- **Not in scope:** the five hits of the sweep above (the loop's CLI parser, which is F-05 for the orchestrator; the spawn window; the six-character floor; other cell tests; the run record); any change to `colab/m4_run.sh`, `tests/fake_llm.py`, `pyproject.toml`, `bench/report.py` or `docs/BENCHMARKS.md`; a Colab run or a model download; the push and its CI; a rewrite of any commit.
- **Test command:** `.venv/bin/python -m pytest -q tests/test_llm.py tests/test_pipeline_measure.py tests/test_colab_scripts.py`, then `.venv/bin/python -m pytest -q`, `.venv/bin/ruff check .` and `bash -n colab/m4_run.sh`.
- **Gate:** none
- **Review rule of the final round.** The reviewer reads only the commits of `$BASE~1..HEAD`: `<plan>`, which adds this section and fixes the T23a Files and Acceptance in place, `<fix>`, which corrects this section after R1, and the six commits of R1–R6. A finding blocks only when it shows one of these: a box of "Acceptance of round 4 of T23a" that is not met; a bug in a line that a commit of this round changes, which is wrong behaviour or a test that does not check what its name says; a false statement in a line that a commit of this round changes. Anything else goes in the review report as a note for the orchestrator and does not block: a true sentence that could be shorter, a line this round did not change, a new idea, and the five sweep hits above, which this section names and leaves out on purpose. The CI of the pushed tip is outside this rule, because it runs after the push.
- **Re-check of the plan fix: the parser's refusal.** The re-check of `cd43b91`, `41432ae` and `59600b5` found two more forms in which argparse quotes a word that the redaction let through, after the abbreviated flag, the ambiguous prefix and the `%r` with a backslash that the reviews before it found: the suffix after `-h`, and, in 3.12.12 and 3.13.9, a word after `--` with a double quote before its `=` and a single quote after it. The assumption under all of them was that the error argparse builds from `argv` can be redacted by the words of `argv`. It cannot: argparse quotes a piece of a word that its own parsing chose (whole, the part after `=`, or the part after a one-letter flag; and, in 3.12.12 and 3.13.9, a word after `--`, whole), and `repr` escapes a single quote only when that piece holds both quotes, so the form of a value depends on text the redaction does not see. A redaction would have to parse as each version of argparse does.
  - **Decision: (a), at the cause, in T23a.** The parser's `error` writes the usage, which argparse builds from the parser alone, and one fixed line, and drops the message, so nothing taken from `argv` reaches stderr, in any form, and no case is left to find (`29b11f6`). It is one method of two lines, and it removes the held stderr instead of adding one more case. (b) would have left a known leak in the parser that a person runs by hand, with a URL that may come from Colab Secrets, and the same class open in the next review.
  - **Facts.** The planner ran these on 2026-11-29 on the local machine (Linux x86_64, 8 CPUs, Python 3.12.3), with `PYTHONPATH=<copy>/src` and `PYTHONDONTWRITEBYTECODE=1`, on a clean copy of `git archive 59600b5` (1 and 2) and of `git archive 285e506` (4). `<argparse>` is the stdlib `argparse.py` of 3.12.3, or that of 3.11.14, 3.12.12 or 3.13.9, read from `raw.githubusercontent.com` at its tag and put first on `PYTHONPATH`, so the measurement and, in 4, the loop's CLI it starts both load it. The URL is synthetic, with a single quote in its password and a double quote in its path.
    1. `-h--URL` after a valid `run` line printed `argument -h/--help: ignored explicit argument '--https://usuario-sintetico:senha\'sintetica@<redacted>/<redacted>'` under all four `<argparse>`.
    2. `--` followed by `-chave"sintetica=URL`, with the URL cut before the double quote of its path, printed `argument command: invalid choice: '<redacted>=https://usuario-sintetico:senha\'sintetica@<redacted>/v1'` under 3.12.12 and 3.13.9, and `invalid choice: '--'` under 3.12.3 and 3.11.14.
    3. In each of the four `argparse.py`, `error` is the one caller of `exit` with a message; `print_usage` and `print_help` write what `format_usage` and `format_help` build from the parser; the help and the version go to stdout; and, in 3.13.9 only, `_warning` also writes to stderr, for an argument declared `deprecated`, which this parser does not declare. `add_subparsers` sets `parser_class` to `type(self)` in all four, so `turns` and `run` refuse through the same `error`.
    4. With the same URL and the `measure.py` of `29b11f6`, under each `<argparse>`: through `main`, `--server-url=` given `-h--URL`, `--server-=URL`, `--s=URL`, `--server-url=URL` or `-xURL` was refused by `_check_reserved` (the second and third) or by the loop's parser with `argument --server-url: expected one argument` (the other three), with no part of the URL in the error. A direct call of `run` whose `cli_args` held the word `-h--URL` raised the error of R3 with the loop's `argument -h/--help: ignored explicit argument` line, the user and part of the password in it.
  - **What stays open, and where.** The class is closed for the measurement's own parser. `_redact_text` still redacts by case the CLI output that an error of `run` quotes, so the loop's parser can still put a URL in it (Fact 4); that is F-05, whose cost line above now names the same refusal for the loop's parser. Of the paths tried, only a direct call of `run` with such a word reached it. T23b does not take that path: `run_measure` in `colab/m4_run.sh` calls `measure run` with the URL that the loopback fake writes to `out/server-url`, `http://127.0.0.1:<port>`, which holds no user, password or quote, with `--stt` and `--tts` from the cell, `--server-model modelo-de-teste` and `--threads`.
  - **The notes of that re-check.** Note 4, a `\n` inside one log message that `_tail` splits before `_redact_text` sees the whole value, is the same redaction by case on the `run` path, so it goes to F-05, which redacts the whole log before `_tail`. Note 5, the spawn window, stays where "The spawn window" above leaves it.
- **Re-check rule of the plan fix.** The first re-check of the plan fix (`cd43b91`, `41432ae`, `59600b5`) blocked on three findings: the suffix that argparse quotes after `-h`, and in 3.12.12 and 3.13.9 a word after `--` with a double quote before its `=` and a single quote after it, both of which the redaction of the parser's stderr let through (`measure.py:715` of `cd43b91`); the tab and glued cases of `test_a_hash_glued_to_the_t23b_pip_list_is_part_of_its_command`, built from the plan's own cell, which failed on a valid cell (`tests/test_colab_scripts.py:1120` of `41432ae`); and two statements of the comment rule, in the Status (`PLAN.md:1591` of `59600b5`) and in the docstring of `_cell_commands` (`tests/test_colab_scripts.py:1090` of `41432ae`). The planner fixed all three itself, in `29b11f6` and `285e506`, and the `docs(plan)` commit right after `285e506` records them in the T23a Status and Files, adds "Re-check of the plan fix: the parser's refusal" above, and rewrites the F-05 hit and this bullet. The reviewer reads only these three commits, against those three findings. A finding blocks only when one of the three is still open, when a line these commits change has a bug (wrong behaviour, or a test that does not check what its name says), or when a statement these commits add is false. Anything else is a note for the orchestrator, and so are notes 4 and 5 of that re-check, which go where the bullet above sends them, and the note of the final review on the spawn window of `_run_cli`, which stays where "The spawn window" above leaves it. These commits change three boxes of the round-4 acceptance: `$BASE~1..HEAD` now lists fourteen commits; `grep -cF 'contextlib.redirect_stderr(held)' src/hybrid_voice_kit/pipeline/measure.py` now prints `0`, because the held stderr is gone, and `grep -cF 'class _Parser(argparse.ArgumentParser)' src/hybrid_voice_kit/pipeline/measure.py` prints `1` in its place; and `.venv/bin/python -m pytest -q` gives 797 passed.
- **Before the push and T23b:**
  - What gates the push: the approval of this round, by the rule above, then green CI on the pushed tip, which T23b needs ("Before, locally"). Only the orchestrator orders the push.
  - The GPU cost of T23b does not change: ≈ 17 min, or ≈ 26 min with A3–A7 doubled ("Colab runtime estimate"). No R touches `setup`, the downloads, the turns, the repetitions or the work of a CLI process. R2 adds a handler that runs only on a signal, and R3 takes one redaction pass off each turn that succeeds.
  - What changes no number T23b measures: R1–R5. With the loopback fake, whose URL is `http://127.0.0.1:<port>`, the round-3 redaction never touched a `stage=` or `route=` line, so finding 4 did not reach the T23b path; R1–R5 land before the push so that one push carries them, because the push waits for this review.

## Round 2: commercial on-device voice stack and post-round-1 backlog

Written on 2026-12-14 on top of `205c632` after the Round 2 licensing discovery recorded in [THIRD_PARTY.md](../THIRD_PARTY.md#round-2-commercial-licensing-discovery-not-installed). Round 2 unlocks an end-to-end commercially shippable on-device voice stack (no CC BY-NC-SA and no GPL/LGPL on the phone) and formally tracks the post-round-1 items.

### Approved decisions (2026-12-14)

| Id | Decision | Choice |
|---|---|---|
| D-R2-1 | Front A commercial wake word | `microWakeWord` (`OHF-Voice/micro-wake-word`, `pymicro-wakeword`, `pymicro-features`, Apache-2.0 + BSD-3-Clause) over custom `.tflite` INT8 trained from zero on commercial pt-BR sources; ONNX-only DS-CNN/BC-ResNet stays as fallback only |
| D-R2-2 | Front B commercial pt-BR TTS | Direct ONNX Runtime (`MIT`) inference of Kokoro v1.0 (`Apache-2.0`) driven by an own rule-based pt-BR G2P (`Apache-2.0` in `hybrid_voice_kit.tts`), removing `kokoro-onnx`, `phonemizer`, and `espeakng-loader` from the commercial phone path |
| D-R2-3 | Fast/compact commercial TTS sibling | Include Piper `pt_BR-cadu-medium.onnx` (`CC0`/`MIT`, `60.3 MiB`) via direct ONNX Runtime + the same own pt-BR G2P (without `piper-tts` GPL) in the same Colab benchmark |
| D-R2-4 | `Supertonic 2` and `3` | Discarded (BigScience Open RAIL-M use-based restrictions and archived upstream repository) |

### Priority 1: unblock commercial Front A and Front B

Execution follows the three-part GPU split (`a` local/CI script -> `b` Colab run on green CI SHA -> `c` committed result JSON + docs). Estimated Colab GPU time across all three GPU runs is ~2.5–3.8 h on a Tesla T4.

| Task | Front | Gate | Verifiable scope | Colab GPU est. |
|---|---|---|---|---|
| `R2-00` | General | `none` | Sync `main` to `205c632`; record Round 2 commercial discovery in `THIRD_PARTY.md`, Round 2 plan and P1–P5 backlog in `docs/PLAN.md` and `docs/MILESTONES.md` (no model downloads) | 0 |
| `R2-B1` | B (TTS) | `none` | Implement stdlib-only Apache-2.0 pt-BR G2P (`src/hybrid_voice_kit/tts/`: `kokoro_vocab.py`, `ptbr_numbers.py`, `ptbr_exceptions.json`, `g2p_ptbr.py`) targeting Kokoro's 114 IPA symbols + unit tests (`tests/test_g2p_ptbr.py`) | 0 |
| `R2-B2a` | B (TTS) | `none` | Add direct ONNX loaders (`kokoro_direct.py`, `piper_direct.py`) using `onnxruntime` + `numpy` only, `tts-commercial` extra in `pyproject.toml`, registry ids in `bench/tts.py`, Colab script support, and stubbed unit tests | 0 |
| `R2-B2b` | B (TTS) | `GPU` | On a clean Colab runtime with `tts-commercial` only (zero GPL packages in `pip list`), synthesize and score 100 FLEURS `pt_br` rows (`--limit 10` smoke -> 100 full); target round-trip WER <= 0.045 | ~0.5–0.8 h |
| `R2-B2c` | B (TTS) | `none` | Commit JSON results to `benchmarks/results/`, update `docs/BENCHMARKS.md`, `THIRD_PARTY.md`, and `installed.json` (open short rule-tuning task `R2-B3` only if WER misses target) | 0 |
| `R2-A1` | A (Wake) | `none` | Extend `pipeline/wake_vad.py` (`format: "microwakeword-tflite/1"`, `microwakeword_scorer`), `pipeline/real.py`, `wake-commercial` extra (`pymicro-wakeword==2.5.0`), light-import guards, and stubbed tests | 0 |
| `R2-A2` | A (Wake) | `GPU` | External training run: train custom INT8 `.tflite` (~60–80 KB) pt-BR wake word with `OHF-Voice/micro-wake-word` on commercial synthetic pt-BR speech + permissive negatives (`FLEURS`/`MLS`/`LibriSpeech` CC BY 4.0) | ~1.5–2.5 h |
| `R2-A3a/b/c` | A + B | `none` -> `GPU` -> `none` | Commit commercial `artifacts/wake_v3/` (`.tflite` + `wake.json`), run full commercial M4 loop on Colab (`--wake real` + `silero-vad` + `parakeet-v3-int8` + `decision_v0` + `kokoro-pt-pf_dora-direct`) with zero `openwakeword`/`kokoro-onnx`/`phonemizer`/`espeak-ng`/`piper-tts`, commit results and update docs | ~0.5 h |

### Post-round-1 backlog (`P1`–`P5`)

| Id | Backlog item | Entry criterion / dependencies | Gate | Tracked in |
|---|---|---|---|---|
| `P1` | Real human-voice wake word validation (`O2`, outside git; never commit real voice recordings) | After `R2-A2`/`R2-A3` (evaluate the commercial `microWakeWord` `.tflite` artifact locally, optionally compared against `wake_v2`) | `DONO` | `docs/PLAN.md`, `docs/MILESTONES.md` (`## M1 record`) |
| `P2` | Real Android phone benchmark following [PHONE_PROTOCOL.md](PHONE_PROTOCOL.md) (`parakeet-v3-int8` vs `whisper-small-int8`) | Ready now (independent of Fronts A and B; requires cross-compiling `sherpa-onnx-offline` for `arm64-v8a` and running via `adb` on 2 phones) | `DONO` | `docs/PLAN.md`, `docs/BENCHMARKS.md` (§5) |
| `P3` | `decision_v1` ONNX export for mobile and calibration toward >= 95% local precision | After Priority 1 (baseline `decision_v0`: `0.9216` precision at `57.0%` local coverage on 179 test rows; `745 ms` p50 CPU in PyTorch); requires quantized/ONNX export + expanded templates/near-misses + validation calibration | `none` -> `GPU` (~1 h) -> `none` | `docs/PLAN.md`, `docs/DECISION_MODEL.md` |
| `P4` | Thin mobile app prototype (`M4`) | Blocked by Priority 1 (100% commercial Front A + Front B), `P2` (on-phone STT choice), and `P3` (`decision_v1` ONNX export) | `none` + `DONO` | `docs/PLAN.md`, `docs/MILESTONES.md` (`## M4 mobile prototype`) |
| `P5` | Realtime-speech-shaped event API (`M5`) | Blocked by `P4` (or a stable commercial M4 loop contract) | `none` | `docs/PLAN.md`, `docs/MILESTONES.md` (`## M5 scope`) |
