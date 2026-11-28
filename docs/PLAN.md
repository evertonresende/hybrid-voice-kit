# Plan: round 1 (M2, M3 v0, M4 in Python)

Rules for every task: [AGENTS.md](../AGENTS.md). This plan was written on 2026-11-28 from the code at commit `3846b42` (the idea document only, no code yet).

Out of round 1: the mobile app, M5 (the Realtime-style event API), and running the phone protocol on real phones.

## Definition of done

- **B1. Python project.** `pyproject.toml`, `src/`, `tests/`. `.venv/bin/python -m pytest` is green, and the GitHub Actions test workflow is green on the last commit.
- **B2. M2, benchmark in Python.**
  - Speech to text with at least 2 on-device models and text to speech with at least 2 voices, in pt-BR, on a fixed sample of the FLEURS `pt_br` test split.
  - Run on Colab.
  - `docs/BENCHMARKS.md` has WER, latency/RTF, memory and the machine, for every model and voice.
  - `docs/PHONE_PROTOCOL.md` says how the owner measures the same models on 2 phones.
- **B3. M3 v0, decision model.**
  - A dataset of pt-BR phrases for a CLOSED list of generic intents.
  - A small decision model (a backbone of at most 1.5B parameters + a decision head, Jev-style) trained on Colab.
  - `docs/DECISION_MODEL.md` has accuracy, calibration (ECE) and the share of turns sent to the server at the chosen threshold.
- **B4. M4, reference pipeline in Python.** One command line: wav → wake word → VAD → STT → decision → OpenAI-compatible text server → TTS → wav. It has an end-to-end test with a fake server, and the log shows the latency of each stage.
- **B5. Honest docs.** The README shows the real state of each milestone. `THIRD_PARTY.md` lists every new source with its licence.
- **B6. Leak sweep.** Leak sweep done by the Reviewer.

## Gates

| Gate | Meaning |
|---|---|
| none | Runs on the local machine or in CI: code, tests, docs, small scripts. |
| GPU | Needs a Colab runtime. Never on the local machine. |
| DONO | Only the repo owner can do or decide it (history rewrite, private files, a licence call). |

## Principles

1. **Split every heavy piece in three.** Light code tested locally with stubs (gate none) → Colab run, first a smoke run with `--limit`, then the full run (GPU) → write-up of the numbers (none).
2. **Light imports.** The default and `dev` dependencies are `numpy`, `pytest` and `ruff` only. Heavy libraries (torch, onnxruntime, transformers, the speech runtimes) live in the extras `bench`, `train` and `pipeline`. Those extras are never installed locally or in CI. Heavy imports happen only inside the functions that load a real model. Each module that has such a function has a test that checks that importing it loads none of them.
3. **Every number has its run.** Each result JSON carries a run record: UTC date, command line, git SHA, Python, platform, CPU model, cores, RAM, GPU or none, and the versions of the packages used. Docs copy numbers only from committed JSON. Anything not executed is written as `not run`.
4. **One Colab machine for M2.** One GPU runtime. The on-device candidates are forced to the CPU with a fixed thread count, because a phone has no GPU like that. Only the reference ASR of the TTS check uses the GPU. The CPU model is recorded.
5. **Green CI first.** A Colab run uses a commit whose CI is already green. Any history rewrite (D1) happens before the first GPU task, because the runs record the SHA.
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
| `data/`, `models/`, `out/`, `.venv/` | no | downloads, audio and caches (`.gitignore`) |

## Order and dependencies

```mermaid
flowchart TD
  D1["D1 Decide on the footer of the first commit<br/>DONO"]
  D2["D2 Wake word model for the real pipeline run<br/>DONO"]
  T01["T01 Python project skeleton<br/>none"]
  T02["T02 Light test workflow in CI<br/>none"]
  T03["T03 Licence check and THIRD_PARTY.md<br/>none"]
  T04["T04 Run record and text metrics<br/>none"]
  T05["T05 FLEURS pt_br sample and manifest<br/>none"]
  T06["T06 STT benchmark runner<br/>none"]
  T07["T07 TTS benchmark runner<br/>none"]
  T08["T08 STT benchmark on Colab<br/>GPU"]
  T09["T09 TTS benchmark on Colab<br/>GPU"]
  T10["T10 docs/BENCHMARKS.md from the results<br/>none"]
  T11["T11 docs/PHONE_PROTOCOL.md<br/>none"]
  T12["T12 Intent list and phrase generator<br/>none"]
  T13["T13 Hand-written test set<br/>none"]
  T14["T14 Calibration and routing metrics<br/>none"]
  T15["T15 Decision model training code<br/>none"]
  T16["T16 Train and score the decision model on Colab<br/>GPU"]
  T17["T17 docs/DECISION_MODEL.md from the results<br/>none"]
  T18["T18 Pipeline core with stub stages<br/>none"]
  T19["T19 OpenAI-compatible text client and fake server<br/>none"]
  T20["T20 Pipeline CLI and end-to-end test<br/>none"]
  T21["T21 Real wake word and VAD backends<br/>none"]
  T22["T22 Real STT, decision and TTS backends in the CLI<br/>none"]
  T23["T23 Real pipeline run on Colab<br/>GPU"]
  T24["T24 README state and THIRD_PARTY.md audit<br/>none"]
  T25["T25 Leak sweep<br/>none"]
  T26["T26 Final check of B1–B6<br/>none"]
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
  D1 --> T08
  T02 --> T08
  T06 --> T08
  T07 --> T09
  T08 --> T09
  T08 --> T10
  T09 --> T10
  T03 --> T11
  T05 --> T11
  T01 --> T12
  T12 --> T13
  T12 --> T14
  T03 --> T15
  T04 --> T15
  T12 --> T15
  T14 --> T15
  D1 --> T16
  T02 --> T16
  T13 --> T16
  T15 --> T16
  T16 --> T17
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
  D2 --> T23
  T10 --> T23
  T16 --> T23
  T22 --> T23
  T10 --> T24
  T11 --> T24
  T17 --> T24
  T23 --> T24
  D1 --> T25
  T24 --> T25
  T25 --> T26
```

The "Depends on" column below is the source of truth; the graph is drawn from it.

| Step | Tasks | Can run in parallel |
|---|---|---|
| 1 | D1, D2, T01, T03 | yes (different files) |
| 2 | T02, T04, T05, T12 | yes |
| 3 | T06, T07, T11, T13, T14, T18 | yes |
| 4 | T08 (GPU), T15, T19 | yes |
| 5 | T09 (GPU), then T16 (GPU); T20 beside them | yes, except the two GPU tasks |
| 6 | T10, T17, T21 | yes |
| 7 | T22 | no |
| 8 | T23 (GPU) | no |
| 9 | T24, then T25, then T26 | no |

GPU tasks run one at a time (one Colab runtime). Tasks in the same step touch different files, except `pyproject.toml`: each task adds only its own extra and rebases before its push.

| Id | Title | Block | Gate | Depends on | Effort |
|---|---|---|---|---|---|
| D1 | Decide on the footer of the first commit | — | DONO | — | owner decision |
| D2 | Wake word model for the real pipeline run | B4 | DONO | — | owner decision |
| T01 | Python project skeleton | B1 | none | — | 1 h |
| T02 | Light test workflow in CI | B1 | none | T01 | 1 h |
| T03 | Licence check and `THIRD_PARTY.md` | B2, B3, B5 | none | — | 2–3 h |
| T04 | Run record and text metrics | B2 | none | T01 | 2 h |
| T05 | FLEURS `pt_br` sample and manifest | B2 | none | T01, T03 | 2 h |
| T06 | STT benchmark runner | B2 | none | T03, T04, T05 | 3 h |
| T07 | TTS benchmark runner | B2 | none | T03, T04, T05 | 3 h |
| T08 | STT benchmark on Colab | B2 | GPU | D1, T02, T06 | 1 h of work; wall-clock not measured |
| T09 | TTS benchmark on Colab | B2 | GPU | T07, T08 | 1 h of work; wall-clock not measured |
| T10 | `docs/BENCHMARKS.md` from the results | B2 | none | T08, T09 | 2 h |
| T11 | `docs/PHONE_PROTOCOL.md` | B2 | none | T03, T05 | 2 h |
| T12 | Intent list and phrase generator | B3 | none | T01 | 3 h |
| T13 | Hand-written test set | B3 | none | T12 | 2 h |
| T14 | Calibration and routing metrics | B3 | none | T12 | 2–3 h |
| T15 | Decision model training code | B3 | none | T03, T04, T12, T14 | 3 h |
| T16 | Train and score the decision model on Colab | B3 | GPU | D1, T02, T13, T15 | 1 h of work; wall-clock not measured |
| T17 | `docs/DECISION_MODEL.md` from the results | B3 | none | T16 | 2 h |
| T18 | Pipeline core with stub stages | B4 | none | T01, T12 | 3 h |
| T19 | OpenAI-compatible text client and fake server | B4 | none | T18 | 2 h |
| T20 | Pipeline CLI and end-to-end test | B4 | none | T18, T19 | 2–3 h |
| T21 | Real wake word and VAD backends | B4 | none | T03, T20 | 2 h |
| T22 | Real STT, decision and TTS backends in the CLI | B4 | none | T06, T07, T15, T21 | 2 h |
| T23 | Real pipeline run on Colab | B4 | GPU | D2, T10, T16, T22 | 1 h of work; wall-clock not measured |
| T24 | README state and `THIRD_PARTY.md` audit | B5 | none | T10, T11, T17, T23 | 2 h |
| T25 | Leak sweep | B6 | none | D1, T24 | 1 h |
| T26 | Final check of B1–B6 | all | none | T25 | 1 h |

Effort is implementation time. For GPU tasks it is the runner's work; the wall-clock time on Colab was never measured.

---

## D1. Decide on the footer of the first commit

- **Goal:** the owner decides if the history must change before any run records a SHA.
- **Facts:** the message of the first commit (`3846b42`) ends with a footer of the kind AGENTS.md now forbids. Agents must not touch `git config` or rewrite history.
- **Options:**
  1. Keep the history as it is.
  2. Reword that message and force-push `main`. Every SHA after it changes.
- **Why now:** a rewrite after T08 would break the SHA stored in the result JSON files.
- **Files:** none, or the history if option 2 is chosen.
- **Acceptance:**
  - [ ] The owner chose option 1 or 2, and the choice is written in the task report.
  - [ ] If option 2: the Reviewer confirms the footer is gone from `git log origin/main --format=%B`, and every agent re-synced before pushing again.
- **Test command:** `git log origin/main --format=%B`
- **Gate:** DONO. A force-push is the owner's call, never an agent's.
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
- **Files:** none. `THIRD_PARTY.md` gets a ⚠️ row in T24 if option 1 is chosen.
- **Acceptance:**
  - [ ] The owner chose option 1 or 2, and the choice is written in the task report.
  - [ ] If option 1: the runner has the files on Colab, and no path or file of them appears in git.
- **Test command:** —
- **Gate:** DONO
- **Depends on:** —

## T01. Python project skeleton

- **Status:** done, in commit `f03c2ed`. Re-checked on 2026-11-28: `.venv/bin/python -m pytest -q` (2 passed), `.venv/bin/ruff check .` (clean), `git check-ignore -q` matches `data/`, `models/`, `out/` and `.venv/`, and no heavy library is in the default or `dev` dependencies.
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
  - [x] No torch, onnxruntime, tensorflow or transformers in the default or `dev` dependencies.
- **Test command:** `.venv/bin/python -m pytest -q && .venv/bin/ruff check .`
- **Gate:** none
- **Depends on:** —

## T02. Light test workflow in CI

- **Status:** done, in commit `e2962f5`. Re-checked on 2026-11-28: `.venv/bin/python -m pytest -q` (2 passed), `.venv/bin/ruff check .` (clean), and run `46088985356` of `tests.yml` finished `success` on `e2962f5` for both `tests (3.11)` and `tests (3.13)`, with `headSha` equal to `git rev-parse origin/main`.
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

- **Status:** done, in commits `647452c` and `6c9e803`. Re-checked on 2026-11-28: `.venv/bin/python -m pytest -q` (2 passed), `.venv/bin/ruff check .` (clean), every row of `THIRD_PARTY.md` carries all its columns, and the GPL `phonemizer`/`espeakng-loader` stack pulled by `kokoro-onnx` has its own ⚠️ rows.
- **Goal:** every model, voice, dataset and runtime of round 1 is confirmed for commercial use before anything is downloaded (B2, B3, B5).
- **Candidates to confirm** (none of them is a fact yet):
  - STT, at least 2: multilingual Whisper (tiny, base or small; MIT) through faster-whisper or sherpa-onnx; Parakeet TDT 0.6B v3 (CC BY 4.0) through its sherpa-onnx int8 export; another sherpa-onnx pt model if one of them fails.
  - TTS, at least 2 voices, from 2 engines if possible: Kokoro-82M pt-BR voices (Apache 2.0); Piper pt_BR voices whose datasets allow commercial use. The M1 trainer's licence table already lists some; check again from the source, do not copy it.
  - Reference ASR for the TTS check (GPU, never on the phone): Whisper large-v3 (MIT).
  - VAD: Silero VAD (MIT).
  - Decision backbone, at most 1.5B parameters: Qwen2.5-0.5B-Instruct or Qwen3-0.6B (Apache 2.0).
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

- **Status:** done, in commit `3fd0dc4`. Re-checked on 2026-11-28: `.venv/bin/python -m pytest -q` (22 passed), `.venv/bin/ruff check .` (clean), the WER cases (one substitution, one insertion, one deletion, an empty hypothesis) give their exact values, `normalize_ptbr("Olá, Mundo!  ")` returns `"olá mundo"`, `run_record` carries every field of principle 3 plus `git_dirty`, and a fake secret in an environment variable does not appear in `json.dumps(run_record(...))`.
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

- **Status:** done, in commit `bcd6caf`. Re-checked on 2026-11-28: `.venv/bin/python -m pytest -q` (49 passed), `.venv/bin/ruff check .` (clean), `pick_sample` gave the same ids for the same seed whatever the input order and raised `ValueError` when `n` was bigger than the list, a written manifest read back equal to its rows, `read_transcripts` rejected a short row and a duplicate id, and kept a quoted transcription whole, and importing `bench.fleurs` loaded none of the 13 heavy modules checked. The download path runs offline in the tests against a synthetic TSV and a synthetic `.tar.gz` in memory: `download` and `main` write `audio/<id>.wav` (16 kHz mono 16-bit), `manifest.jsonl`, `ids.txt` and a `source.json` with the pinned revision; a sampled member missing from the archive raises `RuntimeError`; and an empty sample never opens the archive. `download` against the real dataset was not run: the `test` archive is not measured here, and the download runs on Colab in T08.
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

- **Status:** done, in commit `5e7e9a8`, with the fixes `bd119ee`, `5597392`, `6eb7d4a` and `9c63cb9`. Re-checked on 2026-11-28: `.venv/bin/python -m pytest -q` (70 passed), `.venv/bin/ruff check .` (clean), and `tests/test_bench_stt.py` (21 passed). A stub backend with a fake clock gives the exact expected WER, CER and RTF; the first utterance is written as `first_latency_s` and kept out of the RTF mean, p50 and p95, which are `None` when there is no warm utterance. A stub that fails on one utterance is counted in `failures` and the run goes on, and a `duration_s` at or below zero is a failure and no longer a `ZeroDivisionError` outside the block. The JSON has every summary field (`n`, `scored`, `failures`, `wer`, `cer`, `rtf_mean`, `rtf_p50`, `rtf_p95`, `first_latency_s`, `load_s`, `peak_rss_mb`, `threads`) and the run record. Importing `bench.stt` loads none of the 13 heavy modules checked. Both loaders check the pinned directory and its four files before loading, so neither silent Hub fallback nor a bare C++ error can happen, and a wav that is not mono 16-bit 16 kHz is rejected. The two real backends over the FLEURS audio were not run: no model files and no audio exist on the local machine, so the first real numbers are the Colab run of T08.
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

- **Status:** done, in commit `7713ff8`, with the review fixes of `f2df8f0`, `e5294f7` and `2da951d`. Re-checked on 2026-11-28: `.venv/bin/python -m pytest -q` (108 passed), `.venv/bin/ruff check .` (clean), and `tests/test_bench_tts.py` (38 passed). `load_asr` loads the model and the processor with `local_files_only=True` and passes the loaded objects to `pipeline`, because the pinned `transformers==5.24.1` raises `TypeError` when `local_files_only` reaches both its own `hub_kwargs` and `model_kwargs`. A stub voice whose length follows the text and a stub ASR give the exact `audio_s`, `synth_s`, RTF mean, p50 and p95, and the round-trip WER and CER with the reference floor; a streaming stub gives `time_to_first_audio_s`, and a non-streaming one leaves it `None` (rendered as `not measured`). A stub that fails on one text is counted in `synth.failures`, a voice that returns no audio is a failure, and a failed transcription is counted in `score.failures`. The JSON has every `synth` and `score` field and one run record per phase (`run`, `score_run`), so the reference ASR never inflates the voice's peak RSS. Both loaders check the pinned directory and its files before loading, and the reference ASR checks its own. Importing `bench.tts` loads none of the 13 heavy modules checked. Both voice loaders build the ONNX Runtime session themselves on `CPUExecutionProvider` with `--threads` intra-op threads and one inter-op thread (principle 4), and `synth` records `threads`. The synthesized audio keeps the voice's own rate (24 kHz for Kokoro, 22.05 kHz for Piper) and `score` resamples it to 16 kHz with numpy before the reference ASR, so the score phase does not depend on `torchaudio`; the resample is linear interpolation with no anti-alias filter, a known simplification whose effect on the scores was not measured. `score` clears its own fields before writing them again, so a re-run cannot count a row that now fails, and `--limit` bounds only the rows that run attempts. `torch==2.15.0` and `transformers==5.24.1` are in the `bench` extra, which now holds its eight pins in one place; installing and resolving that extra was not run on the local machine (it downloads torch and the CUDA wheels, well past the 500 MB local limit), so it belongs to the Colab runs of T08 and T09. The four real voices over the FLEURS audio were not run: no model files and no audio exist on the local machine, so the first real numbers are the Colab run of T09.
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

## T08. STT benchmark on Colab

- **Goal:** real STT numbers for every confirmed backend (B2).
- **Files:**
  - `colab/m2_bench.sh` (new): clones the repo at a commit with green CI (the token comes from Colab Secrets and is never printed), runs `pip install -e '.[bench]'`, builds the FLEURS sample, runs a smoke pass with `--limit 5` per backend, then the full 200, on the CPU with a fixed thread count;
  - `benchmarks/results/stt-<id>.json` (new, one per backend);
  - `benchmarks/results/fleurs_pt_br_ids.txt` (new, sample ids only, no audio, no text).
- **Acceptance:**
  - [ ] `bash -n colab/m2_bench.sh` passes.
  - [ ] Every confirmed STT backend has a JSON with 200 utterances, or its failures are listed in it.
  - [ ] Each run record has a SHA whose CI is green, the CPU model, the thread count and the date.
  - [ ] No audio and no secret is committed.
- **Test command:** `bash -n colab/m2_bench.sh`, then the script on Colab.
- **Gate:** GPU
- **Depends on:** D1, T02, T06

## T09. TTS benchmark on Colab

- **Goal:** real TTS numbers for every confirmed voice (B2).
- **Files:**
  - `colab/m2_bench.sh` (the TTS part: `synth` on the CPU, then `score` on the GPU);
  - `benchmarks/results/tts-<id>.json` (new, one per voice).
- **Acceptance:**
  - [ ] `bash -n colab/m2_bench.sh` passes.
  - [ ] Every confirmed voice has a JSON with 100 texts, or its failures are listed in it.
  - [ ] Each JSON has the reference ASR floor on the original audio.
  - [ ] Each run record has a SHA whose CI is green, the CPU and GPU models and the date.
  - [ ] Synthesized audio stays in `out/` and is not committed.
- **Test command:** `bash -n colab/m2_bench.sh`, then the script on Colab.
- **Gate:** GPU
- **Depends on:** T07, T08 (same runtime and script)

## T10. `docs/BENCHMARKS.md` from the results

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
  - [ ] With fixture JSON files, `report.py` gives the expected tables.
  - [ ] A test checks that the tables in `docs/BENCHMARKS.md` equal the output of `report.py` on the committed results.
  - [ ] Every model and voice from T03 is in the tables, with numbers or with `not run`.
  - [ ] `.venv/bin/python -m pytest -q` is green.
- **Test command:** `.venv/bin/python -m pytest -q tests/test_bench_report.py`
- **Gate:** none
- **Depends on:** T08, T09

## T11. `docs/PHONE_PROTOCOL.md`

- **Status:** done, in commit `ddf2d37`, corrected in commits `85786ac`, `cdaba93` and `57fdd96` after review. The first version named tools that cannot run the protocol: the Android `SherpaOnnxSimulateStreamingAsr` demo records only from the microphone and prints no timing, and the iOS `SherpaOnnxAsr` example loads only streaming models and also records only from the microphone. The first correction rewrites §3 around what can actually run: on Android the `sherpa-onnx-offline` command-line binary at `2.0.3`, which prints `recognizer created in`, `Elapsed seconds` and `Real time factor (RTF)`; on iOS the honest `not run`, with the minimal `SherpaOnnxOfflineRecognizer` runner written down as the path that does not exist yet. That correction also fixes `latency_end_of_audio_s` (split by input type, because for an offline decode of a finished file the subtraction gave a negative number and the metric is `not run`), the temperature section (a primary external probe on the back of the phone plus a separate `temp_source` column, the Android battery sensor demoted to a labelled fallback, the false claim that the iOS system UI shows a numeric temperature removed), the Piper row (both real blockers: the T03 `.onnx` needs the metadata rewrite and `tokens.txt`, so it is not the same binary, and from `2.0.0` the core dropped `espeak-ng`, leaving the external GPL `piper-phonemize` that the upstream APKs bundle), and the CSV granularity. The third correction is the one that changes the method: passing 30 wavs to one invocation does **not** decode them one at a time — `sherpa-onnx-offline.cc` calls `DecodeStreams` once over all arguments and the NeMo transducer path pads them and runs one encoder tensor of `(batch_size=30, feat_dim, T_max)` — so the protocol now calls the binary once per wav in a shell loop. That pins `batch_size=1`, keeps the run comparable to the Colab `decode_stream` path, removes the padded batch that could exhaust RAM on the older phone, and makes `rtf_p50`/`rtf_p95` fillable from the per-file appendix, while `load_s` stays outside `Elapsed seconds` and is recorded per row. The same correction states the Android build prerequisites that the build script actually enforces (`ANDROID_NDK` and CMake ≥ 3.15) and the real output path `build-android-arm64-v8a/install/`, replaces the impossible `dumpsys meminfo <package>` fallback for a native CLI with `VmHWM` from `/proc/<pid>/status`, aligns the CSV `input` values with the §7 modes (`wav_single`/`wav_batch`/`realtime_1x`, no `microphone` row), makes §6 read battery and temperature at the start and end of each of the four runs instead of once per block, names the real Piper metadata keys (`comment="piper"`, `model_type="vits"`; `is_piper` is the C++ field derived from `comment`), mentions `ios-swiftui/` in §3.2, and updates `THIRD_PARTY.md` so `adb` no longer claims to install a demo, the Xcode row states the `Package.swift` requirement (`swift-tools-version: 5.9`, iOS 15.0 / macOS 10.15, i.e. Xcode 15+) for a runner that is `not run`, and the NDK and CMake rows exist. Re-checked on 2026-11-28 against the `v2.0.3` source of `android/SherpaOnnxSimulateStreamingAsr/.../screens/Home.kt`, `ios-swift/SherpaOnnxAsr/{Model,ViewController}.swift`, `ios-swiftui/SherpaOnnxSubtitle/SubtitleViewModel.swift`, `sherpa-onnx/csrc/{sherpa-onnx-offline.cc,offline-recognizer-transducer-nemo-impl.h,CMakeLists.txt}`, `build-android-arm64-v8a.sh`, `Package.swift`, `scripts/piper/add_meta_data.py`, the `model_type == "nemo_transducer"` branch of `offline-recognizer-impl.cc`, the `--vits-data-dir` deprecation note in `offline-tts-vits-model-config.cc` and upstream PR #4055. Every item of the list below is in the document, and each tool it names has a row in `THIRD_PARTY.md`, which also has the pinned sherpa-onnx 2.0.3 row it reuses. The document has no measured number: every result is `not run`, and the remaining values are protocol constants (30 ids, 3 repetitions, 10 minutes of cool-down, a 60-minute battery window) or `<placeholder>` fields. Three candidate groups (`whisper-small-ct2`, the Kokoro voices and the Piper voices) are written as `not run` with the concrete reason, instead of being measured with a different file; only `parakeet-v3-int8` has a confirmed phone artefact, and only on Android.
- **Goal:** the owner can measure the same models on 2 phones and get numbers that sit next to the Colab ones (B2).
- **Files:** `docs/PHONE_PROTOCOL.md` (new). It covers:
  - the phones: one recent, one 4–5 years old; write down the model, chip, RAM and OS version;
  - the tools: the command-line binary of the runtime chosen in T03 (on Android the `sherpa-onnx-offline` CLI, pushed with `adb`, one process per wav so the decode stays batch=1), each with its version; on iOS both the runtime's Swift example directories are streaming- and microphone-only for this model, so iOS is `not run` until an offline runner over the bundled wavs exists, and that path is written down instead of being promised;
  - the material: the first 30 ids of `fleurs_pt_br_ids.txt`, as 16 kHz wav, copied to the phone and never into git;
  - the conditions: battery ≥ 80%, airplane mode, fixed brightness, room temperature, 10 minutes of cool-down between models, 3 repetitions;
  - the metrics: RTF (and its p50/p95 only when a per-file time exists), latency from end of audio to final text (only for real-time 1× input; for an offline file decode the metric is `not run` and `decode_s` is the number), peak memory when the tool shows it, battery % per hour while the STT tool loops (with the wake word on only if a tool for it exists; else `not run`), and surface temperature at start and end, from an external probe, with a `temp_source` column so a battery-sensor reading is never mixed in unlabelled;
  - a CSV template for the results, with the run granularity spelled out (`n_wavs`, `threads`, `load_s`, and the allowed `repetition` values `cold`, `1`, `2`, `3` and `battery_loop`), and where they go (a "Phones" section of `docs/BENCHMARKS.md`, with device and date).
- **Acceptance:**
  - [x] Every item of the list above is in the document.
  - [x] Every tool named in it has a row in `THIRD_PARTY.md`.
  - [x] The document has no measured number.
- **Test command:** — (docs only)
- **Gate:** none
- **Depends on:** T03, T05

## T12. Intent list and phrase generator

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
  - [ ] The same seed gives the same files.
  - [ ] Every label is in the closed list, and every intent is in train and in validation.
  - [ ] No template id is in both splits, and no validation text equals a train text after `normalize_ptbr`.
  - [ ] Each class is between 10% and 40% of train.
  - [ ] The output is under 5 MB, and the run takes seconds on the local machine.
  - [ ] `.venv/bin/python -m pytest -q` is green.
- **Test command:** `.venv/bin/python -m pytest -q tests/test_dataset.py`
- **Gate:** none
- **Depends on:** T01

## T13. Hand-written test set

- **Goal:** a test set that the generator did not make, so the score is not a template echo (B3).
- **Files:**
  - `eval/decision_v0_test.jsonl` (new): at least 30 utterances per known intent and at least 50 `other`, of which at least 20 are near-misses. STT style: lowercase, no punctuation. Generic only: no real people, brands or places;
  - `tests/test_eval_set.py` (new).
- **Acceptance:**
  - [ ] Every line has `text` and `intent`, and every intent is in the closed list.
  - [ ] The counts above hold.
  - [ ] No duplicates, and no line equals generator output for seeds 0, 1 and 2 after `normalize_ptbr`.
  - [ ] `.venv/bin/python -m pytest -q` is green.
- **Test command:** `.venv/bin/python -m pytest -q tests/test_eval_set.py`
- **Gate:** none
- **Depends on:** T12

## T14. Calibration and routing metrics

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
  - [ ] A tiny example computed by hand gives the exact ECE and macro-F1.
  - [ ] Perfectly calibrated synthetic data (n ≥ 10,000) gives ECE < 0.02.
  - [ ] Overconfident logits give a fitted T > 1, and the ECE goes down after scaling.
  - [ ] `pick_threshold` meets the target on its own data, and τ > 1 sends 100% to the server.
  - [ ] A top intent of `other` always goes to the server.
  - [ ] `.venv/bin/python -m pytest -q` is green.
- **Test command:** `.venv/bin/python -m pytest -q tests/test_decision_metrics.py`
- **Gate:** none
- **Depends on:** T12 (the label order and the index of `other`)

## T15. Decision model training code

- **Goal:** a Jev-style decision model: a frozen backbone, a pooled hidden state, a linear decision head with calibrated probabilities over the closed list (B3).
- **Files:**
  - `src/hybrid_voice_kit/decision/train.py` (new):
    - `embed(texts, backbone)`: mean-pooled last hidden state with the attention mask, a fixed prompt format, and torch and transformers imported inside the function;
    - `train_head(X, y)`: multinomial logistic regression in numpy (L2), with no new dependency;
    - `run(...)`: train the head, fit the temperature and pick τ on validation, score the test set once, save `artifacts/decision_v0/head.npz` and `config.json` (backbone id and revision, pooling, label order, T, τ, feature size), and write `benchmarks/results/decision_v0.json` with every metric of T14 and the run record;
    - `python -m hybrid_voice_kit.decision.train --backbone <id> [--limit N]`;
  - `pyproject.toml`: extra `train`;
  - `tests/test_train.py` (new).
- **Acceptance:**
  - [ ] On separable toy features, `train_head` reaches accuracy 1.0.
  - [ ] Saving then loading the head gives the same probabilities.
  - [ ] `run` with a stub embedder on a tiny dataset writes the JSON with every field and the run record, and τ comes from validation only.
  - [ ] Importing `decision.train` loads no heavy library.
  - [ ] `.venv/bin/python -m pytest -q` is green.
- **Test command:** `.venv/bin/python -m pytest -q tests/test_train.py`
- **Gate:** none
- **Depends on:** T03, T04, T12, T14

## T16. Train and score the decision model on Colab

- **Goal:** the real M3 v0 numbers (B3).
- **Files:**
  - `colab/m3_train.sh` (new): clones at a commit with green CI, runs `pip install -e '.[train]'`, generates the dataset with seed 0, runs a smoke pass with `--limit 50`, then the full training;
  - `benchmarks/results/decision_v0.json` (new);
  - `artifacts/decision_v0/head.npz`, `artifacts/decision_v0/config.json` (new).
- **Acceptance:**
  - [ ] `bash -n colab/m3_train.sh` passes.
  - [ ] The JSON has, on the test set: accuracy, macro-F1, ECE before and after temperature scaling, T, τ, share sent to the server, precision of the turns kept on the phone, the confusion matrix and the reliability bins.
  - [ ] The run record has a SHA whose CI is green, the GPU model and the date.
  - [ ] `artifacts/decision_v0/` is under 100 KB.
- **Test command:** `bash -n colab/m3_train.sh`, then the script on Colab.
- **Gate:** GPU
- **Depends on:** D1, T02, T13, T15

## T17. `docs/DECISION_MODEL.md` from the results

- **Goal:** the M3 v0 numbers in one page, with what they do not prove (B3).
- **Files:**
  - `src/hybrid_voice_kit/decision/report.py` (new): renders the results tables from `decision_v0.json`;
  - `docs/DECISION_MODEL.md` (new):
    - the intents;
    - the data: generator, sizes, where the test set came from;
    - the model: backbone, pooling, head;
    - the run: command, date, machine, SHA;
    - results: accuracy, macro-F1, ECE before and after scaling, τ and its rule, share sent to the server, precision of the turns kept on the phone;
    - the confusion matrix and the reliability table;
    - the 10 worst test errors;
    - limits: synthetic training data, a test set written by an agent, no real STT errors, no phone export yet;
  - `tests/test_decision_report.py` (new).
- **Acceptance:**
  - [ ] A test checks that the tables in the doc equal the output of `report.py` on the committed JSON.
  - [ ] The doc has accuracy, ECE and the share sent to the server at the chosen τ.
  - [ ] `.venv/bin/python -m pytest -q` is green.
- **Test command:** `.venv/bin/python -m pytest -q tests/test_decision_report.py`
- **Gate:** none
- **Depends on:** T16

## T18. Pipeline core with stub stages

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
  - [ ] A confident known intent → route `local`; the server stub is never called.
  - [ ] `other` → route `server`; the server stub is called once with the transcript.
  - [ ] A known intent below τ → route `server`.
  - [ ] No wake word, or no speech after it → route `stopped`; STT, server and TTS are not called, and there is no output audio.
  - [ ] A server stub that raises → route `server_error`, the fallback reply is spoken, and the error is logged.
  - [ ] Every stage that ran has a timing; wav write then read gives the same samples; a stereo or 8 kHz file gives a clear error.
  - [ ] `.venv/bin/python -m pytest -q` is green.
- **Test command:** `.venv/bin/python -m pytest -q tests/test_pipeline_core.py`
- **Gate:** none
- **Depends on:** T01, T12

## T19. OpenAI-compatible text client and fake server

- **Goal:** the server stage speaks the OpenAI chat completions format, and the tests have a fake server (B4).
- **Files:**
  - `src/hybrid_voice_kit/pipeline/llm.py` (new, stdlib `urllib`):
    - `POST {base_url}/chat/completions` with `model`, `messages` (a short pt-BR system prompt + the transcript) and `max_tokens`;
    - `Authorization: Bearer <key>` only when the environment variable `HVK_LLM_API_KEY` is set;
    - a timeout; returns `choices[0].message.content`;
    - a timeout, HTTP ≥ 400, bad JSON or a missing field raises `LlmError` with the status, never the key;
  - `tests/fake_llm.py` (new): `http.server` on `127.0.0.1`, port 0, in a thread; it records the requests and answers as scripted (ok, 500, slow, bad JSON);
  - `tests/test_llm.py` (new).
- **Acceptance:**
  - [ ] The fake server sees the right path, model and messages.
  - [ ] The auth header is there when the key is set, and absent when it is not.
  - [ ] The key value is never in the logs or in the text of any error.
  - [ ] 500, timeout and bad JSON each raise `LlmError`.
  - [ ] A base URL with or without a trailing `/` works.
  - [ ] `.venv/bin/python -m pytest -q` is green.
- **Test command:** `.venv/bin/python -m pytest -q tests/test_llm.py`
- **Gate:** none
- **Depends on:** T18 (same package, and the server stage contract)

## T20. Pipeline CLI and end-to-end test

- **Goal:** the one command line of B4, proven end to end with stub stages and the fake server (B4).
- **Files:**
  - `src/hybrid_voice_kit/pipeline/__main__.py` (new): `python -m hybrid_voice_kit.pipeline --in in.wav --out out.wav --server-url URL --server-model NAME [--tau F] [--backends stub|real]`;
  - `src/hybrid_voice_kit/pipeline/stubs.py` (new): a wake word that fires at the start, an energy VAD, an STT that reads the transcript from the `.txt` file with the same name as the input wav, a keyword decider, a TTS that makes a tone whose length follows the text;
  - `tests/test_pipeline_e2e.py` (new). The input wav is synthetic (tone and silence), made in the test. No recording of a person.
- **Acceptance:**
  - [ ] An open question ("quantos dias tem um ano") → exit 0, a valid 16 kHz mono `out.wav`, and the fake server got exactly 1 request with that text.
  - [ ] "coloca um timer de cinco minutos" → route `local`, and the fake server got 0 requests.
  - [ ] The log has a `stage=` line with milliseconds for `wake`, `vad`, `stt`, `decide`, `server` (when called) and `tts`, plus `total_ms`.
  - [ ] Server down (an unused port) → exit 0, the fallback audio, and `route=server_error` in the log.
  - [ ] `.venv/bin/python -m pytest -q` is green.
- **Test command:** `.venv/bin/python -m pytest -q tests/test_pipeline_e2e.py`
- **Gate:** none
- **Depends on:** T18, T19

## T21. Real wake word and VAD backends

- **Goal:** the first two real stages, ready for Colab (B4).
- **Files:**
  - `src/hybrid_voice_kit/pipeline/wake_vad.py` (new):
    - wake word: openWakeWord-format files given by flags (head + feature models), fed in 80 ms blocks (1280 samples at 16 kHz), threshold and patience from flags;
    - VAD: Silero VAD at the version pinned in T03; returns the first speech segment after the wake word;
    - heavy imports inside the loaders;
  - `pyproject.toml`: extra `pipeline`;
  - `tests/test_wake_vad.py` (new).
- **Acceptance:**
  - [ ] The block slicer gives 1280-sample blocks and handles a short last block (pure Python test).
  - [ ] A missing model file gives an error that names the flag to set.
  - [ ] Importing `pipeline.wake_vad` loads no heavy library.
  - [ ] No model runs locally.
  - [ ] `.venv/bin/python -m pytest -q` is green.
- **Test command:** `.venv/bin/python -m pytest -q tests/test_wake_vad.py`
- **Gate:** none
- **Depends on:** T03, T20 (both live in `pipeline/`)

## T22. Real STT, decision and TTS backends in the CLI

- **Goal:** `--backends real` runs the same models as the benchmarks and the trained decision head (B4).
- **Files:**
  - `src/hybrid_voice_kit/pipeline/real.py` (new): reuses the loaders of `bench.stt` and `bench.tts` (no copies) and the head of `decision.train`; wires them and `wake_vad` into the CLI with `--stt <id>`, `--tts <id>`, `--decision-dir artifacts/decision_v0`;
  - `src/hybrid_voice_kit/pipeline/__main__.py`;
  - `tests/test_pipeline_real.py` (new).
- **Acceptance:**
  - [ ] With the loaders replaced by stubs, `--backends real` maps each flag to the right loader.
  - [ ] An unknown `--stt` or `--tts` id gives an error that lists the valid ids.
  - [ ] Importing `pipeline.real` loads no heavy library.
  - [ ] `.venv/bin/python -m pytest -q` is green.
- **Test command:** `.venv/bin/python -m pytest -q tests/test_pipeline_real.py`
- **Gate:** none
- **Depends on:** T06, T07, T15, T21

## T23. Real pipeline run on Colab

- **Goal:** the latency of each real stage of the loop, measured (B4).
- **Files:**
  - `colab/m4_run.sh` (new):
    - makes 3 synthetic input turns on Colab with a confirmed voice: wake word, pause, request; one local intent, one open question, one near-miss;
    - runs the CLI with `--backends real`: the wake word from D2 (or the stub if D2 chose option 2), the STT and the voice with the best results in `BENCHMARKS.md`, the decision head from T16;
    - CPU with a fixed thread count; the fake server, unless the owner gives an endpoint through Colab Secrets;
    - 5 repetitions per turn;
  - `benchmarks/results/m4-run.json` (new): routes, per-stage p50 and p95 in ms, and the run record;
  - `docs/BENCHMARKS.md`: a "Pipeline (M4)" section rendered by `bench/report.py`.
- **Acceptance:**
  - [ ] `bash -n colab/m4_run.sh` passes.
  - [ ] The JSON has p50 and p95 for every stage that ran, and the route of each turn.
  - [ ] A turn that routes in an unexpected way, or a wake word that misses, is reported as it is, not tuned away.
  - [ ] Output audio is not committed.
  - [ ] `.venv/bin/python -m pytest -q` is green (the report test now covers the M4 section).
- **Test command:** `bash -n colab/m4_run.sh`, then the script on Colab.
- **Gate:** GPU
- **Depends on:** D2, T10, T16, T22

## T24. README state and `THIRD_PARTY.md` audit

- **Goal:** the README claims only what ran, and every source is listed with its licence (B5).
- **Files:**
  - `README.md`:
    - a status line that is no longer "idea";
    - each milestone M0–M5 with its state (done, partial or not started) and a link to its evidence;
    - the Building blocks table with the choices confirmed in T03;
    - a Quick start: venv, tests, the CLI with `--backends stub`;
  - `THIRD_PARTY.md`;
  - `tests/test_third_party.py` (new): every dependency in `pyproject.toml` and every backend id in the registries has a row in `THIRD_PARTY.md`.
- **Acceptance:**
  - [ ] Every milestone has a state, and every "done" or "partial" links to a doc or a result JSON.
  - [ ] Every number in the README is also in a committed JSON; everything else that did not run says `not run`.
  - [ ] Every model, voice, dataset, runtime and library named in the code or in the docs has a row in `THIRD_PARTY.md`.
  - [ ] `.venv/bin/python -m pytest -q` is green.
- **Test command:** `.venv/bin/python -m pytest -q tests/test_third_party.py`
- **Gate:** none
- **Depends on:** T10, T11, T17, T23 (or T23's BLOQUEIO, written as `not run`)

## T25. Leak sweep

- **Goal:** leak sweep done by the Reviewer (B6).
- **Files:** —
- **Acceptance:**
  - [ ] The Reviewer reports the sweep clean.
- **Test command:** run by the Reviewer.
- **Gate:** none
- **Depends on:** D1, T24

## T26. Final check of B1–B6

- **Goal:** each item of the definition of done has its evidence (all).
- **Files:** — (fixes go to their own `F-xx` tasks)
- **Acceptance:**
  - [ ] `.venv/bin/python -m pytest -q` and `.venv/bin/ruff check .` are green on a fresh venv.
  - [ ] `gh run list --workflow tests.yml --branch main -L 1 --json headSha,conclusion` shows `success`, and `headSha` equals `git rev-parse origin/main`.
  - [ ] B2–B6 each point to their file or report: `BENCHMARKS.md`, `PHONE_PROTOCOL.md`, `DECISION_MODEL.md`, the e2e test, the README, `THIRD_PARTY.md`, the Reviewer's report.
  - [ ] `git status` is clean, and `main` equals `origin/main`.
- **Test command:** the commands above.
- **Gate:** none
- **Depends on:** T25
