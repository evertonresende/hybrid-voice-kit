"""Render the M2 results as markdown, for ``docs/BENCHMARKS.md`` (T10).

Every number in the page comes from the result JSON files in
``benchmarks/results/``, written by the T08b and T09b runs on Colab and
committed unchanged by T08c and T09c. The module reads those files and nothing
else, so the page and the JSON cannot disagree: the test of T10 renders the
committed files and compares the result with the blocks pasted into the doc.

The doc keeps its static text (the confirmed candidates of T03 and T27, the
reference ASR, the phones and the pipeline) and holds one rendered block per
section, between markers:

* :data:`RUN_BEGIN`/:data:`RUN_END`: the machine of the run and one row per
  result file and phase, with the UTC time, the command and the packages;
* :data:`STT_BEGIN`/:data:`STT_END`: the speech-to-text results;
* :data:`TTS_BEGIN`/:data:`TTS_END`: the text-to-speech results;
* :data:`PIPELINE_BEGIN`/:data:`PIPELINE_END`: the M4 pipeline results, from
  ``benchmarks/results/m4-run.json`` when it exists, and ``not run`` before then;
* :data:`LIMITS_BEGIN`/:data:`LIMITS_END`: the limits, including the 29.5 s cut
  of ``whisper-small-int8`` and, per voice, the three modes of the reference
  ASR call of F-03.

Those five are the page order, and :func:`render` emits them in it.

The model files and their sizes are pinned by ``THIRD_PARTY.md`` (T03 and T27)
and are not in the result JSON, so they are constants here; a test checks that
the candidates table of the doc carries the same values.

The modes of F-03 are counted from the JSON with the same arithmetic as
``resample_to_16k``: ``c = round(round(audio_s * sample_rate) * 16000 /
sample_rate)``. A decimal cut on ``audio_s`` is wrong, because 30.009977... s at
22.05 kHz and exactly 30.01 s at 24 kHz both resample to 480,160 samples.

Print the rendered blocks with::

    python -m hybrid_voice_kit.bench.report
"""

import argparse
import json
from pathlib import Path

from hybrid_voice_kit.bench.stt import BACKENDS as STT_IDS
from hybrid_voice_kit.bench.tts import VOICES as TTS_IDS

DEFAULT_RESULTS_DIR = Path("benchmarks") / "results"

RUN_BEGIN = "<!-- run:begin -->"
RUN_END = "<!-- run:end -->"
STT_BEGIN = "<!-- stt:begin -->"
STT_END = "<!-- stt:end -->"
TTS_BEGIN = "<!-- tts:begin -->"
TTS_END = "<!-- tts:end -->"
LIMITS_BEGIN = "<!-- limits:begin -->"
LIMITS_END = "<!-- limits:end -->"
PIPELINE_BEGIN = "<!-- pipeline:begin -->"
PIPELINE_END = "<!-- pipeline:end -->"

NO_RUN = "not run"
NOT_MEASURED = "not measured"

M4_FILE = "m4-run.json"
"""The M4 result written by T23b and committed by T23c."""

M4_REQUIRED = ("wake", "reps", "stages", "turns", "run")

WAKE_STUB = "stub"
WAKE_REAL = "real"
"""The wake word of an M4 document: the stub of T20, or the real head of D-W1."""

MICROWAKEWORD_FORMAT = "microwakeword-tflite/1"
"""The Round 2 commercial microWakeWord manifest format (R2-A1)."""

TRAINING_VOICE_PAIRS = (
    (
        "e8f8617353694b9b00bcf00a04b4d44ba53c45e7d0e3013c033cc4a078e3809d",
        "kokoro-pt-pf_dora",
    ),
)
"""Each ``(head_digest, voice_id)`` pair that a T32a Status confirmed.

The wake manifest is generic and does not say which voices trained a head, so a
document cannot confirm the pair by itself (D-W5). T30 leaves this empty; T32c
fills it with the digest of ``artifacts/wake_v2/head.onnx`` and the voice that
the T32a Status confirmed, and only then does the note of :func:`m4_note` state
that the turn voice is a training voice of the head.
"""

STAGE_ORDER = ("wake", "vad", "stt", "decide", "server", "tts")
"""The stage names the loop logs, in the order they run."""

CUT_S = 29.5
"""The recognizer input cut of ``whisper-small-int8``, in seconds (T27)."""

SHORT_FORM_SAMPLES = 480_000
"""From here the pipeline stops truncating and the call adds the timestamps flag."""

LONG_FORM_SAMPLES = 480_160
"""From here the reference ASR decodes in sequential 30 s windows (F-03)."""

STT_MODEL_FILES = {
    "parakeet-v3-int8": (
        "`encoder.int8.onnx`, `decoder.int8.onnx`, `joiner.int8.onnx`, `tokens.txt`"
    ),
    "whisper-small-ct2": "`config.json`, `model.bin`, `tokenizer.json`, `vocabulary.txt`",
    "whisper-small-int8": (
        "`small-encoder.int8.onnx`, `small-decoder.int8.onnx`, `small-tokens.txt`"
    ),
}

STT_MODEL_SIZES = {
    "parakeet-v3-int8": "670,576,784 B (639.5 MiB)",
    "whisper-small-ct2": "486,212,372 B (463.7 MiB)",
    "whisper-small-int8": "375,485,327 B (358.1 MiB)",
}

_STT_REQUIRED = ("backend", "summary", "run", "utterances")
_TTS_REQUIRED = ("voice", "synth", "score", "run", "score_run", "utterances")


def load_results(results_dir=DEFAULT_RESULTS_DIR):
    """Return ``(stt, tts)``: the result documents, keyed by id and sorted.

    A backend or voice with no result file is absent from its mapping, which the
    tables render as ``not run``. Every found document is checked for the keys
    the tables read, so a truncated file fails here and not inside a table.
    """
    results_dir = Path(results_dir)
    stt = {}
    for backend_id in sorted(STT_IDS):
        path = results_dir / f"stt-{backend_id}.json"
        if path.is_file():
            stt[backend_id] = _load(path, _STT_REQUIRED)
    tts = {}
    for voice_id in sorted(TTS_IDS):
        path = results_dir / f"tts-{voice_id}.json"
        if path.is_file():
            tts[voice_id] = _load(path, _TTS_REQUIRED)
    return stt, tts


def load_m4(results_dir=DEFAULT_RESULTS_DIR):
    """Return the M4 result document, or ``None`` when it has not run.

    The pipeline section is ``not run`` until T23b writes and T23c commits
    ``m4-run.json``; a present file is checked for the keys the tables read, so
    a truncated one fails here and not inside a table. A real run also needs its
    ``wake_model``: without it the note cannot name the head that ran.
    """
    path = Path(results_dir) / M4_FILE
    if not path.is_file():
        return None
    document = _load(path, M4_REQUIRED)
    if document["wake"] == WAKE_REAL and "wake_model" not in document:
        raise ValueError(f"{path}: a real run has no 'wake_model'")
    return document


def render(stt, tts, m4=None):
    """Return every rendered block, in page order, separated by blank lines.

    The order is the page order — the run, the speech to text, the text to
    speech, the pipeline (M4) and then the limits — not the order the blocks are
    computed in, so the CLI prints what the doc holds, section by section.
    """
    return "\n\n".join(
        [
            run_block(stt, tts),
            stt_block(stt),
            tts_block(tts),
            m4_block(m4),
            limits_block(stt, tts),
        ]
    )


def run_block(stt, tts):
    """Return the machine table and the row-per-file table of the run."""
    return "\n\n".join([RUN_BEGIN, "### Machine", machine_table(stt, tts), "### Result files", run_table(stt, tts), RUN_END])


def stt_block(stt):
    """Return the speech-to-text results block, markers included."""
    return "\n\n".join([STT_BEGIN, stt_results_table(stt), stt_results_note(stt), STT_END])


def tts_block(tts):
    """Return the text-to-speech results block, markers included."""
    return "\n\n".join([TTS_BEGIN, tts_results_table(tts), tts_results_note(tts), TTS_END])


def limits_block(stt, tts):
    """Return the limits block, with the sample size and the F-03 modes of each voice."""
    return "\n\n".join(
        [
            LIMITS_BEGIN,
            sample_note(stt, tts),
            stt_cut_note(stt),
            tts_modes_note(),
            tts_modes_table(tts),
            *[
                f"- {bullet}"
                for bullet in (
                    (
                        "The M2 numbers come from the Colab runs in T08 and T09, on the CPU of "
                        "a GPU runtime. A Colab CPU is not a phone CPU."
                    ),
                    "FLEURS is read speech, not app utterances.",
                    (
                        "No phone measurement exists yet; the protocol is in "
                        "[PHONE_PROTOCOL.md](./PHONE_PROTOCOL.md)."
                    ),
                    "A failed backend is reported as it is; results are not tuned away.",
                )
            ],
            LIMITS_END,
        ]
    )


def m4_block(m4):
    """Return the pipeline block of the M4 run, markers included."""
    return "\n\n".join(
        [PIPELINE_BEGIN, m4_stage_table(m4), m4_turns_table(m4), m4_note(m4), PIPELINE_END]
    )


def m4_stage_table(m4):
    """Return the per-stage latency table of the M4 run, or ``not run``."""
    if m4 is None:
        return (
            "| Stage | p50 ms | p95 ms | Repetitions |\n"
            "|---|---|---|---|\n"
            f"| {NO_RUN} | {NO_RUN} | {NO_RUN} | {NO_RUN} |"
        )
    lines = ["| Stage | p50 ms | p95 ms | Repetitions |", "|---|---|---|---|"]
    for name in _m4_stage_order(m4):
        summary = m4["stages"][name]
        lines.append(
            f"| `{name}` | {_num(summary['p50_ms'])} | {_num(summary['p95_ms'])} "
            f"| {summary['n']} |"
        )
    if len(lines) == 2:
        lines.append(f"| {NO_RUN} | {NO_RUN} | {NO_RUN} | {NO_RUN} |")
    return "\n".join(lines)


def m4_turns_table(m4):
    """Return the per-turn table of the M4 run: the expected and the seen route."""
    header = (
        "| Turn | Text | Expected route | Routes seen | Repetitions |"
    )
    if m4 is None:
        return f"{header}\n|---|---|---|---|---|\n| {NO_RUN} | {NO_RUN} | {NO_RUN} | {NO_RUN} | {NO_RUN} |"
    lines = [header, "|---|---|---|---|---|"]
    for turn in m4["turns"]:
        routes = [repetition["route"] for repetition in turn["repetitions"]]
        seen = ", ".join("none" if route is None else f"`{route}`" for route in routes)
        lines.append(
            f"| {turn['turn']} | {_cell_text(turn['text'])} | `{turn['expected_route']}` "
            f"| {seen} | {len(turn['repetitions'])} |"
        )
    return "\n".join(lines)


def _wake_digest(model):
    """Return the primary model SHA-256 hex digest from a ``wake_model`` record."""
    digests = model["sha256"]
    if "head" in digests:
        return str(digests["head"])
    return str(digests["model"])


def m4_note(m4):
    """Return the bullet that names the wake word, its operating point and the machine.

    A stub run gives the text of T23c. A real run (D-W1) names the first 12 hex
    digits of the head's digest, the threshold, the patience and the warm-up the
    manifest gave, and says the run is latency and integration evidence, not
    accuracy. It adds the sentence about the turn voice only for a pair that
    :data:`TRAINING_VOICE_PAIRS` holds (D-W5).
    """
    if m4 is None:
        return (
            "- The pipeline has not been measured: M4 (`m4-run.json`) is `not run`. "
            "The reference loop is built in T18 to T23."
        )
    run = m4["run"]
    gpu = f"`{run['gpu']}`" if run["gpu"] else NO_RUN
    stamp = (
        f"- The M4 numbers come from the run of `m4-run.json`, stamped "
        f"`{run['git_sha']}` at `{run['utc']}`, on `{run['cpu']}` with {gpu}. "
    )
    tail = (
        "Each stage is the CLI's own `stage=<name> ms=<float>` "
        "line, pooled over every repetition of every turn; the route is the CLI's "
        "`route=` line, reported as it came out."
    )
    if m4["wake"] != WAKE_REAL:
        return stamp + (
            f"The wake word is the stub (`{m4['wake']}`, D2 option 2); the real wake "
            f"word stage is `not run`. {tail}"
        )
    model = m4["wake_model"]
    if model.get("format") == MICROWAKEWORD_FORMAT:
        model_digest = _wake_digest(model)[:12]
        return stamp + (
            f"The wake word is real (`{m4['wake']}`, microWakeWord, D-R2-1): its "
            f"model is `{model_digest}`, at threshold {_exact_num(model['threshold'])}, "
            f"sliding window {model['sliding_window_size']}, patience {model['patience']} "
            f"and warm-up {model['warmup_blocks']} blocks. The run is latency and "
            f"integration evidence, not accuracy. {tail}"
        )
    head = _wake_digest(model)[:12]
    note = stamp + (
        f"The wake word is real (`{m4['wake']}`, D-W1): its head is `{head}`, at "
        f"threshold {_exact_num(model['threshold'])}, patience {model['patience']} and "
        f"warm-up {model['warmup_blocks']} blocks. The run is latency and integration "
        f"evidence, not accuracy. {tail}"
    )
    if _is_training_voice(m4):
        note += (
            " For this run, the turn voice is a training voice of this head, so this "
            "run gives no recall."
        )
    return note


def _is_training_voice(m4):
    """Return whether the document's head and turn voice are a confirmed pair (D-W5)."""
    voice = m4.get("turn_voice")
    if not isinstance(voice, str) or not voice:
        return False
    digest = _wake_digest(m4["wake_model"]).lower()
    return any(
        digest == head.lower() and voice == voice_id
        for head, voice_id in TRAINING_VOICE_PAIRS
    )


def _m4_stage_order(m4):
    """Return the stages in the CLI order, then any other the run logged."""
    known = [name for name in STAGE_ORDER if name in m4["stages"]]
    extra = [name for name in m4["stages"] if name not in known]
    return known + extra


def _cell_text(text):
    """Return ``text`` as one table cell: pipes escaped, newlines flattened."""
    return " ".join(str(text).splitlines()).replace("|", "\\|")


def sample_note(stt, tts):
    """Return the bullet that names the fixed sample and its size, from the JSON."""
    stt_n = {document["summary"]["n"] for document in stt.values()}
    synth_n = {document["synth"]["n"] for document in tts.values()}
    return (
        "- The sample is fixed by T05: `pick_sample(ids, 200, 0)` over the FLEURS `pt_br` "
        "test split, with the ids committed in "
        "[`fleurs_pt_br_ids.txt`](../benchmarks/results/fleurs_pt_br_ids.txt). "
        f"The speech-to-text runs score {_one_value(stt_n, 'the speech-to-text runs')} "
        f"utterances; the text-to-speech runs synthesize "
        f"{_one_value(synth_n, 'the text-to-speech runs')} texts."
    )


def machine_table(stt, tts):
    """Return the machine of the run, read from the first result record.

    Every result file of the session carries the same record; the test checks
    that, so one table describes all of them.
    """
    run = _first_run(stt, tts)
    clean = "clean (`git_dirty` false)" if run["git_dirty"] is False else "dirty"
    rows = [
        ("Git SHA", f"`{run['git_sha']}`" if run["git_sha"] else NO_RUN),
        ("Working tree", clean),
        ("GPU", f"`{run['gpu']}`" if run["gpu"] else NO_RUN),
        ("CPU", f"`{run['cpu']}`" if run["cpu"] else NO_RUN),
        ("Cores", NO_RUN if run["cores"] is None else str(run["cores"])),
        ("RAM (MB)", NO_RUN if run["ram_mb"] is None else str(run["ram_mb"])),
        ("Python", run["python"] or NO_RUN),
        ("Platform", f"`{run['platform']}`" if run["platform"] else NO_RUN),
    ]
    lines = ["| Field | Value |", "|---|---|"]
    lines.extend(f"| {name} | {value} |" for name, value in rows)
    return "\n".join(lines)


def run_table(stt, tts):
    """Return one row per result file and phase: UTC, SHA, command, packages."""
    lines = [
        "| File | Phase | UTC | SHA | Command | Packages |",
        "|---|---|---|---|---|---|",
    ]
    for backend_id, document in sorted(stt.items()):
        lines.append(_run_row(f"stt-{backend_id}.json", "`stt`", document["run"]))
    for voice_id, document in sorted(tts.items()):
        lines.append(_run_row(f"tts-{voice_id}.json", "`synth`", document["run"]))
        lines.append(_run_row(f"tts-{voice_id}.json", "`score`", document["score_run"]))
    return "\n".join(lines)


def stt_results_table(stt):
    """Return the speech-to-text results table, one row per confirmed backend."""
    lines = [
        (
            "| Backend | Files | Size on disk | WER | CER | RTF p50 | RTF p95 "
            "| First-utterance latency s | Load s | Peak RSS MB |"
        ),
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for backend_id in sorted(STT_IDS):
        document = stt.get(backend_id)
        summary = None if document is None else document["summary"]
        cells = (
            [NO_RUN] * 7
            if summary is None
            else [
                _measured(summary["wer"]),
                _measured(summary["cer"]),
                _measured(summary["rtf_p50"]),
                _measured(summary["rtf_p95"]),
                _measured(summary["first_latency_s"]),
                _measured(summary["load_s"]),
                _measured(summary["peak_rss_mb"]),
            ]
        )
        lines.append(
            f"| `{backend_id}` | {STT_MODEL_FILES[backend_id]} "
            f"| {STT_MODEL_SIZES[backend_id]} | " + " | ".join(cells) + " |"
        )
    return "\n".join(lines)


def stt_results_note(stt):
    """Return the scored-row line of the speech-to-text table."""
    parts = []
    for backend_id in sorted(STT_IDS):
        document = stt.get(backend_id)
        if document is None:
            parts.append(f"`{backend_id}`: {NO_RUN}")
            continue
        summary = document["summary"]
        parts.append(
            f"`{backend_id}`: {_scored(summary['scored'], summary['n'], summary['failures'])}"
        )
    return "Rows scored: " + "; ".join(parts) + ". `n` is the manifest rows the run attempted."


def tts_results_table(tts):
    """Return the text-to-speech results table, one row per confirmed voice."""
    lines = [
        (
            "| Voice | Round-trip WER | CER | Floor WER | Floor CER | RTF p50 | RTF p95 "
            "| Time to first audio s | Load s | Peak RSS MB |"
        ),
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for voice_id in sorted(TTS_IDS):
        document = tts.get(voice_id)
        if document is None:
            cells = [NO_RUN] * 9
        else:
            synth = document["synth"]
            score = document["score"] or {}
            cells = [
                _measured(score.get("wer")),
                _measured(score.get("cer")),
                _measured(score.get("floor_wer")),
                _measured(score.get("floor_cer")),
                _measured(synth["rtf_p50"]),
                _measured(synth["rtf_p95"]),
                _measured(synth["time_to_first_audio_s"], missing=NOT_MEASURED),
                _measured(synth["load_s"]),
                _measured(synth["peak_rss_mb"]),
            ]
        lines.append(f"| `{voice_id}` | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def tts_results_note(tts):
    """Return the synthesized and scored lines of the text-to-speech table."""
    parts = []
    for voice_id in sorted(TTS_IDS):
        document = tts.get(voice_id)
        if document is None:
            parts.append(f"`{voice_id}`: {NO_RUN}")
            continue
        synth = document["synth"]
        score = document["score"] or {}
        parts.append(
            f"`{voice_id}`: synthesized {_scored(synth['synthesized'], synth['n'], synth['failures'])}"
            + (
                ""
                if not score
                else ", scored " + _scored(score["scored"], score["n"], score["failures"])
            )
        )
    return (
        "Rows: " + "; ".join(parts) + ". "
        "The floor is the same reference ASR on the original FLEURS audio of the same ids."
    )


def stt_cut_note(stt):
    """Return the 29.5 s cut bullet, with the sample rows the cut touched.

    The cut belongs to ``whisper-small-int8`` alone, so its count is ``not run``
    when that backend has no result: the rows of another backend say nothing
    about a cut only this decode path applies.
    """
    document = stt.get("whisper-small-int8")
    if document is None:
        cut = f"`{NO_RUN}` (there is no `whisper-small-int8` result)"
    else:
        rows = [row for row in document["utterances"] if row.get("audio_s", 0) >= CUT_S]
        cut = f"{len(rows)} of the {len(document['utterances'])} rows"
        if rows:
            longest = max(rows, key=lambda row: row["audio_s"])
            cut += f" (the longest is `{longest['id']}` at {_measured(longest['audio_s'])} s)"
    return (
        f"- `whisper-small-int8` decodes at most {CUT_S:g} s of a wav: the sherpa-onnx "
        "build cuts a longer wav to its first 2950 frames of 10 ms (`max_num_frames` 3000 "
        "in `offline-recognizer-whisper-impl.h` at `v2.0.3`). The cut applies to the "
        "**input of the recognizer**, not to the scoring: `decode_s` is measured around a "
        "`transcribe` call that reads the whole wav, `audio_s` is the manifest "
        "`duration_s` and is the denominator of `rtf`, and WER and CER align the "
        "hypothesis with the whole reference text. A 29.5 s cap on the recognizer input "
        f"is thus not a 29.5 s cap on the measurement. The cut applies to {cut}."
    )


def tts_modes_note():
    """Return the bullet that names the F-03 cut and the modes table."""
    return (
        "- The reference ASR call of `score` is chosen from the 16 kHz count "
        f"`c = round(round(audio_s * sample_rate) * 16000 / sample_rate)`, never from a "
        f"decimal cut on `audio_s`: the plain call when `c <= {SHORT_FORM_SAMPLES:,}`, "
        f"the flagged short form when `{SHORT_FORM_SAMPLES:,} < c < {LONG_FORM_SAMPLES:,}`, "
        f"and the long form, decoded in sequential 30 s windows, when "
        f"`c >= {LONG_FORM_SAMPLES:,}`. A mode is the call and the decoding the count "
        "predicts, not a decoding that finished. Only the rows `score` attempted are "
        "counted, which are the rows with a `hypothesis` or a `score_error`; a `synth` "
        "row keeps its `audio_s` and `sample_rate` whether or not `score` reached it, "
        "and a `score --limit` keeps the rows past the limit in the document with the "
        "fields `synth` wrote and with no scoring field. The table gives, "
        "per voice, the attempted rows of each mode and, of those, the rows with a "
        "`hypothesis` and the rows with a `score_error`; a mode with no row is "
        "`not run`. A floor call carries no flag when it runs, "
        "because every FLEURS clip of the sample is at most 29.64 s, and for a row with "
        "a `score_error` the JSON does not say whether its floor call ran."
    )


def tts_modes_table(tts):
    """Return the per-voice table of the three reference ASR modes of F-03."""
    lines = [
        (
            f"| Voice | Rows | Plain call `c <= {SHORT_FORM_SAMPLES:,}` "
            f"| Flagged short form `{SHORT_FORM_SAMPLES:,} < c < {LONG_FORM_SAMPLES:,}` "
            f"| Long form `c >= {LONG_FORM_SAMPLES:,}` | Largest `c` | Longest `audio_s` |"
        ),
        "|---|---|---|---|---|---|---|",
    ]
    for voice_id in sorted(TTS_IDS):
        document = tts.get(voice_id)
        if document is None:
            lines.append(f"| `{voice_id}` | {NO_RUN} | {NO_RUN} | {NO_RUN} | {NO_RUN} | {NO_RUN} | {NO_RUN} |")
            continue
        modes = tts_modes(document)
        cells = [
            _mode_cell(modes, name)
            for name in ("plain", "flagged", "long")
        ]
        largest = NO_RUN if not modes["counts"] else f"{max(modes['counts']):,}"
        longest = (
            NO_RUN
            if not modes["audio_s"]
            else _measured(max(modes["audio_s"]))
        )
        lines.append(
            f"| `{voice_id}` | {len(modes['counts'])} | "
            + " | ".join(cells)
            + f" | {largest} | {longest} |"
        )
    return "\n".join(lines)


def tts_modes(document):
    """Return the F-03 modes of one voice: per band, its rows, hypothesis and errors.

    Only the rows ``score`` attempted are counted, which are the rows with a
    ``hypothesis`` or a ``score_error``. A row written by ``synth`` already has
    ``audio_s`` and ``sample_rate``, so its presence alone does not say that
    ``score`` reached it: a phase that never ran, or a ``score --limit`` that
    stopped earlier, must not show up as a mode with rows.

    ``counts`` and ``audio_s`` hold the 16 kHz counts and the durations of the
    attempted rows.
    """
    bands = {"plain": [], "flagged": [], "long": []}
    counts = []
    audio_s = []
    for row in document["utterances"]:
        if "hypothesis" not in row and "score_error" not in row:
            continue
        count = count_16k(row["audio_s"], row["sample_rate"])
        counts.append(count)
        audio_s.append(row["audio_s"])
        if count <= SHORT_FORM_SAMPLES:
            bands["plain"].append(row)
        elif count < LONG_FORM_SAMPLES:
            bands["flagged"].append(row)
        else:
            bands["long"].append(row)
    return {
        "bands": bands,
        "counts": counts,
        "audio_s": audio_s,
        "hypothesis": {name: sum("hypothesis" in row for row in rows) for name, rows in bands.items()},
        "errors": {name: sum("score_error" in row for row in rows) for name, rows in bands.items()},
    }


def count_16k(audio_s, sample_rate):
    """Return the 16 kHz sample count of a clip, as ``resample_to_16k`` gets it."""
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate}")
    return round(round(audio_s * sample_rate) * 16000 / sample_rate)


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m hybrid_voice_kit.bench.report",
        description="Render the M2 results as the markdown blocks of docs/BENCHMARKS.md.",
    )
    parser.add_argument(
        "--results-dir", default=str(DEFAULT_RESULTS_DIR), help="directory of the result JSON files"
    )
    args = parser.parse_args(argv)
    stt, tts = load_results(args.results_dir)
    print(render(stt, tts, load_m4(args.results_dir)))


def _load(path, required):
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    for key in required:
        if key not in document:
            raise ValueError(f"{path}: the result has no {key!r}")
    return document


def _first_run(stt, tts):
    document = _first_document(stt) or _first_document(tts)
    if document is None:
        raise ValueError("no result document to read the machine from")
    return document["run"]


def _first_document(documents):
    return next(iter(documents.values()), None) if documents else None


def _run_row(path, phase, run):
    if run is None:
        return f"| `{path}` | {phase} | {NO_RUN} | {NO_RUN} | {NO_RUN} | {NO_RUN} |"
    packages = ", ".join(
        f"{name} {version}" for name, version in sorted((run.get("packages") or {}).items())
    )
    return (
        f"| `{path}` | {phase} | {run['utc']} | `{run['git_sha']}` "
        f"| `{run['command']}` | {packages or 'none'} |"
    )


def _scored(scored, n, failures):
    if failures:
        return f"{scored} of {n}, {failures} failure(s)"
    return f"{scored} of {n}, 0 failures"


def _mode_cell(modes, name):
    rows = modes["bands"][name]
    if not rows:
        return NO_RUN
    total = f"{len(rows)} row" if len(rows) == 1 else f"{len(rows)} rows"
    return f"{total}: {modes['hypothesis'][name]} / {modes['errors'][name]}"


def _one_value(values, what):
    """Return the single value of ``values`` as text, or ``NO_RUN`` when it is empty."""
    if not values:
        return NO_RUN
    if len(values) > 1:
        raise ValueError(f"{what} disagree on the sample size: {sorted(values)}")
    return str(next(iter(values)))


def _measured(value, *, missing=NO_RUN):
    return missing if value is None else _num(value)


def _num(value):
    """Format a measured number with at most six decimals and no trailing zeros."""
    return f"{value:.6f}".rstrip("0").rstrip(".")


def _exact_num(value):
    """Format a number as the shortest decimal that reads back as the same value.

    The threshold of a real run is an operating point, not a table cell: the
    page must keep the value the manifest stored, so a threshold of
    ``0.1234567`` is written with its seven decimals and not rounded to six.
    """
    text = repr(value)
    if "." in text and "e" not in text and "E" not in text:
        text = text.rstrip("0").rstrip(".")
    return text


if __name__ == "__main__":
    main()
