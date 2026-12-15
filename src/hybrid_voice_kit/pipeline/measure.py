"""Measure the reference loop end to end on synthetic turns (T23a, B4).

The M4 run needs a wav per turn, and no recording of a person may be used, so
the input turns are synthesized with a benchmark voice:

* :data:`TURN_TEXTS` holds three fixed, generic pt-BR requests, each with the
  route it is expected to take: one known intent (``local``), one open question
  (``server``) and one near-miss in the style of ``other_01``–``other_16`` of the
  decision dataset (``server``);
* :func:`make_turns` synthesizes each text with a voice of
  :mod:`hybrid_voice_kit.bench.tts` (its loader, not a copy), resamples it to
  16 kHz with that module's resampler, and writes 0.5 s of silence, the speech
  and 0.5 s of silence as ``turn-<n>.wav``, plus ``turns.json`` with the paths.
  With ``--wake real`` (D-W1) it first reads the wake folder's manifest, then
  writes a lead-in long enough to lose the warm-up, the manifest's activation
  phrase, 0.3 s of silence, the request and the same trailing 0.5 s;
* :func:`run` runs the CLI of :mod:`hybrid_voice_kit.pipeline` with
  ``--backends real --wake stub`` once per repetition, or with
  ``--wake real --wake-dir <folder>`` when the turns were made for the real
  wake word of D-W1, and parses its ``stage=<name> ms=<float>`` and
  ``route=<route> total_ms=<float>`` lines.

The expected route is a label, not a promise: :func:`run` records the expected
and the seen route of every repetition side by side, so a turn that routed in
an unexpected way is reported as it is and not tuned away.

The measurement is CPU work with a fixed thread count (plan principle 4), and
every heavy import sits inside the voice loader of ``bench.tts``, so importing
this module loads none of them.
"""

import json
import logging
import os
import re
import shlex
import signal
import subprocess
import sys
from functools import partial
from pathlib import Path

import numpy as np

from hybrid_voice_kit.bench import stt as bench_stt
from hybrid_voice_kit.bench import tts as bench_tts
from hybrid_voice_kit.metrics import percentile
from hybrid_voice_kit.pipeline import audio_io, wake_vad
from hybrid_voice_kit.pipeline.__main__ import RefusingParser
from hybrid_voice_kit.runinfo import run_record

TURN_TEXTS = (
    ("coloca um timer de cinco minutos", "local"),
    ("qual é a previsão do tempo", "server"),
    ("o timer de cinco minutos não funcionou", "server"),
)
"""The three request texts and the route each one is expected to take."""

PAD_SAMPLES = 8000
"""0.5 s of silence at 16 kHz, before and after the speech of a turn."""

PHRASE_PAUSE_SAMPLES = 4800
"""0.3 s of silence at 16 kHz between the wake phrase and the request (T30)."""

TURNS_FILE = "turns.json"
"""The manifest :func:`make_turns` writes and :func:`run` reads back."""

AUDIO_DIR = "m4-audio"
"""Where :func:`run` writes the reply wav of each repetition, under the result."""

WAKE_STUB = "stub"
WAKE_REAL = "real"
WAKE_BACKENDS = (WAKE_STUB, WAKE_REAL)
"""The wake word of the turns: the stub of T20 by default, or the real head of D-W1.

``WAKE_STUB`` keeps the turn and the loop at the stub of D2 option 2, which is
how round 1 ran. ``WAKE_REAL`` is the wake word of v2 (D-W1): the turn carries a
synthetic activation from the wake folder's manifest, and the loop runs the real
head at the operating point that manifest gives.
"""

REDACTED = "<redacted>"
"""What the run record and the diagnostics show in place of a value that may be a secret."""

SECRET_FLAGS = ("--server-url",)
"""The flags whose value may come from Colab Secrets and must not be stamped."""

_FLAG_NAME = re.compile(r"-[A-Za-z0-9_-]*")
"""How every flag name of this module's parser and of the loop's parser is spelled."""

API_KEY_ENV = "HVK_LLM_API_KEY"
"""The bearer token of the text server, removed only from the fake-server child."""

FAKE_SERVER_ENV = "HVK_FAKE_SERVER"
"""Set by ``colab/m4_run.sh`` when the text server is the loopback fake it started.

Only then may the measurement drop the bearer token: a real endpoint needs it,
and dropping it there sent the loop unauthenticated.
"""

DEFAULT_REPS = 5
"""The repetitions of the full run; the smoke uses one."""

PIPELINE_PACKAGES = ("torch", "transformers", "silero-vad")
"""The decision backbone and the VAD the loop loads on top of the STT and voice."""

WAKE_FORMAT_PACKAGES = {
    wake_vad.WAKE_FORMAT: ("openwakeword",),
    wake_vad.MICROWAKEWORD_FORMAT: ("pymicro-wakeword", "pymicro-features"),
}
"""Runtime package names stamped for each real wake word manifest format."""

STAGE_ORDER = ("wake", "vad", "stt", "decide", "server", "tts")
"""The stage names the CLI logs, in the order they run."""

LOCAL_ROUTE = "local"
SERVER_ROUTE = "server"
SERVER_ERROR_ROUTE = "server_error"
STOPPED_ROUTE = "stopped"
"""The four routes the loop logs, the same names of :mod:`hybrid_voice_kit.pipeline.core`."""

_LOCAL_STAGES = ("wake", "vad", "stt", "decide", "tts")
_SERVER_STAGES = ("wake", "vad", "stt", "decide", "server", "tts")

ROUTE_STAGES = {
    STOPPED_ROUTE: (("wake",), ("wake", "vad")),
    LOCAL_ROUTE: (_LOCAL_STAGES,),
    SERVER_ROUTE: (_SERVER_STAGES,),
    SERVER_ERROR_ROUTE: (_SERVER_STAGES,),
}
"""Per route, the stage sequences a log of it may carry, in the CLI order.

A stopped turn ended at the wake word or at the VAD and never reaches the STT;
a ``local`` turn runs every stage but the server, and a ``server`` turn runs all
six. ``server_error`` is a server turn whose call raised and is still timed. The
stage names all come from :data:`STAGE_ORDER`.
"""

_STAGE_MESSAGE = re.compile(r"stage=(\w+) ms=([0-9]+(?:\.[0-9]+)?)\Z")
_ROUTE_MESSAGE = re.compile(r"route=(\w+) total_ms=([0-9]+(?:\.[0-9]+)?)\Z")
"""The two messages, compared whole: a prefix such as ``1.2oops`` is not ``1.2``."""

_LEVEL_NAMES = frozenset(logging.getLevelNamesMapping())
"""The level names of :mod:`logging`, the first field of every line the CLI logs."""

_RESERVED_FLAGS = ("--backends", "--wake", "--wake-dir")
"""The flags the loop's own measurement sets; a caller must not override them."""


def parse_log(text):
    """Return the stages, the route and the total of a CLI log.

    ``stage=<name> ms=<float>`` lines become ``stages[name] = milliseconds``; a
    name logged twice in one process keeps the last value, which is the one the
    turn ended with. ``route=<route> total_ms=<float>`` becomes ``route`` and
    ``total_ms``, and both stay ``None`` when the line is absent.

    Each line is compared whole against the format the CLI emits,
    ``<LEVEL> <message>``, as :mod:`hybrid_voice_kit.pipeline.__main__` formats
    it, so only the message of a real log line is read. A message from another
    process that merely ends in the pattern, such as ``DEBUG quoted payload:
    stage=wake ms=1.5``, is not a measurement: a search anchored at the end of
    the line would accept it, and the number of a foreign message is not the
    number this run measured.

    The number is a plain decimal, so ``ms=1.2oops`` and ``ms=1.2e3`` are not
    read as ``1.2``.
    """
    stages = {}
    route = None
    total_ms = None
    for line in str(text).splitlines():
        message = _log_message(line)
        if message is None:
            continue
        stage = _STAGE_MESSAGE.match(message)
        if stage:
            stages[stage.group(1)] = float(stage.group(2))
        match = _ROUTE_MESSAGE.match(message)
        if match:
            route = match.group(1)
            total_ms = float(match.group(2))
    return {"stages": stages, "route": route, "total_ms": total_ms}


def _log_message(line):
    """Return the message of a ``<LEVEL> <message>`` line, or ``None``.

    The level has to be one :mod:`logging` knows, so ``a) INFO stage=...`` and
    ``DEBUG quoted payload: stage=...`` are both refused: the first is not a
    line of this format at all, and the second is a message that happens to end
    in a measurement.
    """
    level, _, message = line.partition(" ")
    if level not in _LEVEL_NAMES:
        return None
    return message


def check_measurement(parsed, turn):
    """Return ``parsed`` if it is a complete measurement of ``turn``, or raise.

    A zero exit status is not a measurement. The turn needs a route line with a
    total, the route must be one the loop logs, and its stage lines must be one
    of the sequences :data:`ROUTE_STAGES` gives that route, in the CLI order. A
    missing stage is a log that stopped early; an extra one, such as a ``server``
    stage on a ``local`` turn, or a stage out of order, is a line from another
    process. Either way the run stops instead of stamping an empty or a mixed
    result.

    The route is only compared against the routes the loop logs, never against
    the expected one: a turn that routed another way is a result, and it is
    reported as it came out.
    """
    route = parsed["route"]
    stages = tuple(parsed["stages"])
    if route is None or parsed["total_ms"] is None:
        raise RuntimeError(
            f"turn {turn['turn']}: the log has no measurement (no route/total_ms line)"
        )
    if route not in ROUTE_STAGES:
        raise RuntimeError(
            f"turn {turn['turn']}: the log has no known route, got {route!r}; "
            f"known: {sorted(ROUTE_STAGES)}"
        )
    allowed = ROUTE_STAGES[route]
    if stages not in allowed:
        expected = " or ".join(_names(sequence) for sequence in allowed)
        raise RuntimeError(
            f"turn {turn['turn']}: route {route} needs the stages {expected} "
            f"in that order, and the log measured {_names(stages)}"
        )
    return parsed


def _names(stages):
    """Return a stage sequence as ``wake, vad, ...`` for an error message."""
    return ", ".join(stages) if stages else "(none)"


def _check_reserved(cli_args):
    """Refuse any argument the loop's own parser would read as a reserved flag.

    A plain ``in`` test is not enough: the loop's parser also takes
    ``--wake=real`` and the unambiguous prefix ``--back real``, so the loop would
    run the real wake word while the JSON still said ``stub``. Each argument is
    resolved the way the parser resolves it, against the parser's own option
    table: an exact name, else a unique prefix. A flag that is not a prefix of a
    reserved name passes; an ambiguous prefix (``--wak``, which could be
    ``--wake`` or ``--wake-dir``) is refused here too, because the loop could not
    run it either.
    """
    options = _loop_options()
    for arg in cli_args:
        if not arg.startswith("--"):
            continue
        name = arg.split("=", 1)[0]
        option = _resolve_option(name, options)
        if option in _RESERVED_FLAGS:
            raise ValueError(
                f"{option} is reserved: it is set by this measurement and must not be "
                f"passed in cli_args (got {name!r})"
            )


def _resolve_option(name, options):
    """Return the option ``name`` names, ``None`` when it names none.

    This is the rule of :meth:`argparse.ArgumentParser.parse_known_args`: an
    exact option string wins, otherwise a unique prefix of one; a prefix of two
    or more options is ambiguous and is refused.
    """
    if name in options:
        return name
    matches = [option for option in options if option.startswith(name)]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise ValueError(
            f"ambiguous argument {name!r}, it could match {', '.join(sorted(matches))}"
        )
    return None


def _loop_options():
    """Return the option strings of the loop's own parser.

    The parser of :mod:`hybrid_voice_kit.pipeline.__main__` holds the flags, and
    importing it loads no model, so it is read here instead of being copied: a
    new flag is then covered without a second list to keep in sync.
    """
    from hybrid_voice_kit.pipeline.__main__ import build_parser

    return tuple(build_parser()._option_string_actions)


def redact_command_line(command):
    """Return ``command`` with the value of every :data:`SECRET_FLAGS` replaced.

    The text server may be a real endpoint given through Colab Secrets, and the
    run record copies the command line, so the value is replaced by
    :data:`REDACTED` before it is stamped.

    Each word is resolved the way the loop's own parser resolves it, against the
    parser's option table, so the four spellings of the flag are all covered:
    ``--server-url URL``, ``--server-url=URL`` and the unique prefixes
    ``--server-u URL`` and ``--server-u=URL``. A spelling the parser would
    refuse is left alone, because then no value reached the loop.
    """
    words = shlex.split(command)
    options = _loop_options()
    index = 0
    while index < len(words):
        word = words[index]
        index += 1
        if not word.startswith("--"):
            continue
        name, separator, _value = word.partition("=")
        try:
            option = _resolve_option(name, options)
        except ValueError:
            continue
        if option not in SECRET_FLAGS:
            continue
        if separator:
            words[index - 1] = name + "=" + REDACTED
        elif index < len(words):
            words[index] = REDACTED
    return " ".join(shlex.quote(word) for word in words)


def _child_env(fake_server):
    """Return the environment of one measurement process.

    The fake text server keeps the headers it receives in memory, so a bearer
    token present in the shell must not reach it: when ``fake_server`` is true,
    the key alone is removed and the rest of the environment, the proxy and TLS
    variables the CLI may need included, is copied unchanged.

    A real endpoint is another case: it is the one that needs the bearer token,
    and removing it there made the measurement unauthenticated while the direct
    CLI sent the header. So the key is kept unless this script started the fake.
    """
    if not fake_server:
        return dict(os.environ)
    return {name: value for name, value in os.environ.items() if name != API_KEY_ENV}


def _check_wake(wake):
    """Return ``wake`` when it names a wake backend, or raise naming the two."""
    if wake not in WAKE_BACKENDS:
        raise ValueError(f"unknown wake backend {wake!r}; known: {list(WAKE_BACKENDS)}")
    return wake


def _wake_manifest(wake_dir):
    """Return the manifest of ``wake_dir``, or fail naming ``--wake-dir`` when it is unset."""
    if wake_dir is None:
        raise ValueError(
            f"{wake_vad.WAKE_DIR_FLAG} is not set; it takes a wake folder with "
            f"{wake_vad.WAKE_MANIFEST_FILE}"
        )
    return wake_vad.read_wake_manifest(wake_dir)


def _check_turns(turns, wake):
    """Return the one voice of a real manifest, or fail on a turn the run cannot use.

    Every turn has to be written for the wake word of the run: a turn without a
    ``wake`` key reads as :data:`WAKE_STUB`, so a real run refuses it and a stub
    run refuses a real turn. A real turn names the voice that said it, and the
    document records that one voice, so real turns of more than one voice are
    refused instead of one of them being picked.
    """
    for turn in turns:
        mode = turn.get("wake", WAKE_STUB)
        if mode != wake:
            raise ValueError(
                f"turn {turn['turn']} was written for the {mode} wake word, "
                f"but this run uses {wake}"
            )
    if wake != WAKE_REAL:
        return None
    voices = {}
    for turn in turns:
        voice = turn.get("voice")
        if not isinstance(voice, str) or not voice:
            raise ValueError(
                f"turn {turn['turn']} has no voice; a real turn names the voice that "
                "said it, as a non-empty string"
            )
        voices.setdefault(voice, []).append(turn["turn"])
    if len(voices) > 1:
        raise ValueError(
            "the real turns name more than one voice, so the run has no single turn "
            f"voice: {', '.join(sorted(voices))}"
        )
    return next(iter(voices))


def _wake_model(manifest):
    """Return the model digests and operating point, as the document holds them."""
    record = {
        "sha256": dict(manifest.sha256),
        "threshold": manifest.threshold,
        "patience": manifest.patience,
        "warmup_blocks": manifest.warmup_blocks,
    }
    if manifest.format != wake_vad.WAKE_FORMAT:
        record["format"] = manifest.format
        record["sliding_window_size"] = manifest.sliding_window_size
    return record


def make_turns(voice_id, out_dir, *, threads=1, load=None, wake=WAKE_STUB, wake_dir=None):
    """Synthesize the three turns into ``out_dir`` and return their manifest.

    Each text is synthesized with the voice of ``voice_id``, resampled to 16 kHz
    with the resampler of :mod:`hybrid_voice_kit.bench.tts`, and written as
    ``turn-<n>.wav``: 0.5 s of silence, the speech, then 0.5 s of silence, so the
    energy VAD of a real run has a clean edge to find. ``load`` replaces the
    voice loader, so the tests synthesize with a stub.

    With ``wake=WAKE_REAL`` the folder's manifest is read before the voice
    loads, so a wrong digest stops the run before it makes a turn. A real turn
    is the lead-in, the manifest's activation phrase, 0.3 s of silence, the
    request and the same trailing 0.5 s. The lead-in is at least
    ``warmup_blocks`` blocks of 80 ms plus 0.5 s, so the model's buffers fill on
    silence and the warm-up never fires the wake word (T29, T30). The manifest
    entry of a real turn also carries ``wake``, ``phrase`` and ``voice``.

    A voice that returns no samples is a :class:`ValueError`, because a turn with
    no speech would stop the loop before the STT and measure nothing.
    """
    if threads < 1:
        raise ValueError("threads must be one or more")
    _check_wake(wake)
    manifest = _wake_manifest(wake_dir) if wake == WAKE_REAL else None

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    loader = load if load is not None else partial(
        bench_tts.load_voice, voice_id, threads=threads
    )
    voice = loader()

    silence = np.zeros(PAD_SAMPLES, dtype="float32")
    lead_in = None
    if manifest is not None:
        lead_in = np.zeros(
            manifest.warmup_blocks * wake_vad.BLOCK_SAMPLES + PAD_SAMPLES,
            dtype="float32",
        )
    pause = np.zeros(PHRASE_PAUSE_SAMPLES, dtype="float32")

    def speech_of(text, number):
        samples, sample_rate = voice.synthesize(text)
        speech = bench_tts.resample_to_16k(samples, sample_rate)
        if speech.size == 0:
            raise ValueError(f"the voice returned no audio for turn {number}")
        return speech

    turns = []
    for number, (text, expected_route) in enumerate(TURN_TEXTS, start=1):
        if manifest is None:
            samples = np.concatenate([silence, speech_of(text, number), silence])
        else:
            samples = np.concatenate(
                [
                    lead_in,
                    speech_of(manifest.phrase, number),
                    pause,
                    speech_of(text, number),
                    silence,
                ]
            )
        path = out_dir / f"turn-{number}.wav"
        audio_io.write_wav(path, samples)
        turn = {
            "turn": number,
            "text": text,
            "expected_route": expected_route,
            "path": str(path),
        }
        if manifest is not None:
            turn["wake"] = WAKE_REAL
            turn["phrase"] = manifest.phrase
            turn["voice"] = voice_id
        turns.append(turn)

    write_turns(out_dir / TURNS_FILE, turns)
    return turns


def write_turns(path, turns):
    """Write the turn manifest as indented JSON, creating its directory."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(list(turns), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_turns(path):
    """Return the turn manifest :func:`make_turns` wrote."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def run_packages(stt_id, tts_id, *, wake=WAKE_STUB, wake_format=wake_vad.WAKE_FORMAT):
    """Return the package names the run's record stamps, in a stable order.

    A real wake word adds the runtime packages for ``wake_format``; the stub
    adds nothing.
    """
    names = list(bench_stt.BACKEND_PACKAGES.get(stt_id, ()))
    names += list(bench_tts.BACKEND_PACKAGES.get(tts_id, ()))
    names += list(PIPELINE_PACKAGES)
    if wake == WAKE_REAL:
        if wake_format not in WAKE_FORMAT_PACKAGES:
            raise ValueError(
                f"unknown wake manifest format {wake_format!r}; "
                f"known: {sorted(WAKE_FORMAT_PACKAGES)}"
            )
        names.extend(WAKE_FORMAT_PACKAGES[wake_format])
    return tuple(dict.fromkeys(names))


def run(turns, reps, cli_args, result_path, *, wake=WAKE_STUB, wake_dir=None, runner=None):
    """Run the CLI once per turn and repetition, and return the result document.

    ``turns`` is the manifest of :func:`make_turns`, ``cli_args`` the flags the
    loop needs (``--stt``, ``--tts``, ``--server-url``, ``--server-model`` and
    the thread count), and ``result_path`` where ``m4-run.json`` is written. The
    flags of the measurement itself, ``--backends``, ``--wake`` and
    ``--wake-dir``, are set here and refused in ``cli_args``.

    With ``wake=WAKE_REAL`` each child gets ``--backends real --wake real
    --wake-dir <folder>``, the folder's manifest is read before any process, and
    the document records the head's three digests and operating point in
    ``wake_model`` and the one ``voice`` of its turns in ``turn_voice`` (T30).
    A turn written for the other wake word, a real turn with no voice and real
    turns of more than one voice are refused before a process runs.

    ``runner`` replaces the process call: it takes the argv after ``python -m
    hybrid_voice_kit.pipeline`` and returns ``(returncode, log)``, so the tests
    drive the whole path with a canned log and no model. A non-zero exit is a
    :class:`RuntimeError` that carries the tail of the log, so a failing turn
    stops the run and names the failure (plan principle 7).

    A non-zero exit is not the only failure: a turn whose log has no route line,
    no total, or not the stages its route runs is refused by
    :func:`check_measurement`. And when no turn of the whole run reached the TTS
    stage, the run raised instead of returning: a loop that never speaks measured
    nothing of the loop, even though every process exited zero.

    The log is parsed as the CLI wrote it. An error that quotes the CLI output,
    or what the log measured, goes through :func:`_redact_text` with
    ``cli_args``, which hides their values in it, whatever flag carried them.
    The whole output is redacted before its tail is cut, so a value the CLI
    printed across two lines is hidden as one.

    The document pools the milliseconds of every repetition of a stage into its
    p50 and p95, and keeps the expected and the seen route of each repetition.
    """
    turns = list(turns)
    if not isinstance(reps, int) or isinstance(reps, bool) or reps < 1:
        raise ValueError(f"reps must be an integer of one or more, got {reps!r}")
    cli_args = [str(arg) for arg in cli_args]
    _check_reserved(cli_args)
    if not turns:
        raise ValueError("the run needs at least one turn")
    _check_wake(wake)
    manifest = _wake_manifest(wake_dir) if wake == WAKE_REAL else None
    turn_voice = _check_turns(turns, wake)

    result_path = Path(result_path)
    audio_dir = result_path.parent / AUDIO_DIR
    audio_dir.mkdir(parents=True, exist_ok=True)
    run_call = runner if runner is not None else _run_cli

    records = []
    collected = {}
    completed = 0
    for turn in turns:
        repetitions = []
        for repetition in range(1, reps + 1):
            out_path = audio_dir / f"turn-{turn['turn']}-rep-{repetition}.wav"
            argv = ["--backends", "real", "--wake", wake]
            if manifest is not None:
                argv += ["--wake-dir", str(wake_dir)]
            argv += [
                *cli_args,
                "--in",
                turn["path"],
                "--out",
                str(out_path),
            ]
            returncode, log = run_call(argv)
            if returncode != 0:
                raise RuntimeError(
                    f"turn {turn['turn']} repetition {repetition} exited {returncode}: "
                    + _tail(_redact_text(log, cli_args))
                )
            try:
                parsed = check_measurement(parse_log(log), turn)
            except RuntimeError as error:
                raise RuntimeError(_redact_text(str(error), cli_args)) from None
            if "tts" in parsed["stages"]:
                completed += 1
            for name, milliseconds in parsed["stages"].items():
                collected.setdefault(name, []).append(milliseconds)
            repetitions.append(
                {
                    "rep": repetition,
                    "route": parsed["route"],
                    "total_ms": parsed["total_ms"],
                }
            )
        records.append(
            {
                "turn": turn["turn"],
                "text": turn["text"],
                "expected_route": turn["expected_route"],
                "repetitions": repetitions,
            }
        )

    if completed == 0:
        raise RuntimeError(
            f"no turn reached the TTS stage: the {len(turns)} turn(s) stopped before "
            "the end of the loop, so the run measured no reply"
        )

    wake_format = manifest.format if manifest is not None else wake_vad.WAKE_FORMAT
    document = {
        "wake": wake,
        "reps": reps,
        "stages": _stage_summary(collected),
        "turns": records,
        "run": _run_record(run_packages(*_ids_from(cli_args), wake=wake, wake_format=wake_format)),
    }
    if manifest is not None:
        document["wake_model"] = _wake_model(manifest)
        document["turn_voice"] = turn_voice
    write_result(result_path, document)
    return document


def _run_record(packages):
    """Return the run record with the secret flags of the command redacted."""
    record = run_record(packages)
    record["command"] = redact_command_line(record["command"])
    return record


def write_result(path, result):
    """Write the result document as indented JSON, creating its directory."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else [str(arg) for arg in argv]
    args = _build_parser().parse_args(argv)
    if args.command == "turns":
        turns = make_turns(
            args.tts,
            args.out,
            threads=args.threads,
            wake=args.wake,
            wake_dir=args.wake_dir,
        )
        print(f"wrote {len(turns)} turns to {Path(args.out) / TURNS_FILE}")
        return turns

    document = run(
        read_turns(args.turns),
        args.reps,
        _cli_args(args),
        args.result,
        wake=args.wake,
        wake_dir=args.wake_dir,
    )
    print(
        f"wrote {args.result}: {len(document['turns'])} turn(s) x {document['reps']} "
        f"repetition(s), wake {document['wake']}"
    )
    return document


def _build_parser():
    parser = RefusingParser(
        prog="python -m hybrid_voice_kit.pipeline.measure",
        description="Synthesize the M4 turns and measure the reference loop on them.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    turns = commands.add_parser("turns", help="synthesize the input turns")
    turns.add_argument("--tts", required=True, help="voice id of hybrid_voice_kit.bench.tts")
    turns.add_argument("--out", required=True, help="directory for the wav files")
    turns.add_argument("--threads", type=int, default=1, help="CPU threads for the voice")
    _add_wake_arguments(turns)

    run_parser = commands.add_parser("run", help="run the loop on the turns")
    run_parser.add_argument("--turns", required=True, help=f"the {TURNS_FILE} of the turns")
    run_parser.add_argument("--reps", type=int, default=DEFAULT_REPS, help="repetitions per turn")
    run_parser.add_argument("--result", required=True, help="result JSON path")
    run_parser.add_argument("--stt", required=True, help="STT backend id")
    run_parser.add_argument("--tts", required=True, help="voice id")
    run_parser.add_argument("--server-url", required=True, help="base URL of the text server")
    run_parser.add_argument("--server-model", required=True, help="model name for the text server")
    run_parser.add_argument("--threads", type=int, default=1, help="CPU threads for the loop")
    _add_wake_arguments(run_parser)

    return parser


def _add_wake_arguments(parser):
    """Add ``--wake`` and ``--wake-dir`` to a command of this module's parser."""
    parser.add_argument(
        "--wake",
        choices=WAKE_BACKENDS,
        default=WAKE_STUB,
        help="stub wake word, or the real head of the --wake-dir folder",
    )
    parser.add_argument(
        "--wake-dir",
        default=None,
        help=f"wake folder with {wake_vad.WAKE_MANIFEST_FILE} and its model file(s) (real wake)",
    )


def _cli_args(args):
    """Return the flags the loop needs, as the CLI takes them."""
    return [
        "--stt",
        args.stt,
        "--tts",
        args.tts,
        "--server-url",
        args.server_url,
        "--server-model",
        args.server_model,
        "--threads",
        str(args.threads),
    ]


def _ids_from(cli_args):
    """Return ``(stt_id, tts_id)`` from the loop flags, ``None`` when absent."""
    return _flag(cli_args, "--stt"), _flag(cli_args, "--tts")


def _flag(cli_args, name):
    if name not in cli_args:
        return None
    index = cli_args.index(name)
    return cli_args[index + 1] if index + 1 < len(cli_args) else None


def _stage_summary(collected):
    """Return ``{name: {n, p50_ms, p95_ms}}`` for every stage that ran."""
    summary = {}
    for name in STAGE_ORDER:
        values = collected.get(name)
        if not values:
            continue
        summary[name] = {
            "n": len(values),
            "p50_ms": round(percentile(values, 50), 3),
            "p95_ms": round(percentile(values, 95), 3),
        }
    return summary


def _run_cli(argv):
    """Run one CLI process and return ``(returncode, log)``; its log is on stderr.

    The process gets :func:`_child_env`: the key of the text server is removed
    only when this script started the loopback fake, because that fake keeps the
    headers it receives in memory.

    A SIGTERM to this process ends the child too: :func:`_stop_on_signal` turns
    it into :class:`SystemExit`, and while :func:`subprocess.run` waits for the
    CLI in ``communicate``, it kills and reaps the CLI on any exception before
    re-raising it, so this process exits after its CLI. A SIGTERM in the
    instant between the fork of the CLI and that wait is not covered: the CLI
    is then not killed.

    The output comes back as the CLI wrote it: :func:`run` parses the
    measurement from it, and quotes it in an error only through
    :func:`_redact_text`. Redacting it here changed the measurement itself: a
    server at ``http://server:8000/v1`` turned ``stage=server`` and
    ``route=server`` into ``<redacted>``, and the turn was refused.
    """
    completed = subprocess.run(
        [sys.executable, "-m", "hybrid_voice_kit.pipeline", *argv],
        capture_output=True,
        text=True,
        check=False,
        env=_child_env(bool(os.environ.get(FAKE_SERVER_ENV))),
    )
    return completed.returncode, completed.stderr + completed.stdout


def _redact_text(text, argv):
    """Return ``text`` with the values of ``argv`` replaced by :data:`REDACTED`.

    This is the rule for the CLI output or log that an error of :func:`run`
    quotes, which this module did not write. Such a text gives no way to tell
    which word is the server URL, so every value of six characters or more is
    hidden (:func:`_hidden_values`), whatever flag it came with, and so are its
    netloc, host and path when they have six characters or more, because the
    CLI may quote only part of a URL it refused. Each of them is hidden as it
    is and as :func:`repr` writes it, which doubles a backslash and escapes a
    newline, a control character and, in a string that holds both quotes, the
    single quote.

    It is a redaction by case, of what is left after the parsers: a refusal
    of the loop's parser, like one of the measurement's, takes nothing from
    ``argv`` (:class:`~hybrid_voice_kit.pipeline.__main__.RefusingParser`), and
    no message of the loop quotes the ``--server-url`` value. What the loop
    still quotes is the value of another flag, a path or an id, at times in a
    form of its own (a path with ``//`` collapsed, or only its parent), and
    there only the strings above that it holds are hidden.

    The measurement never goes through here: :func:`run` parses the log as the
    CLI wrote it.
    """
    for secret in _hidden_strings(argv):
        text = text.replace(secret, REDACTED)
    return text


def _hidden_strings(argv):
    """Return every string :func:`_redact_text` replaces for ``argv``, longest first.

    These are each value of :func:`_hidden_values` and its :func:`_url_parts`,
    as they are and as :func:`repr` writes them inside its quotes. A value or
    a part shorter than six characters stays: no http or https URL is that
    short, and replacing words of a few letters would garble the message.
    Longer strings go first, so a URL is replaced before a shorter value or
    part inside it.
    """
    secrets = set()
    for value in _hidden_values(argv):
        for part in (value, *_url_parts(value)):
            if len(part) >= 6:
                secrets.update((part, repr(part)[1:-1]))
    return sorted(secrets, key=len, reverse=True)


def _hidden_values(argv):
    """Return the words of ``argv``, or the parts of them, that a diagnostic hides.

    A value is a word that does not start with ``-``, or the part after ``=``
    of a word that does. The part before that ``=``, or the whole word when it
    has none, stays only when it is spelled like a flag name
    (:data:`_FLAG_NAME`), because the error and the usage name the flags.
    Any other word that starts with ``-``, such as ``--server-urlhttps://...``
    or ``-host/path``, is no flag of the loop's parser, and argparse may quote it
    whole, as an unrecognized argument, so it is hidden too.
    """
    values = []
    for word in argv:
        if not word.startswith("-"):
            values.append(word)
            continue
        name, separator, value = word.partition("=")
        if separator:
            values.append(value)
        if not _FLAG_NAME.fullmatch(name):
            values.append(name)
    return values


def _url_parts(value):
    """Return the netloc, the host and the path of ``value``.

    The CLI may print only part of a URL it refused, and :func:`urlsplit` may
    refuse ``value`` as well, so the parts are taken by hand here.
    """
    rest = value.split("://", 1)[-1]
    netloc, _, path = rest.partition("/")
    host = netloc.rpartition("@")[2].split(":", 1)[0]
    return netloc, host, path


def _tail(text, lines=5):
    """Return the last ``lines`` non-empty lines of ``text``, joined with `` | ``."""
    entries = [line for line in str(text).splitlines() if line.strip()]
    return " | ".join(entries[-lines:]) or "(no output)"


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
