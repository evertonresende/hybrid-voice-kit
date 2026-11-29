"""The one command line of B4: a wav in, the turn loop, a wav out.

``python -m hybrid_voice_kit.pipeline --in in.wav --out out.wav \\
    --server-url http://127.0.0.1:8000/v1 --server-model nome-do-modelo``

reads one 16 kHz mono 16-bit wav, runs wake word → VAD → STT → decision → local
action or text server → TTS, and writes the spoken reply as a 16 kHz mono
16-bit wav. Every stage writes one ``stage=<name> ms=<float>`` line and the
turn ends with ``route=<route> total_ms=<float>``, so the log carries the
latency of each stage.

``--backends stub`` (the default) wires the stand-ins of
:mod:`hybrid_voice_kit.pipeline.stubs`, so the whole loop runs with no model,
no download and no audio of a person: the transcript comes from a ``.txt``
file beside the input. ``--backends real`` wires the stages of
:mod:`hybrid_voice_kit.pipeline.real`: the STT and the voice of the benchmarks
(``--stt``, ``--tts``), the trained decision head (``--decision-dir``) and the
real wake word and VAD (``--wake real``, the default there) or the stub wake
word with the real VAD (``--wake stub``). On that path ``--tau`` defaults to
the tau the training chose and stored in the head's config, the scale its
probabilities were calibrated on; on the stub path it defaults to
:data:`DEFAULT_TAU`.

The exit status is 0 when the turn ran, including a turn whose server stage
failed: that turn speaks the fallback reply and logs ``route=server_error``.
A command line the parser refuses is exit status 2 with the usage and one
fixed line on stderr, neither taken from the command line
(:class:`RefusingParser`). An unreadable input or an unusable output is exit
status 2 with one line on stderr. Both are reported before the turn runs. The
API key comes only from ``HVK_LLM_API_KEY``, read by
:mod:`hybrid_voice_kit.pipeline.llm` at request time, and never reaches the
log.
"""

import argparse
import logging
import math
import sys
from pathlib import Path

from hybrid_voice_kit.pipeline import audio_io, core, real, stubs
from hybrid_voice_kit.pipeline.llm import server_stage

PROG = "python -m hybrid_voice_kit.pipeline"

STUB_BACKENDS = "stub"
REAL_BACKENDS = "real"
BACKENDS = (STUB_BACKENDS, REAL_BACKENDS)

WAKE_REAL = real.WAKE_REAL
WAKE_STUB = real.WAKE_STUB
WAKE_CHOICES = (WAKE_REAL, WAKE_STUB)

DEFAULT_TAU = 0.5
"""The routing threshold of ``--backends stub`` when ``--tau`` is not given.

The trained head of T16 writes its own tau into ``artifacts/decision_v0``, and
``--backends real`` reads it from there; this default is the stub-run value,
chosen so the keyword decider's match stays on the phone.
"""

LOG_FORMAT = "%(levelname)s %(message)s"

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


def build_parser():
    parser = RefusingParser(
        prog=PROG,
        description="Run one turn of the reference voice loop on a wav file.",
    )
    parser.add_argument("--in", dest="in_path", required=True, help="input wav, 16 kHz mono 16-bit")
    parser.add_argument(
        "--out", dest="out_path", required=True, help="output wav, written 16 kHz mono 16-bit"
    )
    parser.add_argument(
        "--server-url", required=True, help="base URL of the OpenAI-compatible text server"
    )
    parser.add_argument("--server-model", required=True, help="model name sent to the text server")
    parser.add_argument(
        "--tau",
        type=float,
        default=None,
        help=(
            "routing threshold, zero or more; above 1 sends every turn to the "
            f"server (default {DEFAULT_TAU} for stub backends, the trained "
            "tau of --decision-dir for real backends)"
        ),
    )
    parser.add_argument(
        "--backends",
        choices=BACKENDS,
        default=STUB_BACKENDS,
        help="stub stages, or the real stages of T22",
    )
    parser.add_argument("--stt", default=None, help="STT backend id of the real backends")
    parser.add_argument("--tts", default=None, help="voice id of the real backends")
    parser.add_argument(
        "--decision-dir",
        default=None,
        help="directory with the trained head and its config (real backends)",
    )
    parser.add_argument(
        "--wake",
        dest="wake_backend",
        choices=WAKE_CHOICES,
        default=WAKE_REAL,
        help="real wake word and VAD, or the stub wake word with the real VAD",
    )
    parser.add_argument("--wake-head", default=None, help="openWakeWord-format head file")
    parser.add_argument(
        "--wake-melspec-model", default=None, help="openWakeWord melspec model file"
    )
    parser.add_argument(
        "--wake-embedding-model", default=None, help="openWakeWord embedding model file"
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=1,
        help="CPU threads for the real backends (default 1, plan principle 4)",
    )
    return parser


def build_stages(
    *,
    in_path,
    server_url,
    server_model,
    backends=STUB_BACKENDS,
    stt=None,
    tts=None,
    decision_dir=None,
    wake=None,
    threads=None,
    wake_head=None,
    wake_melspec_model=None,
    wake_embedding_model=None,
    config=None,
):
    """Return the :class:`core.Stages` the flags name, or raise ``ValueError``.

    ``real`` comes from :mod:`hybrid_voice_kit.pipeline.real`, whose own imports
    are all light; the heavy libraries stay inside its loaders. Its flags are
    passed through unchanged: they are checked on that path, and a stub run that
    names one does not read it.

    ``config`` is the head config :func:`run` already read for its tau, handed
    to the real path so the file is read and validated once.
    """
    if backends == REAL_BACKENDS:
        return real.build_stages(
            server_url=server_url,
            server_model=server_model,
            stt=stt,
            tts=tts,
            decision_dir=decision_dir,
            wake=wake,
            threads=threads,
            wake_head=wake_head,
            wake_melspec_model=wake_melspec_model,
            wake_embedding_model=wake_embedding_model,
            config=config,
        )
    if backends != STUB_BACKENDS:
        raise ValueError(f"unknown backends {backends!r}; known: {list(BACKENDS)}")
    return core.Stages(
        wake=stubs.wake_stage(),
        vad=stubs.energy_vad(),
        stt=stubs.transcript_stage(in_path),
        decide=stubs.keyword_decider(),
        server=server_stage(server_url, server_model),
        tts=stubs.tone_tts(),
    )


def run(
    in_path,
    out_path,
    *,
    server_url,
    server_model,
    tau=None,
    backends=STUB_BACKENDS,
    stt=None,
    tts=None,
    decision_dir=None,
    wake=None,
    threads=None,
    wake_head=None,
    wake_melspec_model=None,
    wake_embedding_model=None,
):
    """Run one turn end to end, write the reply wav and return the ``TurnResult``.

    The output file is written only when the turn produced audio: a stopped
    turn writes nothing, and a missing ``--out`` is not created empty.

    A ``--out`` that cannot be written, and an ``--in`` that is missing or is not
    a 16 kHz mono 16-bit wav, are refused here, before the stages are built and
    the turn runs: otherwise a long turn, including a request to the text server
    and the load of gigabytes of models, would finish before the write failed.

    ``tau`` defaults to :data:`DEFAULT_TAU` on the stub path and to the tau the
    training stored in the real head's config, because that is the threshold
    the calibrated probabilities were picked against. A NaN tau is refused: it
    is false against every probability, so it would send every turn to the
    server without saying so.
    """
    _check_output(out_path)
    audio, _rate = audio_io.read_wav(in_path)
    config = None
    if backends == REAL_BACKENDS:
        real.check_flags(stt, tts)
        decision_dir = _resolve_decision_dir(decision_dir)
        config = real.read_config(decision_dir)
        if tau is None:
            tau = real.trained_tau(config)
    if tau is None:
        tau = DEFAULT_TAU
    _check_tau(tau)
    stages = build_stages(
        in_path=in_path,
        server_url=server_url,
        server_model=server_model,
        backends=backends,
        stt=stt,
        tts=tts,
        decision_dir=decision_dir,
        wake=wake,
        threads=threads,
        wake_head=wake_head,
        wake_melspec_model=wake_melspec_model,
        wake_embedding_model=wake_embedding_model,
        config=config,
    )
    result = core.run_turn(audio, stages, tau)
    if result.audio is not None:
        audio_io.write_wav(out_path, result.audio)
    return result


def _resolve_decision_dir(decision_dir):
    """Return the decision directory both the CLI and ``real`` read.

    ``None`` takes the default, and an empty string is the default too: the two
    modules used to disagree here, so ``--decision-dir ""`` read the trained tau
    from one directory and the head from another.
    """
    return real.DEFAULT_DECISION_DIR if not decision_dir else decision_dir


def _check_tau(tau):
    """Refuse a tau that is negative, NaN or infinite."""
    if (
        isinstance(tau, bool)
        or not isinstance(tau, (int, float))
        or not math.isfinite(tau)
        or tau < 0.0
    ):
        raise ValueError(f"--tau must be a finite number of zero or more, got {tau!r}")


def _check_output(out_path):
    """Refuse an output path the turn could not write, before the turn runs."""
    path = Path(out_path)
    if path.is_dir():
        raise ValueError(f"--out: {path} is a directory, not a wav path")
    parent = path.parent
    if not parent.is_dir():
        raise ValueError(f"--out: {parent} is not a directory")


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    _configure_logging()
    try:
        run(
            args.in_path,
            args.out_path,
            server_url=args.server_url,
            server_model=args.server_model,
            tau=args.tau,
            backends=args.backends,
            stt=args.stt,
            tts=args.tts,
            decision_dir=args.decision_dir,
            wake=args.wake_backend,
            threads=args.threads,
            wake_head=args.wake_head,
            wake_melspec_model=args.wake_melspec_model,
            wake_embedding_model=args.wake_embedding_model,
        )
    except (OSError, ValueError) as error:
        print(f"{PROG}: {error}", file=sys.stderr)
        return 2
    return 0


def _configure_logging():
    """Send the turn log to stderr, once, unless the caller set logging up.

    The handler goes on the package logger, so a library user that keeps the
    root logger quiet still sees a library handler's silence, and a test with
    ``caplog`` reads the records through propagation either way.
    """
    logger = logging.getLogger("hybrid_voice_kit")
    if logger.handlers:
        return
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter(LOG_FORMAT))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)


if __name__ == "__main__":
    raise SystemExit(main())
