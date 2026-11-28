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
file beside the input. ``--backends real`` is the wiring of T22 and is not
available yet.

The exit status is 0 when the turn ran, including a turn whose server stage
failed: that turn speaks the fallback reply and logs ``route=server_error``.
A bad argument, an unreadable input or an unusable output is exit status 2
with one line on stderr. The API key comes only from ``HVK_LLM_API_KEY``, read
by :mod:`hybrid_voice_kit.pipeline.llm` at request time, and never reaches the
log.
"""

import argparse
import logging
import sys

from hybrid_voice_kit.pipeline import audio_io, core, stubs
from hybrid_voice_kit.pipeline.llm import server_stage

PROG = "python -m hybrid_voice_kit.pipeline"

STUB_BACKENDS = "stub"
REAL_BACKENDS = "real"
BACKENDS = (STUB_BACKENDS, REAL_BACKENDS)

DEFAULT_TAU = 0.5
"""The routing threshold when ``--tau`` is not given.

The trained head of T16 writes its own tau into ``artifacts/decision_v0``; this
default is the stub-run value, chosen so the keyword decider's match stays on
the phone.
"""

LOG_FORMAT = "%(levelname)s %(message)s"


def build_parser():
    parser = argparse.ArgumentParser(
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
        default=DEFAULT_TAU,
        help=(
            "routing threshold, zero or more; above 1 sends every turn to the "
            f"server (default {DEFAULT_TAU})"
        ),
    )
    parser.add_argument(
        "--backends",
        choices=BACKENDS,
        default=STUB_BACKENDS,
        help="stub stages, or the real backends of T22",
    )
    return parser


def build_stages(*, in_path, server_url, server_model, backends=STUB_BACKENDS):
    """Return the :class:`core.Stages` the flags name, or raise ``ValueError``.

    ``real`` is a flag of the plan's command line that T22 fills in: until
    then it is refused by name instead of quietly running the stubs, which
    would make a real run look like it ran.
    """
    if backends == REAL_BACKENDS:
        raise ValueError(
            "--backends real is the wiring of T22 and is not available yet; "
            f"use --backends {STUB_BACKENDS}"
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


def run(in_path, out_path, *, server_url, server_model, tau=DEFAULT_TAU, backends=STUB_BACKENDS):
    """Run one turn end to end, write the reply wav and return the ``TurnResult``.

    The output file is written only when the turn produced audio: a stopped
    turn writes nothing, and a missing ``--out`` is not created empty.
    """
    if not 0.0 <= tau:
        raise ValueError(f"tau must be zero or more, got {tau}")
    stages = build_stages(
        in_path=in_path, server_url=server_url, server_model=server_model, backends=backends
    )
    audio, _rate = audio_io.read_wav(in_path)
    result = core.run_turn(audio, stages, tau)
    if result.audio is not None:
        audio_io.write_wav(out_path, result.audio)
    return result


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
