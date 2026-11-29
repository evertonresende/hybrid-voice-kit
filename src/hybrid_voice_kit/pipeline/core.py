"""The routing logic of one turn and the milliseconds of each stage (B4).

The loop is wake word → VAD → STT → decision → local action or server → TTS.
Every stage is a plain callable handed in through :class:`Stages`, so this
module holds the routing rules and never a model: the stubs of T20 and the real
backends of T21 and T22 plug into the same contract.

The contract, and only it:

* ``wake(audio) -> bool``: true when the wake word is in the audio;
* ``vad(audio) -> samples | None``: the speech after the wake word, or ``None``
  (an empty array counts as no speech) when the person says nothing;
* ``stt(samples) -> str``: the transcript;
* ``decide(transcript) -> (intent_id, probability)``: a top intent of the
  closed list of :mod:`hybrid_voice_kit.decision.intents` and its confidence
  in ``[0, 1]``, the two numbers the decision head of T15 gives;
* ``server(transcript) -> str``: the reply text of the text server;
* ``tts(text) -> samples``: the audio of a reply at 16 kHz.

A confident known intent runs a fixed local action and never calls the server.
Everything else goes to the server, and a server that raises gives a fixed
fallback reply instead of an interrupted turn: the person always hears
something, and the error is logged, never spoken. It is logged with its
traceback, as the stage raised it, so a stage that holds a secret must raise
nothing that quotes it: the text client of :mod:`hybrid_voice_kit.pipeline.llm`
turns every exception of the HTTP stack into one with a fixed message and no
chained exception. A turn without the wake word,
or with no speech after it, stops before STT, so the server and TTS never run
and there is no output audio.
"""

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from hybrid_voice_kit.decision.intents import KNOWN_INTENT_IDS, is_known

logger = logging.getLogger(__name__)

LOCAL_ROUTE = "local"
SERVER_ROUTE = "server"
SERVER_ERROR_ROUTE = "server_error"
STOPPED_ROUTE = "stopped"

LOCAL_REPLIES = {
    "set_timer": "temporizador iniciado",
    "play_music": "tocando agora",
    "order_status": "o seu pedido está a caminho",
    "talk_to_support": "chamando o atendimento",
}
"""The fixed pt-BR reply of each known intent: no real side effect happens."""

SERVER_FALLBACK_REPLY = "não consegui falar com o servidor agora, tente de novo em instantes"
"""Spoken when the server stage raises, so the turn still ends with audio."""

if tuple(LOCAL_REPLIES) != KNOWN_INTENT_IDS:
    raise RuntimeError("every known intent needs one local reply")


@dataclass(frozen=True)
class Stages:
    """The six callables of the loop, each one replaceable by a stub."""

    wake: Callable
    vad: Callable
    stt: Callable
    decide: Callable
    server: Callable
    tts: Callable


@dataclass(frozen=True)
class TurnResult:
    """What one turn produced.

    ``transcript``, ``intent``, ``probability`` and ``reply`` are ``None`` when
    the turn stopped before that stage ran, and ``audio`` is ``None`` whenever
    nothing was spoken. ``timings`` holds one entry per stage that ran, in the
    order they ran.
    """

    transcript: str | None
    intent: str | None
    probability: float | None
    route: str
    reply: str | None
    audio: object | None
    timings: dict[str, float] = field(default_factory=dict)


def run_turn(audio, stages, tau, *, clock=time.perf_counter):
    """Run one turn through ``stages`` and return its :class:`TurnResult`.

    ``tau`` is the routing threshold of T14: a known intent is kept on the phone
    only when its probability is at least ``tau``. A ``tau`` above 1 (the
    ``NO_THRESHOLD`` of the metrics) sends every turn to the server, so the
    upper bound of ``tau`` is not checked.

    The probability is a plain ``float`` in ``[0, 1]``, converted from whatever
    the decision stage returns and checked before the routing rule: ``nan`` is
    false against every ``tau``, so without the check it would keep the turn on
    the phone even under ``NO_THRESHOLD``. ``clock`` is a monotonic seconds
    callable, so the tests can drive the timings.
    """
    if not tau >= 0.0:
        raise ValueError(f"tau must be zero or more, got {tau}")
    timings = {}

    woke = _measure(timings, "wake", clock, lambda: stages.wake(audio))
    if not bool(woke):
        return _stop(timings)

    speech = _measure(timings, "vad", clock, lambda: stages.vad(audio))
    if speech is None or len(speech) == 0:
        return _stop(timings)

    transcript = _measure(timings, "stt", clock, lambda: stages.stt(speech))

    intent, probability = _measure(
        timings, "decide", clock, lambda: stages.decide(transcript)
    )
    known = is_known(intent)
    probability = float(probability)
    if not 0.0 <= probability <= 1.0:
        raise ValueError(f"probability must be in [0, 1], got {probability}")
    if not known or probability < tau:
        return _to_server(stages, transcript, intent, probability, timings, clock)

    reply = LOCAL_REPLIES[intent]
    output = _measure(timings, "tts", clock, lambda: stages.tts(reply))
    return _finish(transcript, intent, probability, LOCAL_ROUTE, reply, output, timings)


def _to_server(stages, transcript, intent, probability, timings, clock):
    started = clock()
    try:
        reply = stages.server(transcript)
    except Exception:
        timings["server"] = _elapsed_ms(clock, started)
        logger.exception("server stage failed for the transcript %r", transcript)
        reply = SERVER_FALLBACK_REPLY
        route = SERVER_ERROR_ROUTE
    else:
        timings["server"] = _elapsed_ms(clock, started)
        route = SERVER_ROUTE
    output = _measure(timings, "tts", clock, lambda: stages.tts(reply))
    return _finish(transcript, intent, probability, route, reply, output, timings)


def _measure(timings, name, clock, call):
    """Call one stage, store its milliseconds under ``name`` and return its value."""
    started = clock()
    try:
        return call()
    finally:
        timings[name] = _elapsed_ms(clock, started)


def _elapsed_ms(clock, started):
    return (clock() - started) * 1000.0


def _finish(transcript, intent, probability, route, reply, output, timings):
    _log(timings, route)
    return TurnResult(
        transcript=transcript,
        intent=intent,
        probability=probability,
        route=route,
        reply=reply,
        audio=output,
        timings=timings,
    )


def _stop(timings):
    _log(timings, STOPPED_ROUTE)
    return TurnResult(
        transcript=None,
        intent=None,
        probability=None,
        route=STOPPED_ROUTE,
        reply=None,
        audio=None,
        timings=timings,
    )


def _log(timings, route):
    for name, milliseconds in timings.items():
        logger.info("stage=%s ms=%.3f", name, milliseconds)
    logger.info(
        "route=%s total_ms=%.3f", route, sum(timings.values())
    )
