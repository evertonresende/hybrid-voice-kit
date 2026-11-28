"""The closed list of intents of the v0 decision model (B3).

The order of ``INTENTS`` is the label index: the decision head writes one
probability column per intent in this order, and the dataset, the metrics and
the trained head all read the index from here. ``other`` is the last one and its
index is published as ``OTHER_INDEX``, because a turn labelled ``other`` is
always sent to the server.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Intent:
    """One intent of the closed list: an id and a one-line description."""

    id: str
    description: str


INTENTS = (
    Intent("set_timer", "The speaker asks for a countdown or an alarm to be set."),
    Intent("play_music", "The speaker asks to play or resume music."),
    Intent("order_status", "The speaker asks where a placed order is."),
    Intent("talk_to_support", "The speaker asks to talk to a person about a problem."),
    Intent("other", "Anything else: no request, an unsupported ask, or a near-miss."),
)

INTENT_IDS = tuple(intent.id for intent in INTENTS)
KNOWN_INTENT_IDS = INTENT_IDS[:-1]
OTHER = INTENT_IDS[-1]
OTHER_INDEX = INTENT_IDS.index(OTHER)

if len(set(INTENT_IDS)) != len(INTENT_IDS):
    raise RuntimeError("the intent list has a duplicate id")
if OTHER_INDEX != len(INTENT_IDS) - 1:
    raise RuntimeError("other must be the last intent")


def index_of(intent_id):
    """Return the label index of ``intent_id`` in the closed list."""
    try:
        return INTENT_IDS.index(intent_id)
    except ValueError:
        raise ValueError(f"unknown intent {intent_id!r}; known: {list(INTENT_IDS)}") from None


def is_known(intent_id):
    """True for an intent of the closed list that is not ``other``."""
    index_of(intent_id)
    return intent_id != OTHER
