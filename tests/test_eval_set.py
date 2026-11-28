import json
import re
from collections import Counter
from pathlib import Path

import pytest

from hybrid_voice_kit.decision.dataset import TEMPLATES, drop_accents, generate
from hybrid_voice_kit.decision.intents import INTENT_IDS, KNOWN_INTENT_IDS, OTHER
from hybrid_voice_kit.metrics import normalize_ptbr

EVAL_PATH = Path(__file__).resolve().parents[1] / "eval" / "decision_v0_test.jsonl"

FIELDS = ("text", "intent")
MIN_PER_KNOWN_INTENT = 30
MIN_OTHER = 50
MIN_NEAR_MISSES = 20
NEAR_MISS_WORDS = (
    "timer",
    "alarme",
    "cronômetro",
    "despertador",
    "lembrete",
    "música",
    "playlist",
    "pedido",
    "encomenda",
    "entrega",
    "entregador",
    "atendente",
    "atendimento",
    "suporte",
)


def read_eval_set():
    """Return the hand-written rows of the test set, in file order."""
    text = EVAL_PATH.read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line]


def is_near_miss(row):
    """True when an ``other`` row names a domain of the closed list."""
    tokens = set(normalize_ptbr(row["text"]).split())
    return any(word in tokens for word in NEAR_MISS_WORDS)


def test_the_eval_file_exists():
    assert EVAL_PATH.is_file()


def test_every_line_has_exactly_text_and_intent():
    for row in read_eval_set():
        assert tuple(row) == FIELDS, row
        assert isinstance(row["text"], str), row
        assert isinstance(row["intent"], str), row


def test_the_eval_file_has_no_blank_lines():
    text = EVAL_PATH.read_text(encoding="utf-8")

    assert text.endswith("\n")
    assert all(line.strip() for line in text.splitlines())


def test_every_intent_is_in_the_closed_list():
    for row in read_eval_set():
        assert row["intent"] in INTENT_IDS, row


def test_every_known_intent_has_at_least_30_lines():
    counts = Counter(row["intent"] for row in read_eval_set())

    for intent_id in KNOWN_INTENT_IDS:
        assert counts[intent_id] >= MIN_PER_KNOWN_INTENT, (intent_id, counts)


def test_other_has_at_least_50_lines():
    counts = Counter(row["intent"] for row in read_eval_set())

    assert counts[OTHER] >= MIN_OTHER, counts


def test_other_has_at_least_20_near_misses():
    other_rows = [row for row in read_eval_set() if row["intent"] == OTHER]

    near_misses = [row for row in other_rows if is_near_miss(row)]
    assert len(near_misses) >= MIN_NEAR_MISSES, len(near_misses)


def test_every_text_is_stt_style_lowercase_without_punctuation():
    for row in read_eval_set():
        text = row["text"]
        assert text, row
        assert text == normalize_ptbr(text), row


def test_no_text_repeats_after_normalisation():
    keys = [normalize_ptbr(row["text"]) for row in read_eval_set()]

    assert len(keys) == len(set(keys))
    assert len({row["text"] for row in read_eval_set()}) == len(keys)


@pytest.mark.parametrize("seed", (0, 1, 2))
def test_no_text_equals_generator_output(seed):
    train, valid = generate(seed)
    generated = {normalize_ptbr(row["text"]) for row in train + valid}

    collisions = [
        row["text"] for row in read_eval_set() if normalize_ptbr(row["text"]) in generated
    ]
    assert not collisions, collisions


def eval_key(text):
    """Normalise ``text`` the way the generator does when it drops accents."""
    return drop_accents(normalize_ptbr(text))


def test_no_text_copies_a_template_without_slots():
    plain_templates = {eval_key(template.text) for template in TEMPLATES if "{" not in template.text}

    collisions = [
        row["text"]
        for row in read_eval_set()
        if eval_key(row["text"]) in plain_templates
    ]
    assert not collisions, collisions


def template_skeleton(template):
    """Return a regex matching any text that fills every slot of ``template``.

    Accents are dropped on both sides, because the generator emits the
    accent-dropped form of every template and an eval line that happens to carry
    no accented character would otherwise look unlike the template it echoes.
    """
    parts = []
    for part in re.split(r"(\{[a-z]+\})", template.text):
        if re.fullmatch(r"\{[a-z]+\}", part):
            parts.append(".+")
        elif eval_key(part):
            parts.append(re.escape(eval_key(part)))
    return re.compile(" ".join(parts))


def text_variants(text):
    """Return ``text`` and ``text`` without its first word.

    A line that only adds one word in front of a template is still a copy of it,
    so the skeleton has to be tried against the stripped form too.
    """
    key = eval_key(text)
    words = key.split()
    if len(words) < 2:
        return (key,)
    return (key, " ".join(words[1:]))


def test_no_text_matches_a_template_skeleton():
    skeletons = [(template.template_id, template_skeleton(template)) for template in TEMPLATES]

    collisions = []
    for row in read_eval_set():
        for variant in text_variants(row["text"]):
            for template_id, skeleton in skeletons:
                if skeleton.fullmatch(variant):
                    collisions.append((row["text"], template_id))
    assert not collisions, collisions


def test_no_text_has_an_at_sign_or_a_url():
    for row in read_eval_set():
        assert "@" not in row["text"], row
        assert "http" not in row["text"], row
