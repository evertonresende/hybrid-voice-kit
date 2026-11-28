import json
import os
import re
import string
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

from hybrid_voice_kit.decision import dataset
from hybrid_voice_kit.decision.dataset import (
    FIELDS,
    SLOT_VALUES,
    TEMPLATES,
    Template,
    drop_accents,
    expand,
    generate,
    main,
    slot_names,
    split_templates,
    write_dataset,
    write_split,
)
from hybrid_voice_kit.decision.intents import (
    INTENT_IDS,
    INTENTS,
    KNOWN_INTENT_IDS,
    OTHER,
    OTHER_INDEX,
    Intent,
    index_of,
    is_known,
)
from hybrid_voice_kit.metrics import normalize_ptbr

HEAVY_MODULES = (
    "ctranslate2",
    "faster_whisper",
    "kokoro_onnx",
    "numpy",
    "onnxruntime",
    "piper",
    "sherpa_onnx",
    "torch",
    "transformers",
)

NEAR_MISS_WORDS = (
    "timer",
    "alarme",
    "cronômetro",
    "música",
    "playlist",
    "pedido",
    "atendente",
    "suporte",
)


def _read_jsonl(path):
    text = Path(path).read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line]


def test_same_seed_gives_byte_identical_files(tmp_path):
    first = tmp_path / "first"
    second = tmp_path / "second"

    write_dataset(first, seed=0)
    write_dataset(second, seed=0)

    for name in ("train.jsonl", "valid.jsonl", "source.json"):
        assert (first / name).read_bytes() == (second / name).read_bytes()


def test_same_seed_gives_the_same_rows_in_another_process(tmp_path):
    out = tmp_path / "out"
    script = (
        "from hybrid_voice_kit.decision.dataset import write_dataset\n"
        f"write_dataset({str(out)!r}, seed=3)\n"
    )
    env = dict(os.environ, PYTHONHASHSEED="12345")
    subprocess.run([sys.executable, "-c", script], check=True, capture_output=True, env=env)
    first = {name: (out / name).read_bytes() for name in ("train.jsonl", "valid.jsonl", "source.json")}

    env["PYTHONHASHSEED"] = "999"
    subprocess.run([sys.executable, "-c", script], check=True, capture_output=True, env=env)

    for name, content in first.items():
        assert (out / name).read_bytes() == content, name


def test_the_intent_ids_keep_their_declared_order():
    assert INTENT_IDS == (
        "set_timer",
        "play_music",
        "order_status",
        "talk_to_support",
        "other",
    )


def test_other_is_last_and_has_its_published_index():
    assert OTHER == INTENT_IDS[-1] == "other"
    assert OTHER_INDEX == 4
    assert OTHER_INDEX == len(INTENT_IDS) - 1


def test_index_of_gives_the_position_in_the_closed_list():
    for position, intent_id in enumerate(INTENT_IDS):
        assert index_of(intent_id) == position


def test_index_of_rejects_an_unknown_intent():
    with pytest.raises(ValueError, match="unknown intent"):
        index_of("play_podcast")


def test_is_known_is_false_only_for_other():
    for intent_id in KNOWN_INTENT_IDS:
        assert is_known(intent_id), intent_id
    assert not is_known(OTHER)


def test_is_known_rejects_an_unknown_intent():
    with pytest.raises(ValueError, match="unknown intent"):
        is_known("play_podcast")


def test_every_intent_has_a_one_line_description():
    assert len(INTENTS) == len(INTENT_IDS)
    for intent in INTENTS:
        assert isinstance(intent, Intent), intent
        assert intent.description.strip(), intent
        assert "\n" not in intent.description, intent


def test_a_different_seed_gives_a_different_split():
    first = generate(0)
    second = generate(1)

    assert [row["text"] for row in first[0]] != [row["text"] for row in second[0]]
    assert [row["text"] for row in first[1]] != [row["text"] for row in second[1]]


def test_every_label_is_in_the_closed_list():
    train, valid = generate(0)

    for row in train + valid:
        assert row["intent"] in INTENT_IDS


def test_every_intent_is_in_both_splits():
    train, valid = generate(0)

    assert {row["intent"] for row in train} == set(INTENT_IDS)
    assert {row["intent"] for row in valid} == set(INTENT_IDS)


def test_no_template_id_is_in_both_splits():
    train, valid = generate(0)

    assert {row["template_id"] for row in train}.isdisjoint(
        {row["template_id"] for row in valid}
    )


def test_no_validation_text_equals_a_train_text_after_normalisation():
    train, valid = generate(0)
    train_keys = {normalize_ptbr(row["text"]) for row in train}

    assert not [row for row in valid if normalize_ptbr(row["text"]) in train_keys]


@pytest.mark.parametrize("seed", range(6))
def test_each_class_is_between_10_and_40_percent_of_train(seed):
    train, _valid = generate(seed)
    total = len(train)

    shares = Counter(row["intent"] for row in train)
    for intent in INTENT_IDS:
        assert 0.10 <= shares[intent] / total <= 0.40, (seed, intent, shares)


@pytest.mark.parametrize("seed", range(3))
def test_the_output_stays_under_5_mb(tmp_path, seed):
    out = tmp_path / "out"

    write_dataset(out, seed=seed)

    size = sum(path.stat().st_size for path in out.iterdir())
    assert size < 5 * 1024 * 1024


def test_each_known_intent_has_at_least_15_templates():
    counts = Counter(template.intent for template in TEMPLATES)

    for intent in KNOWN_INTENT_IDS:
        assert counts[intent] >= 15, intent


def test_other_has_at_least_30_templates():
    assert Counter(template.intent for template in TEMPLATES)[OTHER] >= 30


def test_other_has_near_misses_for_every_known_action():
    other_texts = [template.text for template in TEMPLATES if template.intent == OTHER]

    for word in NEAR_MISS_WORDS:
        assert any(word in text for text in other_texts), word


def test_other_has_near_misses_that_do_not_ask_for_the_action():
    other_texts = " ".join(template.text for template in TEMPLATES if template.intent == OTHER)

    assert "não funcionou" in other_texts
    assert "chegou errado" in other_texts
    assert "não quero falar com atendente" in other_texts
    assert "não gostei da música" in other_texts


def test_every_text_is_stt_style_lowercase_without_punctuation():
    train, valid = generate(0)
    punctuation = set(string.punctuation)

    for row in train + valid:
        assert row["text"] == row["text"].lower(), row
        assert not punctuation & set(row["text"]), row
        assert row["text"] == row["text"].strip()
        assert "  " not in row["text"]


def test_the_texts_carry_numbers_as_words_and_as_digits():
    train, _valid = generate(0)
    texts = " ".join(row["text"] for row in train)

    assert re.search(
        r"\b(um|uma|dois|duas|três|tres|quatro|cinco|seis|sete|oito|nove|dez|quinze|vinte|meia|quarenta)\b",
        texts,
    )
    assert re.search(r"\b\d+\b", texts)


def test_the_texts_carry_accented_and_dropped_accent_forms():
    train, _valid = generate(0)
    texts = {row["text"] for row in train}

    assert any("cronômetro" in text for text in texts)
    assert any("cronometro" in text for text in texts)


def test_the_slot_values_are_generic_and_short():
    for name, values in SLOT_VALUES.items():
        assert values, name
        for forms in values:
            assert forms
            for form in forms:
                assert "@" not in form
                assert "http" not in form
                assert len(form.split()) <= 5


def test_rows_carry_exactly_the_three_fields(tmp_path):
    path = tmp_path / "split.jsonl"

    write_split(path, [{"text": "oi", "intent": OTHER, "template_id": "t", "extra": 1}])

    assert list(_read_jsonl(path)[0]) == list(FIELDS)


def test_write_split_rejects_a_row_without_all_fields(tmp_path):
    with pytest.raises(ValueError, match="missing"):
        write_split(tmp_path / "split.jsonl", [{"text": "oi"}])


def test_write_dataset_writes_the_three_files(tmp_path):
    out = tmp_path / "decision"

    train, valid = write_dataset(out, seed=0)

    assert _read_jsonl(out / "train.jsonl") == train
    assert _read_jsonl(out / "valid.jsonl") == valid
    source = json.loads((out / "source.json").read_text(encoding="utf-8"))
    assert source["seed"] == 0
    assert source["intents"] == list(INTENT_IDS)
    assert source["train"]["total"] == len(train)
    assert source["valid"]["total"] == len(valid)


def test_main_writes_the_dataset_through_the_cli(tmp_path, capsys):
    out = tmp_path / "decision"

    main(["--out", str(out), "--seed", "0"])

    assert len(_read_jsonl(out / "train.jsonl")) > 0
    assert "train rows" in capsys.readouterr().out


def test_split_templates_rejects_a_duplicate_id():
    templates = (
        Template("dup", "set_timer", "coloca um timer"),
        Template("dup", "play_music", "toca jazz"),
    )

    with pytest.raises(ValueError, match="duplicate"):
        split_templates(templates, 0)


def test_split_templates_rejects_an_unknown_intent():
    templates = (
        Template("a", "set_timer", "coloca um timer"),
        Template("b", "not_an_intent", "toca jazz"),
    )

    with pytest.raises(ValueError, match="unknown intent"):
        split_templates(templates, 0)


def test_split_templates_rejects_an_intent_with_one_template():
    templates = (Template("a", "set_timer", "coloca um timer"),)

    with pytest.raises(ValueError, match="at least two"):
        split_templates(templates, 0)


def test_expand_gives_distinct_texts_up_to_the_limit():
    template = Template("t", "set_timer", "coloca um timer de {duration}")

    texts = expand(template, dataset.random.Random(0), limit=4)

    assert len(texts) == 4
    assert len(set(texts)) == 4


def test_expand_stops_at_the_number_of_distinct_surfaces():
    template = Template("t", "other", "obrigado")

    texts = expand(template, dataset.random.Random(0), limit=4)

    assert texts == ["obrigado"]


def test_expand_drops_the_accents_of_a_slot():
    template = Template("t", "talk_to_support", "preciso de ajuda com {topic}")

    texts = [
        text
        for seed in range(20)
        for text in expand(template, dataset.random.Random(seed), limit=20)
    ]

    assert any("devolução" in text for text in texts)
    assert any("devolucao" in text for text in texts)


def test_expand_gives_both_forms_of_the_same_slot_value():
    template = Template("t", "set_timer", "coloca um timer de {duration}")

    texts = [
        text
        for seed in range(20)
        for text in expand(template, dataset.random.Random(seed), limit=40)
    ]

    assert "coloca um timer de cinco minutos" in texts
    assert "coloca um timer de 5 minutos" in texts


def test_slot_names_returns_the_slots_in_order():
    assert slot_names("coloca {playlist} em {duration}") == ["playlist", "duration"]
    assert slot_names("bom dia") == []


def test_slot_names_rejects_an_unknown_slot():
    with pytest.raises(ValueError, match="unknown slot"):
        slot_names("toca {artist}")


def test_drop_accents_removes_the_combining_marks():
    assert drop_accents("cronômetro e devolução") == "cronometro e devolucao"
    assert drop_accents("bom dia") == "bom dia"


def test_every_template_id_is_unique_and_matches_its_intent_prefix():
    ids = [template.template_id for template in TEMPLATES]

    assert len(ids) == len(set(ids))
    for template in TEMPLATES:
        assert template.template_id.startswith(template.intent)


def test_no_text_repeats_inside_a_split():
    train, valid = generate(0)

    for rows in (train, valid):
        keys = [normalize_ptbr(row["text"]) for row in rows]
        assert len(keys) == len(set(keys))


def test_the_duplicate_guard_rejects_a_validation_text_seen_in_train():
    train = [{"text": "bom dia", "intent": OTHER, "template_id": "a"}]
    valid = [{"text": "Bom dia!", "intent": OTHER, "template_id": "b"}]

    with pytest.raises(ValueError, match="repeats a train text"):
        dataset._check_no_repeated_text(train, valid)


def test_each_row_keeps_the_intent_of_its_template():
    by_id = {template.template_id: template.intent for template in TEMPLATES}
    train, valid = generate(0)

    for row in train + valid:
        assert row["intent"] == by_id[row["template_id"]]


def test_importing_dataset_loads_no_heavy_library():
    code = (
        "import sys\n"
        "import hybrid_voice_kit.decision.dataset\n"
        f"heavy = [name for name in {HEAVY_MODULES!r} if name in sys.modules]\n"
        "print(','.join(heavy))\n"
    )

    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )

    assert result.stdout.strip() == ""
