"""Reproducible pt-BR training set for the closed intent list (B3).

The training data is generated from hand-written templates, one set per intent
of :mod:`hybrid_voice_kit.decision.intents`. A template may hold slots
(``{duration}``, ``{genre}``, ``{playlist}``, ``{order}``, ``{topic}``); the slot values are
generic (durations, music genres, order numbers, support topics), never a real
person, brand or place. Each template expands into a few STT-style surfaces:
lowercase, no punctuation, numbers as words or as digits, and optionally the
accents dropped.

Reproducibility comes from three fixed rules:

* the templates are a declared order, and every draw uses a seeded
  ``random.Random`` built from the seed and the template id, so the same seed
  gives the same rows whatever the process;
* the split is by template id, stratified by intent, so a template is never in
  both splits and every intent is in both;
* a text may appear only once in the dataset, and a validation text may never
  equal a train text after ``normalize_ptbr``, otherwise the score of T16
  would count a template echo.

The output runs on the local machine in seconds and stays under a few hundred
kilobytes: ``python -m hybrid_voice_kit.decision.dataset --out data/decision_v0
--seed 0`` writes ``train.jsonl``, ``valid.jsonl`` and ``source.json``.
"""

import argparse
import itertools
import json
import random
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from string import Formatter

from hybrid_voice_kit.decision.intents import INTENT_IDS
from hybrid_voice_kit.metrics import normalize_ptbr

FIELDS = ("text", "intent", "template_id")
VALID_FRACTION = 0.2
VARIANTS_PER_TEMPLATE = 4
_MAX_DRAWS = 6

DURATIONS = (
    ("cinco minutos", "5 minutos"),
    ("dez minutos", "10 minutos"),
    ("quinze minutos", "15 minutos"),
    ("vinte minutos", "20 minutos"),
    ("dois minutos", "2 minutos"),
    ("três minutos", "3 minutos"),
    ("meia hora", "30 minutos"),
    ("uma hora", "1 hora"),
    ("duas horas", "2 horas"),
    ("uma hora e meia", "90 minutos"),
    ("cinco segundos", "5 segundos"),
    ("quarenta e cinco segundos", "45 segundos"),
)

GENRES = tuple(
    (genre,)
    for genre in (
        "sertanejo",
        "rock",
        "jazz",
        "mpb",
        "forró",
        "samba",
        "pagode",
        "axé",
        "pop",
        "funk",
        "bossa nova",
        "reggae",
        "blues",
        "eletrônica",
    )
)

PLAYLISTS = (
    ("minha playlist",),
    ("a minha playlist",),
    ("minha playlist favorita",),
)

ORDERS = (
    ("quatro oito dois um", "4821"),
    ("um três sete cinco", "1375"),
    ("nove zero dois quatro", "9024"),
    ("seis quatro um três", "6413"),
    ("dois sete zero oito", "2708"),
    ("cinco um nove dois", "5192"),
    ("três seis quatro sete", "3647"),
    ("oito dois cinco zero", "8250"),
)

SUPPORT_TOPICS = (
    ("cobrança",),
    ("entrega",),
    ("cadastro",),
    ("aplicativo",),
    ("fatura",),
    ("devolução",),
)

SLOT_VALUES = {
    "duration": DURATIONS,
    "genre": GENRES,
    "playlist": PLAYLISTS,
    "order": ORDERS,
    "topic": SUPPORT_TOPICS,
}


@dataclass(frozen=True)
class Template:
    """One sentence pattern: an id, its intent and a text with optional slots."""

    template_id: str
    intent: str
    text: str


TEMPLATES = (
    Template("set_timer_01", "set_timer", "coloca um timer de {duration}"),
    Template("set_timer_02", "set_timer", "põe um alarme pra daqui a {duration}"),
    Template("set_timer_03", "set_timer", "me lembra daqui a {duration}"),
    Template("set_timer_04", "set_timer", "quero um despertador pra {duration}"),
    Template("set_timer_05", "set_timer", "define um cronômetro de {duration}"),
    Template("set_timer_06", "set_timer", "faz um alarme de {duration} por favor"),
    Template("set_timer_07", "set_timer", "marca {duration} no cronômetro"),
    Template("set_timer_08", "set_timer", "preciso de um lembrete em {duration}"),
    Template("set_timer_09", "set_timer", "avisa depois de {duration}"),
    Template("set_timer_10", "set_timer", "agenda um timer de {duration}"),
    Template("set_timer_11", "set_timer", "bota um alarme pra {duration}"),
    Template("set_timer_12", "set_timer", "cria um lembrete daqui a {duration}"),
    Template("set_timer_13", "set_timer", "conta {duration} e me avisa"),
    Template("set_timer_14", "set_timer", "inicia o cronômetro por {duration}"),
    Template("set_timer_15", "set_timer", "quero ser avisado em {duration}"),
    Template("set_timer_16", "set_timer", "dispara um alarme em {duration}"),
    Template("set_timer_17", "set_timer", "programa um timer de {duration}"),
    Template("set_timer_18", "set_timer", "me acorda em {duration}"),
    Template("set_timer_19", "set_timer", "define o despertador pra daqui a {duration}"),
    Template("play_music_01", "play_music", "toca {genre}"),
    Template("play_music_02", "play_music", "coloca {genre} pra tocar"),
    Template("play_music_03", "play_music", "quero ouvir {genre}"),
    Template("play_music_04", "play_music", "dá play em {genre}"),
    Template("play_music_05", "play_music", "põe uma música de {genre}"),
    Template("play_music_06", "play_music", "toca {playlist}"),
    Template("play_music_07", "play_music", "inicia {playlist}"),
    Template("play_music_08", "play_music", "coloca {playlist} em repetição"),
    Template("play_music_09", "play_music", "toca {genre} no volume baixo"),
    Template("play_music_10", "play_music", "bota {genre} pra tocar"),
    Template("play_music_11", "play_music", "quero escutar {genre}"),
    Template("play_music_12", "play_music", "retoma a música"),
    Template("play_music_13", "play_music", "volta a tocar a playlist"),
    Template("play_music_14", "play_music", "toca {genre} pra mim"),
    Template("play_music_15", "play_music", "começa a tocar {genre}"),
    Template("play_music_16", "play_music", "abre minha playlist"),
    Template("play_music_17", "play_music", "quero música de {genre}"),
    Template("play_music_18", "play_music", "toca {genre} de novo"),
    Template("order_status_01", "order_status", "onde está o meu pedido"),
    Template("order_status_02", "order_status", "cadê o pedido {order}"),
    Template("order_status_03", "order_status", "como está o pedido {order}"),
    Template("order_status_04", "order_status", "quero saber do pedido {order}"),
    Template("order_status_05", "order_status", "me diz onde tá o pedido {order}"),
    Template("order_status_06", "order_status", "qual o status do pedido {order}"),
    Template("order_status_07", "order_status", "acompanha o meu pedido"),
    Template("order_status_08", "order_status", "consulta a entrega do pedido {order}"),
    Template("order_status_09", "order_status", "o que aconteceu com o pedido {order}"),
    Template("order_status_10", "order_status", "quando chega o pedido {order}"),
    Template("order_status_11", "order_status", "rastreia o pedido {order}"),
    Template("order_status_12", "order_status", "verifica meu pedido"),
    Template("order_status_13", "order_status", "tem previsão de entrega pro pedido {order}"),
    Template("order_status_14", "order_status", "me atualiza sobre o pedido {order}"),
    Template("order_status_15", "order_status", "quero o rastreio do pedido {order}"),
    Template("order_status_16", "order_status", "quanto tempo falta pro pedido {order} chegar"),
    Template("order_status_17", "order_status", "me fala do pedido {order}"),
    Template("talk_to_support_01", "talk_to_support", "quero falar com um atendente"),
    Template("talk_to_support_02", "talk_to_support", "me passa pra um humano"),
    Template("talk_to_support_03", "talk_to_support", "preciso de suporte"),
    Template("talk_to_support_04", "talk_to_support", "chama o atendimento"),
    Template("talk_to_support_05", "talk_to_support", "quero ajuda de uma pessoa"),
    Template("talk_to_support_06", "talk_to_support", "transfere pra um atendente por favor"),
    Template("talk_to_support_07", "talk_to_support", "tem como falar com alguém do suporte"),
    Template("talk_to_support_08", "talk_to_support", "quero abrir um chamado no suporte"),
    Template("talk_to_support_09", "talk_to_support", "me conecta com o atendimento"),
    Template("talk_to_support_10", "talk_to_support", "preciso falar com uma pessoa de verdade"),
    Template("talk_to_support_11", "talk_to_support", "chama alguém do suporte"),
    Template("talk_to_support_12", "talk_to_support", "quero reclamar com um atendente"),
    Template("talk_to_support_13", "talk_to_support", "abre um protocolo de atendimento"),
    Template("talk_to_support_14", "talk_to_support", "solicita suporte técnico"),
    Template("talk_to_support_15", "talk_to_support", "quero atendimento humano"),
    Template("talk_to_support_16", "talk_to_support", "chama um atendente agora"),
    Template("talk_to_support_17", "talk_to_support", "me coloca na fila do atendimento"),
    Template("talk_to_support_18", "talk_to_support", "quero falar com o suporte sobre {topic}"),
    Template("talk_to_support_19", "talk_to_support", "preciso de ajuda com {topic}"),
    Template("talk_to_support_20", "talk_to_support", "tem um atendente pra ver {topic}"),
    Template("talk_to_support_21", "talk_to_support", "quero resolver {topic} com uma pessoa"),
    Template("talk_to_support_22", "talk_to_support", "me passa pro setor de {topic}"),
    Template("talk_to_support_23", "talk_to_support", "chama o suporte por causa de {topic}"),
    Template("talk_to_support_24", "talk_to_support", "quero reclamar de {topic} com alguém"),
    Template("talk_to_support_25", "talk_to_support", "abre um chamado sobre {topic}"),
    Template("other_01", "other", "o timer de {duration} não funcionou"),
    Template("other_02", "other", "esse alarme de {duration} é muito alto"),
    Template("other_03", "other", "o cronômetro de {duration} ficou travado"),
    Template("other_04", "other", "o alarme de {duration} tocou sem eu pedir"),
    Template("other_05", "other", "não gostei da música de {genre}"),
    Template("other_06", "other", "essa música de {genre} é boa"),
    Template("other_07", "other", "{genre} é meu estilo favorito"),
    Template("other_08", "other", "a playlist parou no meio"),
    Template("other_09", "other", "o pedido {order} chegou errado"),
    Template("other_10", "other", "o pedido {order} veio quebrado"),
    Template("other_11", "other", "a entrega do pedido {order} atrasou"),
    Template("other_12", "other", "o atendente de ontem foi grosseiro"),
    Template("other_13", "other", "o suporte demorou muito pra responder"),
    Template("other_14", "other", "não quero falar com atendente nenhum"),
    Template("other_15", "other", "já pedi pra falar com o suporte ontem"),
    Template("other_16", "other", "a música de {genre} ficou presa"),
    Template("other_17", "other", "qual é a previsão do tempo"),
    Template("other_18", "other", "quanto é dois mais dois"),
    Template("other_19", "other", "que horas são"),
    Template("other_20", "other", "quantos dias tem um ano"),
    Template("other_21", "other", "me conta uma piada"),
    Template("other_22", "other", "como se escreve obrigado"),
    Template("other_23", "other", "o que é fotossíntese"),
    Template("other_24", "other", "bom dia"),
    Template("other_25", "other", "tudo bem"),
    Template("other_26", "other", "obrigado"),
    Template("other_27", "other", "não entendi"),
    Template("other_28", "other", "repete por favor"),
    Template("other_29", "other", "qual é o seu nome"),
    Template("other_30", "other", "conta até dez"),
    Template("other_31", "other", "traduz bom dia pro inglês"),
    Template("other_32", "other", "me explica o que é inflação"),
    Template("other_33", "other", "fala mais alto"),
    Template("other_34", "other", "aumenta o volume"),
    Template("other_35", "other", "desliga a luz"),
    Template("other_36", "other", "que dia é hoje"),
    Template("other_37", "other", "quanto tempo falta pra chegar"),
    Template("other_38", "other", "quanto custa um café"),
    Template("other_39", "other", "o que tem pra hoje"),
    Template("other_40", "other", "não sei"),
    Template("other_41", "other", "pode repetir"),
    Template("other_42", "other", "pare por favor"),
)


def drop_accents(text):
    """Return ``text`` with its combining marks removed, in NFC."""
    decomposed = unicodedata.normalize("NFD", text)
    stripped = "".join(char for char in decomposed if unicodedata.category(char) != "Mn")
    return unicodedata.normalize("NFC", stripped)


def slot_names(text):
    """Return the slot names of a template text, in order, rejecting unknown ones."""
    names = []
    for _literal, field, _spec, _conversion in Formatter().parse(text):
        if field is None:
            continue
        if field not in SLOT_VALUES:
            raise ValueError(f"unknown slot {{{field}}} in {text!r}")
        names.append(field)
    return names


def expand(template, rng, limit=VARIANTS_PER_TEMPLATE):
    """Return up to ``limit`` distinct STT-style texts for ``template``.

    Each draw picks one value per slot, and every form of those values (the
    spoken and the digit one, the accented and the dropped one) is a candidate.
    The draws repeat until ``limit`` distinct texts are found, which keeps the
    number of texts per template close to the same across intents.
    """
    names = slot_names(template.text)
    texts = []
    seen = set()
    for _draw in range(_MAX_DRAWS):
        if len(texts) >= limit:
            break
        chosen = [rng.choice(SLOT_VALUES[name]) for name in names]
        for forms in itertools.product(*chosen):
            filled = template.text.format(**dict(zip(names, forms, strict=True)))
            for candidate in (filled, drop_accents(filled)):
                if candidate in seen:
                    continue
                seen.add(candidate)
                texts.append(candidate)
                if len(texts) >= limit:
                    return texts
    return texts


def split_templates(templates, seed, valid_fraction=VALID_FRACTION):
    """Split ``templates`` by template id into train and validation lists.

    The split is stratified by intent, so every intent of the closed list ends
    up in both splits, and a template is only ever in one of them. The label
    share of the two splits therefore comes from the declared template counts.
    """
    groups = {intent: [] for intent in INTENT_IDS}
    seen_ids = set()
    for template in templates:
        if template.intent not in groups:
            raise ValueError(
                f"template {template.template_id} has unknown intent {template.intent!r}"
            )
        if template.template_id in seen_ids:
            raise ValueError(f"duplicate template id {template.template_id!r}")
        seen_ids.add(template.template_id)
        groups[template.intent].append(template)

    train = []
    valid = []
    for intent in INTENT_IDS:
        group = groups[intent]
        if len(group) < 2:
            raise ValueError(f"intent {intent!r} needs at least two templates to be split")
        random.Random(f"split:{seed}:{intent}").shuffle(group)
        n_valid = round(len(group) * valid_fraction)
        n_valid = min(max(n_valid, 1), len(group) - 1)
        valid.extend(group[:n_valid])
        train.extend(group[n_valid:])
    return train, valid


def generate(seed):
    """Return ``(train_rows, valid_rows)`` for ``seed``; rows carry ``FIELDS``."""
    train_templates, valid_templates = split_templates(TEMPLATES, seed)
    train = _rows(train_templates, seed)
    valid = _rows(valid_templates, seed)
    _check_no_repeated_text(train, valid)
    return train, valid


def write_split(path, rows):
    """Write ``rows`` as JSONL with exactly ``text``, ``intent`` and ``template_id``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            missing = [field for field in FIELDS if field not in row]
            if missing:
                raise ValueError(f"row is missing {missing}")
            handle.write(json.dumps({field: row[field] for field in FIELDS}, ensure_ascii=False))
            handle.write("\n")


def write_dataset(out, seed=0):
    """Generate the dataset under ``out`` and return ``(train_rows, valid_rows)``."""
    out = Path(out)
    train, valid = generate(seed)
    write_split(out / "train.jsonl", train)
    write_split(out / "valid.jsonl", valid)
    source = {
        "seed": seed,
        "intents": list(INTENT_IDS),
        "valid_fraction": VALID_FRACTION,
        "train": _summary(train),
        "valid": _summary(valid),
    }
    (out / "source.json").write_text(
        json.dumps(source, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return train, valid


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m hybrid_voice_kit.decision.dataset",
        description="Generate the reproducible pt-BR training set of the decision model.",
    )
    parser.add_argument(
        "--out", required=True, help="output directory, for example data/decision_v0"
    )
    parser.add_argument("--seed", type=int, default=0, help="generation seed")
    args = parser.parse_args(argv)
    train, valid = write_dataset(args.out, seed=args.seed)
    print(f"wrote {len(train)} train rows and {len(valid)} valid rows to {args.out}")


def _rows(templates, seed):
    rows = []
    seen = set()
    for template in templates:
        rng = random.Random(f"text:{seed}:{template.template_id}")
        for text in expand(template, rng):
            key = normalize_ptbr(text)
            if key in seen:
                continue
            seen.add(key)
            rows.append(
                {"text": text, "intent": template.intent, "template_id": template.template_id}
            )
    return rows


def _check_no_repeated_text(train, valid):
    train_keys = {normalize_ptbr(row["text"]) for row in train}
    for row in valid:
        if normalize_ptbr(row["text"]) in train_keys:
            raise ValueError(
                f"template {row['template_id']} repeats a train text: {row['text']!r}"
            )


def _summary(rows):
    counts = {intent: 0 for intent in INTENT_IDS}
    for row in rows:
        counts[row["intent"]] += 1
    counts["total"] = len(rows)
    counts["templates"] = len({row["template_id"] for row in rows})
    return counts


if __name__ == "__main__":
    main()
