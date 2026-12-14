"""Tests for the Apache-2.0 rule-based Brazilian Portuguese G2P (R2-B1)."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from hybrid_voice_kit.tts import (
    KOKORO_VOCAB,
    KOKORO_VOCAB_CHARS,
    encode_phonemes,
    normalize_text_ptbr,
    phonemize_ptbr,
    phonemize_word_ptbr,
    stress_index_ptbr,
    syllabify_ptbr,
    unknown_phonemes,
)

HEAVY_MODULES = (
    "ctranslate2",
    "datasets",
    "espeakng_loader",
    "faster_whisper",
    "kokoro_onnx",
    "librosa",
    "onnxruntime",
    "openwakeword",
    "pandas",
    "phonemizer",
    "piper",
    "pyarrow",
    "pymicro_wakeword",
    "sherpa_onnx",
    "silero_vad",
    "soundfile",
    "torch",
    "transformers",
)

EXCEPTIONS_PATH = (
    Path(__file__).resolve().parents[1]
    / "src"
    / "hybrid_voice_kit"
    / "tts"
    / "ptbr_exceptions.json"
)


def test_importing_tts_modules_loads_no_heavy_libraries():
    script = (
        "import sys; "
        "import hybrid_voice_kit.tts; "
        "import hybrid_voice_kit.tts.g2p_ptbr; "
        f"loaded = sorted(m for m in {HEAVY_MODULES!r} if m in sys.modules); "
        "assert loaded == [], f'loaded heavy modules: {loaded}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_kokoro_vocab_matches_pinned_size_and_ipa_g():
    assert len(KOKORO_VOCAB) == 114
    assert len(KOKORO_VOCAB_CHARS) == 114
    assert "g" not in KOKORO_VOCAB
    assert "\u0261" in KOKORO_VOCAB
    assert encode_phonemes("\u02c8\u0261atu") == [156, 92, 43, 62, 63]


def test_encode_phonemes_rejects_unsupported_symbols_when_strict():
    assert unknown_phonemes("gato") == {"g"}
    with pytest.raises(ValueError, match="unsupported phoneme"):
        encode_phonemes("gato")
    assert encode_phonemes("gato", strict=False) == [43, 62, 57]


def test_exceptions_lexicon_is_valid_and_within_kokoro_vocab():
    data = json.loads(EXCEPTIONS_PATH.read_text(encoding="utf-8"))
    assert len(data) >= 70
    for word, ipa in data.items():
        assert isinstance(word, str) and word == word.lower() and word.strip() == word
        assert isinstance(ipa, str) and ipa
        assert "g" not in ipa, f"ASCII g in exception {word!r}: {ipa!r}"
        assert unknown_phonemes(ipa) == set(), f"bad symbol in {word!r}: {ipa!r}"


@pytest.mark.parametrize(
    ("word", "expected"),
    [
        ("casa", ["ca", "sa"]),
        ("carro", ["car", "ro"]),
        ("massa", ["mas", "sa"]),
        ("chave", ["cha", "ve"]),
        ("filho", ["fi", "lho"]),
        ("sonho", ["so", "nho"]),
        ("queijo", ["quei", "jo"]),
        ("guerra", ["guer", "ra"]),
        ("prato", ["pra", "to"]),
        ("transporte", ["trans", "por", "te"]),
        ("saúde", ["sa", "\u00fa", "de"]),
        ("país", ["pa", "\u00eds"]),
        ("tia", ["ti", "a"]),
        ("caixa", ["cai", "xa"]),
    ],
)
def test_syllabify_ptbr_respects_digraphs_clusters_and_hiatus(word, expected):
    assert syllabify_ptbr(word) == expected


@pytest.mark.parametrize(
    ("word", "expected_idx"),
    [
        ("café", 1),
        ("lâmpada", 0),
        ("árvore", 0),
        ("papel", 1),
        ("casa", 0),
        ("coração", 2),
        ("falam", 0),
        ("o", -1),
        ("de", -1),
        ("que", -1),
    ],
)
def test_stress_index_ptbr(word, expected_idx):
    assert stress_index_ptbr(syllabify_ptbr(word)) == expected_idx


def test_syllabify_and_stress_edge_errors():
    assert syllabify_ptbr("") == []
    assert syllabify_ptbr("   ") == []
    with pytest.raises(ValueError, match="empty"):
        stress_index_ptbr([])


@pytest.mark.parametrize(
    ("word", "expected"),
    [
        ("tia", "\u02c8\u02a7i\u0250"),
        ("dia", "\u02c8\u02a4i\u0250"),
        ("noite", "\u02c8noj\u02a7i"),
        ("cidade", "si\u02c8da\u02a4i"),
        ("tarde", "\u02c8ta\u0281\u02a4i"),
        ("dente", "\u02c8de\u0303\u02a7i"),
        ("brasil", "b\u027ea\u02c8ziw"),
        ("sol", "\u02c8s\u0254w"),
        ("alto", "\u02c8awtu"),
        ("papel", "pa\u02c8p\u025bw"),
        ("caro", "\u02c8ka\u027eu"),
        ("carro", "\u02c8ka\u0281u"),
        ("rato", "\u02c8\u0281atu"),
        ("honra", "\u02c8o\u0303\u0281\u0250"),
        ("casa", "\u02c8kaz\u0250"),
        ("massa", "\u02c8mas\u0250"),
        ("nascer", "na\u02c8se\u0281"),
        ("exce\u00e7\u00e3o", "ese\u02c8s\u0250\u0303w\u0303"),
        ("feliz", "fe\u02c8lis"),
        ("aço", "\u02c8asu"),
        ("mesmo", "\u02c8mezmu"),
        ("chave", "\u02c8\u0283avi"),
        ("xícara", "\u02c8\u0283ika\u027e\u0250"),
        ("exame", "e\u02c8z\u0250\u0303mi"),
        ("exagero", "eza\u02c8\u0292e\u027eu"),
        ("texto", "\u02c8testu"),
        ("extra", "\u02c8\u025bst\u027e\u0250"),
        ("táxi", "\u02c8taksi"),
        ("próximo", "\u02c8p\u027e\u0254simu"),
        ("filho", "\u02c8fi\u028eu"),
        ("sonho", "\u02c8so\u0272u"),
        ("queijo", "\u02c8kej\u0292u"),
        ("guerra", "\u02c8\u0261\u025b\u0281\u0250"),
        ("gato", "\u02c8\u0261atu"),
        ("não", "\u02c8n\u0250\u0303w\u0303"),
        ("coração", "ko\u027ea\u02c8s\u0250\u0303w\u0303"),
        ("também", "t\u0250\u0303\u02c8be\u0303j\u0303"),
        ("falam", "\u02c8fal\u0250\u0303w\u0303"),
        ("põe", "\u02c8po\u0303j\u0303"),
        ("dorme", "\u02c8do\u0281mi"),
        ("café", "ka\u02c8f\u025b"),
        ("lâmpada", "\u02c8l\u0250\u0303pad\u0250"),
        ("árvore", "\u02c8a\u0281vo\u027ei"),
        ("o", "u"),
        ("de", "\u02a4i"),
        ("que", "ki"),
        ("guarda-chuva", "\u02c8\u0261wa\u0281d\u0250 \u02c8\u0283uv\u0250"),
    ],
)
def test_phonemize_word_ptbr_phonology(word, expected):
    ipa = phonemize_word_ptbr(word)
    assert ipa == expected
    assert "g" not in ipa
    assert unknown_phonemes(ipa) == set()


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("R$ 12,50", "doze reais e cinquenta centavos"),
        ("R$ 1,00", "um real"),
        ("R$ 0,50", "cinquenta centavos"),
        ("R$ 5", "cinco reais"),
        ("25%", "vinte e cinco por cento"),
        ("3,5%", "três vírgula cinco por cento"),
        ("14h30", "catorze horas e trinta minutos"),
        ("8h", "oito horas"),
        ("1h", "uma hora"),
        ("09:15", "nove horas e quinze minutos"),
        ("08:00", "oito horas"),
        ("1\u00ba lugar", "primeiro lugar"),
        ("2\u00aa fila", "segunda fila"),
        ("3,14", "três vírgula catorze"),
        ("3,05", "três vírgula zero cinco"),
        ("-5", "menos cinco"),
        ("0", "zero"),
        ("100", "cem"),
        ("101", "cento e um"),
        ("1.200", "mil e duzentos"),
        ("2026", "dois mil e vinte e seis"),
        ("1000000", "um milhão"),
        ("0421", "zero quatro dois um"),
        ("Dr. Paulo, 5 km em 10 min", "doutor Paulo, cinco quilômetros em dez minutos"),
        ("Sra. Ana etc.", "senhora Ana etcétera"),
    ],
)
def test_normalize_text_ptbr(raw, expected):
    assert normalize_text_ptbr(raw) == expected


@pytest.mark.parametrize(
    "sentence",
    [
        "Olá, mundo! Tudo bem?",
        "Coloca um timer de 5 min.",
        "Qual é a previsão do tempo hoje?",
        "O pedido número 0421 custou R$ 12,50 às 14h30.",
        "Tocar MPB ou rock no wi-fi às 09:15 com 25% de volume.",
        "Água, café, coração, táxi, próximo exame e guerra.",
        "Em 1\u00ba lugar, precisamos de 1.200 itens até 2026!",
    ],
)
def test_phonemize_ptbr_emits_only_kokoro_vocab_and_encodes(sentence):
    phonemes = phonemize_ptbr(sentence)
    assert phonemes
    assert "g" not in phonemes
    assert unknown_phonemes(phonemes) == set()
    ids = encode_phonemes(phonemes)
    assert len(ids) == len(phonemes)
    assert phonemize_ptbr(sentence) == phonemes


def test_phonemize_ptbr_handles_nfd_edges_punctuation_and_invalid_types():
    assert phonemize_ptbr("") == ""
    assert phonemize_ptbr("   \t\n  ") == ""
    assert phonemize_ptbr("---") == ""
    assert phonemize_ptbr("...,!?") == "...,!?"
    assert phonemize_ptbr("Olá 😀 🌍 €!") == "o\u02c8la!"
    assert phonemize_ptbr("na\u0303o caf\u0065\u0301") == phonemize_ptbr("não café")
    for bad in (None, 123, b"ola"):
        with pytest.raises(TypeError):
            phonemize_ptbr(bad)
        with pytest.raises(TypeError):
            normalize_text_ptbr(bad)
        with pytest.raises(TypeError):
            phonemize_word_ptbr(bad)
        with pytest.raises(TypeError):
            encode_phonemes(bad)
