"""Apache-2.0 Brazilian Portuguese text normalization and G2P for Kokoro TTS."""

from hybrid_voice_kit.tts.g2p_ptbr import (
    phonemize_ptbr,
    phonemize_word_ptbr,
    stress_index_ptbr,
    syllabify_ptbr,
)
from hybrid_voice_kit.tts.kokoro_vocab import (
    KOKORO_VOCAB,
    KOKORO_VOCAB_CHARS,
    encode_phonemes,
    unknown_phonemes,
)
from hybrid_voice_kit.tts.ptbr_numbers import normalize_text_ptbr

__all__ = [
    "KOKORO_VOCAB",
    "KOKORO_VOCAB_CHARS",
    "encode_phonemes",
    "normalize_text_ptbr",
    "phonemize_ptbr",
    "phonemize_word_ptbr",
    "stress_index_ptbr",
    "syllabify_ptbr",
    "unknown_phonemes",
]
