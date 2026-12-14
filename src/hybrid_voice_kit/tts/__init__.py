"""Apache-2.0 Brazilian Portuguese text normalization, G2P, and direct ONNX TTS."""

from hybrid_voice_kit.tts.g2p_ptbr import (
    phonemize_ptbr,
    phonemize_word_ptbr,
    stress_index_ptbr,
    syllabify_ptbr,
)
from hybrid_voice_kit.tts.kokoro_direct import (
    KOKORO_SAMPLE_RATE,
    MAX_PHONEME_LENGTH,
    KokoroDirectSynthesizer,
    load_kokoro_direct,
    split_phoneme_batches,
)
from hybrid_voice_kit.tts.kokoro_vocab import (
    KOKORO_VOCAB,
    KOKORO_VOCAB_CHARS,
    encode_phonemes,
    unknown_phonemes,
)
from hybrid_voice_kit.tts.piper_direct import (
    PIPER_BOS,
    PIPER_EOS,
    PIPER_PAD,
    PiperDirectSynthesizer,
    load_piper_direct,
    map_kokoro_to_piper_phonemes,
    phonemes_to_piper_ids,
)
from hybrid_voice_kit.tts.ptbr_numbers import normalize_text_ptbr

__all__ = [
    "KOKORO_SAMPLE_RATE",
    "KOKORO_VOCAB",
    "KOKORO_VOCAB_CHARS",
    "MAX_PHONEME_LENGTH",
    "PIPER_BOS",
    "PIPER_EOS",
    "PIPER_PAD",
    "KokoroDirectSynthesizer",
    "PiperDirectSynthesizer",
    "encode_phonemes",
    "load_kokoro_direct",
    "load_piper_direct",
    "map_kokoro_to_piper_phonemes",
    "normalize_text_ptbr",
    "phonemes_to_piper_ids",
    "phonemize_ptbr",
    "phonemize_word_ptbr",
    "split_phoneme_batches",
    "stress_index_ptbr",
    "syllabify_ptbr",
    "unknown_phonemes",
]
