"""Rule-based Brazilian Portuguese G2P targeting the Kokoro v1.0 IPA vocabulary.

Apache-2.0, stdlib-only, with no external lexicons or GPL dependencies. All IPA
strings in source use ASCII ``\\uXXXX`` escapes so no raw Unicode combining
marks appear in tracked source files.
"""

import json
import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from importlib import resources
from types import MappingProxyType

from hybrid_voice_kit.tts.kokoro_vocab import KOKORO_VOCAB_CHARS
from hybrid_voice_kit.tts.ptbr_numbers import normalize_text_ptbr

_ACCENTED_VOWELS = frozenset(
    "\u00e1\u00e0\u00e2\u00e9\u00ea\u00ed\u00f3\u00f4\u00fa"
)
_NASAL_TILDE_VOWELS = frozenset("\u00e3\u00f5")
_ALL_VOWELS = frozenset(
    "aeiou" + "\u00e1\u00e0\u00e2\u00e3\u00e9\u00ea\u00ed\u00f3\u00f4\u00f5\u00fa"
)
_UNACCENTED_STRONG = frozenset("aeo\u00e1\u00e0\u00e2\u00e3\u00e9\u00ea\u00f3\u00f4\u00f5")
_GLIDES = frozenset("iu")
_FRONT_VOWELS = frozenset("ei\u00e9\u00ea\u00edy")
_OPEN_BACK_VOWELS = frozenset("ao\u00e1\u00e0\u00e2\u00e3\u00f3\u00f4\u00f5u\u00fa")
_VOICED_CONSONANTS = frozenset("bdgvzjm\u0292nlr\u027e\u0281\u0272\u028e\u0261")
_INDIVISIBLE_CLUSTERS = frozenset(
    {
        "ch",
        "lh",
        "nh",
        "qu",
        "gu",
        "pr",
        "br",
        "tr",
        "dr",
        "cr",
        "gr",
        "fr",
        "vr",
        "pl",
        "bl",
        "cl",
        "gl",
        "fl",
    }
)
_UNSTRESSED_MONOSYLLABLES = frozenset(
    {
        "o",
        "a",
        "os",
        "as",
        "de",
        "do",
        "da",
        "dos",
        "das",
        "em",
        "no",
        "na",
        "nos",
        "nas",
        "e",
        "ou",
        "ao",
        "aos",
        "por",
        "que",
        "se",
        "me",
        "te",
        "lhe",
        "lhes",
        "mas",
        "nem",
        "num",
        "nuns",
    }
)
_OXYTONE_ENDINGS = (
    "im",
    "ins",
    "um",
    "uns",
    "is",
    "us",
    "i",
    "u",
    "r",
    "l",
    "z",
    "x",
)
_PLAIN_VOWEL_MAP = {
    "\u00e1": "a",
    "\u00e0": "a",
    "\u00e2": "\u0250",
    "\u00e9": "\u025b",
    "\u00ea": "e",
    "\u00ed": "i",
    "\u00f3": "\u0254",
    "\u00f4": "o",
    "\u00fa": "u",
    "a": "a",
    "e": "e",
    "i": "i",
    "o": "o",
    "u": "u",
}
_NASAL_VOWEL_MAP = {
    "a": "\u0250\u0303",
    "\u00e1": "\u0250\u0303",
    "\u00e2": "\u0250\u0303",
    "\u00e3": "\u0250\u0303",
    "e": "e\u0303",
    "\u00e9": "e\u0303",
    "\u00ea": "e\u0303",
    "i": "i\u0303",
    "\u00ed": "i\u0303",
    "o": "o\u0303",
    "\u00f3": "o\u0303",
    "\u00f4": "o\u0303",
    "\u00f5": "o\u0303",
    "u": "u\u0303",
    "\u00fa": "u\u0303",
}
_DIPHTHONG_MAP = {
    "ai": "aj",
    "\u00e1i": "aj",
    "ei": "ej",
    "\u00eai": "ej",
    "\u00e9i": "\u025bj",
    "oi": "oj",
    "\u00f4i": "oj",
    "\u00f3i": "\u0254j",
    "ui": "uj",
    "\u00fai": "uj",
    "au": "aw",
    "\u00e1u": "aw",
    "eu": "ew",
    "\u00eau": "ew",
    "\u00e9u": "\u025bw",
    "iu": "iw",
    "\u00edu": "iw",
    "ou": "o",
}
_PUNCT_TOKENS = frozenset(".,!?;:\u2014\u2026\"()\u201c\u201d")
_TOKEN_RE = re.compile(
    r"[A-Za-z\u00c0-\u00d6\u00d8-\u00f6\u00f8-\u00ff]+(?:-[A-Za-z\u00c0-\u00d6\u00d8-\u00f6\u00f8-\u00ff]+)*"
    r"|[.,!?;:\u2014\u2026\"()\u201c\u201d]"
)
_NO_SPACE_BEFORE = frozenset(".,!?;:\u2026)\u201d")
_NO_SPACE_AFTER = frozenset("(\u201c")


@dataclass(frozen=True)
class _SyllableParts:
    onset: str
    nucleus: str
    coda: str


@lru_cache(maxsize=1)
def _load_exceptions() -> MappingProxyType[str, str]:
    """Load the curated pt-BR exceptions lexicon as an immutable mapping."""
    raw = resources.files(__package__).joinpath("ptbr_exceptions.json").read_text(encoding="utf-8")
    return MappingProxyType(json.loads(raw))


def _is_silent_qu_gu(word: str, pos: int) -> bool:
    return (
        pos >= 1
        and word[pos] == "u"
        and word[pos - 1] in ("q", "g")
        and pos + 1 < len(word)
        and word[pos + 1] in _FRONT_VOWELS
    )


def _find_nuclei(word: str) -> list[tuple[int, int]]:
    """Locate ``(start, end)`` spans of vowel nuclei in a lowercase pt-BR word."""
    nuclei: list[tuple[int, int]] = []
    idx = 0
    length = len(word)
    while idx < length:
        ch = word[idx]
        if ch not in _ALL_VOWELS or _is_silent_qu_gu(word, idx):
            idx += 1
            continue
        end = idx + 1
        if (
            idx >= 1
            and ch == "u"
            and word[idx - 1] in ("q", "g")
            and end < length
            and word[end] in _OPEN_BACK_VOWELS
        ):
            idx += 1
            continue
        if end < length and (word[idx:end + 1] in ("\u00e3o", "\u00e3e", "\u00f5e")):
            end += 1
        elif ch in _UNACCENTED_STRONG and end < length and word[end] in _GLIDES:
            after = word[end + 1:]
            is_hiatus = after.startswith("nh") or (
                len(after) == 1 and after in ("r", "z")
            )
            if not is_hiatus:
                end += 1
        elif ch == "u" and end < length and word[end] == "i":
            after = word[end + 1:]
            if not (len(after) == 1 and after in ("r", "z")):
                end += 1
        nuclei.append((idx, end))
        idx = end
    return nuclei


def syllabify_ptbr(word: str) -> list[str]:
    """Split a Brazilian Portuguese word into phonological syllables."""
    if not isinstance(word, str):
        raise TypeError(f"word must be str, got {type(word).__name__}")
    clean = unicodedata.normalize("NFC", word).strip().lower()
    if not clean:
        return []
    nuclei = _find_nuclei(clean)
    if not nuclei:
        return [clean]
    splits = [0]
    for i in range(len(nuclei) - 1):
        c_start = nuclei[i][1]
        c_end = nuclei[i + 1][0]
        cluster = clean[c_start:c_end]
        if not cluster:
            splits.append(c_end)
        elif len(cluster) == 1:
            splits.append(c_start)
        elif cluster[-2:] in _INDIVISIBLE_CLUSTERS:
            splits.append(c_end - 2)
        else:
            splits.append(c_end - 1)
    splits.append(len(clean))
    return [clean[splits[i]:splits[i + 1]] for i in range(len(splits) - 1)]


def stress_index_ptbr(syllables: list[str]) -> int:
    """Return the 0-based index of the stressed syllable, or ``-1`` for clitics."""
    if not syllables:
        raise ValueError("syllables must not be empty")
    word = "".join(syllables)
    if len(syllables) == 1:
        return -1 if word in _UNSTRESSED_MONOSYLLABLES else 0
    for idx, syl in enumerate(syllables):
        if any(ch in _ACCENTED_VOWELS for ch in syl):
            return idx
    for idx in range(len(syllables) - 1, -1, -1):
        if any(ch in _NASAL_TILDE_VOWELS for ch in syllables[idx]):
            return idx
    if word.endswith(_OXYTONE_ENDINGS):
        return len(syllables) - 1
    return len(syllables) - 2


def _split_syllable(syl: str) -> _SyllableParts:
    nuclei = _find_nuclei(syl)
    if not nuclei:
        return _SyllableParts(onset=syl, nucleus="", coda="")
    start, end = nuclei[0]
    return _SyllableParts(onset=syl[:start], nucleus=syl[start:end], coda=syl[end:])


def _phonemize_digraph(pair: str, next_char: str) -> str | None:
    if pair == "ch":
        return "\u0283"
    if pair == "lh":
        return "\u028e"
    if pair == "nh":
        return "\u0272"
    if pair in ("qu", "gu"):
        base = "k" if pair == "qu" else "\u0261"
        return base if next_char in _FRONT_VOWELS else base + "w"
    return None


def _phonemize_onset(
    onset: str,
    next_char: str,
    *,
    is_word_start: bool,
    prev_syl: str,
    prev_coda: str,
    nucleus_starts_i: bool,
) -> str:
    if not onset:
        return ""
    out: list[str] = []
    idx = 0
    while idx < len(onset):
        digraph = _phonemize_digraph(onset[idx:idx + 2], next_char)
        if digraph is not None:
            out.append(digraph)
            idx += 2
            continue
        ch = onset[idx]
        following = onset[idx + 1] if idx + 1 < len(onset) else next_char
        before_i = (idx == len(onset) - 1) and nucleus_starts_i
        if ch == "\u00e7":
            out.append("s")
        elif ch == "c":
            out.append("s" if following in _FRONT_VOWELS else "k")
        elif ch == "g":
            out.append("\u0292" if following in _FRONT_VOWELS else "\u0261")
        elif ch == "j":
            out.append("\u0292")
        elif ch == "r":
            strong = (is_word_start and idx == 0) or (
                idx == 0 and prev_coda in ("r", "l", "n", "s")
            )
            out.append("\u0281" if strong else "\u027e")
        elif ch == "s":
            voiced_prev = idx == 0 and not is_word_start and prev_coda == ""
            out.append("z" if voiced_prev else "s")
        elif ch == "x":
            is_ex_vowel = idx == 0 and prev_syl in ("e", "\u00ea")
            out.append("z" if is_ex_vowel else "\u0283")
        elif ch == "t":
            out.append("\u02a7" if before_i else "t")
        elif ch == "d":
            out.append("\u02a4" if before_i else "d")
        elif ch == "y":
            out.append("j")
        elif ch in ("b", "f", "k", "l", "m", "n", "p", "q", "v", "w", "z"):
            out.append(ch)
        idx += 1
    return "".join(out)


def _phonemize_nucleus_and_coda(
    parts: _SyllableParts,
    *,
    stressed: bool,
    is_final: bool,
    next_onset: str,
) -> tuple[str, bool]:
    """Return ``(ipa_nucleus_plus_coda, emitted_i_vowel_for_palatalization)``."""
    nuc, coda = parts.nucleus, parts.coda
    if is_final and not stressed and coda == "m" and nuc == "a":
        return "\u0250\u0303w\u0303", False
    if is_final and coda in ("m", "ms", "n", "ns") and nuc in ("e", "\u00e9", "\u00ea"):
        tail = "s" if coda.endswith("s") else ""
        return "e\u0303j\u0303" + tail, False
    if coda in ("m", "n", "ms", "ns"):
        nasal = _NASAL_VOWEL_MAP.get(nuc, _DIPHTHONG_MAP.get(nuc, nuc) + "\u0303")
        tail = "s" if coda.endswith("s") else ""
        return nasal + tail, False

    if nuc == "\u00e3o":
        nuc_ipa, starts_i = "\u0250\u0303w\u0303", False
    elif nuc == "\u00e3e":
        nuc_ipa, starts_i = "\u0250\u0303j\u0303", False
    elif nuc == "\u00f5e":
        nuc_ipa, starts_i = "o\u0303j\u0303", False
    elif nuc in ("\u00e3", "\u00f5"):
        nuc_ipa, starts_i = _NASAL_VOWEL_MAP[nuc], False
    elif nuc in _DIPHTHONG_MAP:
        nuc_ipa, starts_i = _DIPHTHONG_MAP[nuc], False
    elif is_final and not stressed and coda in ("", "s") and nuc in ("a", "e", "o"):
        reduced = {"a": "\u0250", "e": "i", "o": "u"}[nuc]
        nuc_ipa, starts_i = reduced, reduced == "i"
    elif stressed and coda.startswith("l") and nuc in ("e", "o"):
        nuc_ipa, starts_i = ("\u025b" if nuc == "e" else "\u0254"), False
    else:
        nuc_ipa = _PLAIN_VOWEL_MAP.get(nuc, nuc)
        starts_i = nuc_ipa == "i"

    coda_ipa = _phonemize_coda(coda, next_onset=next_onset)
    return nuc_ipa + coda_ipa, starts_i


def _phonemize_coda(coda: str, *, next_onset: str) -> str:
    if not coda:
        return ""
    out: list[str] = []
    for pos, ch in enumerate(coda):
        following = coda[pos + 1] if pos + 1 < len(coda) else (next_onset[:1])
        if ch == "l":
            out.append("w")
        elif ch == "r":
            out.append("\u0281")
        elif ch in ("s", "z"):
            out.append("z" if following and following in _VOICED_CONSONANTS else "s")
        elif ch == "x":
            if next_onset[:1] in ("c", "s", "\u00e7"):
                pass
            elif following:
                out.append("s")
            else:
                out.append("ks")
        elif ch in ("p", "b", "t", "d", "k", "f", "v"):
            out.append(ch)
        elif ch == "c":
            out.append("k")
        elif ch == "g":
            out.append("\u0261")
    return "".join(out)


def _strip_geminate_coda(coda: str, next_onset: str, next_nucleus: str) -> str:
    if not coda or not next_onset:
        return coda
    if coda[-1] == "r" and next_onset.startswith("r"):
        return coda[:-1]
    is_front_c = next_onset == "c" and next_nucleus[:1] in _FRONT_VOWELS
    if coda[-1] == "s" and (next_onset.startswith(("s", "\u00e7")) or is_front_c):
        return coda[:-1]
    return coda


def _phonemize_alpha_word(word: str) -> str:
    exceptions = _load_exceptions()
    if word in exceptions:
        return exceptions[word]
    if word in _UNSTRESSED_MONOSYLLABLES and word in ("de", "te"):
        return "\u02a4i" if word == "de" else "\u02a7i"

    syllables = syllabify_ptbr(word)
    stress_idx = stress_index_ptbr(syllables)
    parsed = [_split_syllable(syl) for syl in syllables]
    out: list[str] = []
    for idx, parts in enumerate(parsed):
        is_final = idx == len(parsed) - 1
        stressed = idx == stress_idx
        next_onset = parsed[idx + 1].onset if not is_final else ""
        next_nucleus = parsed[idx + 1].nucleus if not is_final else ""
        prev_coda = parsed[idx - 1].coda if idx > 0 else ""
        prev_syl = syllables[idx - 1] if idx > 0 else ""
        adj_coda = _strip_geminate_coda(parts.coda, next_onset, next_nucleus)
        adj_parts = _SyllableParts(parts.onset, parts.nucleus, adj_coda)
        nuc_coda_ipa, starts_i = _phonemize_nucleus_and_coda(
            adj_parts,
            stressed=stressed,
            is_final=is_final,
            next_onset=next_onset,
        )
        onset_ipa = _phonemize_onset(
            parts.onset,
            parts.nucleus[:1],
            is_word_start=(idx == 0),
            prev_syl=prev_syl,
            prev_coda=prev_coda,
            nucleus_starts_i=starts_i,
        )
        if stressed:
            out.append("\u02c8")
        out.append(onset_ipa + nuc_coda_ipa)
    return "".join(out)


def phonemize_word_ptbr(word: str) -> str:
    """Convert one Brazilian Portuguese word (optionally hyphenated) to Kokoro IPA."""
    if not isinstance(word, str):
        raise TypeError(f"word must be str, got {type(word).__name__}")
    clean = unicodedata.normalize("NFC", word).strip().lower()
    if not clean:
        return ""
    exceptions = _load_exceptions()
    if clean in exceptions:
        return exceptions[clean]
    if "-" in clean:
        pieces = [phonemize_word_ptbr(part) for part in clean.split("-") if part]
        return " ".join(piece for piece in pieces if piece)
    return _phonemize_alpha_word(clean)


def phonemize_ptbr(text: str) -> str:
    """Normalize and phonemize Brazilian Portuguese text into Kokoro IPA symbols.

    Every character in the returned string is guaranteed to belong to
    :data:`KOKORO_VOCAB_CHARS`.
    """
    normalized = normalize_text_ptbr(text)
    if not normalized:
        return ""
    tokens = _TOKEN_RE.findall(normalized)
    chunks: list[str] = []
    prev_token = ""
    for token in tokens:
        if token in _PUNCT_TOKENS:
            piece = token
            attach_left = token in _NO_SPACE_BEFORE
        else:
            piece = phonemize_word_ptbr(token)
            attach_left = prev_token in _NO_SPACE_AFTER
        if not piece:
            continue
        if chunks and not attach_left:
            chunks.append(" ")
        chunks.append(piece)
        prev_token = token
    result = "".join(chunks)
    return "".join(char for char in result if char in KOKORO_VOCAB_CHARS)
