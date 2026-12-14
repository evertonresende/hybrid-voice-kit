"""Pure-Python Brazilian Portuguese text normalizer for TTS."""

import re
import unicodedata

_MAX_INT = 999_999_999

_DIGITS = ("zero", "um", "dois", "três", "quatro", "cinco", "seis", "sete", "oito", "nove")
_DIGITS_FEM = ("zero", "uma", "duas", "três", "quatro", "cinco", "seis", "sete", "oito", "nove")
_TEENS = (
    "dez",
    "onze",
    "doze",
    "treze",
    "catorze",
    "quinze",
    "dezesseis",
    "dezessete",
    "dezoito",
    "dezenove",
)
_TENS = (
    "",
    "dez",
    "vinte",
    "trinta",
    "quarenta",
    "cinquenta",
    "sessenta",
    "setenta",
    "oitenta",
    "noventa",
)
_HUNDREDS = (
    "",
    "cento",
    "duzentos",
    "trezentos",
    "quatrocentos",
    "quinhentos",
    "seiscentos",
    "setecentos",
    "oitocentos",
    "novecentos",
)
_HUNDREDS_FEM = (
    "",
    "cento",
    "duzentas",
    "trezentas",
    "quatrocentas",
    "quinhentas",
    "seiscentas",
    "setecentas",
    "oitocentas",
    "novecentas",
)

_ORDINALS_MASC = {
    1: "primeiro",
    2: "segundo",
    3: "terceiro",
    4: "quarto",
    5: "quinto",
    6: "sexto",
    7: "sétimo",
    8: "oitavo",
    9: "nono",
    10: "décimo",
}
_ORDINALS_FEM = {
    1: "primeira",
    2: "segunda",
    3: "terceira",
    4: "quarta",
    5: "quinta",
    6: "sexta",
    7: "sétima",
    8: "oitava",
    9: "nona",
    10: "décima",
}

_ABBREVIATIONS = (
    (re.compile(r"\bSra\.(?=\s|$|[,!?;:])", re.IGNORECASE), "senhora"),
    (re.compile(r"\bSr\.(?=\s|$|[,!?;:])", re.IGNORECASE), "senhor"),
    (re.compile(r"\bDra\.(?=\s|$|[,!?;:])", re.IGNORECASE), "doutora"),
    (re.compile(r"\bDr\.(?=\s|$|[,!?;:])", re.IGNORECASE), "doutor"),
    (re.compile(r"\betc\.(?=\s|$|[,!?;:])", re.IGNORECASE), "etcétera"),
    (re.compile(r"\bkm\b", re.IGNORECASE), "quilômetros"),
    (re.compile(r"\bkg\b", re.IGNORECASE), "quilogramas"),
    (re.compile(r"\bmin\b", re.IGNORECASE), "minutos"),
    (re.compile(r"\bseg\b", re.IGNORECASE), "segundos"),
)

_CURRENCY_RE = re.compile(r"R\$\s*(-?)(\d{1,3}(?:\.\d{3})+|\d+)(?:,(\d{1,2}))?(?!\d)")
_TIME_H_RE = re.compile(r"(?<![A-Za-z0-9])([01]?\d|2[0-3])[hH]([0-5]\d)?(?![A-Za-z0-9])")
_TIME_COLON_RE = re.compile(r"(?<!\d)([01]?\d|2[0-3]):([0-5]\d)(?!\d)")
_PERCENT_RE = re.compile(r"(?<![A-Za-z0-9])(-?(?:\d{1,3}(?:\.\d{3})+|\d+)(?:,\d+)?)\s*%")
_ORDINAL_RE = re.compile(r"\b(10|[1-9])([\u00ba\u00b0\u00aa])\b")
_NUMBER_RE = re.compile(r"(?<![\w.])(-?)(?:(\d{1,3}(?:\.\d{3})+)|(\d+))(?:,(\d+))?(?!\.\d)(?![\w])")


def _under_thousand(number: int, *, feminine: bool = False) -> str:
    """Convert an integer in ``0..999`` to Brazilian Portuguese words."""
    if number == 0:
        return _DIGITS[0]
    if number == 100:
        return "cem"
    digits = _DIGITS_FEM if feminine else _DIGITS
    hundreds_table = _HUNDREDS_FEM if feminine else _HUNDREDS
    parts: list[str] = []
    hundreds, rem = divmod(number, 100)
    if hundreds:
        parts.append(hundreds_table[hundreds])
    if rem:
        if 1 <= rem <= 9:
            parts.append(digits[rem])
        elif 10 <= rem <= 19:
            parts.append(_TEENS[rem - 10])
        else:
            tens, ones = divmod(rem, 10)
            parts.append(_TENS[tens])
            if ones:
                parts.append(digits[ones])
    return " e ".join(parts)


def int_to_words_ptbr(number: int, *, feminine: bool = False) -> str:
    """Convert a non-negative integer up to ``999_999_999`` to pt-BR words."""
    if number < 0 or number > _MAX_INT:
        return digits_to_words_ptbr(str(abs(number)))
    if number < 1000:
        return _under_thousand(number, feminine=feminine)
    millions, below_million = divmod(number, 1_000_000)
    thousands, rest = divmod(below_million, 1000)
    chunks: list[str] = []
    if millions:
        m_word = "um milhão" if millions == 1 else f"{_under_thousand(millions)} milhões"
        chunks.append(m_word)
    if thousands:
        t_word = "mil" if thousands == 1 else f"{_under_thousand(thousands)} mil"
        chunks.append(t_word)
    if rest:
        chunks.append(_under_thousand(rest, feminine=feminine))
    if len(chunks) == 1:
        return chunks[0]
    last_val = rest if rest else thousands * 1000
    needs_conj = (rest != 0 and (rest < 100 or rest % 100 == 0)) or (rest == 0 and bool(millions))
    if len(chunks) == 2 and needs_conj:
        return f"{chunks[0]} e {chunks[1]}"
    if rest and (rest < 100 or rest % 100 == 0) and last_val:
        return f"{' '.join(chunks[:-1])} e {chunks[-1]}"
    return " ".join(chunks)


def digits_to_words_ptbr(digits_str: str) -> str:
    """Read a string of ASCII digits one digit at a time in pt-BR."""
    return " ".join(_DIGITS[int(ch)] for ch in digits_str)


def _parse_int_str(raw: str) -> int:
    return int(raw.replace(".", ""))


def _format_number_words(sign: str, int_raw: str, frac_raw: str | None) -> str:
    prefix = "menos " if sign == "-" else ""
    if len(int_raw) >= 2 and int_raw.startswith("0") and frac_raw is None:
        return prefix + digits_to_words_ptbr(int_raw)
    int_val = _parse_int_str(int_raw)
    if int_val > _MAX_INT:
        int_words = digits_to_words_ptbr(int_raw.replace(".", ""))
    else:
        int_words = int_to_words_ptbr(int_val)
    if frac_raw is None:
        return prefix + int_words
    if frac_raw.startswith("0") or len(frac_raw) > 9:
        frac_words = digits_to_words_ptbr(frac_raw)
    else:
        frac_words = int_to_words_ptbr(int(frac_raw))
    return f"{prefix}{int_words} vírgula {frac_words}"


def _replace_currency(match: re.Match[str]) -> str:
    sign, int_raw, cents_raw = match.group(1), match.group(2), match.group(3)
    prefix = "menos " if sign == "-" else ""
    reais = _parse_int_str(int_raw)
    cents = int(cents_raw.ljust(2, "0")) if cents_raw is not None else 0
    parts: list[str] = []
    if reais or cents == 0:
        reais_words = int_to_words_ptbr(reais)
        if reais == 1:
            parts.append(f"{reais_words} real")
        elif reais >= 1_000_000 and reais % 1_000_000 == 0:
            parts.append(f"{reais_words} de reais")
        else:
            parts.append(f"{reais_words} reais")
    if cents:
        cents_words = int_to_words_ptbr(cents)
        unit = "centavo" if cents == 1 else "centavos"
        parts.append(f"{cents_words} {unit}")
    return prefix + " e ".join(parts)


def _format_time(hour_str: str, minute_str: str | None) -> str:
    hour = int(hour_str)
    hour_word = int_to_words_ptbr(hour, feminine=True)
    hour_unit = "hora" if hour == 1 else "horas"
    if minute_str is None or int(minute_str) == 0:
        return f"{hour_word} {hour_unit}"
    minute = int(minute_str)
    min_word = int_to_words_ptbr(minute)
    min_unit = "minuto" if minute == 1 else "minutos"
    return f"{hour_word} {hour_unit} e {min_word} {min_unit}"


def _replace_percent(match: re.Match[str]) -> str:
    raw = match.group(1)
    sign = "-" if raw.startswith("-") else ""
    body = raw[1:] if sign else raw
    int_raw, _, frac_raw = body.partition(",")
    words = _format_number_words(sign, int_raw, frac_raw if frac_raw else None)
    return f"{words} por cento"


def _replace_ordinal(match: re.Match[str]) -> str:
    value = int(match.group(1))
    table = _ORDINALS_FEM if match.group(2) == "\u00aa" else _ORDINALS_MASC
    return table[value]


def normalize_text_ptbr(text: str) -> str:
    """Normalize Brazilian Portuguese text (NFC, currency, times, numbers, abbrevs)."""
    if not isinstance(text, str):
        raise TypeError(f"text must be str, got {type(text).__name__}")
    out = unicodedata.normalize("NFC", text).replace("\u00a0", " ")
    out = _CURRENCY_RE.sub(_replace_currency, out)
    out = _TIME_H_RE.sub(lambda m: _format_time(m.group(1), m.group(2)), out)
    out = _TIME_COLON_RE.sub(lambda m: _format_time(m.group(1), m.group(2)), out)
    out = _PERCENT_RE.sub(_replace_percent, out)
    out = _ORDINAL_RE.sub(_replace_ordinal, out)
    for pattern, replacement in _ABBREVIATIONS:
        out = pattern.sub(replacement, out)
    out = _NUMBER_RE.sub(
        lambda m: _format_number_words(m.group(1), m.group(2) or m.group(3), m.group(4)),
        out,
    )
    return " ".join(out.split())
