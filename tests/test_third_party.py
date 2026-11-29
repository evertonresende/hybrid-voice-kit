"""The licence table covers every dependency, backend id and audit change (T24, B5).

The table is the one committed in ``THIRD_PARTY.md``. A dependency added to
``pyproject.toml`` (the build requirements included), a backend id added to a
registry, or a missed audit change turns one of these tests red before the row
is written. The checks compare the first column of the expected section, so a
mention in another cell or in running text does not stand in for a row.
"""

import re
import tomllib
from pathlib import Path

from hybrid_voice_kit.bench import stt, tts
from hybrid_voice_kit.decision import train

ROOT = Path(__file__).resolve().parents[1]
THIRD_PARTY = ROOT / "THIRD_PARTY.md"
PYPROJECT = ROOT / "pyproject.toml"

RUNTIMES = "Runtimes and phonemizers"
MODELS = "Models, voices and datasets"
BACKEND_IDS = "Backend ids"

ALIASES = {"torch": "pytorch"}
"""Distribution names whose row key is not the distribution name itself."""

GPL_ROWS = ("piper-tts", "espeak-ng", "phonemizer", "espeakng-loader")
"""The rows whose licence is copyleft (owner, 2026-11-28)."""


def _normalise(text):
    """Lowercase and drop every character that is not a letter or a digit."""
    return re.sub(r"[^a-z0-9]+", "", text.lower())


def _sections():
    """Return the Markdown tables of ``THIRD_PARTY.md`` as ``{heading: rows}``."""
    sections = {}
    heading = None
    for line in THIRD_PARTY.read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            heading = line[3:].strip()
            sections[heading] = []
        elif heading is not None and line.startswith("|"):
            sections[heading].append(
                [cell.strip() for cell in line.strip().strip("|").split("|")]
            )
    return sections


def _rows(sections, heading):
    """Return the data rows of one section, without its header and separator."""
    rows = sections.get(heading, [])
    return [row for row in rows[2:] if any(cell.strip("-: ") for cell in row)]


def _keys(sections, heading):
    """Return the normalised first column of one section's data rows."""
    return {_normalise(row[0]) for row in _rows(sections, heading)}


def _package_name(requirement):
    """Return the distribution name of a PEP 508 requirement string."""
    return re.split(r"[<>=!~;\[\s]", requirement, maxsplit=1)[0]


def _requirements():
    """Return every requirement of ``pyproject.toml``, the build ones included."""
    data = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))
    names = list(data["build-system"]["requires"])
    names.extend(data["project"]["dependencies"])
    for extra in data["project"]["optional-dependencies"].values():
        names.extend(extra)
    return names


def _backend_ids():
    """Return every backend id of the registries."""
    return sorted({*stt.BACKENDS, *tts.VOICES, *train.BACKBONES})


def test_every_pyproject_requirement_has_a_row():
    sections = _sections()
    keys = _keys(sections, RUNTIMES) | _keys(sections, MODELS)
    missing = []
    for requirement in _requirements():
        name = _package_name(requirement)
        key = _normalise(name)
        if ALIASES.get(key, key) not in keys:
            missing.append(name)
    assert missing == []


def test_every_backend_id_has_a_row():
    keys = _keys(_sections(), BACKEND_IDS)
    missing = [
        backend_id for backend_id in _backend_ids() if _normalise(backend_id) not in keys
    ]
    assert missing == []


def test_openwakeword_and_tflite_are_runtimes():
    sections = _sections()
    runtime_keys = _keys(sections, RUNTIMES)
    model_keys = _keys(sections, MODELS)
    for name in ("openWakeWord", "TFLite Runtime"):
        assert _normalise(name) in runtime_keys
        assert _normalise(name) not in model_keys


def test_onnx_runtime_names_every_user():
    sections = _sections()
    rows = {
        row[0]: row for row in _rows(sections, RUNTIMES)
    }
    used_for = rows["ONNX Runtime"][1]
    for user in (
        "sherpa-onnx",
        "parakeet-v3-int8",
        "whisper-small-int8",
        "kokoro-onnx",
        "Piper",
        "Silero VAD",
        "openWakeWord",
    ):
        assert user in used_for
    assert "`wake` extra" in used_for


def test_gpl_rows_serve_the_measurement_only():
    sections = _sections()
    rows = {
        row[0]: row for row in _rows(sections, RUNTIMES)
    }
    for name in GPL_ROWS:
        commercial = rows[name][3]
        lowered = commercial.lower()
        assert "⚠️" in commercial
        assert "measurement" in lowered
        assert "t09" in lowered
        assert "t23" in lowered
        assert "never shipped" in lowered
