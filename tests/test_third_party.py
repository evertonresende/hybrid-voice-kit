"""The licence table covers every dependency, backend id and audit change (T24, B5).

The table is the one committed in ``THIRD_PARTY.md``. A dependency added to
``pyproject.toml``, a backend id added to a registry, or a missed audit change
turns one of these tests red before the row is written.
"""

import re
import tomllib
from pathlib import Path

from hybrid_voice_kit.bench import stt, tts
from hybrid_voice_kit.decision import train

ROOT = Path(__file__).resolve().parents[1]
THIRD_PARTY = ROOT / "THIRD_PARTY.md"
PYPROJECT = ROOT / "pyproject.toml"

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


def _package_name(requirement):
    """Return the distribution name of a PEP 508 requirement string."""
    return re.split(r"[<>=!~;\[\s]", requirement, maxsplit=1)[0]


def _dependencies():
    """Return every dependency of ``pyproject.toml``, the extras included."""
    data = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))
    names = list(data["project"]["dependencies"])
    for extra in data["project"]["optional-dependencies"].values():
        names.extend(extra)
    return names


def _backend_ids():
    """Return every backend id of the registries."""
    return sorted({*stt.BACKENDS, *tts.VOICES, *train.BACKBONES})


def test_every_pyproject_dependency_has_a_row():
    text = _normalise(THIRD_PARTY.read_text(encoding="utf-8"))
    missing = [
        _package_name(requirement)
        for requirement in _dependencies()
        if _normalise(_package_name(requirement)) not in text
    ]
    assert missing == []


def test_every_backend_id_has_a_row():
    text = THIRD_PARTY.read_text(encoding="utf-8").lower()
    missing = [backend_id for backend_id in _backend_ids() if backend_id not in text]
    assert missing == []


def test_openwakeword_and_tflite_are_runtimes():
    sections = _sections()
    runtimes = " ".join(
        " ".join(row) for row in _rows(sections, "Runtimes and phonemizers")
    )
    models = " ".join(
        " ".join(row) for row in _rows(sections, "Models, voices and datasets")
    )
    assert "openWakeWord" in runtimes
    assert "TFLite Runtime" in runtimes
    assert "openWakeWord" not in models
    assert "TFLite Runtime" not in models


def test_onnx_runtime_names_every_user():
    sections = _sections()
    rows = {
        row[0]: row for row in _rows(sections, "Runtimes and phonemizers")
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
        row[0]: row for row in _rows(sections, "Runtimes and phonemizers")
    }
    for name in GPL_ROWS:
        commercial = rows[name][3]
        assert "⚠️" in commercial
        assert "measurement" in commercial.lower()
        assert "T23" in commercial
        assert "never shipped" in commercial.lower()
