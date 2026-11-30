"""The licence table covers every source inside the T24 boundary (B5).

The boundary is "Round 3 of T24" in ``docs/PLAN.md``. The table is the one
committed in ``THIRD_PARTY.md``, and the installed set is the committed manifest
``benchmarks/results/installed.json``. A requirement, a backend id, a pinned
download, a CI action or an installed distribution with no row, a row whose
version or declared licence differs from the manifest, or a loosened GPL
restriction turns one of these tests red. Names are compared exactly.
"""

import json
import re
import tomllib
from pathlib import Path

from hybrid_voice_kit.bench import fleurs, stt, tts
from hybrid_voice_kit.decision import train

ROOT = Path(__file__).resolve().parents[1]
THIRD_PARTY = ROOT / "THIRD_PARTY.md"
PYPROJECT = ROOT / "pyproject.toml"
RESULTS = ROOT / "benchmarks" / "results"
MANIFEST = RESULTS / "installed.json"
COLAB = ROOT / "colab"
WORKFLOWS = ROOT / ".github" / "workflows"

BACKEND_IDS = "Backend ids"
MODELS = "Models, voices and datasets"
RUNTIMES = "Runtimes and phonemizers"
INSTALLED = "Installed dependencies"
CI = "CI actions"
DISTRIBUTION_SECTIONS = (MODELS, RUNTIMES, INSTALLED)

ALIASES = {
    "av": "PyAV",
    "onnxruntime": "ONNX Runtime",
    "silero-vad": "Silero VAD",
    "torch": "PyTorch",
}
"""Distributions whose row is named after the project, not the distribution."""

UNRECORDED_EXTRAS = ("wake",)
"""Extras that no recorded run installed (D2); only their direct requirements count."""

RECORDS = ("local-dev", "t23b")

GPL_ROWS = ("piper-tts", "espeak-ng", "phonemizer", "espeakng-loader")
"""The rows whose licence is copyleft (owner, 2026-11-28)."""

GPL_RESTRICTION = (
    "measurement runs only (the T09 benchmark and the T23 measurement), never shipped"
)


def _distribution(name):
    """Return the PEP 503 normal form of a distribution name."""
    return re.sub(r"[-_.]+", "-", name).lower()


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


def _key(row):
    """Return the first cell of a row without its backticks."""
    return row[0].strip("`")


def _distribution_rows():
    """Return ``{key: row}`` over the sections whose rows are distributions."""
    sections = _sections()
    return {
        _key(row): row for heading in DISTRIBUTION_SECTIONS for row in _rows(sections, heading)
    }


def _row_for(name, rows):
    """Return the row of a distribution, or ``None`` when it has none."""
    alias = ALIASES.get(_distribution(name))
    if alias is not None:
        return rows.get(alias)
    matches = [row for key, row in rows.items() if _distribution(key) == _distribution(name)]
    return matches[0] if matches else None


def _package_name(requirement):
    """Return the distribution name of a PEP 508 requirement string."""
    return re.split(r"[<>=!~;\[\s]", requirement, maxsplit=1)[0]


def _pin(requirement):
    """Return the version of an ``name==version`` requirement, or ``None``."""
    match = re.fullmatch(r"[A-Za-z0-9._-]+==([0-9][0-9.]*)", requirement.strip())
    return match.group(1) if match else None


def _requirements(*, recorded_only=False):
    """Return every requirement of ``pyproject.toml``, the build ones included."""
    data = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))
    names = list(data["build-system"]["requires"])
    names.extend(data["project"]["dependencies"])
    for extra, requirements in data["project"]["optional-dependencies"].items():
        if not (recorded_only and extra in UNRECORDED_EXTRAS):
            names.extend(requirements)
    return names


def _manifest():
    """Return the distributions of the committed manifest."""
    return json.loads(MANIFEST.read_text(encoding="utf-8"))["distributions"]


def _versions(cell):
    """Return every dotted version written in a cell, each as a whole token."""
    return re.findall(r"\d+(?:\.\d+)+", cell)


def _holds(cell, text):
    """Return whether ``text`` is in ``cell`` and not part of a longer token."""
    return re.search(r"(?<![\w-])" + re.escape(text) + r"(?![\w-])", cell) is not None


def _backend_ids():
    """Return every backend id of the registries."""
    return sorted({*stt.BACKENDS, *tts.VOICES, *train.BACKBONES})


def _pinned_downloads():
    """Return the ``(repo, revision or tag)`` pairs that the scripts and registries pin."""
    pins = {(fleurs.DATASET_REPO, fleurs.DATASET_REVISION)}
    pins.update((b["model_id"], b["revision"]) for b in train.BACKBONES.values())
    for script in sorted(COLAB.glob("*.sh")):
        text = script.read_text(encoding="utf-8")
        repos = dict(re.findall(r'^([A-Z0-9_]+)_REPO="([^"]+)"$', text, re.MULTILINE))
        revisions = dict(re.findall(r'^([A-Z0-9_]+)_REV="([0-9a-f]{40})"$', text, re.MULTILINE))
        assert repos.keys() == revisions.keys(), script.name
        pins.update((repos[name], revisions[name]) for name in repos)
        releases = re.findall(r'^KOKORO_RELEASE="([^"]+)"$', text, re.MULTILINE)
        sources = set(re.findall(r"https://github\.com/([^/]+/[^/]+)/releases/download/", text))
        pins.update((source, tag) for source in sources for tag in releases)
    return sorted(pins)


def test_every_pyproject_requirement_has_a_row():
    rows = _distribution_rows()
    missing = [
        _package_name(requirement)
        for requirement in _requirements()
        if _row_for(_package_name(requirement), rows) is None
    ]
    assert missing == []


def test_every_backend_id_has_a_row():
    keys = {_key(row) for row in _rows(_sections(), BACKEND_IDS)}
    missing = [backend_id for backend_id in _backend_ids() if backend_id not in keys]
    assert missing == []


def test_openwakeword_and_tflite_are_runtimes():
    sections = _sections()
    runtime_keys = {_key(row) for row in _rows(sections, RUNTIMES)}
    model_keys = {_key(row) for row in _rows(sections, MODELS)}
    for name in ("openWakeWord", "TFLite Runtime"):
        assert name in runtime_keys
        assert name not in model_keys


def test_onnx_runtime_names_every_user():
    rows = {_key(row): row for row in _rows(_sections(), RUNTIMES)}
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
    rows = {_key(row): row for row in _rows(_sections(), RUNTIMES)}
    for name in GPL_ROWS:
        commercial = rows[name][3]
        assert commercial.startswith("⚠️ copyleft")
        assert commercial.endswith(GPL_RESTRICTION)


def test_the_manifest_is_well_formed():
    entries = _manifest()
    assert entries == sorted(entries, key=lambda entry: (entry["name"], entry["record"]))
    assert len({(entry["name"], entry["record"]) for entry in entries}) == len(entries)
    for entry in entries:
        assert entry["name"] == _distribution(entry["name"])
        assert re.fullmatch(r"\d+(?:\.\d+)+", entry["version"])
        assert entry["record"] in RECORDS


def test_the_manifest_holds_every_recorded_requirement():
    recorded = {(entry["name"], entry["version"]) for entry in _manifest()}
    names = {name for name, _version in recorded}
    problems = []
    for requirement in _requirements(recorded_only=True):
        name = _distribution(_package_name(requirement))
        pin = _pin(requirement)
        if name not in names:
            problems.append(f"{name}: not in the manifest")
        elif pin is not None and (name, pin) not in recorded:
            problems.append(f"{name}: the pin {pin} is not the recorded version")
    assert problems == []


def test_every_installed_distribution_has_its_row_version_and_licence():
    rows = _distribution_rows()
    problems = []
    for entry in _manifest():
        row = _row_for(entry["name"], rows)
        if row is None:
            problems.append(f"{entry['name']}: no row")
            continue
        if entry["version"] not in _versions(row[5]):
            problems.append(f"{entry['name']}: {entry['version']} not in {row[5]!r}")
        if entry["declared"] is not None and not _holds(row[2], entry["declared"]):
            problems.append(f"{entry['name']}: {entry['declared']!r} not in {row[2]!r}")
    assert problems == []


def test_every_run_record_package_is_in_the_manifest():
    recorded = {(entry["name"], entry["version"]) for entry in _manifest()}
    missing = []
    for path in sorted(RESULTS.glob("*.json")):
        if path == MANIFEST:
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        for record in (data.get("run"), data.get("score_run")):
            for name, version in ((record or {}).get("packages") or {}).items():
                if (_distribution(name), version) not in recorded:
                    missing.append(f"{path.name}: {name}=={version}")
    assert missing == []


def test_every_pinned_download_has_a_model_row():
    rows = _rows(_sections(), MODELS)
    missing = [
        f"{repo}@{revision}"
        for repo, revision in _pinned_downloads()
        if not any(repo in row[4] and revision in row[5] for row in rows)
    ]
    assert missing == []


def test_every_ci_action_has_a_row():
    rows = {_key(row): row for row in _rows(_sections(), CI)}
    missing = []
    for workflow in sorted(WORKFLOWS.glob("*.yml")):
        text = workflow.read_text(encoding="utf-8")
        for action, ref in re.findall(r"^\s*-?\s*uses:\s*([\w.-]+/[\w.-]+)@(\S+)\s*$", text, re.MULTILINE):
            row = rows.get(action)
            if row is None or f"`{ref}`" not in row[5]:
                missing.append(f"{action}@{ref}")
    assert missing == []
