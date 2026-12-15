"""The licence table covers every source inside the T24 boundary (B5).

The boundary is "Round 3 of T24" in ``docs/PLAN.md``, with I1 as "Round 9 of
T24" redraws it; what each test reads and compares is R4-1 of "Round 4 of T24"
there, and what the tests must catch is R5-0 of "Round 5 of T24". The table is
the one committed in ``THIRD_PARTY.md``; the installed set is the committed
manifest ``benchmarks/results/installed.json`` and the environment that runs
the suite.

Two rules hold for every test:

- An input is read whole, or the test fails. Each reader finds what it reads by
  a token, and a token in a form that the reader does not accept fails, never
  skipped: a ``|`` in ``THIRD_PARTY.md``; the word ``uses`` in a workflow; a
  ``*_REPO``, ``*_REV`` or ``*_RELEASE`` word, a URL or a download call in a
  Colab script. JSON and TOML are parsed whole, a repeated JSON key fails, and
  every value that a test iterates must have the type it expects.
- A value is compared whole, with ``==``: a cell against its approved text, a
  version against the first token of a statement, a licence against the whole
  cell or a whole backticked span, a link against its host and repository, and
  the folder of a downloaded file against the folder that a link points into.
"""

import json
import re
import sys
import tomllib
from importlib import metadata
from pathlib import Path
from urllib.parse import urlsplit

from hybrid_voice_kit.bench import fleurs, stt, tts
from hybrid_voice_kit.decision import train

ROOT = Path(__file__).resolve().parents[1]
THIRD_PARTY = ROOT / "THIRD_PARTY.md"
PYPROJECT = ROOT / "pyproject.toml"
RESULTS = ROOT / "benchmarks" / "results"
MANIFEST = RESULTS / "installed.json"
COLAB = ROOT / "colab"
WORKFLOWS = ROOT / ".github" / "workflows"
ENVIRONMENT = sys.path
"""Where ``importlib.metadata`` finds the distributions of the environment that runs the suite."""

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

UNRECORDED_EXTRAS = ("wake-commercial",)
"""Extras awaiting their first Colab run before entering ``installed.json``.

``wake`` entered ``installed.json`` in T32b; ``wake-commercial`` (R2-A1) awaits
its first Colab install in R2-A3b. Its pinned distribution must still have a
row in ``THIRD_PARTY.md`` stating its ``==`` version.
"""

RECORDS = ("local-dev", "t23b", "t32b")
LOCAL_DEV_LABEL = "(local `.venv`)"
"""The label that follows a version the ``local-dev`` record observed."""

FIELDS = {"name", "version", "record", "wheel", "declared"}
"""The fields of a manifest entry, all of them required."""

GPL_RESTRICTION = (
    "measurement runs only (the T09 benchmark and the T23 measurement), never shipped"
)
GPL_CELLS = {
    "piper-tts": f"⚠️ copyleft; {GPL_RESTRICTION}",
    "espeak-ng": f"⚠️ copyleft; {GPL_RESTRICTION}",
    "phonemizer": f"⚠️ copyleft; {GPL_RESTRICTION}",
    "espeakng-loader": f"⚠️ copyleft via the bundled espeak-ng; {GPL_RESTRICTION}",
}
"""The whole *Commercial use* cell of each copyleft row (owner, 2026-11-28)."""

ONNX_RUNTIME_USERS = (
    "sherpa-onnx (`parakeet-v3-int8`, `whisper-small-int8`), kokoro-onnx, Piper, "
    "Silero VAD, the openWakeWord ONNX path of the `wake` extra, and the direct "
    "ONNX TTS voices of the `tts-commercial` extra"
)
"""The whole *Used for* cell of the ONNX Runtime row."""

TABLE_ROW = re.compile(r"\|(.*)\|")
ASSIGNMENT = re.compile(r'(\w+_(?:REPO|REV|RELEASE))="([^"\s$`\\]+)"')
PIN_NAME = re.compile(r"\b\w+_(REPO|REV|RELEASE)\b")
PIN_VALUE = {"REPO": r"[\w.-]+/[\w.-]+", "REV": r"[0-9a-f]{40}", "RELEASE": r"[\w.-]+"}
URL = re.compile(r"""[^\s"']*(?:://|(?i:github\.com|huggingface\.co))[^\s"']*""")
HF_URL = "https://huggingface.co/$repo/resolve/$revision/$path"
"""The URL of ``download_hf``, accepted only inside that function and once per script."""
FUNCTION = re.compile(r"([\w-]+)\(\) \{")
RELEASE_URL = re.compile(
    r"https://github\.com/([\w.-]+/[\w.-]+)/releases/download/\$(\w+_RELEASE)/([\w.-]+)"
)
DOWNLOADER = re.compile(
    r"\b(?:download_hf|snapshot_download|hf_hub_download|from_pretrained|huggingface-cli)\b"
    r"|\bhf\s+download\b"
)
DOWNLOAD_CALL = re.compile(
    r"""download_hf\(\) \{$|download_hf "\$(\w+)_REPO" "\$\1_REV"(?=\s|$)"""
    r"""|(?<=import )snapshot_download(?=;)"""
    r"""|snapshot_download\(repo_id='\$(\w+)_REPO', revision='\$\2_REV'\)"""
)
DOWNLOAD_PATH = re.compile(r' "((?:(?:[\w.-]+|\$short)/)*)(?:[\w.-]|\$\w+)+"(?=\s|$)')
"""The path argument of a ``download_hf`` call: folders, each a name or ``$short``, then a file."""
USES_WORD = re.compile(r"(?<![\w-])uses(?![\w-])", re.IGNORECASE)
USES_STEP = re.compile(
    r"""\s*-\s+uses:\s+(?:"([^"\s]+)"|'([^'\s]+)'|([^\s"'#]\S*))(?:\s+#.*)?"""
)
ACTION = re.compile(r"([\w.-]+/[\w.-]+)@([\w.-]+)")
WHEEL = re.compile(
    r"([A-Za-z0-9_.]+)-([A-Za-z0-9_.!+]+)(?:-\d[A-Za-z0-9_]*)?"
    r"(?:-[A-Za-z0-9_]+(?:\.[A-Za-z0-9_]+)*){3}\.whl"
)
"""A wheel file name: distribution, version, optional build tag, then the three tags.

Every part is made of the characters the wheel spec allows, so a path separator,
a space or any other character fails, and each tag is one or more non-empty
components joined by dots, so an empty component fails.
"""


def _distribution(name):
    """Return the PEP 503 normal form of a distribution name."""
    return re.sub(r"[-_.]+", "-", name).lower()


def _sections():
    """Return the one table of each ``## `` section of ``THIRD_PARTY.md``, as rows of cells.

    A table is a run of lines that start and end with ``|``, with a blank line
    before and after it. Its cells are split as GFM splits them: one outer
    ``|`` off each end, then at every ``|``, empty cells kept. Any other line
    with a ``|``, a ``|`` line after the run has ended, an escaped ``\\|``, a
    row whose cell count is not the header's, a missing delimiter row, an HTML
    tag or a code fence fails: the rendered page would not show such a row as
    the reader reads it.
    """
    text = THIRD_PARTY.read_text(encoding="utf-8")
    assert not re.search(r"<[A-Za-z!/?]|```|~~~|\\\|", text), "a tag, a fence or an escaped pipe"
    lines = text.splitlines()
    sections = {}
    heading = None
    ended = False
    for number, line in enumerate(lines):
        if line.startswith("## "):
            assert "|" not in line, f"a pipe in a heading: {line!r}"
            heading, ended = line[3:].strip(), False
            assert heading not in sections, f"two sections {heading!r}"
            sections[heading] = []
        elif "|" in line:
            row = TABLE_ROW.fullmatch(line)
            assert row and heading is not None and not ended, f"an unread row: {line!r}"
            around = [lines[number - 1], lines[number + 1] if number + 1 < len(lines) else ""]
            assert all(other == "" or "|" in other for other in around), f"no blank line: {line!r}"
            sections[heading].append([cell.strip() for cell in row[1].split("|")])
        elif heading is not None and sections[heading]:
            ended = True
    for heading, rows in sections.items():
        if rows:
            assert len(rows) > 1, f"{heading}: a table of one row"
            assert all(re.fullmatch(r":?-+:?", cell) for cell in rows[1]), f"{heading}: no delimiter row"
            assert all(len(row) == len(rows[0]) for row in rows), f"{heading}: another cell count"
    return sections


def _rows(sections, heading):
    """Return the data rows of one section, without its header and delimiter row."""
    return sections[heading][2:]


def _key(row):
    """Return the first cell of a row without its backticks."""
    return row[0].strip("`")


def _by_key(rows, key=_key):
    """Return ``{key: row}``; two rows with one key fail, since a lookup would see one."""
    keyed = {}
    for row in rows:
        assert key(row) not in keyed, f"two rows for {key(row)!r}"
        keyed[key(row)] = row
    return keyed


def _distribution_rows():
    """Return ``{key: row}`` over the sections whose rows are distributions.

    Two rows with one PEP 503 form of their key fail too.
    """
    sections = _sections()
    rows = [row for heading in DISTRIBUTION_SECTIONS for row in _rows(sections, heading)]
    _by_key(rows, key=lambda row: _distribution(_key(row)))
    return _by_key(rows)


def _row_for(name, rows):
    """Return the row of a distribution, or ``None`` when it has none.

    An alias is looked up by its exact key; any other name by the PEP 503 form of the key.
    """
    alias = ALIASES.get(_distribution(name))
    if alias is not None:
        return rows.get(alias)
    matches = [row for key, row in rows.items() if _distribution(key) == _distribution(name)]
    return matches[0] if matches else None


def _spans(cell):
    """Return the backticked spans of a cell, in order."""
    return re.findall(r"`([^`]*)`", cell)


def _package_name(requirement):
    """Return the distribution name of a PEP 508 requirement string."""
    return re.split(r"[<>=!~;\[\s]", requirement, maxsplit=1)[0]


def _pin(requirement):
    """Return the whole version of a ``name==version`` requirement; ``None`` without ``==``."""
    if "==" not in requirement:
        return None
    match = re.fullmatch(r"[A-Za-z0-9._-]+==([^\s;,]+)", requirement)
    assert match, f"unread pin {requirement!r}"
    return match.group(1)


def _requirements():
    """Return ``(extra, requirement)`` for every requirement of ``pyproject.toml``.

    The build requirements and the dependencies come with the extra ``None``.
    A top-level table other than ``[build-system]``, ``[project]`` and ``[tool]``
    (``[dependency-groups]``, say), a requirement list that is not a list of
    strings, and a requirement with an ``@``, such as ``name @ <url>``, fail.
    """
    data = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))
    assert set(data) <= {"build-system", "project", "tool"}, f"another top-level table: {sorted(data)}"
    groups = [(None, data["build-system"]["requires"]), (None, data["project"]["dependencies"])]
    groups.extend(data["project"]["optional-dependencies"].items())
    pairs = []
    for extra, requirements in groups:
        assert isinstance(requirements, list), f"{extra}: not a list"
        assert all(isinstance(item, str) for item in requirements), f"{extra}: not a list of strings"
        assert all("@" not in item for item in requirements), f"{extra}: a requirement with an @"
        pairs.extend((extra, requirement) for requirement in requirements)
    return pairs


def _json(path):
    """Return the JSON of ``path``; a key that appears twice in one object fails."""

    def pairs(items):
        keys = [key for key, _value in items]
        assert len(keys) == len(set(keys)), f"{path.name}: a repeated key in {keys}"
        return dict(items)

    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=pairs)


def _manifest():
    """Return the distributions of the committed manifest."""
    return _json(MANIFEST)["distributions"]


def _states(cell, version, record):
    """Return whether a version cell states ``version`` as observed by ``record``.

    The cell is split at ``"; "`` into statements. A statement states a version
    when its first token, up to the first space, equals it. The rest of a
    ``local-dev`` statement is exactly ``LOCAL_DEV_LABEL``; any other record's
    statement has any other rest.
    """
    for statement in cell.split("; "):
        token, _, label = statement.partition(" ")
        if token == version and (label == LOCAL_DEV_LABEL) == (record == "local-dev"):
            return True
    return False


def _quotes(cell, declared):
    """Return whether ``declared`` is the whole cell or a whole backticked span of it."""
    return cell == declared or declared in _spans(cell)


def _backend_ids():
    """Return every backend id of the registries."""
    return sorted({*stt.BACKENDS, *tts.VOICES, *train.BACKBONES})


def _script_pins(script):
    """Return the ``(repository URL, version cell)`` pairs that one Colab script pins, and its files.

    Outside a comment line, every word that ends in ``_REPO``, ``_REV`` or
    ``_RELEASE`` is either its one ``NAME="value"`` assignment, at the start of
    the line and with a value of its kind, or a plain ``$NAME`` or ``${NAME}``.
    Every URL, and every word with ``github.com`` or ``huggingface.co`` in any
    case, is the ``download_hf`` URL, inside ``download_hf`` and once, or a
    GitHub release URL of a ``*_RELEASE`` tag. Every download call passes a
    ``*_REPO`` and its ``*_REV``, each a whole argument, and a ``download_hf``
    call then a path of ``DOWNLOAD_PATH``, whose ``*_REPO`` is assigned.
    Anything else fails: a reassignment, a ``+=``, an ``export``, an expansion
    that changes the value, a literal repository, a copy of the ``download_hf``
    URL or an unknown host spelling.

    The files are ``(repository URL, version cell, folder, None)`` for each
    ``download_hf`` folder, with ``$short`` replaced by the part after the last
    ``-`` of each id of ``tts.PIPER_VOICES`` (``${id##*-}`` in ``m4_run.sh``),
    and ``(repository URL, version cell, None, file name)`` for each release URL.
    """
    values = {}
    releases = []
    calls = []
    hf_urls = 0
    function = None
    for line in script.read_text(encoding="utf-8").splitlines():
        if line.lstrip().startswith("#"):
            continue
        definition = FUNCTION.fullmatch(line)
        function = definition[1] if definition else None if line == "}" else function
        assignment = ASSIGNMENT.fullmatch(line)
        for name in PIN_NAME.finditer(line):
            start, end = name.span()
            if assignment and start == 0:
                assert name[0] not in values, f"{script.name}: {name[0]} assigned twice"
                value = re.fullmatch(PIN_VALUE[name[1]], assignment[2])
                assert value, f"{script.name}: not a {name[1]} value in {line!r}"
                values[name[0]] = assignment[2]
            else:
                plain = line[start - 1 : start] == "$" or (
                    line[start - 2 : start] == "${" and line[end : end + 1] == "}"
                )
                assert plain, f"{script.name}: unread {name[0]} in {line!r}"
        for call in DOWNLOADER.finditer(line):
            match = DOWNLOAD_CALL.match(line, call.start())
            assert match, f"{script.name}: unread call {line!r}"
            if match[1]:
                path = DOWNLOAD_PATH.match(line, match.end())
                assert path, f"{script.name}: unread path {line!r}"
                calls.append((match[1], path[1].rstrip("/")))
        for url in URL.findall(line):
            release = RELEASE_URL.fullmatch(url)
            hf_url = url == HF_URL and function == "download_hf"
            assert hf_url or release, f"{script.name}: unread URL {url!r}"
            hf_urls += hf_url
            if release:
                releases.append(release)
    assert hf_urls <= 1, f"{script.name}: {hf_urls} copies of the download_hf URL"
    repos = {name[: -len("_REPO")]: v for name, v in values.items() if name.endswith("_REPO")}
    revisions = {name[: -len("_REV")]: v for name, v in values.items() if name.endswith("_REV")}
    assert repos.keys() == revisions.keys(), f"{script.name}: a _REPO without its _REV, or the reverse"
    hub = "https://huggingface.co"
    pins = {(f"{hub}/{repo}", f"`{revisions[name]}`") for name, repo in repos.items()}
    files = set()
    shorts = [voice_id.rpartition("-")[2] for voice_id in tts.PIPER_VOICES]
    for name, folder in calls:
        assert name in repos, f"{script.name}: {name}_REPO not assigned"
        folders = {folder.replace("$short", short) for short in shorts} if "$short" in folder else {folder}
        files.update((f"{hub}/{repos[name]}", f"`{revisions[name]}`", each, None) for each in folders)
    for release in releases:
        assert release[2] in values, f"{script.name}: {release[2]} not assigned"
        repo, cell = f"https://github.com/{release[1]}", f"tag `{values[release[2]]}`"
        pins.add((repo, cell))
        files.add((repo, cell, None, release[3]))
    return pins, files


def _pinned_downloads():
    """Return the ``(repository URL, version cell)`` pairs that the scripts and registries pin."""
    hub = "https://huggingface.co"
    pins = {(f"{hub}/datasets/{fleurs.DATASET_REPO}", f"`{fleurs.DATASET_REVISION}`")}
    pins.update((f"{hub}/{b['model_id']}", f"`{b['revision']}`") for b in train.BACKBONES.values())
    for script in _scripts():
        pins.update(_script_pins(script)[0])
    return sorted(pins)


def _downloaded_files():
    """Return the files of every Colab script, as ``_script_pins`` gives them.

    A file name of a ``download_hf`` path is read at the folder that the path
    writes. The ``$name`` of both scripts takes files of ``stt.BACKEND_FILES``
    or ``tts.ASR_FILES``, and the ``$voice.$suffix`` of ``m2_bench.sh`` Piper files
    of ``tts.BACKEND_FILES``
    (``test_m2_bench_setup_downloads_exactly_the_files_the_loaders_check`` and
    ``test_m4_run_lists_the_files_the_stt_loaders_check``), so a file of those
    registries with a ``/`` fails.
    """
    registry = [*stt.BACKEND_FILES.values(), *tts.BACKEND_FILES.values(), tts.ASR_FILES]
    folders = sorted(name for names in registry for name in names if "/" in name)
    assert folders == [], f"registry files in a folder: {folders}"
    return {file for script in _scripts() for file in _script_pins(script)[1]}


def _repository(link):
    """Return the repository URL that a source link points into, or ``None``.

    The link is one ``https`` URL with no query or fragment, on Hugging Face (a
    model, or a dataset under ``datasets/``) or GitHub; the repository is its host
    and the two path segments after that prefix.
    """
    url = urlsplit(link)
    if url.scheme != "https" or url.query or url.fragment or re.search(r"\s", link):
        return None
    parts = url.path.split("/")[1:]
    prefix = f"https://{url.netloc}"
    if url.netloc == "huggingface.co" and parts[:1] == ["datasets"]:
        prefix, parts = f"{prefix}/datasets", parts[1:]
    elif url.netloc not in ("huggingface.co", "github.com"):
        return None
    if len(parts) < 2 or not all(parts[:2]):
        return None
    return f"{prefix}/{parts[0]}/{parts[1]}"


def _location(link):
    """Return the folder of its repository that a source link points into, or ``None``.

    It is ``""`` for the repository itself and for a ``blob/<ref>/<file>`` link to
    a file at its root, the folder of the file for a ``blob/<ref>/<folder>/<file>``
    link, and ``None`` for any other link.
    """
    repository = _repository(link)
    if repository == link:
        return ""
    parts = link[len(repository):].split("/")[1:] if repository else []
    if len(parts) > 2 and parts[0] == "blob":
        return "/".join(parts[2:-1])
    return None


def _scripts():
    """Return the Colab scripts; a file in that folder without ``.sh`` fails."""
    paths = sorted(COLAB.iterdir())
    names = [path.name for path in paths]
    assert all(path.is_file() and path.suffix == ".sh" for path in paths), f"not a script: {names}"
    return paths


def _workflows():
    """Return the workflow files; a file in that folder without ``.yml`` or ``.yaml`` fails."""
    paths = sorted(WORKFLOWS.iterdir())
    names = [path.name for path in paths]
    assert all(path.is_file() and path.suffix in (".yml", ".yaml") for path in paths), f"not a workflow: {names}"
    return paths


def _ci_actions():
    """Return the ``(action, ref)`` of every ``uses`` key of the workflows.

    Every line that holds the word ``uses``, in any case, outside a comment line,
    must be one ``- uses: owner/repo@ref`` step line, with optional quotes and an
    optional ``#`` comment, or the test fails: an explicit ``? uses`` key, a flow
    mapping or a step with another key before ``uses`` is not read.
    """
    actions = []
    for workflow in _workflows():
        for line in workflow.read_text(encoding="utf-8").splitlines():
            if line.lstrip().startswith("#") or not USES_WORD.search(line):
                continue
            match = USES_STEP.fullmatch(line)
            action = match and ACTION.fullmatch(match[1] or match[2] or match[3])
            assert action, f"{workflow.name}: unread {line!r}"
            actions.append((action[1], action[2]))
    return actions


def _unlisted_distributions():
    """Return the PEP 503 names of the distributions on ``ENVIRONMENT`` that have no row.

    This project is left out. A distribution that pip installed from a direct
    URL (one with a ``direct_url.json``, PEP 610: a URL, a path or a VCS) fails:
    its row lists it by name, not by that URL. In CI the environment is the
    hosted Python with what the workflow installed into it before its Test step.
    """
    rows = _distribution_rows()
    found = [
        (_distribution(dist.metadata["Name"]), dist.read_text("direct_url.json"))
        for dist in metadata.distributions(path=ENVIRONMENT)
    ]
    found = [(name, url) for name, url in found if name != "hybrid-voice-kit"]
    direct = sorted(name for name, url in found if url is not None)
    assert direct == [], f"installed from a URL: {direct}"
    return sorted({name for name, _url in found if _row_for(name, rows) is None})


def test_every_distribution_of_this_environment_has_a_row():
    assert _unlisted_distributions() == []


def test_every_pyproject_requirement_has_a_row():
    """Every requirement has a row; one of an unrecorded extra also has its pin stated there.

    A version is stated when it is the first token, up to its first space, of
    a ``"; "`` statement of the version cell.
    """
    rows = _distribution_rows()
    problems = []
    for extra, requirement in _requirements():
        row = _row_for(_package_name(requirement), rows)
        if row is None:
            problems.append(f"{requirement}: no row")
        elif extra in UNRECORDED_EXTRAS:
            versions = [statement.partition(" ")[0] for statement in row[5].split("; ")]
            if _pin(requirement) not in versions:
                problems.append(f"{requirement}: no == pin stated in {row[5]!r}")
    assert problems == []


def test_every_backend_id_has_a_row():
    keys = _by_key(_rows(_sections(), BACKEND_IDS)).keys()
    missing = [backend_id for backend_id in _backend_ids() if backend_id not in keys]
    assert missing == []


def test_openwakeword_and_tflite_are_runtimes():
    sections = _sections()
    runtime_keys = _by_key(_rows(sections, RUNTIMES)).keys()
    model_keys = _by_key(_rows(sections, MODELS)).keys()
    for name in ("openWakeWord", "TFLite Runtime"):
        assert name in runtime_keys
        assert name not in model_keys


def test_onnx_runtime_names_every_user():
    rows = _by_key(_rows(_sections(), RUNTIMES))
    assert rows["ONNX Runtime"][1] == ONNX_RUNTIME_USERS


def test_gpl_rows_serve_the_measurement_only():
    rows = _by_key(_rows(_sections(), RUNTIMES))
    assert {name: rows[name][3] for name in GPL_CELLS} == GPL_CELLS


def test_the_manifest_is_well_formed():
    data = _json(MANIFEST)
    assert set(data) == {"records", "rule", "distributions"}, "top keys"
    records = data["records"]
    assert isinstance(records, dict) and set(records) == set(RECORDS), "records"
    assert all(isinstance(text, str) for text in (data["rule"], *records.values())), "texts"
    entries = data["distributions"]
    assert isinstance(entries, list), "distributions"
    assert all(isinstance(entry, dict) and set(entry) == FIELDS for entry in entries), "fields"
    order = sorted(entries, key=lambda entry: (entry["name"], entry["record"]))
    assert entries == order, "not sorted"
    assert len({(entry["name"], entry["record"]) for entry in entries}) == len(entries), "twice"
    for entry in entries:
        strings = all(isinstance(entry[field], str) for field in ("name", "version", "record"))
        assert strings, f"not strings: {entry}"
        assert entry["name"] == _distribution(entry["name"]), f"not PEP 503: {entry}"
        assert re.fullmatch(r"\d+(?:\.\d+)+", entry["version"]), f"version: {entry}"
        assert entry["record"] in RECORDS, f"record: {entry}"
        declared = entry["declared"]
        assert declared is None or isinstance(declared, str), f"declared: {entry}"
        if entry["record"] == "local-dev":
            assert entry["wheel"] is None, f"a local-dev wheel: {entry}"
        else:
            assert isinstance(entry["wheel"], str), f"no wheel: {entry}"
            wheel = WHEEL.fullmatch(entry["wheel"])
            assert wheel, f"wheel name: {entry}"
            named = (_distribution(wheel[1]), wheel[2])
            assert named == (entry["name"], entry["version"]), f"another wheel: {entry}"


def test_the_manifest_holds_every_recorded_requirement():
    recorded = {(entry["name"], entry["version"]) for entry in _manifest()}
    names = {name for name, _version in recorded}
    problems = []
    for extra, requirement in _requirements():
        if extra in UNRECORDED_EXTRAS:
            continue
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
        if not _states(row[5], entry["version"], entry["record"]):
            problems.append(f"{entry['name']}: {entry['version']} not stated in {row[5]!r}")
        if entry["declared"] is not None and not _quotes(row[2], entry["declared"]):
            problems.append(f"{entry['name']}: {entry['declared']!r} not quoted in {row[2]!r}")
    assert problems == []


def test_every_run_record_package_is_in_the_manifest():
    """Every result JSON has a ``run`` object, and ``score_run`` is absent, ``null`` or an object.

    ``null`` is what the TTS bench writes before it scores. Each record has a
    ``packages`` object whose versions are strings; any other type fails.
    """
    recorded = {(entry["name"], entry["version"]) for entry in _manifest()}
    missing = []
    for path in sorted(RESULTS.glob("*.json")):
        if path == MANIFEST:
            continue
        data = _json(path)
        assert isinstance(data, dict) and isinstance(data.get("run"), dict), f"{path.name}: no run"
        records = [data["run"]]
        if data.get("score_run") is not None:
            records.append(data["score_run"])
        for record in records:
            packages = record.get("packages") if isinstance(record, dict) else None
            assert isinstance(packages, dict), f"{path.name}: unread packages {packages!r}"
            for name, version in packages.items():
                assert isinstance(version, str), f"{path.name}: {name}={version!r}"
                if (_distribution(name), version) not in recorded:
                    missing.append(f"{path.name}: {name}=={version}")
    assert missing == []


def test_every_pinned_download_has_a_model_row():
    stated = {(_repository(row[4]), row[5]) for row in _rows(_sections(), MODELS)}
    missing = [f"{repo} {cell}" for repo, cell in _pinned_downloads() if (repo, cell) not in stated]
    assert missing == []


def test_every_downloaded_file_has_a_row_of_its_own():
    """Each file of ``_downloaded_files`` matches one *Models, voices and datasets* row, not two.

    The row has the file's repository and version cell, and a Source link into
    the file's folder (for a file at its root, the repository itself or a
    ``blob/<ref>/<file>`` link), or, for a release file, the file name as a whole
    backticked span of its *Used for* cell.
    """
    rows = _rows(_sections(), MODELS)
    problems = []
    for repo, cell, folder, name in _downloaded_files():
        own = [
            row
            for row in rows
            if _repository(row[4]) == repo
            and row[5] == cell
            and (name in _spans(row[1]) if folder is None else _location(row[4]) == folder)
        ]
        if len(own) != 1:
            problems.append(f"{repo} {cell} {folder if folder is not None else name!r}: {len(own)} rows")
    assert problems == []


def test_every_ci_action_has_a_row():
    rows = _by_key(_rows(_sections(), CI))
    missing = [
        f"{action}@{ref}"
        for action, ref in _ci_actions()
        if action not in rows or _spans(rows[action][5])[:1] != [ref]
    ]
    assert missing == []
