"""Each reading rule and each comparison of ``test_third_party`` fails on an input that breaks it.

A case writes small valid inputs to a temporary folder, makes one edit (two for a
case of ``FIRST_EDITS``), points the path constants and the registries of
``test_third_party`` there and expects one reader or test to fail with the message
of one rule; without that rule the case fails. Each pattern alternative that finds
a token has its own case. Why: "Round 9 of T24" and "Round 10 of T24" in
``docs/PLAN.md``.
"""

from types import SimpleNamespace

import pytest

import test_third_party as reader

REV = "0123456789abcdef0123456789abcdef01234567"
COLUMNS = "| Name | Used for | Licence | Use | Source | Version |\n|---|---|---|---|---|---|\n"
GPL_ROWS = "".join(f"| {name} | x | GPL | {cell} | s | 1 |\n" for name, cell in reader.GPL_CELLS.items())
PIN_B = f'B_REPO="o/b"\nB_REV="{REV}"\n'
"""A second pin, valid on its own."""
HF_URL = '  curl -o "$4" "https://huggingface.co/$repo/resolve/$revision/$path"\n'
LOCAL = '{"name": "a", "version": "1.0", "record": "local-dev", "wheel": null, "declared": null}'
T23B = (
    '{"name": "a", "version": "1.0", "record": "t23b", '
    '"wheel": "a-1.0-py3-none-any.whl", "declared": "MIT"}'
)
TREE = {
    "THIRD_PARTY.md": (
        "# Third-party\n\n"
        "## Backend ids\n\n| Id | Kind |\n|---|---|\n| `a` | STT |\n\n"
        f"## Models, voices and datasets\n\n{COLUMNS}"
        f"| m | x | MIT | ok | https://huggingface.co/o/m | `{REV}` |\n"
        f"| d | x | MIT | ok | https://huggingface.co/datasets/o/d | `{REV}` |\n"
        f"| v | x | MIT | ok | https://huggingface.co/o/v/blob/main/d/v/c | `{REV}` |\n"
        "| k | `k.onnx` | MIT | ok | https://github.com/o/k | tag `v1` |\n\n"
        f"## Runtimes and phonemizers\n\n{COLUMNS}"
        f"| ONNX Runtime | {reader.ONNX_RUNTIME_USERS} | MIT | ok | s | 1 |\n"
        "| openWakeWord | x | MIT | ok | s | 1 |\n"
        "| TFLite Runtime | x | MIT | ok | s | 1 |\n"
        f"{GPL_ROWS}\n"
        f"## Installed dependencies\n\n{COLUMNS}"
        "| PyTorch | x | BSD | ok | s | 2.0 (PyPI) |\n"
        "| a | x | MIT | ok | s | 1.0 (local `.venv`); 1.0 (T23b) |\n\n"
        f"## CI actions\n\n{COLUMNS}| o/a | x | MIT | ok | s | `v1` |\n"
    ),
    "pyproject.toml": (
        '[build-system]\nrequires = ["a"]\n\n'
        '[project]\ndependencies = ["a==1.0"]\n\n'
        '[project.optional-dependencies]\ndev = ["a"]\nwake = ["torch==2.0"]\n'
    ),
    "results/installed.json": (
        '{"records": {"local-dev": "l", "t23b": "t", "t32b": "t"}, "rule": "r", "distributions": [\n'
        f"{LOCAL},\n{T23B}\n]}}\n"
    ),
    "results/run.json": '{"run": {"packages": {"a": "1.0"}}, "score_run": null}\n',
    "colab/a.sh": (
        'A_REPO="o/m"\n'
        f'A_REV="{REV}"\n'
        'V_REPO="o/v"\n'
        f'V_REV="{REV}"\n'
        'K_RELEASE="v1"\n'
        "download_hf() {\n"
        f"{HF_URL}"
        "}\n"
        'download_hf "$A_REPO" "$A_REV" "$name" f\n'
        'download_hf "$V_REPO" "$V_REV" "d/$short/$voice.$suffix"\n'
        'curl -O "https://github.com/o/k/releases/download/$K_RELEASE/k.onnx"\n'
    ),
    "workflows/tests.yml": "jobs:\n  tests:\n    steps:\n      - uses: o/a@v1\n",
    "site/a-1.0.dist-info/METADATA": "Name: a\nVersion: 1.0\n",
    "site/hybrid_voice_kit-0.1.0.dist-info/METADATA": "Name: hybrid-voice-kit\nVersion: 0.1.0\n",
    "site/hybrid_voice_kit-0.1.0.dist-info/direct_url.json": '{"url": "file:///p", "dir_info": {"editable": true}}',
}
"""The valid inputs, each file at its path in the temporary folder."""
REGISTRIES = {
    "stt": SimpleNamespace(BACKENDS={"a": None}, BACKEND_FILES={"a": ("f",)}),
    "tts": SimpleNamespace(VOICES={"a": None}, PIPER_VOICES={"p-v": None}, BACKEND_FILES={"a": ("f",)}, ASR_FILES=("f",)),
    "train": SimpleNamespace(BACKBONES={"a": {"model_id": "o/m", "revision": REV}}),
    "fleurs": SimpleNamespace(DATASET_REPO="o/d", DATASET_REVISION=REV),
}
"""The valid registries: the backend ids, the Piper voices, the files, the backbone and the dataset pins."""

READERS = (
    "_sections",
    "_distribution_rows",
    "_requirements",
    "_manifest",
    "_scripts",
    "_pinned_downloads",
    "_downloaded_files",
    "_ci_actions",
    *sorted(name for name in vars(reader) if name.startswith("test_")),
)
"""Every reader a case calls, and every test; on the valid inputs, none of them fails."""

TABLES = "THIRD_PARTY.md"
TOML = "pyproject.toml"
MANIFEST = "results/installed.json"
RUN = "results/run.json"
SCRIPT = "colab/a.sh"
WORKFLOW = "workflows/tests.yml"
APPEND = None
"""As the ``old`` of an edit: add ``new`` at the end of the file, or create it."""
REQUIREMENTS = "test_every_pyproject_requirement_has_a_row"
RUNTIMES = "test_openwakeword_and_tflite_are_runtimes"
HOLDS = "test_the_manifest_holds_every_recorded_requirement"
INSTALLED = "test_every_installed_distribution_has_its_row_version_and_licence"
PINS = "test_every_pinned_download_has_a_model_row"
OWN = "test_every_downloaded_file_has_a_row_of_its_own"
ACTIONS = "test_every_ci_action_has_a_row"

CASES = {
    # THIRD_PARTY.md, each alternative of the tag, fence and escaped-pipe pattern
    "tag": (TABLES, "| m |", "| m <br> |", "_sections", "a tag, a fence"),
    "comment": (TABLES, APPEND, "<!-- x -->\n", "_sections", "a tag, a fence"),
    "closing tag": (TABLES, APPEND, "</p>\n", "_sections", "a tag, a fence"),
    "instruction": (TABLES, APPEND, "<?x?>\n", "_sections", "a tag, a fence"),
    "backtick fence": (TABLES, APPEND, "```\n", "_sections", "a tag, a fence"),
    "tilde fence": (TABLES, APPEND, "~~~\n", "_sections", "a tag, a fence"),
    "escaped pipe": (TABLES, "| m |", r"| m \| n |", "_sections", "a tag, a fence"),
    # THIRD_PARTY.md, the structure
    "pipe in a heading": (TABLES, APPEND, "\n## A | B\n", "_sections", "a pipe in a heading"),
    "two sections": (TABLES, APPEND, "\n## CI actions\n", "_sections", "two sections"),
    "half row": (TABLES, APPEND, "\n## Notes\n\nx | y\n", "_sections", "an unread row"),
    "row before a heading": (TABLES, "# Third-party\n", "# Third-party\n\n| x |\n", "_sections", "an unread row"),
    "row after its table": (TABLES, "(T23b) |\n", "(T23b) |\n\nnote\n\n| b | MIT |\n", "_sections", "an unread row"),
    "no blank line": (TABLES, "(T23b) |\n", "(T23b) |\nnote\n", "_sections", "no blank line"),
    "one row": (TABLES, APPEND, "\n## Notes\n\n| x |\n", "_sections", "a table of one row"),
    "no delimiter": (TABLES, "|---|---|\n| `a` |", "| x | y |\n| `a` |", "_sections", "no delimiter row"),
    "cell count": (TABLES, "| o/a |", "| o/a | x |", "_sections", "another cell count"),
    "row without its last pipe": (TABLES, "(T23b) |", "(T23b)", "_sections", "an unread row"),
    "delimiter with a suffix": (TABLES, "|---|---|\n| `a` |", "|---|---x|\n| `a` |", "_sections", "no delimiter row"),
    "delimiter of a colon": (TABLES, "|---|---|\n| `a` |", "|---|:|\n| `a` |", "_sections", "no delimiter row"),
    "delimiter with two leading colons": (TABLES, "|---|---|\n| `a` |", "|---|::-|\n| `a` |", "_sections", "no delimiter row"),
    "delimiter with two trailing colons": (TABLES, "|---|---|\n| `a` |", "|---|-::|\n| `a` |", "_sections", "no delimiter row"),
    "two rows": (TABLES, "| PyTorch |", "| a |", "_distribution_rows", "two rows for 'a'"),
    "two PEP 503 rows": (TABLES, "| PyTorch |", "| A |", "_distribution_rows", "two rows for 'a'"),
    # pyproject.toml
    "top-level table": (TOML, APPEND, '\n[dependency-groups]\nx = ["b"]\n', "_requirements", "another top-level table"),
    "not a list": (TOML, 'dev = ["a"]', 'dev = "a"', "_requirements", "dev: not a list"),
    "not strings": (TOML, 'dev = ["a"]', "dev = [1]", "_requirements", "dev: not a list of strings"),
    "an @": (TOML, 'dev = ["a"]', 'dev = ["a @ https://example.org/a.whl"]', "_requirements", "dev: a requirement with an @"),
    "unread pin": (TOML, '"a==1.0"', '"a == 1.0"', "test_the_manifest_holds_every_recorded_requirement", "unread pin"),
    "pin with a suffix": (TOML, '"a==1.0"', '"a==1.0;x"', "test_the_manifest_holds_every_recorded_requirement", "unread pin"),
    "pin without a name": (TOML, '"torch==2.0"]', '"torch==2.0", "==2.0"]', REQUIREMENTS, "unread pin"),
    "pin without a version": (TOML, '"torch==2.0"', '"torch=="', REQUIREMENTS, "unread pin"),
    # the manifest
    "repeated key": (MANIFEST, '"rule": "r"', '"rule": "r", "rule": "s"', "_manifest", "a repeated key"),
    "top keys": (MANIFEST, '"rule": "r"', '"rule": "r", "x": 1', "test_the_manifest_is_well_formed", "^top keys"),
    "records list": (MANIFEST, '{"local-dev": "l", "t23b": "t", "t32b": "t"}', '["local-dev", "t23b", "t32b"]', "test_the_manifest_is_well_formed", "^records"),
    "records names": (MANIFEST, '"t23b": "t"', '"other": "t"', "test_the_manifest_is_well_formed", "^records"),
    "texts": (MANIFEST, '"rule": "r"', '"rule": 1', "test_the_manifest_is_well_formed", "^texts"),
    "distributions": (MANIFEST, f"[\n{LOCAL},\n{T23B}\n]", "{}", "test_the_manifest_is_well_formed", "^distributions"),
    "fields": (MANIFEST, ', "declared": null}', "}", "test_the_manifest_is_well_formed", "^fields"),
    "entry not an object": (MANIFEST, LOCAL, '["name", "version", "record", "wheel", "declared"]', "test_the_manifest_is_well_formed", "^fields"),
    "not sorted": (MANIFEST, f"{LOCAL},\n{T23B}", f"{T23B},\n{LOCAL}", "test_the_manifest_is_well_formed", "^not sorted"),
    "twice": (MANIFEST, '"record": "t23b"', '"record": "local-dev"', "test_the_manifest_is_well_formed", "^twice"),
    "not strings in an entry": (MANIFEST, '"version": "1.0", "record": "local-dev"', '"version": 1, "record": "local-dev"', "test_the_manifest_is_well_formed", "^not strings"),
    "not PEP 503": (MANIFEST, '"name": "a", "version": "1.0", "record": "local-dev"', '"name": "A", "version": "1.0", "record": "local-dev"', "test_the_manifest_is_well_formed", "^not PEP 503"),
    "version": (MANIFEST, '"1.0", "record": "local-dev"', '"1.0rc1", "record": "local-dev"', "test_the_manifest_is_well_formed", "^version"),
    "record": (MANIFEST, '"record": "local-dev"', '"record": "other"', "test_the_manifest_is_well_formed", "^record:"),
    "declared": (MANIFEST, '"wheel": null, "declared": null', '"wheel": null, "declared": 1', "test_the_manifest_is_well_formed", "^declared"),
    "a local-dev wheel": (MANIFEST, '"wheel": null', '"wheel": "a-1.0-py3-none-any.whl"', "test_the_manifest_is_well_formed", "^a local-dev wheel"),
    "no wheel": (MANIFEST, '"a-1.0-py3-none-any.whl"', "null", "test_the_manifest_is_well_formed", "^no wheel"),
    "wheel name": (MANIFEST, '"a-1.0-py3-none-any.whl"', '"x/a-1.0-py3-none-any.whl"', "test_the_manifest_is_well_formed", "^wheel name"),
    "another wheel": (MANIFEST, '"a-1.0-py3-none-any.whl"', '"b-1.0-py3-none-any.whl"', "test_the_manifest_is_well_formed", "^another wheel"),
    "wheel build tag": (MANIFEST, '"a-1.0-py3-none-any.whl"', '"a-1.0-x1-py3-none-any.whl"', "test_the_manifest_is_well_formed", "^wheel name"),
    "empty tag component": (MANIFEST, '"a-1.0-py3-none-any.whl"', '"a-1.0-py3.-none-any.whl"', "test_the_manifest_is_well_formed", "^wheel name"),
    "wheel with an empty name": (MANIFEST, f"{LOCAL},\n{T23B}", T23B.replace('"a', '"') + f",\n{LOCAL}", "test_the_manifest_is_well_formed", "^wheel name"),
    "two build tags": (MANIFEST, '"a-1.0-py3-none-any.whl"', '"a-1.0-1-2-py3-none-any.whl"', "test_the_manifest_is_well_formed", "^wheel name"),
    "empty first tag component": (MANIFEST, '"a-1.0-py3-none-any.whl"', '"a-1.0--none-any.whl"', "test_the_manifest_is_well_formed", "^wheel name"),
    "two tags": (MANIFEST, '"a-1.0-py3-none-any.whl"', '"a-1.0-py3-none.whl"', "test_the_manifest_is_well_formed", "^wheel name"),
    "wheel with a suffix": (MANIFEST, '"a-1.0-py3-none-any.whl"', '"a-1.0-py3-none-any.whl.x"', "test_the_manifest_is_well_formed", "^wheel name"),
    "version without a first number": (MANIFEST, '"1.0", "record": "local-dev"', '".0", "record": "local-dev"', "test_the_manifest_is_well_formed", "^version"),
    "version of one number": (MANIFEST, '"1.0", "record": "local-dev"', '"1", "record": "local-dev"', "test_the_manifest_is_well_formed", "^version"),
    "version with an empty number": (MANIFEST, '"1.0", "record": "local-dev"', '"1.", "record": "local-dev"', "test_the_manifest_is_well_formed", "^version"),
    # the run records
    "record list": (RUN, '{"run": {"packages": {"a": "1.0"}}, "score_run": null}', "[]", "test_every_run_record_package_is_in_the_manifest", "run.json: no run"),
    "run list": (RUN, '{"packages": {"a": "1.0"}}', "[]", "test_every_run_record_package_is_in_the_manifest", "run.json: no run"),
    "packages list": (RUN, '{"a": "1.0"}', "[]", "test_every_run_record_package_is_in_the_manifest", r"unread packages \[\]"),
    "score_run list": (RUN, '"score_run": null', '"score_run": []', "test_every_run_record_package_is_in_the_manifest", "unread packages None"),
    "version number": (RUN, '"1.0"', "1", "test_every_run_record_package_is_in_the_manifest", "a=1"),
    # colab/*.sh, the pins
    "assigned twice": (SCRIPT, APPEND, f'A_REV="{REV}"\n', "_pinned_downloads", "A_REV assigned twice"),
    "REPO value": (SCRIPT, 'A_REPO="o/m"', 'A_REPO="m"', "_pinned_downloads", "not a REPO value"),
    "REV value": (SCRIPT, f'A_REV="{REV}"', 'A_REV="main"', "_pinned_downloads", "not a REV value"),
    "RELEASE value": (SCRIPT, 'K_RELEASE="v1"', 'K_RELEASE="v1/2"', "_pinned_downloads", "not a RELEASE value"),
    "assignment with a suffix": (SCRIPT, 'A_REPO="o/m"', 'A_REPO="o/m"; true', "_pinned_downloads", "unread A_REPO"),
    "REV with a suffix": (SCRIPT, f'A_REV="{REV}"', f'A_REV="{REV}0"', "_pinned_downloads", "not a REV value"),
    "REV of 39 digits": (SCRIPT, f'A_REV="{REV}"', f'A_REV="{REV[:-1]}"', "_pinned_downloads", "not a REV value"),
    "REPO without an owner": (SCRIPT, 'A_REPO="o/m"', 'A_REPO="/m"', "_pinned_downloads", "not a REPO value"),
    "REPO without a name": (SCRIPT, 'A_REPO="o/m"', 'A_REPO="o/"', "_pinned_downloads", "not a REPO value"),
    "REPO expansion": (SCRIPT, APPEND, 'echo "${A_REPO%/*}"\n', "_pinned_downloads", "unread A_REPO"),
    "REV expansion": (SCRIPT, APPEND, 'echo "${A_REV:0:7}"\n', "_pinned_downloads", "unread A_REV"),
    "RELEASE expansion": (SCRIPT, APPEND, 'echo "${K_RELEASE#v}"\n', "_pinned_downloads", "unread K_RELEASE"),
    "pin word in a value": (SCRIPT, 'K_RELEASE="v1"', 'K_RELEASE="B_REV"', "_pinned_downloads", "unread B_REV"),
    "a REPO without its REV": (SCRIPT, APPEND, 'B_REPO="o/b"\n', "_pinned_downloads", "a _REPO without its _REV"),
    "release not assigned": (SCRIPT, "/download/$K_RELEASE/", "/download/$X_RELEASE/", "_pinned_downloads", "X_RELEASE not assigned"),
    # colab/*.sh, each alternative of the download calls
    "download_hf": (SCRIPT, APPEND, f'download_hf "o/m" "{REV}" "f" f\n', "_pinned_downloads", "unread call .download_hf"),
    "snapshot_download": (SCRIPT, APPEND, "snapshot_download(repo_id='o/m')\n", "_pinned_downloads", "unread call .snapshot_download"),
    "hf_hub_download": (SCRIPT, APPEND, "hf_hub_download('o/m', 'f')\n", "_pinned_downloads", "unread call .hf_hub_download"),
    "from_pretrained": (SCRIPT, APPEND, "from_pretrained('o/m')\n", "_pinned_downloads", "unread call .from_pretrained"),
    "huggingface-cli": (SCRIPT, APPEND, "huggingface-cli download o/m\n", "_pinned_downloads", "unread call .huggingface-cli"),
    "hf download": (SCRIPT, APPEND, "hf download o/m\n", "_pinned_downloads", "unread call .hf download"),
    # colab/*.sh, each anchor of the accepted download calls
    "argument suffix": (SCRIPT, APPEND, 'download_hf "$A_REPO" "$A_REV"0 "f" f\n', "_pinned_downloads", "unread call"),
    "REV of another pin": (SCRIPT, APPEND, f'{PIN_B}download_hf "$A_REPO" "$B_REV" "f" f\n', "_pinned_downloads", "unread call"),
    "revision of another pin": (SCRIPT, APPEND, f"{PIN_B}snapshot_download(repo_id='$A_REPO', revision='$B_REV')\n", "_pinned_downloads", "unread call"),
    "import as": (SCRIPT, APPEND, "from huggingface_hub import snapshot_download as s\n", "_pinned_downloads", "unread call"),
    "bare import": (SCRIPT, APPEND, "snapshot_download;\n", "_pinned_downloads", "unread call"),
    "one-line definition": (SCRIPT, APPEND, "download_hf() { :; }\n", "_pinned_downloads", "unread call"),
    "download_hf of a bare _REPO": (SCRIPT, APPEND, 'download_hf "$_REPO" "$_REV" "f" f\n', "_pinned_downloads", "unread call"),
    "snapshot_download of a bare _REPO": (SCRIPT, APPEND, "snapshot_download(repo_id='$_REPO', revision='$_REV')\n", "_pinned_downloads", "unread call"),
    # colab/*.sh, the path of a download_hf call, each rule and each bound
    "unquoted path": (SCRIPT, APPEND, 'download_hf "$A_REPO" "$A_REV" f f\n', "_downloaded_files", "unread path"),
    "folder of another variable": (SCRIPT, APPEND, 'download_hf "$A_REPO" "$A_REV" "$x/f" f\n', "_downloaded_files", "unread path"),
    "empty folder": (SCRIPT, APPEND, 'download_hf "$A_REPO" "$A_REV" "/f" f\n', "_downloaded_files", "unread path"),
    "bare dollar in a file": (SCRIPT, APPEND, 'download_hf "$A_REPO" "$A_REV" "f$" f\n', "_downloaded_files", "unread path"),
    "path without a file": (SCRIPT, APPEND, 'download_hf "$A_REPO" "$A_REV" "d/" f\n', "_downloaded_files", "unread path"),
    "path with a suffix": (SCRIPT, APPEND, 'download_hf "$A_REPO" "$A_REV" "f"x f\n', "_downloaded_files", "unread path"),
    "path after another argument": (SCRIPT, APPEND, 'download_hf "$A_REPO" "$A_REV" x "f" f\n', "_downloaded_files", "unread path"),
    "call of an unassigned pin": (SCRIPT, APPEND, 'download_hf "$X_REPO" "$X_REV" "f" f\n', "_downloaded_files", "X_REPO not assigned"),
    "valid call after an unread one": (SCRIPT, APPEND, f'download_hf "o/m" "{REV}" "f" f; download_hf "$A_REPO" "$A_REV" "f" f\n', "_pinned_downloads", "unread call"),
    # colab/*.sh, each alternative of the URLs
    "scheme": (SCRIPT, APPEND, "curl -O https://example.org/f\n", "_pinned_downloads", "unread URL 'https://example.org/f'"),
    "github.com": (SCRIPT, APPEND, "git clone github.com/o/r\n", "_pinned_downloads", "unread URL 'github.com/o/r'"),
    "huggingface.co": (SCRIPT, APPEND, "echo huggingface.co/o/m\n", "_pinned_downloads", "unread URL 'huggingface.co/o/m'"),
    "upper-case host": (SCRIPT, APPEND, "echo HUGGINGFACE.CO/o/m\n", "_pinned_downloads", "unread URL 'HUGGINGFACE.CO/o/m'"),
    "release URL with a query": (SCRIPT, "/k.onnx", "/k.onnx?x=1", "_pinned_downloads", "unread URL"),
    "release URL without an owner": (SCRIPT, "/o/k/releases", "//k/releases", "_pinned_downloads", "unread URL"),
    "release URL without a repository": (SCRIPT, "/o/k/releases", "/o//releases", "_pinned_downloads", "unread URL"),
    "release URL without a file": (SCRIPT, "/k.onnx", "/", "_pinned_downloads", "unread URL"),
    "two download_hf URLs": (SCRIPT, HF_URL, HF_URL * 2, "_pinned_downloads", "2 copies of the download_hf URL"),
    "URL in another function": (SCRIPT, APPEND, f"other() {{\n{HF_URL}}}\n", "_pinned_downloads", "unread URL"),
    "URL after download_hf": (SCRIPT, APPEND, HF_URL, "_pinned_downloads", "unread URL"),
    # colab/ and .github/workflows, their files
    "not a script": ("colab/fetch.py", APPEND, "", "_scripts", "not a script"),
    "folder in colab": ("colab/x.sh/f", APPEND, "", "_scripts", "not a script"),
    "not a workflow": ("workflows/notes.txt", APPEND, "", "_ci_actions", "not a workflow"),
    "folder in workflows": ("workflows/x.yml/f", APPEND, "", "_ci_actions", "not a workflow"),
    # .github/workflows, the uses lines
    "key before uses": (WORKFLOW, "      - uses: o/a@v1\n", "      - id: x\n        uses: o/a@v1\n", "_ci_actions", "unread '        uses"),
    "upper-case uses": (WORKFLOW, "- uses:", "- USES:", "_ci_actions", "unread '      - USES"),
    "local action": (WORKFLOW, "o/a@v1", "./local", "_ci_actions", "unread '      - uses: ./local"),
    "text after the action": (WORKFLOW, "o/a@v1", "o/a@v1 x", "_ci_actions", "unread"),
    "action with a suffix": (WORKFLOW, "o/a@v1", "o/a@v1/x", "_ci_actions", "unread"),
    "no space after the dash": (WORKFLOW, "- uses: o/a@v1", "-uses: o/a@v1 # uses", "_ci_actions", "unread"),
    "no space after the colon": (WORKFLOW, "uses: o/a@v1", "uses:o/a@v1", "_ci_actions", "unread"),
    "comment glued to a quoted action": (WORKFLOW, "o/a@v1", '"o/a@v1"#x', "_ci_actions", "unread"),
    "action without an owner": (WORKFLOW, "o/a@v1", "/a@v1", "_ci_actions", "unread"),
    "action without a repository": (WORKFLOW, "o/a@v1", "o/@v1", "_ci_actions", "unread"),
    "action without a ref": (WORKFLOW, "o/a@v1", "o/a@", "_ci_actions", "unread"),
    # the comparisons, each with a source that the table does not cover
    "requirement without a row": (TOML, 'dev = ["a"]', 'dev = ["a", "c"]', REQUIREMENTS, "c: no row"),
    "alias by another key": (TABLES, "| PyTorch |", "| torch |", REQUIREMENTS, "torch==2.0: no row"),
    "unrecorded pin not stated": (TABLES, "2.0 (PyPI)", "2.1 (PyPI)", REQUIREMENTS, "torch==2.0: no == pin stated"),
    "backend id without a row": (TABLES, "| `a` | STT |", "| `x` | STT |", "test_every_backend_id_has_a_row", r"\['a'\] == \[\]"),
    "openWakeWord not a runtime": (TABLES, "| openWakeWord |", "| openwakeword |", RUNTIMES, "'openWakeWord' in dict_keys"),
    "openWakeWord a model": (TABLES, "| m |", "| openWakeWord |", RUNTIMES, "'openWakeWord' not in dict_keys"),
    "ONNX Runtime users": (TABLES, "`tts-commercial` extra |", "`tts-commercial` extra, and x |", "test_onnx_runtime_names_every_user", "extra, and x"),
    "GPL cell": (TABLES, "| piper-tts | x | GPL | ⚠️", "| piper-tts | x | GPL | ✅ ⚠️", "test_gpl_rows_serve_the_measurement_only", "✅ ⚠️"),
    "requirement not in the manifest": (TOML, 'dev = ["a"]', 'dev = ["a", "c"]', HOLDS, "c: not in the manifest"),
    "pin not recorded": (TOML, '"a==1.0"', '"a==2.0"', HOLDS, "a: the pin 2.0 is not the recorded version"),
    "installed without a row": (TABLES, "| a | x |", "| b | x |", INSTALLED, "a: no row"),
    "version not stated": (TABLES, "1.0 (T23b)", "1.1 (T23b)", INSTALLED, "a: 1.0 not stated in '1.0 \\(local"),
    "local-dev label": (TABLES, "1.0 (local `.venv`)", "1.0 (PyPI)", INSTALLED, "a: 1.0 not stated in '1.0 \\(PyPI"),
    "licence not quoted": (TABLES, "| a | x | MIT |", "| a | x | MIT-0 |", INSTALLED, "'MIT' not quoted in 'MIT-0'"),
    "run package not in the manifest": (RUN, '"1.0"', '"2.0"', "test_every_run_record_package_is_in_the_manifest", "run.json: a==2.0"),
    "pin without its row": (TABLES, "tag `v1`", "tag `v2`", PINS, "github.com/o/k tag `v1`"),
    "http Source link": (TABLES, "https://huggingface.co/o/m |", "http://huggingface.co/o/m |", PINS, "huggingface.co/o/m `"),
    "Source link with a query": (TABLES, "/o/m |", "/o/m?x=1 |", PINS, "huggingface.co/o/m `"),
    "Source link with a fragment": (TABLES, "/o/m |", "/o/m#x |", PINS, "huggingface.co/o/m `"),
    "Source link with a space": (TABLES, "/o/m |", "/o/m/ x |", PINS, "huggingface.co/o/m `"),
    "file in a folder without a row": (SCRIPT, APPEND, 'download_hf "$A_REPO" "$A_REV" "x/f" f\n', OWN, "'x': 0 rows"),
    "two rows for one folder": (TABLES, "| v | x |", f"| w | x | MIT | ok | https://huggingface.co/o/v/blob/main/d/v/e | `{REV}` |\n| v | x |", OWN, "'d/v': 2 rows"),
    "file of another repository": (TABLES, "https://huggingface.co/o/m |", "https://huggingface.co/o/n |", OWN, f"o/m `{REV}` '': 0 rows"),
    "file at another revision": (TABLES, "https://huggingface.co/o/m | `", "https://huggingface.co/o/m | `1", OWN, f"o/m `{REV}` '': 0 rows"),
    "link to a folder": (TABLES, "/blob/main/d/v/c", "/tree/main/d/v/c", OWN, "'d/v': 0 rows"),
    "link to a ref": (TABLES, "https://huggingface.co/o/m |", "https://huggingface.co/o/m/blob/main |", OWN, "'': 0 rows"),
    "release file without its name": (SCRIPT, APPEND, 'curl -O "https://github.com/o/k/releases/download/$K_RELEASE/j.onnx"\n', OWN, "'j.onnx': 0 rows"),
    "action without a row": (WORKFLOW, "o/a@v1", "o/b@v1", ACTIONS, "o/b@v1"),
    "action with another ref": (TABLES, "| `v1` |", "| `v2` |", ACTIONS, "o/a@v1"),
    # the environment that runs the suite
    "unlisted distribution": (
        "site/example_package-1.0.dist-info/METADATA",
        APPEND,
        "Name: example-package\nVersion: 1.0\n",
        "test_every_distribution_of_this_environment_has_a_row",
        "example-package",
    ),
    "installed from a URL": (
        "site/a-1.0.dist-info/direct_url.json",
        APPEND,
        '{"url": "https://example.org/a-1.0-py3-none-any.whl", "archive_info": {}}',
        "test_every_distribution_of_this_environment_has_a_row",
        r"installed from a URL: \['a'\]",
    ),
}
"""``{case: (file, old, new, reader, message)}``: ``old`` is replaced by ``new`` once."""
FIRST_EDITS = {
    "pin without a name": ((TABLES, "| PyTorch |", "| `` | x | BSD | ok | s | 2.0 (PyPI) |\n| PyTorch |"),),
    "pin without a version": ((TABLES, "2.0 (PyPI)", "; 2.0 (PyPI)"),),
}
"""``{case: ((file, old, new), ...)}``: edits made before the edit of the case, as above."""


@pytest.fixture
def tree(tmp_path, monkeypatch):
    """Write ``TREE`` under ``tmp_path``, point the paths of ``test_third_party`` there, and set ``REGISTRIES``."""
    for name, text in TREE.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text, encoding="utf-8")
    for name, value in {
        **REGISTRIES,
        "THIRD_PARTY": tmp_path / TABLES,
        "PYPROJECT": tmp_path / TOML,
        "RESULTS": tmp_path / "results",
        "MANIFEST": tmp_path / MANIFEST,
        "COLAB": tmp_path / "colab",
        "WORKFLOWS": tmp_path / "workflows",
        "ENVIRONMENT": [str(tmp_path / "site")],
        "UNRECORDED_EXTRAS": ("wake",),
    }.items():
        monkeypatch.setattr(reader, name, value)
    return tmp_path


def test_the_valid_inputs_pass(tree):
    for name in READERS:
        getattr(reader, name)()


@pytest.mark.parametrize("case", CASES)
def test_a_broken_rule_fails(tree, case):
    *edit, function, message = CASES[case]
    for name, old, new in (*FIRST_EDITS.get(case, ()), edit):
        path = tree / name
        text = path.read_text(encoding="utf-8") if path.exists() else ""
        if old is APPEND:
            text += new
        else:
            assert text.count(old) == 1, f"{case}: {old!r} is not in {name} once"
            text = text.replace(old, new)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    with pytest.raises(AssertionError, match=message):
        getattr(reader, function)()


@pytest.mark.parametrize(
    ("registry", "name", "files"),
    [("stt", "BACKEND_FILES", {"a": ("f", "x/f")}), ("tts", "BACKEND_FILES", {"a": ("f", "x/f")}), ("tts", "ASR_FILES", ("f", "x/f"))],
)
def test_a_registry_file_in_a_folder_fails(tree, monkeypatch, registry, name, files):
    """A file of ``stt.BACKEND_FILES``, ``tts.BACKEND_FILES`` or ``tts.ASR_FILES`` with a ``/`` fails."""
    monkeypatch.setattr(getattr(reader, registry), name, files)
    with pytest.raises(AssertionError, match=r"registry files in a folder: \['x/f'\]"):
        reader._downloaded_files()
