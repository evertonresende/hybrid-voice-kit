"""Each reading rule of ``test_third_party`` fails on an input that breaks it.

A case writes small valid inputs to a temporary folder, makes one edit, points
the path constants of ``test_third_party`` there and expects one reader to fail
with the message of one rule; without that rule the case fails. Each pattern
alternative that finds a token has its own case. Why: "Round 9 of T24" in
``docs/PLAN.md``.
"""

import pytest

import test_third_party as reader

REV = "0123456789abcdef0123456789abcdef01234567"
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
        "## Models, voices and datasets\n\n| Name | Licence |\n|---|---|\n| m | MIT |\n\n"
        "## Runtimes and phonemizers\n\n| Name | Licence |\n|---|---|\n| r | MIT |\n\n"
        "## Installed dependencies\n\n| Name | Licence |\n|---|---|\n| a | MIT |\n\n"
        "## CI actions\n\n| Action | Licence |\n|---|---|\n| o/a | MIT |\n"
    ),
    "pyproject.toml": (
        '[build-system]\nrequires = ["a"]\n\n'
        '[project]\ndependencies = ["a==1.0"]\n\n'
        '[project.optional-dependencies]\ndev = ["a"]\n'
    ),
    "results/installed.json": (
        '{"records": {"local-dev": "l", "t23b": "t"}, "rule": "r", "distributions": [\n'
        f"{LOCAL},\n{T23B}\n]}}\n"
    ),
    "results/run.json": '{"run": {"packages": {"a": "1.0"}}, "score_run": null}\n',
    "colab/a.sh": (
        'A_REPO="o/m"\n'
        f'A_REV="{REV}"\n'
        'K_RELEASE="v1"\n'
        "download_hf() {\n"
        f"{HF_URL}"
        "}\n"
        'download_hf "$A_REPO" "$A_REV" f f\n'
        'curl -O "https://github.com/o/k/releases/download/$K_RELEASE/k.onnx"\n'
    ),
    "workflows/tests.yml": "jobs:\n  tests:\n    steps:\n      - uses: o/a@v1\n",
    "site/a-1.0.dist-info/METADATA": "Name: a\nVersion: 1.0\n",
    "site/hybrid_voice_kit-0.1.0.dist-info/METADATA": "Name: hybrid-voice-kit\nVersion: 0.1.0\n",
    "site/hybrid_voice_kit-0.1.0.dist-info/direct_url.json": '{"url": "file:///p", "dir_info": {"editable": true}}',
}
"""The valid inputs, each file at its path in the temporary folder."""

READERS = (
    "_sections",
    "_distribution_rows",
    "_requirements",
    "_manifest",
    "_scripts",
    "_pinned_downloads",
    "_ci_actions",
    "test_the_manifest_is_well_formed",
    "test_the_manifest_holds_every_recorded_requirement",
    "test_every_run_record_package_is_in_the_manifest",
    "test_every_distribution_of_this_environment_has_a_row",
)
"""Every reader a case calls; on the valid inputs, none of them fails."""

TABLES = "THIRD_PARTY.md"
TOML = "pyproject.toml"
MANIFEST = "results/installed.json"
RUN = "results/run.json"
SCRIPT = "colab/a.sh"
WORKFLOW = "workflows/tests.yml"
APPEND = None
"""As the ``old`` of an edit: add ``new`` at the end of the file, or create it."""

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
    "row after its table": (TABLES, "| a | MIT |\n", "| a | MIT |\n\nnote\n\n| b | MIT |\n", "_sections", "an unread row"),
    "no blank line": (TABLES, "| a | MIT |\n", "| a | MIT |\nnote\n", "_sections", "no blank line"),
    "one row": (TABLES, APPEND, "\n## Notes\n\n| x |\n", "_sections", "a table of one row"),
    "no delimiter": (TABLES, "|---|---|\n| o/a |", "| x | y |\n| o/a |", "_sections", "no delimiter row"),
    "cell count": (TABLES, "| o/a | MIT |", "| o/a | MIT | x |", "_sections", "another cell count"),
    "row without its last pipe": (TABLES, "| a | MIT |", "| a | MIT", "_sections", "an unread row"),
    "delimiter with a suffix": (TABLES, "|---|---|\n| o/a |", "|---|---x|\n| o/a |", "_sections", "no delimiter row"),
    "two rows": (TABLES, "| a | MIT |", "| a | MIT |\n| a | GPL |", "_distribution_rows", "two rows for 'a'"),
    "two PEP 503 rows": (TABLES, "| a | MIT |", "| a | MIT |\n| R | MIT |", "_distribution_rows", "two rows for 'r'"),
    # pyproject.toml
    "top-level table": (TOML, APPEND, '\n[dependency-groups]\nx = ["b"]\n', "_requirements", "another top-level table"),
    "not a list": (TOML, 'dev = ["a"]', 'dev = "a"', "_requirements", "dev: not a list"),
    "not strings": (TOML, 'dev = ["a"]', "dev = [1]", "_requirements", "dev: not a list of strings"),
    "an @": (TOML, 'dev = ["a"]', 'dev = ["a @ https://example.org/a.whl"]', "_requirements", "dev: a requirement with an @"),
    "unread pin": (TOML, '"a==1.0"', '"a == 1.0"', "test_the_manifest_holds_every_recorded_requirement", "unread pin"),
    "pin with a suffix": (TOML, '"a==1.0"', '"a==1.0;x"', "test_the_manifest_holds_every_recorded_requirement", "unread pin"),
    # the manifest
    "repeated key": (MANIFEST, '"rule": "r"', '"rule": "r", "rule": "s"', "_manifest", "a repeated key"),
    "top keys": (MANIFEST, '"rule": "r"', '"rule": "r", "x": 1', "test_the_manifest_is_well_formed", "^top keys"),
    "records list": (MANIFEST, '{"local-dev": "l", "t23b": "t"}', '["local-dev", "t23b"]', "test_the_manifest_is_well_formed", "^records"),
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
    "REPO expansion": (SCRIPT, APPEND, 'echo "${A_REPO%/*}"\n', "_pinned_downloads", "unread A_REPO"),
    "REV expansion": (SCRIPT, APPEND, 'echo "${A_REV:0:7}"\n', "_pinned_downloads", "unread A_REV"),
    "RELEASE expansion": (SCRIPT, APPEND, 'echo "${K_RELEASE#v}"\n', "_pinned_downloads", "unread K_RELEASE"),
    "pin word in a value": (SCRIPT, 'K_RELEASE="v1"', 'K_RELEASE="B_REV"', "_pinned_downloads", "unread B_REV"),
    "a REPO without its REV": (SCRIPT, APPEND, 'B_REPO="o/b"\n', "_pinned_downloads", "a _REPO without its _REV"),
    "release not assigned": (SCRIPT, "/download/$K_RELEASE/", "/download/$X_RELEASE/", "_pinned_downloads", "X_RELEASE not assigned"),
    # colab/*.sh, each alternative of the download calls
    "download_hf": (SCRIPT, APPEND, f'download_hf "o/m" "{REV}" f f\n', "_pinned_downloads", "unread call .download_hf"),
    "snapshot_download": (SCRIPT, APPEND, "snapshot_download(repo_id='o/m')\n", "_pinned_downloads", "unread call .snapshot_download"),
    "hf_hub_download": (SCRIPT, APPEND, "hf_hub_download('o/m', 'f')\n", "_pinned_downloads", "unread call .hf_hub_download"),
    "from_pretrained": (SCRIPT, APPEND, "from_pretrained('o/m')\n", "_pinned_downloads", "unread call .from_pretrained"),
    "huggingface-cli": (SCRIPT, APPEND, "huggingface-cli download o/m\n", "_pinned_downloads", "unread call .huggingface-cli"),
    "hf download": (SCRIPT, APPEND, "hf download o/m\n", "_pinned_downloads", "unread call .hf download"),
    # colab/*.sh, each anchor of the accepted download calls
    "argument suffix": (SCRIPT, APPEND, 'download_hf "$A_REPO" "$A_REV"0 f f\n', "_pinned_downloads", "unread call"),
    "REV of another pin": (SCRIPT, APPEND, f'{PIN_B}download_hf "$A_REPO" "$B_REV" f f\n', "_pinned_downloads", "unread call"),
    "revision of another pin": (SCRIPT, APPEND, f"{PIN_B}snapshot_download(repo_id='$A_REPO', revision='$B_REV')\n", "_pinned_downloads", "unread call"),
    "import as": (SCRIPT, APPEND, "from huggingface_hub import snapshot_download as s\n", "_pinned_downloads", "unread call"),
    "bare import": (SCRIPT, APPEND, "snapshot_download;\n", "_pinned_downloads", "unread call"),
    "one-line definition": (SCRIPT, APPEND, "download_hf() { :; }\n", "_pinned_downloads", "unread call"),
    # colab/*.sh, each alternative of the URLs
    "scheme": (SCRIPT, APPEND, "curl -O https://example.org/f\n", "_pinned_downloads", "unread URL 'https://example.org/f'"),
    "github.com": (SCRIPT, APPEND, "git clone github.com/o/r\n", "_pinned_downloads", "unread URL 'github.com/o/r'"),
    "huggingface.co": (SCRIPT, APPEND, "echo huggingface.co/o/m\n", "_pinned_downloads", "unread URL 'huggingface.co/o/m'"),
    "upper-case host": (SCRIPT, APPEND, "echo HUGGINGFACE.CO/o/m\n", "_pinned_downloads", "unread URL 'HUGGINGFACE.CO/o/m'"),
    "release URL with a query": (SCRIPT, "/k.onnx", "/k.onnx?x=1", "_pinned_downloads", "unread URL"),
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


@pytest.fixture
def tree(tmp_path, monkeypatch):
    """Write ``TREE`` under ``tmp_path`` and point the inputs of ``test_third_party`` there."""
    for name, text in TREE.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text, encoding="utf-8")
    for constant, path in {
        "THIRD_PARTY": tmp_path / TABLES,
        "PYPROJECT": tmp_path / TOML,
        "RESULTS": tmp_path / "results",
        "MANIFEST": tmp_path / MANIFEST,
        "COLAB": tmp_path / "colab",
        "WORKFLOWS": tmp_path / "workflows",
        "ENVIRONMENT": [str(tmp_path / "site")],
    }.items():
        monkeypatch.setattr(reader, constant, path)
    return tmp_path


def test_the_valid_inputs_pass(tree):
    for name in READERS:
        getattr(reader, name)()


@pytest.mark.parametrize("case", CASES)
def test_a_broken_rule_fails(tree, case):
    name, old, new, function, message = CASES[case]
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
