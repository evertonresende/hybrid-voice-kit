import re
import shutil
import subprocess
from pathlib import Path

import pytest

from hybrid_voice_kit.decision.train import BACKBONES

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = sorted((ROOT / "colab").glob("*.sh"))
M3_SCRIPT = ROOT / "colab" / "m3_train.sh"

BASH = shutil.which("bash")


def _text(path):
    return path.read_text(encoding="utf-8")


def _joined(path):
    """Return the script with its line continuations folded into one line."""
    return re.sub(r"\\\n\s*", " ", _text(path))


def _body(text, subcommand):
    """Return the lines of the ``case`` branch of ``subcommand``."""
    lines = []
    inside = False
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith(f"{subcommand})"):
            inside = True
            lines.append(stripped[len(subcommand) + 1 :])
            continue
        if inside:
            if stripped == ";;":
                break
            lines.append(stripped)
    return "\n".join(lines)


def test_the_colab_scripts_exist():
    assert M3_SCRIPT.is_file(), "colab/m3_train.sh is missing"


@pytest.mark.skipif(BASH is None, reason="bash is not installed")
@pytest.mark.parametrize("script", SCRIPTS, ids=lambda path: path.name)
def test_bash_syntax_passes(script):
    result = subprocess.run(
        [BASH, "-n", str(script)], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr


def test_m3_train_names_a_registered_backbone():
    named = [backbone for backbone in BACKBONES if backbone in _text(M3_SCRIPT)]
    assert named, f"colab/m3_train.sh names no backbone of {sorted(BACKBONES)}"


def test_m3_train_has_the_three_subcommands():
    text = _text(M3_SCRIPT)
    for subcommand in ("setup", "smoke", "full"):
        assert f"{subcommand})" in text, f"colab/m3_train.sh has no {subcommand} branch"
        assert _body(text, subcommand).strip(), f"the {subcommand} branch is empty"


def test_m3_train_stops_on_error_and_never_clones_or_commits():
    text = _text(M3_SCRIPT)
    assert "set -euo pipefail" in text
    for forbidden in ("git clone", "git commit", "git push", "git checkout", "TOKEN"):
        assert forbidden not in text, f"colab/m3_train.sh must not hold {forbidden!r}"


def test_m3_train_writes_only_under_out_and_data():
    text = _joined(M3_SCRIPT)
    variables = dict(re.findall(r'^([A-Z_]+)="([^"]*)"', text, flags=re.MULTILINE))
    written = re.findall(r"--(?:out|result|out-dir|data)[ =](\S+)", text)
    assert written, "colab/m3_train.sh writes no path"
    for path in written:
        path = path.strip('"\'')
        path = variables.get(path.lstrip("$"), path)
        assert path.startswith(("out/", "data/")), f"{path} is outside out/ and data/"


def test_m3_train_smoke_limits_the_rows_and_full_does_not():
    text = _text(M3_SCRIPT)
    assert "--limit" in _body(text, "smoke")
    assert "--limit" not in _body(text, "full")
    assert "out/smoke/decision_v0.json" in _body(text, "smoke")
    assert "out/results/decision_v0.json" in _body(text, "full")
