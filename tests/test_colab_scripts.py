import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from hybrid_voice_kit.decision import dataset, train
from hybrid_voice_kit.decision.train import BACKBONES

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = sorted((ROOT / "colab").glob("*.sh"))
M3_SCRIPT = ROOT / "colab" / "m3_train.sh"

BASH = shutil.which("bash")

_STUB = """#!/bin/sh
name=${0##*/}
{
  printf '%s' "$name"
  for arg in "$@"; do
    printf '\\t%s' "$arg"
  done
  printf '\\n'
} >> "$STUB_LOG"
if [ "$name" = pip ]; then
  exit "${PIP_EXIT:-0}"
fi
exit "${PYTHON_EXIT:-0}"
"""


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


def _script_backbone():
    match = re.search(r'^BACKBONE="([^"]+)"', _text(M3_SCRIPT), flags=re.MULTILINE)
    assert match, "colab/m3_train.sh has no BACKBONE"
    return match.group(1)


BACKBONE = _script_backbone()


def _dataset_argv():
    return [
        "-m",
        "hybrid_voice_kit.decision.dataset",
        "--out",
        "data/decision_v0",
        "--seed",
        "0",
    ]


def _train_argv(subcommand):
    argv = [
        "-m",
        "hybrid_voice_kit.decision.train",
        "--backbone",
        BACKBONE,
        "--data",
        "data/decision_v0",
    ]
    if subcommand == "smoke":
        argv += [
            "--limit",
            "50",
            "--out-dir",
            "out/smoke/decision_v0",
            "--result",
            "out/smoke/decision_v0.json",
        ]
    else:
        argv += [
            "--out-dir",
            "out/decision_v0",
            "--result",
            "out/results/decision_v0.json",
        ]
    return argv


@pytest.fixture()
def fake_clone(tmp_path):
    """A minimal clone with the real script and stub ``pip``/``python`` on PATH."""
    repo = tmp_path / "clone"
    decision = repo / "src" / "hybrid_voice_kit" / "decision"
    (repo / "colab").mkdir(parents=True)
    decision.mkdir(parents=True)
    (repo / "data" / "decision_v0").mkdir(parents=True)
    (repo / "eval").mkdir(parents=True)
    shutil.copyfile(M3_SCRIPT, repo / "colab" / "m3_train.sh")
    (decision / "train.py").write_text("", encoding="utf-8")
    for name in ("train", "valid"):
        (repo / "data" / "decision_v0" / f"{name}.jsonl").write_text("", encoding="utf-8")
    (repo / "eval" / "decision_v0_test.jsonl").write_text("", encoding="utf-8")

    bin_dir = repo / "stub_bin"
    bin_dir.mkdir()
    for name in ("pip", "python"):
        stub = bin_dir / name
        stub.write_text(_STUB, encoding="utf-8")
        stub.chmod(0o755)
    return repo, bin_dir


def _run_script(repo, bin_dir, argv, *, cwd=None, pip_exit=0, python_exit=0):
    log = repo / "stub.log"
    if log.exists():
        log.unlink()
    env = dict(os.environ)
    env["PATH"] = f"{bin_dir}{os.pathsep}{env.get('PATH', '')}"
    env["STUB_LOG"] = str(log)
    env["PIP_EXIT"] = str(pip_exit)
    env["PYTHON_EXIT"] = str(python_exit)
    result = subprocess.run(
        [BASH, str(repo / "colab" / "m3_train.sh"), *argv],
        cwd=str(cwd if cwd is not None else repo),
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )
    calls = []
    if log.exists():
        for line in log.read_text(encoding="utf-8").splitlines():
            fields = line.split("\t")
            calls.append((fields[0], fields[1:]))
    return result, calls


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
    assert BACKBONE in BACKBONES, f"{BACKBONE} is not a registered backbone"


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


@pytest.mark.skipif(BASH is None, reason="bash is not installed")
@pytest.mark.parametrize("argv", [[], ["bogus"], ["full", "--limit", "5"]])
def test_m3_train_rejects_a_bad_argument_list(fake_clone, argv):
    repo, bin_dir = fake_clone
    result, calls = _run_script(repo, bin_dir, argv)
    assert result.returncode == 2
    assert "usage:" in result.stderr
    assert calls == []


@pytest.mark.skipif(BASH is None, reason="bash is not installed")
def test_m3_train_rejects_a_cwd_outside_the_clone(fake_clone, tmp_path):
    repo, bin_dir = fake_clone
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    result, calls = _run_script(repo, bin_dir, ["setup"], cwd=outside)
    assert result.returncode == 2
    assert "root of the clone" in result.stderr
    assert calls == []


@pytest.mark.skipif(BASH is None, reason="bash is not installed")
def test_m3_train_setup_installs_then_writes_the_dataset(fake_clone):
    repo, bin_dir = fake_clone
    result, calls = _run_script(repo, bin_dir, ["setup"])
    assert result.returncode == 0, result.stderr
    assert calls == [
        ("pip", ["install", "-e", ".[train]"]),
        ("python", _dataset_argv()),
    ]


@pytest.mark.skipif(BASH is None, reason="bash is not installed")
def test_m3_train_setup_stops_when_pip_fails(fake_clone):
    repo, bin_dir = fake_clone
    result, calls = _run_script(repo, bin_dir, ["setup"], pip_exit=7)
    assert result.returncode == 7
    assert [name for name, _ in calls] == ["pip"]


@pytest.mark.skipif(BASH is None, reason="bash is not installed")
@pytest.mark.parametrize("subcommand", ["smoke", "full"])
def test_m3_train_passes_the_train_flags(fake_clone, subcommand):
    repo, bin_dir = fake_clone
    result, calls = _run_script(repo, bin_dir, [subcommand])
    assert result.returncode == 0, result.stderr
    assert calls == [("python", _train_argv(subcommand))]


@pytest.mark.skipif(BASH is None, reason="bash is not installed")
@pytest.mark.parametrize("subcommand", ["smoke", "full"])
def test_m3_train_keeps_the_train_exit_code(fake_clone, subcommand):
    repo, bin_dir = fake_clone
    result, calls = _run_script(repo, bin_dir, [subcommand], python_exit=9)
    assert result.returncode == 9
    assert len(calls) == 1


@pytest.mark.skipif(BASH is None, reason="bash is not installed")
@pytest.mark.parametrize("subcommand", ["smoke", "full"])
@pytest.mark.parametrize(
    "missing",
    [
        "data/decision_v0/train.jsonl",
        "data/decision_v0/valid.jsonl",
        "eval/decision_v0_test.jsonl",
    ],
)
def test_m3_train_refuses_to_train_without_the_dataset(fake_clone, subcommand, missing):
    repo, bin_dir = fake_clone
    (repo / missing).unlink()
    result, calls = _run_script(repo, bin_dir, [subcommand])
    assert result.returncode == 2
    assert missing in result.stderr
    assert "run setup first" in result.stderr
    assert calls == []


@pytest.mark.skipif(BASH is None, reason="bash is not installed")
def test_the_dataset_argv_matches_the_real_parser(fake_clone, monkeypatch):
    repo, bin_dir = fake_clone
    _, calls = _run_script(repo, bin_dir, ["setup"])
    argv = next(args[2:] for name, args in calls if name == "python")
    captured = {}

    def fake_write_dataset(out, seed=0):
        captured["out"] = out
        captured["seed"] = seed
        return [], []

    monkeypatch.setattr(dataset, "write_dataset", fake_write_dataset)
    dataset.main(argv)
    assert captured == {"out": "data/decision_v0", "seed": 0}


@pytest.mark.skipif(BASH is None, reason="bash is not installed")
@pytest.mark.parametrize("subcommand", ["smoke", "full"])
def test_the_train_argv_matches_the_real_parser(fake_clone, monkeypatch, subcommand):
    repo, bin_dir = fake_clone
    _, calls = _run_script(repo, bin_dir, [subcommand])
    argv = next(args[2:] for name, args in calls if name == "python")
    captured = {}

    def fake_run(train_rows, valid_rows, test_rows, **kwargs):
        captured["kwargs"] = kwargs
        return {
            "test": {"accuracy": 0.0, "ece_before": 0.0, "ece_after": 0.0},
            "temperature": {"value": 0.0},
            "routing": {"tau": 0.0, "server_share": 0.0},
        }

    monkeypatch.setattr(train, "run", fake_run)
    monkeypatch.setattr(
        train, "read_rows", lambda path: [{"text": "x", "intent": "other"}]
    )
    train.main(argv, embedder=lambda texts, backbone: None)

    kwargs = captured["kwargs"]
    assert kwargs["backbone_id"] == BACKBONE
    if subcommand == "smoke":
        assert kwargs["out_dir"] == "out/smoke/decision_v0"
        assert kwargs["result_path"] == "out/smoke/decision_v0.json"
        assert kwargs["limit"] == 50
    else:
        assert kwargs["out_dir"] == "out/decision_v0"
        assert kwargs["result_path"] == "out/results/decision_v0.json"
        assert kwargs["limit"] is None
