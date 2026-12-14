import contextlib
import errno
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import tomllib
from pathlib import Path

import pytest

from hybrid_voice_kit.bench import fleurs as bench_fleurs
from hybrid_voice_kit.bench import stt as bench_stt
from hybrid_voice_kit.bench import tts as bench_tts
from hybrid_voice_kit.decision import dataset, train
from hybrid_voice_kit.decision.train import BACKBONES

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = sorted((ROOT / "colab").glob("*.sh"))
M2_SCRIPT = ROOT / "colab" / "m2_bench.sh"
M3_SCRIPT = ROOT / "colab" / "m3_train.sh"
M4_SCRIPT = ROOT / "colab" / "m4_run.sh"
R2_TTS_SCRIPT = ROOT / "colab" / "r2_tts_bench.sh"
THIRD_PARTY = ROOT / "THIRD_PARTY.md"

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
if [ "$name" = curl ]; then
  dest=""
  prev=""
  for arg in "$@"; do
    if [ "$prev" = "-o" ]; then
      dest="$arg"
    fi
    prev="$arg"
  done
  case "$dest" in
    *wake_v2*) code="${WAKE_CURL_EXIT:-0}" ;;
    *) code="${CURL_EXIT:-0}" ;;
  esac
  if [ -n "$dest" ]; then
    printf 'body' > "$dest"
  fi
  exit "$code"
fi
if [ "$name" = python ]; then
  case " $* " in
    *" os.replace("*)
      wake=""
      for arg in "$@"; do
        case "$arg" in *wake_v2*) wake=1 ;; esac
      done
      if [ -n "$wake" ] && [ -n "${WAKE_PROMOTE_EXIT:-}" ]; then
        exit "$WAKE_PROMOTE_EXIT"
      fi
      exec "${REAL_PYTHON:-python3}" "$@"
      ;;
  esac
  prev=""
  for arg in "$@"; do
    if [ "$prev" = "--ready-file" ]; then
      printf 'http://127.0.0.1:9999\\n' > "$arg"
    fi
    prev="$arg"
    if [ "$arg" = score ]; then
      exit "${SCORE_EXIT:-0}"
    fi
    if [ "$arg" = turns ]; then
      exit "${TURNS_EXIT:-${PYTHON_EXIT:-0}}"
    fi
  done
fi
exit "${PYTHON_EXIT:-0}"
"""


def _text(path):
    return path.read_text(encoding="utf-8")


def _joined(path):
    """Return the script with its line continuations folded into one line."""
    return re.sub(r"\\\n\s*", " ", _text(path))


def _is_import_check(call, *needles):
    """Return True when the stub call is the one-line ``python -c`` check."""
    name, args = call
    return (
        name == "python"
        and len(args) == 2
        and args[0] == "-c"
        and all(needle in args[1] for needle in needles)
    )


def _extras_with_torch():
    with open(ROOT / "pyproject.toml", "rb") as handle:
        extras = tomllib.load(handle)["project"]["optional-dependencies"]
    return {
        name
        for name, deps in extras.items()
        if any(re.split(r"[<>=!~ ]", dep, maxsplit=1)[0] == "torch" for dep in deps)
    }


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
    env["HOME"] = str(repo / "home")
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
    assert calls[0] == ("pip", ["install", "-e", ".[train]"])
    assert calls[1] == (
        "pip",
        ["uninstall", "-y", "torchaudio", "torchvision", "torchao"],
    )
    assert _is_import_check(calls[2], "transformers.models.qwen2.modeling_qwen2")
    assert calls[3] == ("python", _dataset_argv())
    assert len(calls) == 4


@pytest.mark.skipif(BASH is None, reason="bash is not installed")
def test_m3_train_setup_stops_when_the_import_check_fails(fake_clone):
    repo, bin_dir = fake_clone
    result, calls = _run_script(repo, bin_dir, ["setup"], python_exit=9)
    assert result.returncode == 9
    assert [name for name, _ in calls] == ["pip", "pip", "python"]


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
    argv = next(
        args[2:]
        for name, args in calls
        if name == "python"
        and args[:2] == ["-m", "hybrid_voice_kit.decision.dataset"]
    )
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


FLEURS_ARGV = [
    "-m",
    "hybrid_voice_kit.bench.fleurs",
    "--out",
    "data/fleurs_pt_br",
    "--n",
    "200",
    "--seed",
    "0",
]


@pytest.fixture()
def m2_clone(tmp_path):
    """A minimal clone with the real M2 script and stub tools on PATH."""
    repo = tmp_path / "clone"
    bench = repo / "src" / "hybrid_voice_kit" / "bench"
    (repo / "colab").mkdir(parents=True)
    bench.mkdir(parents=True)
    shutil.copyfile(M2_SCRIPT, repo / "colab" / "m2_bench.sh")
    (bench / "stt.py").write_text("", encoding="utf-8")
    fleurs_dir = repo / "data" / "fleurs_pt_br"
    fleurs_dir.mkdir(parents=True)
    (fleurs_dir / "manifest.jsonl").write_text("", encoding="utf-8")

    bin_dir = repo / "stub_bin"
    bin_dir.mkdir()
    for name in ("pip", "python", "curl", "nvidia-smi"):
        stub = bin_dir / name
        stub.write_text(_STUB, encoding="utf-8")
        stub.chmod(0o755)
    nproc = bin_dir / "nproc"
    nproc.write_text("#!/bin/sh\necho 8\n", encoding="utf-8")
    nproc.chmod(0o755)
    return repo, bin_dir


def _run_m2(
    repo,
    bin_dir,
    argv,
    *,
    cwd=None,
    pip_exit=0,
    curl_exit=0,
    python_exit=0,
    score_exit=0,
    extra=None,
):
    log = repo / "stub.log"
    if log.exists():
        log.unlink()
    env = dict(os.environ)
    env["PATH"] = f"{bin_dir}{os.pathsep}{env.get('PATH', '')}"
    env["HOME"] = str(repo / "home")
    env["STUB_LOG"] = str(log)
    env["PIP_EXIT"] = str(pip_exit)
    env["CURL_EXIT"] = str(curl_exit)
    env["PYTHON_EXIT"] = str(python_exit)
    env["SCORE_EXIT"] = str(score_exit)
    env.pop("THREADS", None)
    if extra:
        env.update(extra)
    result = subprocess.run(
        [BASH, str(repo / "colab" / "m2_bench.sh"), *argv],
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


def _m2_downloads(calls):
    """Return the destination and URL of every stub curl call."""
    dests, urls = [], []
    for name, args in calls:
        if name != "curl":
            continue
        index = args.index("-o")
        dests.append(args[index + 1])
        urls.append(args[index + 2])
    return dests, urls


def test_the_m2_script_exists():
    assert M2_SCRIPT.is_file(), "colab/m2_bench.sh is missing"


def test_m2_bench_has_the_three_subcommands():
    text = _text(M2_SCRIPT)
    for subcommand in ("setup", "stt", "tts"):
        assert f"{subcommand})" in text, f"colab/m2_bench.sh has no {subcommand} branch"


def test_m2_bench_names_every_backend_and_voice():
    text = _text(M2_SCRIPT)
    for backend_id in bench_stt.BACKENDS:
        assert backend_id in text, f"colab/m2_bench.sh does not name {backend_id}"
    for voice_id in bench_tts.VOICES:
        assert voice_id in text, f"colab/m2_bench.sh does not name {voice_id}"


def test_every_revision_in_the_colab_scripts_is_in_third_party():
    third_party = _text(THIRD_PARTY)
    for script in SCRIPTS:
        revisions = set(re.findall(r"\b[0-9a-f]{40}\b", _text(script)))
        for revision in sorted(revisions):
            assert revision in third_party, (
                f"{script.name} pins {revision}, which is not in THIRD_PARTY.md"
            )


def test_every_script_that_installs_torch_uninstalls_the_stale_extensions():
    torch_extras = _extras_with_torch()
    assert torch_extras, "no extra names torch; the test would prove nothing"
    for script in SCRIPTS:
        lines = _text(script).splitlines()
        for index, line in enumerate(lines):
            match = re.search(r"pip install -e '\.\[([^\]]+)\]'", line)
            if not match:
                continue
            names = {name.strip() for name in match.group(1).split(",")}
            if not names & torch_extras:
                continue
            later = lines[index + 1 :]
            assert any(
                "pip uninstall -y torchaudio torchvision torchao" in entry
                for entry in later
            ), f"{script.name} installs torch but keeps the stale torch extensions"


def test_m2_bench_stops_on_error_and_never_clones_or_commits():
    text = _text(M2_SCRIPT)
    assert "set -euo pipefail" in text
    for forbidden in ("git clone", "git commit", "git push", "git checkout", "TOKEN"):
        assert forbidden not in text, f"colab/m2_bench.sh must not hold {forbidden!r}"


@pytest.mark.skipif(BASH is None, reason="bash is not installed")
@pytest.mark.parametrize(
    "argv",
    [
        [],
        ["bogus"],
        ["setup", "--limit", "5"],
        ["stt", "--limit"],
        ["tts", "--limit", "x"],
        ["stt", "--bogus"],
    ],
)
def test_m2_bench_rejects_a_bad_argument_list(m2_clone, argv):
    repo, bin_dir = m2_clone
    result, calls = _run_m2(repo, bin_dir, argv)
    assert result.returncode == 2
    assert result.stderr.strip()
    assert calls == []


@pytest.mark.skipif(BASH is None, reason="bash is not installed")
def test_m2_bench_rejects_a_cwd_outside_the_clone(m2_clone, tmp_path):
    repo, bin_dir = m2_clone
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    result, calls = _run_m2(repo, bin_dir, ["setup"], cwd=outside)
    assert result.returncode == 2
    assert "root of the clone" in result.stderr
    assert calls == []


@pytest.mark.skipif(BASH is None, reason="bash is not installed")
def test_m2_bench_setup_installs_downloads_and_writes_the_sample(m2_clone):
    repo, bin_dir = m2_clone
    result, calls = _run_m2(repo, bin_dir, ["setup"])
    assert result.returncode == 0, result.stderr
    assert calls[0] == ("pip", ["install", "-e", ".[bench]"])
    assert calls[1] == (
        "pip",
        ["uninstall", "-y", "torchaudio", "torchvision", "torchao"],
    )
    assert _is_import_check(
        calls[2], "modeling_whisper", "processing_whisper", "transformers.pipelines"
    )
    assert calls[-2] == ("python", FLEURS_ARGV)
    assert calls[-1] == ("nvidia-smi", ["-L"])
    assert {name for name, _ in calls[3:-2]} == {"curl"}
    assert "nproc 8" in result.stdout


@pytest.mark.skipif(BASH is None, reason="bash is not installed")
def test_m2_bench_setup_downloads_exactly_the_files_the_loaders_check(m2_clone):
    repo, bin_dir = m2_clone
    _, calls = _run_m2(repo, bin_dir, ["setup"])
    dests, _urls = _m2_downloads(calls)
    assert dests, "colab/m2_bench.sh downloads nothing"

    expected_all = {
        str(Path("models") / "stt" / backend_id / name)
        for backend_id, files in bench_stt.BACKEND_FILES.items()
        for name in files
    }
    expected_all |= {
        str(Path("models") / "asr" / "whisper-large-v3" / name)
        for name in bench_tts.ASR_FILES
    }
    expected_all |= {
        str(Path("models") / "tts" / name)
        for voice_id in bench_tts.VOICES
        for name in bench_tts.BACKEND_FILES[voice_id]
    }

    assert len(dests) == len(set(dests)), f"duplicated downloads: {sorted(dests)}"
    assert set(dests) == expected_all


@pytest.mark.skipif(BASH is None, reason="bash is not installed")
def test_m2_bench_setup_downloads_to_every_models_subdirectory_only(m2_clone):
    repo, bin_dir = m2_clone
    _, calls = _run_m2(repo, bin_dir, ["setup"])
    dests, _urls = _m2_downloads(calls)
    allowed = {("models", "stt"), ("models", "tts"), ("models", "asr")}
    for dest in dests:
        parts = Path(dest).parts
        assert parts[0] == "models", f"{dest} is outside models/"
        assert parts[:2] in allowed, f"{dest} is in an unexpected models/ subdirectory"


@pytest.mark.skipif(BASH is None, reason="bash is not installed")
def test_m2_bench_pins_every_download(m2_clone):
    repo, bin_dir = m2_clone
    _, calls = _run_m2(repo, bin_dir, ["setup"])
    _dests, urls = _m2_downloads(calls)
    assert urls
    for url in urls:
        if "/resolve/" in url:
            assert re.search(r"/resolve/[0-9a-f]{40}/", url), f"{url} is not pinned"
        else:
            assert "/releases/download/model-files-v1.1/" in url, f"{url} is not pinned"


@pytest.mark.skipif(BASH is None, reason="bash is not installed")
def test_m2_bench_setup_stops_when_pip_fails(m2_clone):
    repo, bin_dir = m2_clone
    result, calls = _run_m2(repo, bin_dir, ["setup"], pip_exit=7)
    assert result.returncode == 7
    assert [name for name, _ in calls] == ["pip"]


@pytest.mark.skipif(BASH is None, reason="bash is not installed")
def test_m2_bench_setup_stops_when_a_download_fails(m2_clone):
    repo, bin_dir = m2_clone
    result, calls = _run_m2(repo, bin_dir, ["setup"], curl_exit=6)
    assert result.returncode == 6
    assert [name for name, _ in calls] == ["pip", "pip", "python", "curl"]
    assert "whisper-small-ct2" in calls[3][1][-2]


@pytest.mark.skipif(BASH is None, reason="bash is not installed")
def test_m2_bench_setup_stops_when_the_import_check_fails(m2_clone):
    repo, bin_dir = m2_clone
    result, calls = _run_m2(repo, bin_dir, ["setup"], python_exit=9)
    assert result.returncode == 9
    assert [name for name, _ in calls] == ["pip", "pip", "python"]


@pytest.mark.skipif(BASH is None, reason="bash is not installed")
@pytest.mark.parametrize("limit", [None, "5"])
def test_m2_bench_stt_runs_every_backend(m2_clone, limit):
    repo, bin_dir = m2_clone
    argv = ["stt"] + ([] if limit is None else ["--limit", limit])
    result, calls = _run_m2(repo, bin_dir, argv)
    assert result.returncode == 0, result.stderr

    out_dir = "out/smoke" if limit is not None else "out/results"
    expected = []
    for backend_id in bench_stt.BACKENDS:
        args = [
            "-m",
            "hybrid_voice_kit.bench.stt",
            "--backend",
            backend_id,
            "--manifest",
            "data/fleurs_pt_br/manifest.jsonl",
            "--out",
            f"{out_dir}/stt-{backend_id}.json",
            "--threads",
            "2",
        ]
        if limit is not None:
            args += ["--limit", limit]
        expected.append(("python", args))

    assert len(calls) == len(expected)
    assert sorted(calls) == sorted(expected)


@pytest.mark.skipif(BASH is None, reason="bash is not installed")
@pytest.mark.parametrize("python_exit", [2, 9, 137])
def test_m2_bench_stt_stops_and_names_the_failed_backend(m2_clone, python_exit):
    repo, bin_dir = m2_clone
    result, calls = _run_m2(repo, bin_dir, ["stt"], python_exit=python_exit)
    assert result.returncode == python_exit
    assert len(calls) == 1
    failed = calls[0][1][calls[0][1].index("--backend") + 1]
    assert failed in bench_stt.BACKENDS
    assert failed in result.stderr


@pytest.mark.skipif(BASH is None, reason="bash is not installed")
@pytest.mark.parametrize("limit", [None, "5"])
def test_m2_bench_tts_synthesizes_then_scores_every_voice(m2_clone, limit):
    repo, bin_dir = m2_clone
    argv = ["tts"] + ([] if limit is None else ["--limit", limit])
    result, calls = _run_m2(repo, bin_dir, argv)
    assert result.returncode == 0, result.stderr

    out_dir = "out/smoke" if limit is not None else "out/results"
    expected = []
    for voice_id in bench_tts.VOICES:
        synth = [
            "-m",
            "hybrid_voice_kit.bench.tts",
            "synth",
            "--voice",
            voice_id,
            "--manifest",
            "data/fleurs_pt_br/manifest.jsonl",
            "--out",
            f"out/tts/{voice_id}",
            "--result",
            f"{out_dir}/tts-{voice_id}.json",
            "--threads",
            "2",
        ]
        if limit is not None:
            synth += ["--limit", limit]
        expected.append(("python", synth))
        expected.append(
            (
                "python",
                [
                    "-m",
                    "hybrid_voice_kit.bench.tts",
                    "score",
                    "--manifest",
                    "data/fleurs_pt_br/manifest.jsonl",
                    "--audio-dir",
                    f"out/tts/{voice_id}",
                    "--result",
                    f"{out_dir}/tts-{voice_id}.json",
                    "--asr-device",
                    "0",
                ],
            )
        )

    assert calls == expected


@pytest.mark.skipif(BASH is None, reason="bash is not installed")
@pytest.mark.parametrize("python_exit", [2, 9, 137])
def test_m2_bench_tts_stops_and_names_the_failed_voice_in_synth(m2_clone, python_exit):
    repo, bin_dir = m2_clone
    result, calls = _run_m2(repo, bin_dir, ["tts"], python_exit=python_exit)
    assert result.returncode == python_exit
    assert len(calls) == 1
    failed = calls[0][1][calls[0][1].index("--voice") + 1]
    assert failed in bench_tts.VOICES
    assert failed in result.stderr
    assert "synth" in result.stderr


@pytest.mark.skipif(BASH is None, reason="bash is not installed")
@pytest.mark.parametrize("score_exit", [2, 9, 137])
def test_m2_bench_tts_stops_and_names_the_failed_voice_in_score(m2_clone, score_exit):
    repo, bin_dir = m2_clone
    result, calls = _run_m2(repo, bin_dir, ["tts"], score_exit=score_exit)
    assert result.returncode == score_exit
    assert len(calls) == 2
    assert calls[0][1][calls[0][1].index("synth")] == "synth"
    assert calls[1][1][calls[1][1].index("score")] == "score"
    failed = calls[0][1][calls[0][1].index("--voice") + 1]
    assert failed in bench_tts.VOICES
    assert failed in result.stderr
    assert "score" in result.stderr


@pytest.mark.skipif(BASH is None, reason="bash is not installed")
def test_m2_bench_honours_the_threads_override(m2_clone):
    repo, bin_dir = m2_clone
    result, calls = _run_m2(repo, bin_dir, ["stt"], extra={"THREADS": "3"})
    assert result.returncode == 0, result.stderr
    assert calls
    for _name, args in calls:
        assert args[args.index("--threads") + 1] == "3"


@pytest.mark.skipif(BASH is None, reason="bash is not installed")
def test_m2_bench_stops_when_nproc_is_smaller_than_threads(m2_clone):
    repo, bin_dir = m2_clone
    (bin_dir / "nproc").write_text("#!/bin/sh\necho 1\n", encoding="utf-8")
    result, calls = _run_m2(repo, bin_dir, ["stt"])
    assert result.returncode == 2
    assert "fewer than THREADS" in result.stderr
    assert calls == []


@pytest.mark.skipif(BASH is None, reason="bash is not installed")
@pytest.mark.parametrize("threads", ["0", "abc", "-1"])
@pytest.mark.parametrize("subcommand", ["stt", "tts"])
def test_m2_bench_rejects_a_bad_threads_value(m2_clone, subcommand, threads):
    repo, bin_dir = m2_clone
    result, calls = _run_m2(repo, bin_dir, [subcommand], extra={"THREADS": threads})
    assert result.returncode == 2
    assert "THREADS" in result.stderr
    assert calls == []


@pytest.mark.skipif(BASH is None, reason="bash is not installed")
@pytest.mark.parametrize("subcommand", ["stt", "tts"])
def test_m2_bench_asks_for_the_manifest_before_running_any_backend(m2_clone, subcommand):
    repo, bin_dir = m2_clone
    (repo / "data" / "fleurs_pt_br" / "manifest.jsonl").unlink()
    result, calls = _run_m2(repo, bin_dir, [subcommand])
    assert result.returncode == 2
    assert "manifest.jsonl" in result.stderr
    assert "run setup first" in result.stderr
    assert calls == []


@pytest.mark.skipif(BASH is None, reason="bash is not installed")
def test_the_fleurs_argv_matches_the_real_parser(m2_clone, monkeypatch):
    repo, bin_dir = m2_clone
    _, calls = _run_m2(repo, bin_dir, ["setup"])
    argv = next(
        args[2:]
        for name, args in calls
        if name == "python" and args[:2] == ["-m", "hybrid_voice_kit.bench.fleurs"]
    )
    captured = {}

    def fake_download(out, n=200, seed=0, revision=None):
        captured["out"] = out
        captured["n"] = n
        captured["seed"] = seed
        return []

    monkeypatch.setattr(bench_fleurs, "download", fake_download)
    bench_fleurs.main(argv)
    assert captured == {"out": "data/fleurs_pt_br", "n": 200, "seed": 0}


@pytest.mark.skipif(BASH is None, reason="bash is not installed")
@pytest.mark.parametrize("limit", [None, "5"])
def test_the_stt_argv_matches_the_real_parser(m2_clone, monkeypatch, limit):
    repo, bin_dir = m2_clone
    argv = ["stt"] + ([] if limit is None else ["--limit", limit])
    _, calls = _run_m2(repo, bin_dir, argv)
    captured = []

    def fake_run(backend_id, rows, **kwargs):
        captured.append({"backend_id": backend_id, **kwargs})
        return {"summary": {"scored": 0, "n": 0, "failures": 0, "wer": 0.0, "rtf_p50": 0.0}}

    monkeypatch.setattr(bench_stt, "run", fake_run)
    monkeypatch.chdir(repo)
    for _name, args in calls:
        bench_stt.main(args[2:])

    assert len(captured) == len(bench_stt.BACKENDS)
    for entry in captured:
        assert entry["backend_id"] in bench_stt.BACKENDS
        assert entry["threads"] == 2
        assert entry["limit"] == (None if limit is None else 5)


@pytest.mark.skipif(BASH is None, reason="bash is not installed")
@pytest.mark.parametrize("limit", [None, "5"])
def test_the_tts_argv_matches_the_real_parser(m2_clone, monkeypatch, limit):
    repo, bin_dir = m2_clone
    argv = ["tts"] + ([] if limit is None else ["--limit", limit])
    _, calls = _run_m2(repo, bin_dir, argv)
    synth_calls, score_calls = [], []

    def fake_synth(voice_id, rows, out_dir, **kwargs):
        synth_calls.append({"voice_id": voice_id, "out_dir": out_dir, **kwargs})
        return {"synth": {"synthesized": 0, "n": 0, "failures": 0, "rtf_p50": 0.0}}

    def fake_score(document, rows, audio_dir, **kwargs):
        score_calls.append({"audio_dir": audio_dir, **kwargs})
        return {"score": {"scored": 0, "n": 0, "failures": 0, "wer": 0.0, "floor_wer": 0.0}}

    monkeypatch.setattr(bench_tts, "synth", fake_synth)
    monkeypatch.setattr(bench_tts, "score", fake_score)
    monkeypatch.chdir(repo)
    for _name, args in calls:
        bench_tts.main(args[2:])

    assert len(synth_calls) == len(bench_tts.VOICES)
    assert len(score_calls) == len(bench_tts.VOICES)
    for entry in synth_calls:
        assert entry["voice_id"] in bench_tts.VOICES
        assert entry["out_dir"] == f"out/tts/{entry['voice_id']}"
        assert entry["threads"] == 2
        assert entry["limit"] == (100 if limit is None else 5)
    for entry in score_calls:
        assert entry["audio_dir"].startswith("out/tts/")
        assert entry["asr_device"] == 0


M4_STT = "parakeet-v3-int8"
M4_TTS = "kokoro-pt-pf_dora"


@pytest.fixture()
def m4_clone(tmp_path):
    """A minimal clone with the real M4 script and stub tools on PATH.

    The M4 loop reads only ``out/turns/turns.json``; there is no FLEURS manifest
    here, because the script neither downloads nor requires one.
    """
    repo = tmp_path / "clone"
    pipeline = repo / "src" / "hybrid_voice_kit" / "pipeline"
    (repo / "colab").mkdir(parents=True)
    pipeline.mkdir(parents=True)
    shutil.copyfile(M4_SCRIPT, repo / "colab" / "m4_run.sh")
    (pipeline / "measure.py").write_text("", encoding="utf-8")
    turns_dir = repo / "out" / "turns"
    turns_dir.mkdir(parents=True)
    (turns_dir / "turns.json").write_text("[]", encoding="utf-8")
    (repo / "tests").mkdir()
    (repo / "tests" / "fake_llm.py").write_text("", encoding="utf-8")
    (repo / "out").mkdir(exist_ok=True)

    bin_dir = repo / "stub_bin"
    bin_dir.mkdir()
    for name in ("pip", "python", "curl", "nvidia-smi"):
        stub = bin_dir / name
        stub.write_text(_STUB, encoding="utf-8")
        stub.chmod(0o755)
    nproc = bin_dir / "nproc"
    nproc.write_text("#!/bin/sh\necho 8\n", encoding="utf-8")
    nproc.chmod(0o755)
    return repo, bin_dir


def _run_m4(
    repo,
    bin_dir,
    argv,
    *,
    cwd=None,
    pip_exit=0,
    curl_exit=0,
    python_exit=0,
    extra=None,
):
    log = repo / "stub.log"
    if log.exists():
        log.unlink()
    ready = repo / "out" / "server-url"
    ready.parent.mkdir(parents=True, exist_ok=True)
    ready.write_text("http://127.0.0.1:9999\n", encoding="utf-8")
    env = dict(os.environ)
    env["PATH"] = f"{bin_dir}{os.pathsep}{env.get('PATH', '')}"
    env["HOME"] = str(repo / "home")
    env["STUB_LOG"] = str(log)
    env["PIP_EXIT"] = str(pip_exit)
    env["CURL_EXIT"] = str(curl_exit)
    env["PYTHON_EXIT"] = str(python_exit)
    env["REAL_PYTHON"] = sys.executable
    env.pop("THREADS", None)
    if extra:
        env.update(extra)
    result = subprocess.run(
        [BASH, str(repo / "colab" / "m4_run.sh"), *argv],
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


def test_the_m4_script_exists_and_has_the_three_subcommands():
    assert M4_SCRIPT.is_file(), "colab/m4_run.sh is missing"
    text = _text(M4_SCRIPT)
    for subcommand in ("setup", "smoke", "full"):
        assert f"{subcommand})" in text, f"colab/m4_run.sh has no {subcommand} branch"


def test_m4_run_names_every_backend_and_voice():
    text = _text(M4_SCRIPT)
    for backend_id in bench_stt.BACKENDS:
        assert backend_id in text, f"colab/m4_run.sh does not name {backend_id}"
    for voice_id in bench_tts.VOICES:
        assert voice_id in text, f"colab/m4_run.sh does not name {voice_id}"


def test_m4_run_accepts_only_the_registered_voices():
    """``setup`` downloads a voice only for an id of ``TTS_IDS``, which ``check_id`` gates.

    The reader of ``$short`` in ``tests/test_third_party.py`` takes the Piper
    voices from ``tts.PIPER_VOICES``, so ``TTS_IDS`` holds no other id.
    """
    ids = re.search(r"^TTS_IDS=\(([^)]*)\)$", _text(M4_SCRIPT), re.MULTILINE)
    assert ids, "colab/m4_run.sh has no TTS_IDS line"
    assert sorted(ids[1].replace('"', "").split()) == sorted(bench_tts.VOICES)


def test_m4_run_lists_the_files_the_stt_loaders_check():
    """``download_stt`` downloads, for each id, the files of its ``STT_FILES_*`` line.

    The reader of ``tests/test_third_party.py`` takes a file name of a path at
    the folder that the path writes, and checks the names of ``stt.BACKEND_FILES``.
    """
    lists = re.findall(r'^STT_FILES_(\w+)="([^"]*)"$', _text(M4_SCRIPT), re.MULTILINE)
    assert {name: files.split() for name, files in lists} == {
        backend_id.replace("-", "_"): list(files)
        for backend_id, files in bench_stt.BACKEND_FILES.items()
    }


def test_m4_run_stops_on_error_and_never_clones_or_commits():
    text = _text(M4_SCRIPT)
    assert "set -euo pipefail" in text
    for forbidden in ("git clone", "git commit", "git push", "git checkout", "TOKEN"):
        assert forbidden not in text, f"colab/m4_run.sh must not hold {forbidden!r}"


@pytest.mark.skipif(BASH is None, reason="bash is not installed")
@pytest.mark.parametrize(
    "argv",
    [
        [],
        ["bogus"],
        ["setup"],
        ["smoke", "--stt", M4_STT],
        ["full", "--tts", M4_TTS],
        ["setup", "--stt", M4_STT, "--tts", M4_TTS, "--bogus"],
        ["setup", "--stt", "nope", "--tts", M4_TTS],
        ["setup", "--stt", M4_STT, "--tts", "nope"],
        ["setup", "--stt", M4_STT, "--tts", M4_TTS, "--wake", "nope"],
    ],
)
def test_m4_run_rejects_a_bad_argument_list(m4_clone, argv):
    repo, bin_dir = m4_clone
    result, calls = _run_m4(repo, bin_dir, argv)
    assert result.returncode == 2
    assert result.stderr.strip()
    assert calls == []


@pytest.mark.skipif(BASH is None, reason="bash is not installed")
def test_m4_run_rejects_a_cwd_outside_the_clone(m4_clone, tmp_path):
    repo, bin_dir = m4_clone
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    result, calls = _run_m4(
        repo, bin_dir, ["setup", "--stt", M4_STT, "--tts", M4_TTS], cwd=outside
    )
    assert result.returncode == 2
    assert "root of the clone" in result.stderr
    assert calls == []


@pytest.mark.skipif(BASH is None, reason="bash is not installed")
def test_m4_run_setup_installs_the_three_extras_and_uninstalls_the_stale_torch(m4_clone):
    repo, bin_dir = m4_clone
    result, calls = _run_m4(repo, bin_dir, ["setup", "--stt", M4_STT, "--tts", M4_TTS])
    assert result.returncode == 0, result.stderr
    assert calls[0] == ("pip", ["install", "-e", ".[bench,train,pipeline]"])
    assert calls[1] == (
        "pip",
        ["uninstall", "-y", "torchaudio", "torchvision", "torchao"],
    )
    assert _is_import_check(
        calls[2],
        "transformers.models.qwen2.modeling_qwen2",
        "silero_vad",
    )


T23B_COMMANDS = [
    "git checkout --detach <SHA> && git rev-parse HEAD",
    "git status --porcelain",
    "bash colab/m4_run.sh setup --stt <id> --tts <id>",
    "python -m pip list --format=freeze",
    "bash colab/m4_run.sh smoke --stt <id> --tts <id>",
    "bash colab/m4_run.sh full --stt <id> --tts <id>",
]
"""The commands of the T23b cell, in order, as the shell runs them."""


def _t23b_cell():
    plan = (ROOT / "docs" / "PLAN.md").read_text(encoding="utf-8")
    section = plan[plan.index("### T23b."):plan.index("### T23c.")]
    start = section.index("```bash") + len("```bash")
    return section[start:section.index("```", start)]


def _cell_commands(cell):
    """Return each non-blank line of ``cell`` without its indent and its comment.

    This is the rule by which the literal commands of the cell are compared,
    not the grammar of the shell: a comment starts at a ``#`` at the start of
    the line or after a space or a tab. A ``#`` glued to a word, as in
    ``--format=freeze#``, stays in the line, because the shell takes it as part
    of that word. The shell also starts a comment after an operator such as
    ``;``; this rule keeps that text in the line, so such a line differs from
    every literal command and fails the comparison. Lines end only at
    ``\\n``, and only spaces and tabs are stripped.
    """
    lines = (
        re.sub(r"(?:^|[ \t])#.*", "", line.strip(" \t")).rstrip(" \t")
        for line in cell.split("\n")
    )
    return [line for line in lines if line]


@pytest.mark.skipif(BASH is None, reason="bash is not installed")
def test_the_t23b_cell_records_every_installed_package_between_setup_and_smoke():
    """T23b's hand-over needs the versions it ran, and the cell is where T08b has it.

    Each line of the cell, without its indent and its comment, is compared, in
    order, with the literal command T23b runs. A commented, echoed, redirected,
    ``|| true`` or moved ``pip list`` changes that list, so none of them
    satisfies this test.
    """
    assert _cell_commands(_t23b_cell()) == T23B_COMMANDS


SYNTHETIC_CELL = "  git status --porcelain\n  python -m pip list --format=freeze   # for the record\n"
"""A fixed cell with one commented command, so the cases below do not depend on the plan."""


def test_a_hash_glued_to_a_word_of_the_cell_is_part_of_its_command():
    """``--format=freeze#`` is one word to the shell, and the comment text runs as arguments."""
    glued = SYNTHETIC_CELL.replace("freeze   #", "freeze#")
    tabbed = SYNTHETIC_CELL.replace("freeze   #", "freeze\t#")
    commands = ["git status --porcelain", "python -m pip list --format=freeze"]

    assert _cell_commands(SYNTHETIC_CELL) == commands
    assert _cell_commands(tabbed) == commands
    assert _cell_commands(glued) == [
        "git status --porcelain",
        "python -m pip list --format=freeze# for the record",
    ]


def test_m4_run_setup_writes_the_turns_and_no_fleurs_sample(m4_clone):
    """The M4 loop reads only the synthesized turns; FLEURS must not be downloaded."""
    repo, bin_dir = m4_clone
    result, calls = _run_m4(repo, bin_dir, ["setup", "--stt", M4_STT, "--tts", M4_TTS])
    assert result.returncode == 0, result.stderr
    modules = [args[1] for name, args in calls if name == "python" and args[:1] == ["-m"]]
    assert "hybrid_voice_kit.bench.fleurs" not in modules
    harness = [args for name, args in calls if name == "python"]
    assert harness[-1][:2] == ["-m", "hybrid_voice_kit.pipeline.measure"]
    assert harness[-1][2] == "turns"
    assert harness[-1][harness[-1].index("--tts") + 1] == M4_TTS


@pytest.mark.skipif(BASH is None, reason="bash is not installed")
def test_m4_run_setup_stops_when_pip_fails(m4_clone):
    repo, bin_dir = m4_clone
    result, calls = _run_m4(
        repo, bin_dir, ["setup", "--stt", M4_STT, "--tts", M4_TTS], pip_exit=7
    )
    assert result.returncode == 7
    assert [name for name, _ in calls] == ["pip"]


@pytest.mark.skipif(BASH is None, reason="bash is not installed")
def test_m4_run_setup_stops_when_the_import_check_fails(m4_clone):
    repo, bin_dir = m4_clone
    result, calls = _run_m4(
        repo, bin_dir, ["setup", "--stt", M4_STT, "--tts", M4_TTS], python_exit=9
    )
    assert result.returncode == 9
    assert [name for name, _ in calls] == ["pip", "pip", "python"]


@pytest.mark.skipif(BASH is None, reason="bash is not installed")
def test_m4_run_setup_stops_when_a_download_fails(m4_clone):
    repo, bin_dir = m4_clone
    result, _calls = _run_m4(
        repo, bin_dir, ["setup", "--stt", M4_STT, "--tts", M4_TTS], curl_exit=6
    )
    assert result.returncode == 6


@pytest.mark.skipif(BASH is None, reason="bash is not installed")
def test_m4_run_setup_leaves_no_partial_wake_feature_behind(m4_clone):
    """A failed fetch must not leave a temporary where a later read expects one."""
    repo, bin_dir = m4_clone
    _write_wake_artifacts(repo)
    result, _calls = _run_m4(
        repo,
        bin_dir,
        ["setup", "--stt", M4_STT, "--tts", M4_TTS, "--wake", "real"],
        extra={"WAKE_CURL_EXIT": "18"},
    )
    assert result.returncode == 18
    assert _temporaries(repo) == []
    wake_folder = repo / "models" / "wake_v2"
    assert not wake_folder.exists() or list(wake_folder.glob("*.onnx")) == []


@pytest.mark.skipif(BASH is None, reason="bash is not installed")
def test_m4_run_setup_leaves_no_partial_stt_file_behind(m4_clone):
    """``download_hf`` shares the temporary rule, so a failed STT fetch leaves nothing either."""
    repo, bin_dir = m4_clone
    result, _calls = _run_m4(
        repo, bin_dir, ["setup", "--stt", M4_STT, "--tts", M4_TTS], curl_exit=18
    )
    assert result.returncode == 18
    assert _temporaries(repo) == []
    assert list((repo / "models").rglob("*.onnx")) == []


@pytest.mark.skipif(BASH is None, reason="bash is not installed")
def test_m4_run_keeps_a_valid_destination_when_the_promotion_fails(m4_clone):
    """A failed rename leaves the old file whole, and the temporary goes away."""
    repo, bin_dir = m4_clone
    _write_wake_artifacts(repo)
    old = b"the file of a previous run"
    dest = repo / "models" / "wake_v2" / "melspectrogram.onnx"
    dest.parent.mkdir(parents=True)
    dest.write_bytes(old)
    result, _calls = _run_m4(
        repo,
        bin_dir,
        ["setup", "--stt", M4_STT, "--tts", M4_TTS, "--wake", "real"],
        extra={"WAKE_PROMOTE_EXIT": "1"},
    )
    assert result.returncode == 1
    assert dest.read_bytes() == old, "the failed promotion must not touch the old file"
    assert _temporaries(repo) == []


@pytest.mark.skipif(BASH is None, reason="bash is not installed")
def test_m4_run_keeps_a_valid_destination_when_the_fetch_fails(m4_clone):
    """A failed fetch keeps the old file and reports curl's own status."""
    repo, bin_dir = m4_clone
    _write_wake_artifacts(repo)
    old = b"the file of a previous run"
    dest = repo / "models" / "wake_v2" / "melspectrogram.onnx"
    dest.parent.mkdir(parents=True)
    dest.write_bytes(old)
    result, _calls = _run_m4(
        repo,
        bin_dir,
        ["setup", "--stt", M4_STT, "--tts", M4_TTS, "--wake", "real"],
        extra={"WAKE_CURL_EXIT": "22"},
    )
    assert result.returncode == 22
    assert dest.read_bytes() == old, "a failed fetch must not touch the old file"
    assert _temporaries(repo) == []


@pytest.mark.skipif(BASH is None, reason="bash is not installed")
def test_m4_run_promotes_the_whole_body_over_an_older_file(m4_clone):
    """The success path replaces an older file whole, and leaves no temporary."""
    repo, bin_dir = m4_clone
    dest = repo / "models" / "stt" / M4_STT / "encoder.int8.onnx"
    dest.parent.mkdir(parents=True)
    dest.write_bytes(b"the file of a previous run")
    result, _calls = _run_m4(repo, bin_dir, ["setup", "--stt", M4_STT, "--tts", M4_TTS])
    assert result.returncode == 0, result.stderr
    assert dest.read_bytes() == b"body"
    assert _temporaries(repo) == []


@pytest.mark.skipif(BASH is None, reason="bash is not installed")
def test_m4_run_gives_each_download_a_temporary_of_its_own(m4_clone):
    """Two fetches into one folder never share a temporary.

    A fixed name, or one outside the folder of the destination, would make the
    second fetch read or overwrite the bytes of the first; neither may happen.
    """
    repo, bin_dir = m4_clone
    result, calls = _run_m4(repo, bin_dir, ["setup", "--stt", M4_STT, "--tts", M4_TTS])
    assert result.returncode == 0, result.stderr
    written = [args[args.index("-o") + 1] for name, args in calls if name == "curl"]
    tts = [path for path in written if path.startswith("models/tts/")]
    assert len(tts) == 2
    assert tts[0] != tts[1], "two fetches of one folder shared a temporary"
    assert all((repo / path).parent == repo / "models" / "tts" for path in tts)
    assert _temporaries(repo) == []


@pytest.mark.skipif(BASH is None, reason="bash is not installed")
def test_m4_run_never_exposes_the_destination_to_a_copy(m4_clone):
    """A copy that fails part-way must not be what writes the destination.

    The reviewer's run had a write limit: `cp` returned 1 after it had already
    put a prefix over the valid file. A fetch that renames cannot do that,
    because it never writes the destination in place.
    """
    repo, bin_dir = m4_clone
    dest = repo / "models" / "stt" / M4_STT / "encoder.int8.onnx"
    dest.parent.mkdir(parents=True)
    old = b"the whole file of a previous run"
    dest.write_bytes(old)
    stub = bin_dir / "cp"
    stub.write_text(_CP_STUB, encoding="utf-8")
    stub.chmod(0o755)
    result, _calls = _run_m4(repo, bin_dir, ["setup", "--stt", M4_STT, "--tts", M4_TTS])
    assert result.returncode == 0, result.stderr
    assert dest.read_bytes() == b"body", "the promotion wrote the whole body"
    assert _temporaries(repo) == []


_CP_STUB = """#!/bin/sh
for arg in "$@"; do
  last="$arg"
done
printf 'a prefix' > "$last"
exit 1
"""
"""A copy that fails after it has already written a prefix, as under a write limit."""


@pytest.mark.skipif(BASH is None, reason="bash is not installed")
@pytest.mark.parametrize(
    "order", [("nope", "stub"), ("stub", "nope")], ids=["invalid-first", "invalid-last"]
)
def test_m4_run_checks_every_wake_occurrence(m4_clone, order):
    """Every ``--wake`` is checked, not only the last one the loop assigns."""
    repo, bin_dir = m4_clone
    argv = ["setup", "--stt", M4_STT, "--tts", M4_TTS]
    for value in order:
        argv += ["--wake", value]
    result, calls = _run_m4(repo, bin_dir, argv)
    assert result.returncode == 2
    assert "must be real or stub" in result.stderr
    invalid = next(value for value in order if value == "nope")
    assert invalid not in result.stderr
    assert calls == []


@pytest.mark.skipif(BASH is None, reason="bash is not installed")
@pytest.mark.parametrize("value", ["nope", "REAL", "real,stub", "$(id)"])
def test_m4_run_reports_a_bad_wake_value_without_echoing_it(m4_clone, value):
    """The fixed message names the allowed values and never repeats the argument."""
    repo, bin_dir = m4_clone
    result, calls = _run_m4(
        repo, bin_dir, ["setup", "--stt", M4_STT, "--tts", M4_TTS, "--wake", value]
    )
    assert result.returncode == 2
    assert "must be real or stub" in result.stderr
    assert value not in result.stderr
    assert calls == []


@pytest.mark.skipif(BASH is None, reason="bash is not installed")
def test_the_stub_turns_falls_back_to_python_exit(tmp_path):
    """A lone ``PYTHON_EXIT`` still reaches ``turns``: ``TURNS_EXIT`` only overrides it."""
    stub = tmp_path / "python"
    stub.write_text(_STUB, encoding="utf-8")
    stub.chmod(0o755)
    log = tmp_path / "stub.log"
    env = dict(os.environ)
    env["STUB_LOG"] = str(log)
    env.pop("TURNS_EXIT", None)
    env["PYTHON_EXIT"] = "9"
    turns = [str(stub), "-m", "hybrid_voice_kit.pipeline.measure", "turns"]

    fallback = subprocess.run([BASH, *turns], env=env, capture_output=True, check=False)
    env["TURNS_EXIT"] = "3"
    override = subprocess.run([BASH, *turns], env=env, capture_output=True, check=False)

    assert fallback.returncode == 9
    assert override.returncode == 3


def _temporaries(repo):
    """Return every temporary that a fetch of this run left under ``models/``."""
    return sorted((repo / "models").rglob("tmp.*"))


def _write_wake_artifacts(repo):
    """Write the head folder that ``setup --wake real`` copies beside the features."""
    folder = repo / "artifacts" / "wake_v2"
    folder.mkdir(parents=True)
    (folder / "head.onnx").write_bytes(b"head")
    (folder / "wake.json").write_text("{}\n", encoding="utf-8")


def _measure_call(calls, *command):
    return next(
        args
        for name, args in calls
        if name == "python" and args[: 2 + len(command)] == [
            "-m",
            "hybrid_voice_kit.pipeline.measure",
            *command,
        ]
    )


@pytest.mark.skipif(BASH is None, reason="bash is not installed")
def test_m4_run_setup_with_real_wake_installs_fetches_and_runs_the_measure(
    m4_clone,
):
    """D-W1: the runtime, the two feature files, the head and the digest check."""
    repo, bin_dir = m4_clone
    _write_wake_artifacts(repo)
    result, calls = _run_m4(
        repo,
        bin_dir,
        ["setup", "--stt", M4_STT, "--tts", M4_TTS, "--wake", "real"],
    )
    assert result.returncode == 0, result.stderr
    pip_calls = [args for name, args in calls if name == "pip"]
    assert ["install", "--no-deps", "openwakeword==0.6.0"] in pip_calls
    assert ["install", "scipy", "scikit-learn", "tqdm", "requests"] in pip_calls
    import_check = next(call for call in calls if _is_import_check(call, "silero_vad"))
    assert "openwakeword.model" in import_check[1][1]
    release = "https://github.com/dscripka/openWakeWord/releases/download/v0.5.1"
    wake_folder = repo / "models" / "wake_v2"
    downloads = {
        args[args.index("-o") + 1]: args[-1]
        for name, args in calls
        if name == "curl" and "wake_v2" in args[args.index("-o") + 1]
    }
    assert sorted(downloads.values()) == [
        f"{release}/embedding_model.onnx",
        f"{release}/melspectrogram.onnx",
    ]
    assert all(
        (repo / written).parent == wake_folder for written in downloads
    ), "the temporary must live beside the destination"
    assert not list(wake_folder.glob("tmp.*")), "a finished fetch leaves no temporary"
    assert (wake_folder / "melspectrogram.onnx").read_bytes() == b"body"
    assert (wake_folder / "embedding_model.onnx").read_bytes() == b"body"
    assert (wake_folder / "head.onnx").read_bytes() == b"head"
    assert (wake_folder / "wake.json").is_file()
    measure = _measure_call(calls, "turns")
    assert measure[measure.index("--wake") + 1] == "real"
    assert measure[measure.index("--wake-dir") + 1] == "models/wake_v2"


@pytest.mark.skipif(BASH is None, reason="bash is not installed")
def test_m4_run_setup_with_real_wake_stops_when_the_measure_fails(m4_clone):
    """The digest check of T30 runs inside ``measure turns``; a failure stops setup."""
    repo, bin_dir = m4_clone
    _write_wake_artifacts(repo)
    result, calls = _run_m4(
        repo,
        bin_dir,
        ["setup", "--stt", M4_STT, "--tts", M4_TTS, "--wake", "real"],
        extra={"TURNS_EXIT": "1"},
    )
    assert result.returncode == 1
    assert calls[-1][0] == "python"
    assert calls[-1][1][:3] == ["-m", "hybrid_voice_kit.pipeline.measure", "turns"]
    assert [name for name, _args in calls].count("nvidia-smi") == 0


@pytest.mark.skipif(BASH is None, reason="bash is not installed")
def test_m4_run_stub_wake_keeps_the_measure_call_without_wake_flags(m4_clone):
    repo, bin_dir = m4_clone
    result, calls = _run_m4(
        repo, bin_dir, ["setup", "--stt", M4_STT, "--tts", M4_TTS]
    )
    assert result.returncode == 0, result.stderr
    measure = _measure_call(calls, "turns")
    assert "--wake" not in measure
    assert "--wake-dir" not in measure


@pytest.mark.skipif(BASH is None, reason="bash is not installed")
@pytest.mark.parametrize("subcommand", ["smoke", "full"])
def test_m4_run_real_wake_passes_the_wake_folder_to_the_measure(m4_clone, subcommand):
    repo, bin_dir = m4_clone
    result, calls = _run_m4(
        repo,
        bin_dir,
        [subcommand, "--stt", M4_STT, "--tts", M4_TTS, "--wake", "real"],
    )
    assert result.returncode == 0, result.stderr
    measure = _measure_call(calls, "run")
    assert measure[measure.index("--wake") + 1] == "real"
    assert measure[measure.index("--wake-dir") + 1] == "models/wake_v2"


@pytest.mark.skipif(BASH is None, reason="bash is not installed")
@pytest.mark.parametrize("subcommand,reps,result_path", [
    ("smoke", "1", "out/smoke/m4-run.json"),
    ("full", "5", "out/results/m4-run.json"),
])
def test_m4_run_smoke_and_full_call_the_measure_runner(m4_clone, subcommand, reps, result_path):
    repo, bin_dir = m4_clone
    result, calls = _run_m4(
        repo, bin_dir, [subcommand, "--stt", M4_STT, "--tts", M4_TTS]
    )
    assert result.returncode == 0, result.stderr
    measure_call = next(
        args
        for name, args in calls
        if name == "python" and args[:3] == ["-m", "hybrid_voice_kit.pipeline.measure", "run"]
    )
    assert measure_call[measure_call.index("--reps") + 1] == reps
    assert measure_call[measure_call.index("--result") + 1] == result_path
    assert measure_call[measure_call.index("--stt") + 1] == M4_STT
    assert measure_call[measure_call.index("--tts") + 1] == M4_TTS
    assert measure_call[measure_call.index("--server-url") + 1] == "http://127.0.0.1:9999"


@pytest.mark.skipif(BASH is None, reason="bash is not installed")
@pytest.mark.parametrize("subcommand", ["smoke", "full"])
def test_m4_run_asks_only_for_the_turns_before_running(m4_clone, subcommand):
    """The loop reads the turns manifest; the FLEURS manifest is not its input.

    The clone of this test has no ``data/fleurs_pt_br`` at all, so a script that
    still required the sample would stop before it started the server.
    """
    repo, bin_dir = m4_clone
    result, _calls = _run_m4(repo, bin_dir, [subcommand, "--stt", M4_STT, "--tts", M4_TTS])
    assert result.returncode == 0, result.stderr
    assert "manifest.jsonl" not in result.stderr


@pytest.mark.skipif(BASH is None, reason="bash is not installed")
@pytest.mark.parametrize("subcommand", ["smoke", "full"])
def test_m4_run_asks_for_the_turns_before_running(m4_clone, subcommand):
    repo, bin_dir = m4_clone
    (repo / "out" / "turns" / "turns.json").unlink()
    result, calls = _run_m4(
        repo, bin_dir, [subcommand, "--stt", M4_STT, "--tts", M4_TTS]
    )
    assert result.returncode == 2
    assert "out/turns/turns.json" in result.stderr
    assert "run setup first" in result.stderr
    assert calls == []


@pytest.mark.skipif(BASH is None, reason="bash is not installed")
@pytest.mark.parametrize("subcommand", ["smoke", "full"])
@pytest.mark.parametrize("threads", ["0", "abc", "-1"])
def test_m4_run_rejects_a_bad_threads_value(m4_clone, subcommand, threads):
    repo, bin_dir = m4_clone
    result, calls = _run_m4(
        repo,
        bin_dir,
        [subcommand, "--stt", M4_STT, "--tts", M4_TTS],
        extra={"THREADS": threads},
    )
    assert result.returncode == 2
    assert "THREADS" in result.stderr
    assert calls == []


@pytest.mark.skipif(BASH is None, reason="bash is not installed")
def test_m4_run_stops_when_measure_fails(m4_clone):
    repo, bin_dir = m4_clone
    result, _calls = _run_m4(
        repo,
        bin_dir,
        ["smoke", "--stt", M4_STT, "--tts", M4_TTS],
        python_exit=9,
    )
    assert result.returncode == 9


FAKE_SERVER_STUB = """#!/bin/sh
name=${0##*/}
{
  printf '%s' "$name"
  for arg in "$@"; do
    printf '\\t%s' "$arg"
  done
  printf '\\n'
} >> "$STUB_LOG"
if [ "$name" = python ]; then
  case " $* " in
    *" tests/fake_llm.py "*)
      echo $$ > "$STUB_LOG.pid"
      prev=""
      for arg in "$@"; do
        if [ "$prev" = "--ready-file" ]; then
          printf 'http://127.0.0.1:9999\\n' > "$arg"
        fi
        prev="$arg"
      done
      while :; do sleep 0.2; done
      ;;
  esac
  exit "${PYTHON_EXIT:-0}"
fi
exit 0
"""


def _alive(pid):
    """Return True while ``pid`` is a live process."""
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


INTERRUPT_STUB = """#!/bin/sh
name=${0##*/}
{
  printf '%s' "$name"
  for arg in "$@"; do
    printf '\\t%s' "$arg"
  done
  printf '\\n'
} >> "$STUB_LOG"
if [ "$name" = python ]; then
  case " $* " in
    *" tests/fake_llm.py "*)
      echo $$ > "$STUB_LOG.server.pid"
      prev=""
      for arg in "$@"; do
        if [ "$prev" = "--ready-file" ]; then
          printf 'http://127.0.0.1:9999\\n' > "$arg"
        fi
        prev="$arg"
      done
      while :; do sleep 0.2; done
      ;;
    *" hybrid_voice_kit.pipeline.measure "*)
      echo $$ > "$STUB_LOG.measure.pid"
      # Bounded on purpose: the bug is a script that lets this work finish and
      # then exits 0, so a stub that never ends would only hide it behind a
      # timeout instead of showing the status the run reported.
      sleep "${STUB_MEASURE_SECONDS:-2}"
      ;;
  esac
fi
exit 0
"""


def _wait_for(path, timeout=20.0):
    """Wait until ``path`` holds a pid, and return it."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.is_file() and path.read_text(encoding="utf-8").strip():
            return int(path.read_text(encoding="utf-8").strip())
        time.sleep(0.05)
    raise AssertionError(f"{path} never received a pid")


def _wait_dead(pid, timeout=10.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not _alive(pid):
            return True
        time.sleep(0.05)
    return False


@contextlib.contextmanager
def _running_m4(
    repo, bin_dir, argv, stub, text=INTERRUPT_STUB, env_extra=None, output_files=False
):
    """Start the script with an interrupting stub, and yield its ``Popen``.

    With ``output_files`` the streams go to files under the clone instead of
    pipes: a child that outlives the script would keep a pipe open and turn a
    wrong exit into a timeout, and the test would then fail on the clock instead
    of on the condition it checks.
    """
    stub.write_text(text, encoding="utf-8")
    stub.chmod(0o755)
    ready = repo / "out" / "server-url"
    ready.parent.mkdir(parents=True, exist_ok=True)
    ready.write_text("http://127.0.0.1:9999\n", encoding="utf-8")
    env = dict(os.environ)
    env["PATH"] = f"{bin_dir}{os.pathsep}{env.get('PATH', '')}"
    env["HOME"] = str(repo / "home")
    env["STUB_LOG"] = str(repo / "stub.log")
    env["REAL_PYTHON"] = sys.executable
    env.pop("THREADS", None)
    if env_extra:
        env.update(env_extra)
    with contextlib.ExitStack() as stack:
        if output_files:
            streams = {
                "stdout": stack.enter_context(
                    open(repo / "run.out", "w", encoding="utf-8")
                ),
                "stderr": stack.enter_context(
                    open(repo / "run.err", "w", encoding="utf-8")
                ),
            }
        else:
            streams = {"stdout": subprocess.PIPE, "stderr": subprocess.PIPE}
        process = subprocess.Popen(
            [BASH, str(repo / "colab" / "m4_run.sh"), *argv],
            cwd=str(repo),
            env=env,
            text=True,
            start_new_session=True,
            **streams,
        )
        try:
            yield process
        finally:
            if process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except OSError:
                    process.kill()
            process.wait(timeout=10)


@pytest.mark.skipif(BASH is None, reason="bash is not installed")
@pytest.mark.parametrize("subcommand", ["smoke", "full"])
@pytest.mark.parametrize("signal_name,status", [("SIGINT", 130), ("SIGTERM", 143)])
def test_m4_run_reports_an_interrupted_measurement_as_a_cancellation(
    m4_clone, subcommand, signal_name, status
):
    """A signal mid-measurement must stop it and exit non-zero, never 0."""
    repo, bin_dir = m4_clone
    argv = [subcommand, "--stt", M4_STT, "--tts", M4_TTS]
    with _running_m4(repo, bin_dir, argv, bin_dir / "python") as process:
        measure_pid = _wait_for(repo / "stub.log.measure.pid")
        server_pid = _wait_for(repo / "stub.log.server.pid")
        process.send_signal(getattr(signal, signal_name))
        try:
            _stdout, stderr = process.communicate(timeout=30)
        except subprocess.TimeoutExpired:
            raise AssertionError("the script did not end after the signal") from None

        assert _wait_dead(measure_pid), "the measurement outlived the interrupted script"
        assert _wait_dead(server_pid), "the fake text server outlived the interrupted script"

    assert process.returncode == status, (
        f"{signal_name} during {subcommand} exited {process.returncode}: {stderr}"
    )


CANCEL_STUB = """#!/bin/sh
name=${0##*/}
if [ "$name" = python ]; then
  case " $* " in
    *" tests/fake_llm.py "*)
      echo $$ > "$STUB_LOG.server.pid"
      prev=""
      for arg in "$@"; do
        if [ "$prev" = "--ready-file" ]; then
          printf 'http://127.0.0.1:9999\\n' > "$arg"
        fi
        prev="$arg"
      done
      while :; do sleep 0.2; done
      ;;
    *" hybrid_voice_kit.pipeline.measure "*)
      echo $$ > "$STUB_LOG.measure.pid"
      exec "$REAL_PYTHON" "$@"
      ;;
  esac
fi
exit 0
"""
"""The fake server of INTERRUPT_STUB, and the real ``measure`` in place of its stub.

``exec`` keeps the pid, so the pid file names the measurement process itself.
"""


def _cli_child(parent, timeout=30.0):
    """Wait until ``parent`` runs the loop's CLI as a child, and return its pid.

    The child is found in ``/proc`` by its parent pid and its command line, so
    the test waits on the process and not on a fixed delay.
    """
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not _alive(parent):
            raise AssertionError(f"process {parent} ended before it started the CLI")
        for entry in Path("/proc").iterdir():
            if not entry.name.isdigit():
                continue
            try:
                stat = (entry / "stat").read_text(encoding="utf-8")
                words = (entry / "cmdline").read_bytes().split(b"\0")
            except OSError:
                continue
            if int(stat.rsplit(")", 1)[1].split()[1]) == parent and (
                b"hybrid_voice_kit.pipeline" in words
            ):
                return int(entry.name)
        time.sleep(0.05)
    raise AssertionError(f"process {parent} never started the CLI")


def _fifo_writer(path, timeout=30.0):
    """Return a write fd of the FIFO ``path`` once a process holds it for reading.

    ``O_NONBLOCK`` makes the open fail with ``ENXIO`` until the CLI has opened
    the FIFO, which it does only after its imports, so by then its parent waits
    for it in ``communicate``. The caller writes nothing and closes the fd only
    in its ``finally``, so the CLI stays blocked in its read until a signal
    stops it.
    """
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            return os.open(path, os.O_WRONLY | os.O_NONBLOCK)
        except OSError as error:
            if error.errno != errno.ENXIO:
                raise
        time.sleep(0.05)
    raise AssertionError(f"no process opened {path} for reading")


@pytest.mark.skipif(BASH is None, reason="bash is not installed")
@pytest.mark.skipif(not Path("/proc/self/stat").is_file(), reason="needs /proc")
@pytest.mark.parametrize("subcommand", ["smoke", "full"])
@pytest.mark.parametrize("signal_name,status", [("SIGINT", 130), ("SIGTERM", 143)])
def test_m4_run_cancellation_ends_the_measurement_its_cli_and_the_server(
    m4_clone, subcommand, signal_name, status
):
    """A signal to the script ends all three processes before the script exits.

    The measurement is the real ``measure`` module and its child is the real
    CLI, whose turn is a FIFO: the CLI blocks reading the wav, with no model,
    until something stops it. The signal goes out only once the CLI holds the
    FIFO open. Each pid is checked right after the script
    returns, with no grace period, because the script must have waited for all
    three.
    """
    repo, bin_dir = m4_clone
    turns_dir = repo / "out" / "turns"
    fifo = turns_dir / "turn-1.wav"
    os.mkfifo(fifo)
    turn = {"turn": 1, "text": "a", "expected_route": "local", "path": "out/turns/turn-1.wav"}
    (turns_dir / "turns.json").write_text(json.dumps([turn]), encoding="utf-8")
    argv = [subcommand, "--stt", M4_STT, "--tts", M4_TTS]
    cli_pid = None
    writer = None
    try:
        with _running_m4(repo, bin_dir, argv, bin_dir / "python", CANCEL_STUB) as process:
            measure_pid = _wait_for(repo / "stub.log.measure.pid")
            server_pid = _wait_for(repo / "stub.log.server.pid")
            cli_pid = _cli_child(measure_pid)
            writer = _fifo_writer(fifo)
            process.send_signal(getattr(signal, signal_name))
            try:
                _stdout, stderr = process.communicate(timeout=30)
            except subprocess.TimeoutExpired:
                raise AssertionError("the script did not end after the signal") from None

            assert process.returncode == status, stderr
            assert not _alive(measure_pid), "the measurement outlived the script"
            assert not _alive(cli_pid), "the CLI of the measurement outlived the script"
            assert not _alive(server_pid), "the fake text server outlived the script"
    finally:
        # A CLI that outlived the script would block on the FIFO forever.
        if cli_pid is not None and _alive(cli_pid):
            with contextlib.suppress(ProcessLookupError):
                os.kill(cli_pid, signal.SIGKILL)
        # Closed only here, after every check: an EOF would end the CLI on its own.
        if writer is not None:
            os.close(writer)


@pytest.mark.skipif(BASH is None, reason="bash is not installed")
@pytest.mark.parametrize("python_exit", [0, 9])
def test_m4_run_reaps_the_fake_server_it_started(m4_clone, python_exit):
    """The fake server must not outlive smoke or full, on success or on failure."""
    repo, bin_dir = m4_clone
    stub = bin_dir / "python"
    stub.write_text(FAKE_SERVER_STUB, encoding="utf-8")
    stub.chmod(0o755)

    result, _calls = _run_m4(
        repo,
        bin_dir,
        ["smoke", "--stt", M4_STT, "--tts", M4_TTS],
        python_exit=python_exit,
    )

    pid_file = repo / "stub.log.pid"
    assert pid_file.is_file(), result.stderr
    pid = int(pid_file.read_text(encoding="utf-8").strip())
    for _ in range(50):
        if not _alive(pid):
            break
        time.sleep(0.1)
    assert not _alive(pid), "the fake text server outlived the script"
    assert result.returncode == python_exit


def _script_function(path, name):
    """Return the source of the shell function ``name`` as the script writes it."""
    lines = _text(path).splitlines()
    start = next(
        index
        for index, line in enumerate(lines)
        if line.startswith(f"{name}() {{")
    )
    body = []
    for line in lines[start:]:
        body.append(line)
        if line == "}":
            break
    return "\n".join(body) + "\n"


def _wait_path(path, timeout=20.0):
    """Wait until ``path`` exists, and return it."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.exists():
            return path
        time.sleep(0.05)
    raise AssertionError(f"{path} never appeared")


_CURL_BODY_STUB = """#!/bin/sh
prev=""
for arg in "$@"; do
  if [ "$prev" = "-o" ]; then
    dest="$arg"
  fi
  prev="$arg"
done
printf 'body' > "$dest"
exit 0
"""
"""A fetch that writes a whole body, so a download in the tests succeeds."""

_DOWNLOAD_TRAPS_DRIVER = """#!/usr/bin/env bash
set -euo pipefail
{function}
trap 'echo GOT_HUP; exit 129' 1
trap 'echo GOT_INT; exit 130' 2
trap 'echo GOT_TERM; exit 143' 15
download_url "http://example.invalid/x" "$1"
printf 'BODY=%s\\n' "$(cat "$1")"
trap -p 1 2 15 > "$2"
: > "$2.ready"
read -r _ < "$3"
"""
"""Call ``download_url`` with a synthetic handler on each of the three signals.

The handler text is fixed, so the report of ``trap -p`` names exactly what the
caller installed: a download that resets the traps to the default leaves the
report empty, and a later term runs no handler.
"""


@pytest.mark.skipif(BASH is None, reason="bash is not installed")
def test_m4_run_download_keeps_the_callers_signal_handlers(tmp_path):
    """A download must not touch the hang-up, interrupt and terminate traps.

    The handlers are installed before a download that succeeds, and the script
    reads ``trap -p`` after it; the three lines of the caller stay, and a term
    that arrives later runs the handler the caller had, and not the default.
    """
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    curl = bin_dir / "curl"
    curl.write_text(_CURL_BODY_STUB, encoding="utf-8")
    curl.chmod(0o755)
    (bin_dir / "python").symlink_to(sys.executable)

    dest = tmp_path / "models" / "file.bin"
    report = tmp_path / "traps.txt"
    gate = tmp_path / "gate"
    os.mkfifo(gate)
    driver = tmp_path / "driver.sh"
    driver.write_text(
        _DOWNLOAD_TRAPS_DRIVER.format(function=_script_function(M4_SCRIPT, "download_url")),
        encoding="utf-8",
    )
    env = dict(os.environ)
    env["PATH"] = f"{bin_dir}{os.pathsep}{env.get('PATH', '')}"
    env["HOME"] = str(tmp_path / "home")
    # Runners like nohup/ACP start with SIGHUP=SIG_IGN, which prevents
    # non-interactive bash from installing a SIGHUP trap; reset in the child.
    reset_and_exec = (
        "import os, signal, sys; "
        "signal.signal(signal.SIGHUP, signal.SIG_DFL); "
        "os.execv(sys.argv[1], sys.argv[1:])"
    )
    process = subprocess.Popen(
        [sys.executable, "-c", reset_and_exec, BASH, str(driver), str(dest), str(report), str(gate)],
        cwd=str(tmp_path),
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        _wait_path(Path(f"{report}.ready"))
        traps = report.read_text(encoding="utf-8")
        process.send_signal(signal.SIGTERM)
        stdout, stderr = process.communicate(timeout=30)
        assert process.returncode == 143, stderr
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=10)

    assert dest.read_bytes() == b"body"
    assert f"trap -- 'echo GOT_HUP; exit 129' {signal.SIGHUP.name}" in traps
    assert "trap -- 'echo GOT_INT; exit 130' SIGINT" in traps
    assert "trap -- 'echo GOT_TERM; exit 143' SIGTERM" in traps
    assert "GOT_TERM" in stdout


_PARK_STUB = """#!/bin/sh
# The tool PARK names parks once, at its point of a download, until the test
# opens the gate; the others, and every call of a later run, go straight on.
park() {
  if [ "${0##*/}" = "${PARK:-}" ] && [ ! -e "$PARK_READY" ]; then
    printf '%s\\n' "$$" > "$PARK_READY"
    read -r _ < "$PARK_GATE"
  fi
}
case "${0##*/}" in
  mktemp)
    name="$(command -p mktemp "$@")" || exit 1
    printf '%s\\n' "$name"
    park
    ;;
  curl)
    prev=""
    for arg in "$@"; do
      if [ "$prev" = "-o" ]; then
        dest="$arg"
      fi
      prev="$arg"
    done
    printf 'body' | head -c 2 > "$dest"
    park
    printf 'body' > "$dest"
    ;;
  python)
    case " $* " in
      *" os.replace("*)
        park
        exec "${REAL_PYTHON:-python3}" "$@"
        ;;
    esac
    ;;
esac
exit 0
"""
"""Park a download at one of its three points: the temporary just made, the
transfer with a prefix written, or the promotion just before the rename.

``mktemp`` has printed the name but has not ended, so the shell has not read it
yet; ``curl`` has written the first two bytes of ``body``; ``python`` holds the
rename. The marker holds the pid of the parked process, and ``exec`` keeps that
pid, so parking and renaming are one process.
"""


def _park_stubs(bin_dir):
    for name in ("mktemp", "curl"):
        stub = bin_dir / name
        stub.write_text(_PARK_STUB, encoding="utf-8")
        stub.chmod(0o755)


@pytest.mark.skipif(BASH is None, reason="bash is not installed")
@pytest.mark.parametrize("park", ["mktemp", "curl", "python"])
@pytest.mark.parametrize("signum", [signal.SIGINT, signal.SIGTERM, signal.SIGKILL])
def test_m4_run_signal_at_any_point_of_a_download_keeps_the_old_file(m4_clone, park, signum):
    """A signal to the group, at any point of a download, keeps the old file.

    The kill is the case no handler sees, and the one a Colab runtime ends with;
    the other two are the interrupt and the terminate, which the script does
    not trap either. The run ends by the signal, and never reports a success.
    A temporary may stay, in the folder of the destination. It is inert: a
    later run ends 0 with the whole body in place, and neither reads, moves nor
    removes it, which its stale bytes show.
    """
    repo, bin_dir = m4_clone
    _park_stubs(bin_dir)
    gate = repo / "park.gate"
    os.mkfifo(gate)
    ready = repo / "park.ready"

    dest = repo / "models" / "stt" / M4_STT / "encoder.int8.onnx"
    dest.parent.mkdir(parents=True)
    old = b"the file of a previous run"
    dest.write_bytes(old)

    argv = ["setup", "--stt", M4_STT, "--tts", M4_TTS]
    with _running_m4(
        repo,
        bin_dir,
        argv,
        bin_dir / "python",
        text=_PARK_STUB,
        env_extra={"PARK": park, "PARK_GATE": str(gate), "PARK_READY": str(ready)},
        output_files=True,
    ) as process:
        _wait_for(ready)
        os.killpg(process.pid, signum)
        process.wait(timeout=30)
        stderr = (repo / "run.err").read_text(encoding="utf-8")
        assert process.returncode in (-signum, 128 + signum), stderr
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)

    assert dest.read_bytes() == old, "the signal must not touch the old destination"
    leftovers = _temporaries(repo)
    assert all(path.parent == dest.parent for path in leftovers)
    if signum == signal.SIGKILL:
        assert len(leftovers) == 1, "no trap sees a kill, so its temporary stays"
    for path in leftovers:
        path.write_bytes(b"stale")

    result, _calls = _run_m4(repo, bin_dir, argv)
    assert result.returncode == 0, result.stderr
    assert dest.read_bytes() == b"body"
    assert _temporaries(repo) == leftovers, "a later run moved, removed or added a temporary"
    assert all(path.read_bytes() == b"stale" for path in leftovers)


@pytest.mark.skipif(BASH is None, reason="bash is not installed")
def test_m4_run_signal_only_to_the_shell_leaves_the_destination_whole(m4_clone):
    """A term that reaches only the shell can leave the promotion running.

    No trap can stop a child once the shell is gone, and a kill that no trap
    sees ends a Colab runtime the same way, so the promotion may land after the
    shell. Until the rename the destination holds the old bytes, and after it
    the whole body: never a prefix, and the temporary is gone with the rename.
    """
    repo, bin_dir = m4_clone
    gate = repo / "park.gate"
    os.mkfifo(gate)
    ready = repo / "park.ready"

    dest = repo / "models" / "stt" / M4_STT / "encoder.int8.onnx"
    dest.parent.mkdir(parents=True)
    old = b"the file of a previous run"
    dest.write_bytes(old)

    argv = ["setup", "--stt", M4_STT, "--tts", M4_TTS]
    with _running_m4(
        repo,
        bin_dir,
        argv,
        bin_dir / "python",
        text=_PARK_STUB,
        env_extra={"PARK": "python", "PARK_GATE": str(gate), "PARK_READY": str(ready)},
        output_files=True,
    ) as process:
        promotion = _wait_for(ready)
        try:
            process.send_signal(signal.SIGTERM)
            process.wait(timeout=30)
            stderr = (repo / "run.err").read_text(encoding="utf-8")
            assert process.returncode == -signal.SIGTERM, stderr
            assert _alive(promotion), "the promotion is the child the shell left"
            assert dest.read_bytes() == old, "the parked promotion has not renamed yet"
            with open(gate, "w", encoding="utf-8") as release:
                release.write("\n")
            assert _wait_dead(promotion), "the released promotion did not end"
        finally:
            if _alive(promotion):
                os.kill(promotion, signal.SIGKILL)

    assert dest.read_bytes() == b"body", "the rename landed the whole body"
    assert _temporaries(repo) == []


@pytest.mark.skipif(BASH is None, reason="bash is not installed")
def test_m4_run_never_shares_a_temporary_between_two_runs(m4_clone):
    """Two runs that fetch the same destinations never write one temporary.

    A signal can leave a fetch running after its shell is gone. If a later run
    wrote the same temporary, that fetch could still write into the file the
    later run promotes; a fresh name for each fetch keeps the two apart.
    """
    repo, bin_dir = m4_clone
    argv = ["setup", "--stt", M4_STT, "--tts", M4_TTS]
    written = []
    for _ in range(2):
        result, calls = _run_m4(repo, bin_dir, argv)
        assert result.returncode == 0, result.stderr
        written.append([args[args.index("-o") + 1] for name, args in calls if name == "curl"])
    assert len(written[0]) == len(written[1]) > 0
    assert not set(written[0]) & set(written[1]), "two runs shared a temporary"


@pytest.mark.skipif(BASH is None, reason="bash is not installed")
@pytest.mark.parametrize(
    ("voice_id", "expected_suffix"),
    [
        ("kokoro-pt-pf_dora-direct", "kokoro-v1.0.onnx"),
        ("piper-pt-cadu-direct", "pt_BR-cadu-medium.onnx.json"),
    ],
)
def test_m4_run_setup_downloads_direct_commercial_voices(m4_clone, voice_id, expected_suffix):
    repo, bin_dir = m4_clone
    result, _calls = _run_m4(repo, bin_dir, ["setup", "--stt", M4_STT, "--tts", voice_id])
    assert result.returncode == 0, result.stderr
    assert (repo / "models" / "tts" / expected_suffix).is_file()
    assert _temporaries(repo) == []


@pytest.fixture()
def r2_tts_clone(tmp_path):
    """A minimal clone with ``colab/r2_tts_bench.sh`` and stub tools on PATH."""
    repo = tmp_path / "clone"
    bench = repo / "src" / "hybrid_voice_kit" / "bench"
    (repo / "colab").mkdir(parents=True)
    bench.mkdir(parents=True)
    shutil.copyfile(R2_TTS_SCRIPT, repo / "colab" / "r2_tts_bench.sh")
    (bench / "tts.py").write_text("", encoding="utf-8")
    fleurs_dir = repo / "data" / "fleurs_pt_br"
    fleurs_dir.mkdir(parents=True)
    (fleurs_dir / "manifest.jsonl").write_text("", encoding="utf-8")

    bin_dir = repo / "stub_bin"
    bin_dir.mkdir()
    for name in ("pip", "python", "curl", "nvidia-smi"):
        stub = bin_dir / name
        stub.write_text(_STUB, encoding="utf-8")
        stub.chmod(0o755)
    nproc = bin_dir / "nproc"
    nproc.write_text("#!/bin/sh\necho 8\n", encoding="utf-8")
    nproc.chmod(0o755)
    return repo, bin_dir


def _run_r2_tts(repo, bin_dir, argv, *, cwd=None, extra=None):
    log = repo / "stub.log"
    if log.exists():
        log.unlink()
    env = dict(os.environ)
    env["PATH"] = f"{bin_dir}{os.pathsep}{env.get('PATH', '')}"
    env["HOME"] = str(repo / "home")
    env["STUB_LOG"] = str(log)
    env.pop("THREADS", None)
    if extra:
        env.update(extra)
    result = subprocess.run(
        [BASH, str(repo / "colab" / "r2_tts_bench.sh"), *argv],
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


def test_r2_tts_script_exists_and_never_clones_or_commits():
    assert R2_TTS_SCRIPT.is_file(), "colab/r2_tts_bench.sh is missing"
    text = _text(R2_TTS_SCRIPT)
    assert "set -euo pipefail" in text
    for forbidden in ("git clone", "git commit", "git push", "git checkout", "TOKEN"):
        assert forbidden not in text, f"colab/r2_tts_bench.sh must not hold {forbidden!r}"


@pytest.mark.skipif(BASH is None, reason="bash is not installed")
def test_r2_tts_setup_synth_installs_commercial_extra_without_gpl_or_torch(r2_tts_clone):
    repo, bin_dir = r2_tts_clone
    result, calls = _run_r2_tts(repo, bin_dir, ["setup-synth"])
    assert result.returncode == 0, result.stderr
    assert calls[0] == ("pip", ["install", "-e", ".[tts-commercial]"])
    assert _is_import_check(calls[1], "onnxruntime", "kokoro_onnx", "phonemizer", "piper")
    dests, _urls = _m2_downloads(calls)
    expected = {
        str(Path("models") / "tts" / name)
        for voice_id in (
            "kokoro-pt-pf_dora-direct",
            "kokoro-pt-pm_alex-direct",
            "piper-pt-cadu-direct",
        )
        for name in bench_tts.BACKEND_FILES[voice_id]
    }
    assert set(dests) == expected
    assert calls[-1] == ("python", FLEURS_ARGV)


@pytest.mark.skipif(BASH is None, reason="bash is not installed")
def test_r2_tts_setup_score_uninstalls_stale_torch_and_fetches_asr(r2_tts_clone):
    repo, bin_dir = r2_tts_clone
    result, calls = _run_r2_tts(repo, bin_dir, ["setup-score"])
    assert result.returncode == 0, result.stderr
    assert calls[0] == ("pip", ["install", "-e", ".[train]"])
    assert calls[1] == (
        "pip",
        ["uninstall", "-y", "torchaudio", "torchvision", "torchao"],
    )
    dests, _urls = _m2_downloads(calls)
    assert set(dests) == {
        str(Path("models") / "asr" / "whisper-large-v3" / name)
        for name in bench_tts.ASR_FILES
    }
    assert calls[-1] == ("nvidia-smi", ["-L"])


@pytest.mark.skipif(BASH is None, reason="bash is not installed")
@pytest.mark.parametrize("limit", [None, "10"])
def test_r2_tts_synth_and_score_run_all_three_commercial_voices(r2_tts_clone, limit):
    repo, bin_dir = r2_tts_clone
    limit_args = [] if limit is None else ["--limit", limit]
    res_synth, calls_synth = _run_r2_tts(repo, bin_dir, ["synth", *limit_args])
    res_score, calls_score = _run_r2_tts(repo, bin_dir, ["score", *limit_args])
    assert res_synth.returncode == 0, res_synth.stderr
    assert res_score.returncode == 0, res_score.stderr
    voices_seen = [args[args.index("--voice") + 1] for _n, args in calls_synth]
    assert voices_seen == [
        "kokoro-pt-pf_dora-direct",
        "kokoro-pt-pm_alex-direct",
        "piper-pt-cadu-direct",
    ]
    assert len(calls_score) == 3
    for _n, args in calls_score:
        assert args[args.index("--asr-device") + 1] == "0"
        if limit is not None:
            assert args[args.index("--limit") + 1] == limit


@pytest.mark.skipif(BASH is None, reason="bash is not installed")
@pytest.mark.parametrize(
    "argv",
    [
        [],
        ["bogus"],
        ["setup-synth", "--limit", "5"],
        ["setup-score", "--limit", "5"],
        ["synth", "--limit"],
        ["score", "--limit", "abc"],
    ],
)
def test_r2_tts_rejects_bad_arguments(r2_tts_clone, argv):
    repo, bin_dir = r2_tts_clone
    result, calls = _run_r2_tts(repo, bin_dir, argv)
    assert result.returncode == 2
    assert result.stderr.strip()
    assert calls == []


@pytest.mark.skipif(BASH is None, reason="bash is not installed")
def test_r2_tts_rejects_wrong_cwd_and_missing_manifest(r2_tts_clone, tmp_path):
    repo, bin_dir = r2_tts_clone
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    bad_cwd, calls = _run_r2_tts(repo, bin_dir, ["setup-synth"], cwd=outside)
    assert bad_cwd.returncode == 2
    assert "root of the clone" in bad_cwd.stderr
    assert calls == []

    (repo / "data" / "fleurs_pt_br" / "manifest.jsonl").unlink()
    no_manifest, calls = _run_r2_tts(repo, bin_dir, ["synth"])
    assert no_manifest.returncode == 2
    assert "manifest.jsonl" in no_manifest.stderr
    assert calls == []
