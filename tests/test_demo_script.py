"""``scripts/demo.sh`` is the one command of the README quick start."""

import os
import shutil
import socket
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlparse

import pytest

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "scripts" / "demo.sh"
README = ROOT / "README.md"
BASH = shutil.which("bash")

pytestmark = pytest.mark.skipif(BASH is None, reason="bash is not installed")


def test_demo_script_is_valid_bash():
    done = subprocess.run(
        [BASH, "-n", str(DEMO)], check=False, capture_output=True, text=True
    )
    assert done.returncode == 0, done.stderr


def test_demo_script_runs_the_stub_loop_and_stops_the_fake_server(tmp_path):
    out = tmp_path / "demo"
    env = {**os.environ, "PYTHON": sys.executable, "PYTHONDONTWRITEBYTECODE": "1"}
    done = subprocess.run(
        [BASH, str(DEMO), str(out)],
        env=env,
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    assert "route=local" in done.stdout + done.stderr
    assert (out / "reply.wav").read_bytes()[:4] == b"RIFF"
    # The trap stopped the fake: nothing listens on its port any more.
    url = urlparse((out / "server-url").read_text(encoding="utf-8").strip())
    with socket.socket() as probe:
        probe.settimeout(2)
        assert probe.connect_ex((url.hostname, url.port)) != 0


def test_readme_quick_start_runs_the_script():
    readme = README.read_text(encoding="utf-8")
    # Alone on its line, in the quick start block: not only the inline mention.
    assert "\nbash scripts/demo.sh\n" in readme
    assert "fake_llm.py" not in readme
