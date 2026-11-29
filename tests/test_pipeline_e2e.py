"""End-to-end tests of the one command line of B4, with stubs and a fake server.

Every input wav is synthetic, made here from a tone and silence: no recording
of a person is in the repo or in the test. Every request of the loop goes to
the loopback fake of :mod:`fake_llm`, so no test reaches the network.
"""

import contextlib
import logging
import os
import re
import socket
import socketserver
import subprocess
import sys
import threading
import wave

import numpy as np
import pytest

import fake_llm
from hybrid_voice_kit.pipeline import __main__ as cli
from hybrid_voice_kit.pipeline import audio_io, core, llm, stubs

OPEN_QUESTION = "quantos dias tem um ano"
"""An open question with no proper noun, so no place, person or brand is named."""

LOCAL_REQUEST = "coloca um timer de cinco minutos"
MODEL = "modelo-de-teste"

PROXY_VARIABLES = (
    "HTTP_PROXY",
    "http_proxy",
    "HTTPS_PROXY",
    "https_proxy",
    "ALL_PROXY",
    "all_proxy",
    "NO_PROXY",
    "no_proxy",
)

STAGE_LINE = re.compile(r"(?:^|\s)stage=(\w+) ms=(\d+\.\d+)$")
ROUTE_LINE = re.compile(r"(?:^|\s)route=(\w+) total_ms=(\d+\.\d+)$")


def _write_input(path, *, tone_s=0.4, silence_s=0.3, rate=audio_io.SAMPLE_RATE):
    """Write a synthetic wav: a tone, then silence, at ``rate`` mono 16-bit."""
    times = np.arange(int(rate * tone_s), dtype=np.float64) / rate
    tone = 0.3 * np.sin(2.0 * np.pi * 220.0 * times)
    silence = np.zeros(int(rate * silence_s), dtype=np.float64)
    samples = np.concatenate([tone, silence]).astype(np.float32)
    return audio_io.write_wav(path, samples)


def _environment():
    """The test environment, with every proxy variable and the key removed."""
    return {
        name: value
        for name, value in os.environ.items()
        if name.lower() not in {variable.lower() for variable in PROXY_VARIABLES}
        and name != "HVK_LLM_API_KEY"
    }


def _command(in_path, out_path, *, server_url, extra=()):
    """The CLI argument list of one turn over these files."""
    return [
        sys.executable,
        "-m",
        "hybrid_voice_kit.pipeline",
        "--in",
        str(in_path),
        "--out",
        str(out_path),
        "--server-url",
        server_url,
        "--server-model",
        MODEL,
        *extra,
    ]


def _run_cli(
    tmp_path, transcript, *, server_url, extra=(), write_transcript=True, out_path=None, env=None
):
    """Run the CLI as a subprocess and return ``(completed, out_path)``.

    ``env`` replaces :func:`_environment`, which removes every proxy variable and the key.
    """
    in_path = _write_input(tmp_path / "entrada.wav")
    if write_transcript:
        in_path.with_suffix(".txt").write_text(transcript + "\n", encoding="utf-8")
    if out_path is None:
        out_path = tmp_path / "saida.wav"
    completed = subprocess.run(
        _command(in_path, out_path, server_url=server_url, extra=extra),
        capture_output=True,
        text=True,
        timeout=120,
        env=_environment() if env is None else env,
        check=False,
    )
    return completed, out_path


def _stage_lines(stderr):
    """Return the ``(name, milliseconds)`` pairs and the route line of a log."""
    stages = []
    route = None
    for line in stderr.splitlines():
        stage = STAGE_LINE.search(line)
        if stage:
            stages.append((stage.group(1), float(stage.group(2))))
            continue
        match = ROUTE_LINE.search(line)
        if match:
            route = (match.group(1), float(match.group(2)))
    return stages, route


def _free_unused_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def test_an_open_question_goes_to_the_server_once_and_writes_a_wav(tmp_path):
    with fake_llm.FakeLlmServer() as server:
        completed, out_path = _run_cli(tmp_path, OPEN_QUESTION, server_url=server.url)

    assert completed.returncode == 0, completed.stderr
    assert len(server.requests) == 1
    assert server.requests[0]["body"]["messages"][-1] == {
        "role": "user",
        "content": OPEN_QUESTION,
    }
    with wave.open(str(out_path), "rb") as handle:
        assert handle.getnchannels() == 1
        assert handle.getframerate() == 16_000
        assert handle.getsampwidth() == 2
        assert handle.getnframes() > 0
    samples, rate = audio_io.read_wav(out_path)
    assert rate == 16_000
    assert np.any(samples != 0.0)


def test_a_local_intent_keeps_the_turn_off_the_server(tmp_path):
    with fake_llm.FakeLlmServer() as server:
        completed, out_path = _run_cli(tmp_path, LOCAL_REQUEST, server_url=server.url)

    assert completed.returncode == 0, completed.stderr
    assert server.requests == []
    _stages, route = _stage_lines(completed.stderr)
    assert route is not None
    assert route[0] == core.LOCAL_ROUTE
    assert out_path.is_file()
    assert "stage=server" not in completed.stderr


def test_the_log_has_a_stage_line_per_stage_and_the_total(tmp_path):
    with fake_llm.FakeLlmServer() as server:
        completed, _out_path = _run_cli(tmp_path, OPEN_QUESTION, server_url=server.url)

    stages, route = _stage_lines(completed.stderr)

    assert [name for name, _ms in stages] == ["wake", "vad", "stt", "decide", "server", "tts"]
    assert all(milliseconds >= 0.0 for _name, milliseconds in stages)
    assert route is not None
    assert route[0] == core.SERVER_ROUTE
    printed_total = sum(milliseconds for _name, milliseconds in stages)
    assert route[1] == pytest.approx(printed_total, abs=0.0005 * len(stages) + 1e-9)


def test_the_log_has_no_server_line_for_a_local_turn(tmp_path):
    with fake_llm.FakeLlmServer() as server:
        completed, _out_path = _run_cli(tmp_path, LOCAL_REQUEST, server_url=server.url)

    stages, route = _stage_lines(completed.stderr)

    assert [name for name, _ms in stages] == ["wake", "vad", "stt", "decide", "tts"]
    assert route[0] == core.LOCAL_ROUTE


def test_a_server_that_is_down_speaks_the_fallback_and_exits_zero(tmp_path):
    url = f"http://127.0.0.1:{_free_unused_port()}/v1"
    completed, out_path = _run_cli(tmp_path, OPEN_QUESTION, server_url=url)

    assert completed.returncode == 0, completed.stderr
    stages, route = _stage_lines(completed.stderr)
    assert [name for name, _ms in stages] == ["wake", "vad", "stt", "decide", "server", "tts"]
    assert route is not None
    assert route[0] == core.SERVER_ERROR_ROUTE
    assert core.SERVER_FALLBACK_REPLY not in completed.stderr
    samples, _rate = audio_io.read_wav(out_path)
    assert np.any(samples != 0.0)
    assert samples.size == len(stubs.tone_tts()(core.SERVER_FALLBACK_REPLY))


def test_a_turn_with_no_speech_writes_no_output_file(tmp_path):
    in_path = audio_io.write_wav(
        tmp_path / "silencio.wav", np.zeros(8_000, dtype=np.float32)
    )
    in_path.with_suffix(".txt").write_text(OPEN_QUESTION + "\n", encoding="utf-8")
    out_path = tmp_path / "saida.wav"
    with fake_llm.FakeLlmServer() as server:
        completed = subprocess.run(
            _command(in_path, out_path, server_url=server.url),
            capture_output=True,
            text=True,
            timeout=120,
            env=_environment(),
            check=False,
        )

    assert completed.returncode == 0, completed.stderr
    _stages, route = _stage_lines(completed.stderr)
    assert route[0] == core.STOPPED_ROUTE
    assert not out_path.exists()
    assert server.requests == []


def test_a_missing_transcript_file_is_reported_and_exits_two(tmp_path):
    completed, out_path = _run_cli(
        tmp_path, OPEN_QUESTION, server_url="http://127.0.0.1:1/v1", write_transcript=False
    )

    assert completed.returncode == 2
    assert "entrada.txt" in completed.stderr
    assert not out_path.exists()


def test_backends_real_names_the_flag_it_is_missing(tmp_path):
    completed, out_path = _run_cli(
        tmp_path, OPEN_QUESTION, server_url="http://127.0.0.1:1/v1", extra=["--backends", "real"]
    )

    assert completed.returncode == 2
    assert "--stt, --tts" in completed.stderr
    assert not out_path.exists()


@pytest.mark.parametrize(
    "server_url",
    ["not-a-url", "ftp://127.0.0.1:1/v1", "http://pessoa:senha-falsa@127.0.0.1:1/v1"],
)
def test_a_server_url_that_is_not_usable_is_refused_with_exit_two(tmp_path, server_url):
    completed, out_path = _run_cli(tmp_path, OPEN_QUESTION, server_url=server_url)

    assert completed.returncode == 2, completed.stderr
    assert "base_url" in completed.stderr
    assert "senha-falsa" not in completed.stderr
    assert not out_path.exists()


def test_a_bad_server_url_is_refused_even_when_the_turn_stays_local(tmp_path):
    completed, out_path = _run_cli(tmp_path, LOCAL_REQUEST, server_url="not-a-url")

    assert completed.returncode == 2, completed.stderr
    assert not out_path.exists()


@pytest.mark.parametrize("server_url", ["not-a-url", "ftp://127.0.0.1:1/v1"])
def test_build_stages_refuses_a_bad_server_url_before_the_turn(server_url):
    with pytest.raises(ValueError, match="http or https"):
        cli.build_stages(
            in_path="entrada.wav", server_url=server_url, server_model=MODEL
        )


def test_an_output_path_that_is_a_directory_is_reported_and_exits_two(tmp_path):
    out_path = tmp_path / "saida.wav"
    out_path.mkdir()
    completed, _out_path = _run_cli(
        tmp_path, OPEN_QUESTION, server_url="http://127.0.0.1:1/v1", out_path=out_path
    )

    assert completed.returncode == 2, completed.stderr
    assert "saida.wav" in completed.stderr
    assert out_path.is_dir()


def test_a_transcript_path_that_is_a_directory_is_reported_and_exits_two(tmp_path):
    in_path = _write_input(tmp_path / "entrada.wav")
    in_path.with_suffix(".txt").mkdir()
    out_path = tmp_path / "saida.wav"
    completed = subprocess.run(
        _command(in_path, out_path, server_url="http://127.0.0.1:1/v1"),
        capture_output=True,
        text=True,
        timeout=120,
        env=_environment(),
        check=False,
    )

    assert completed.returncode == 2, completed.stderr
    assert "entrada.txt" in completed.stderr
    assert not out_path.exists()


def test_an_input_that_is_not_a_wav_is_reported_and_exits_two(tmp_path):
    in_path = tmp_path / "corrompido.wav"
    in_path.write_bytes(b"isto nao e um wav")
    out_path = tmp_path / "saida.wav"
    completed = subprocess.run(
        _command(in_path, out_path, server_url="http://127.0.0.1:1/v1"),
        capture_output=True,
        text=True,
        timeout=120,
        env=_environment(),
        check=False,
    )

    assert completed.returncode == 2, completed.stderr
    assert "corrompido.wav" in completed.stderr
    assert not out_path.exists()


def test_an_input_that_is_not_mono_16_bit_is_reported_and_exits_two(tmp_path):
    in_path = tmp_path / "estereo.wav"
    with wave.open(str(in_path), "wb") as handle:
        handle.setnchannels(2)
        handle.setsampwidth(2)
        handle.setframerate(audio_io.SAMPLE_RATE)
        handle.writeframes(np.zeros(320, dtype="<i2").tobytes())
    out_path = tmp_path / "saida.wav"
    completed = subprocess.run(
        _command(in_path, out_path, server_url="http://127.0.0.1:1/v1"),
        capture_output=True,
        text=True,
        timeout=120,
        env=_environment(),
        check=False,
    )

    assert completed.returncode == 2, completed.stderr
    assert "estereo.wav" in completed.stderr
    assert "mono 16-bit" in completed.stderr
    assert not out_path.exists()


def test_a_missing_input_wav_is_reported_and_exits_two(tmp_path, capsys):
    code = cli.main(
        [
            "--in",
            str(tmp_path / "sem-arquivo.wav"),
            "--out",
            str(tmp_path / "saida.wav"),
            "--server-url",
            "http://127.0.0.1:1/v1",
            "--server-model",
            MODEL,
        ]
    )

    assert code == 2
    assert "sem-arquivo.wav" in capsys.readouterr().err


@pytest.mark.parametrize(
    "host",
    ["texto.private.invalid", "texto.private.invalid\u2100"],
)
def test_a_bad_server_url_names_no_part_of_it_on_stderr(tmp_path, capsys, host):
    """The URL may come from Colab Secrets, so the error must not quote it.

    ``\\u2100`` is incompatible with NFKC, and :func:`urllib.parse.urlsplit`
    raises a ``ValueError`` that quotes the netloc for it. The CLI must print a
    fixed sentence instead, whether the URL is simply not http or is refused by
    the parser itself.
    """
    in_path = _write_input(tmp_path / "entrada.wav")
    in_path.with_suffix(".txt").write_text(LOCAL_REQUEST + "\n", encoding="utf-8")

    code = cli.main(
        [
            "--in",
            str(in_path),
            "--out",
            str(tmp_path / "saida.wav"),
            "--server-url",
            f"ftp://{host}/v1",
            "--server-model",
            MODEL,
        ]
    )

    written = capsys.readouterr().err
    assert code == 2
    assert host not in written
    assert "texto.private.invalid" not in written


ENCODING_URL_MARKER = "marcador-sintetico-de-encoding"
"""A synthetic path segment of a URL the request cannot encode; never a real host or path."""

UNENCODABLE_CHARACTER = "\ue001"
"""A private-use character, which ``http.client`` encodes as ASCII and so refuses."""


def test_a_server_url_the_request_cannot_encode_writes_nothing_of_it(tmp_path):
    """The traceback of the encoding error names a character of the URL, so the client drops it.

    ``http.client`` encodes the request line as ASCII, which raises for the
    private-use character of the path. The loop logs the traceback of a failing
    server stage. That traceback prints the message of the exception, which
    names the rejected character in its escaped form and its position in the
    request line: that is what reached stderr. The ``object`` of the exception
    is the request line itself, ``POST <path> HTTP/1.1``, with the path of the
    URL but not its host; no traceback prints it.
    """
    url = f"http://127.0.0.1:0/v1/{ENCODING_URL_MARKER}{UNENCODABLE_CHARACTER}"
    completed, out_path = _run_cli(
        tmp_path, OPEN_QUESTION, server_url=url, extra=["--tau", "2"]
    )

    assert completed.returncode == 0, completed.stderr
    _stages, route = _stage_lines(completed.stderr)
    assert route is not None
    assert route[0] == core.SERVER_ERROR_ROUTE
    for text in (completed.stderr, completed.stdout):
        assert UNENCODABLE_CHARACTER not in text
        assert ascii(UNENCODABLE_CHARACTER)[1:-1] not in text
        assert ENCODING_URL_MARKER not in text
        assert "UnicodeEncodeError" not in text
    assert "could not be encoded" in completed.stderr
    samples, _rate = audio_io.read_wav(out_path)
    assert np.any(samples != 0.0)


PATH_MARKER = "marcador-sintetico-de-caminho"
"""A synthetic path segment of the server URL; never a real host or path."""

BEARER = "sk-test-marcador-sintetico-de-bearer"
"""A synthetic value of ``HVK_LLM_API_KEY``; never a real key."""

PROXY_URL = "http:/usuario-sintetico:senha-sintetica@proxy-sintetico.invalid:3128"
"""A synthetic proxy URL with one slash after its scheme; never a real proxy."""

REQUEST_MARKERS = (
    PATH_MARKER,
    "marcador-sintetico-de-bearer",
    "host-sintetico",
    "usuario-sintetico",
    "senha-sintetica",
    "proxy-sintetico",
)
"""The parts of the request and of the proxy that no line of the CLI may hold."""

LLM_ERROR_LINE = f"{llm.LlmError.__module__}.{llm.LlmError.__qualname__}: "
"""How the traceback of a failed server stage starts its last line, for an ``LlmError``."""


def _location_reflecting(marker):
    """A server that answers 302 with ``marker`` between brackets in ``Location``.

    That is what a server that reflects the request path or the bearer into
    ``Location`` sends, and ``urlsplit`` takes the brackets for an IPv6 host
    and raises a ``ValueError`` that quotes what is inside them.
    """

    @contextlib.contextmanager
    def case():
        with fake_llm.FakeLlmServer(mode=302, redirect_to=f"http://[{marker}]/") as server:
            variables = {llm.API_KEY_ENV: BEARER}
            yield f"{server.url}/v1/{PATH_MARKER}", variables, "the text server returned HTTP 302"

    return case


class _ClosingProxy(socketserver.ThreadingTCPServer):
    """A loopback listener that closes each connection it accepts: a proxy that never answers."""

    daemon_threads = True

    def __init__(self):
        super().__init__(("127.0.0.1", 0), socketserver.BaseRequestHandler)

    def __enter__(self):
        threading.Thread(target=self.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *exc_info):
        self.shutdown()
        self.server_close()


@contextlib.contextmanager
def _tunnel_to_a_host_with_a_control_character():
    """``Request`` unquotes the host, so ``%00`` reaches the tunnel as a control character.

    ``http.client`` checks the tunnel host once the connection to the proxy is
    open, so the proxy must accept it, and raises ``ValueError("Tunnel host
    can't contain control characters %r")`` with the host. By their source, that
    check is in 3.11.18 and 3.13.18, the versions of the CI, and in a
    distribution build of 3.12.3, but not in 3.11.14, 3.13.9 nor the upstream
    3.12.3. Without it the request goes on to the proxy, which closes the
    connection, and the ``LlmError`` has another message (not run), so only its
    class is fixed here.
    """
    with _ClosingProxy() as proxy:
        variables = {"https_proxy": f"http://127.0.0.1:{proxy.server_address[1]}"}
        yield "https://host-sintetico%00.invalid/v1", variables, None


@contextlib.contextmanager
def _proxy_url_with_no_authority():
    """urllib refuses ``http:/…`` with a ``ValueError`` that quotes the proxy URL whole."""
    variables = {"http_proxy": PROXY_URL}
    url = f"http://127.0.0.1:{_free_unused_port()}/v1"
    yield url, variables, "the request to the text server failed (ValueError)"


HTTP_STACK_CASES = {
    "location-reflecting-the-path": _location_reflecting(PATH_MARKER),
    "location-reflecting-the-bearer": _location_reflecting(BEARER),
    "tunnel-to-a-host-with-a-control-character": _tunnel_to_a_host_with_a_control_character,
    "proxy-url-with-no-authority": _proxy_url_with_no_authority,
}
"""Requests that the HTTP stack refuses with an exception that quotes a part of them.

Each case yields the server URL, the variables to add to the environment and
the message of the ``LlmError`` the log must end with, or ``None`` when only
its class is fixed.
"""


@pytest.mark.parametrize("case", HTTP_STACK_CASES.values(), ids=HTTP_STACK_CASES.keys())
def test_a_request_the_http_stack_refuses_puts_nothing_of_it_on_stderr(tmp_path, case):
    """The loop logs the traceback of a failed server stage, so it must end with an ``LlmError``.

    One traceback, whose last line is an ``LlmError``, and no marker anywhere:
    the exception that the HTTP stack raised is neither chained nor quoted.
    """
    with case() as (server_url, variables, expected):
        completed, out_path = _run_cli(
            tmp_path,
            OPEN_QUESTION,
            server_url=server_url,
            extra=["--tau", "2"],
            env={**_environment(), **variables},
        )

    assert completed.returncode == 0, completed.stderr
    _stages, route = _stage_lines(completed.stderr)
    assert route is not None
    assert route[0] == core.SERVER_ERROR_ROUTE
    for text in (completed.stderr, completed.stdout):
        for marker in REQUEST_MARKERS:
            assert marker not in text
    assert completed.stderr.count("Traceback (most recent call last)") == 1
    errors = [line for line in completed.stderr.splitlines() if line.startswith(LLM_ERROR_LINE)]
    assert len(errors) == 1
    if expected is not None:
        assert errors == [LLM_ERROR_LINE + expected]
    samples, _rate = audio_io.read_wav(out_path)
    assert np.any(samples != 0.0)


PLAIN_URL = "https://texto.private.invalid/v1/marcador-sintetico-de-segredo"

HOSTILE_URL = (
    "https://usuario-sintetico:senha-sintetica'\\\n\x07resto-sintetico"
    '@texto.private.invalid/v1/marcador-sintetico-de-segredo"caminho'
)
"""A synthetic URL with a backslash, a newline, a control character and both quotes."""

LOOP_ARGV = ["--in", "entrada.wav", "--out", "saida.wav", "--server-model", MODEL]
"""Every required flag of the loop but the server URL, so each case fails on its URL word."""

REFUSED_LOOP_LINES = {
    "ambiguous-prefix": lambda url: LOOP_ARGV + ["--server-=" + url],
    "unknown-flag-equals": lambda url: LOOP_ARGV + ["--server-url", "x", "--serverurl=" + url],
    "unknown-flag": lambda url: LOOP_ARGV + ["--server-url", "x", "--serverurl", url],
    "extra-word": lambda url: LOOP_ARGV + ["--server-url", "x", url],
    "invalid-float": lambda url: LOOP_ARGV + ["--server-url", "x", "--tau", url],
    "invalid-int-after-equals": lambda url: LOOP_ARGV + ["--server-url", "x", "--threads=" + url],
    "invalid-choice": lambda url: LOOP_ARGV + ["--server-url", "x", "--backends", url],
    "ignored-explicit-argument": lambda url: LOOP_ARGV + ["--server-url", "x", "--help=" + url],
    "suffix-of-h": lambda url: LOOP_ARGV + ["--server-url", "x", "-h--" + url],
    "single-dash": lambda url: LOOP_ARGV + ["--server-url", "x", "-" + url.split("://", 1)[1]],
    "double-dash": lambda url: LOOP_ARGV + ["--server-url", "x", "--" + url],
    "glued-to-the-flag": lambda url: LOOP_ARGV + ["--server-url", "x", "--server-url" + url],
    "after-double-dash": lambda url: LOOP_ARGV + ["--server-url", "x", "--", url],
}
"""Command lines the loop's parser refuses, each on a word that holds the URL."""


def _loop_refusal():
    """Return what a refusal of the loop's parser writes to stderr: its usage and one line."""
    parser = cli.build_parser()
    return parser.format_usage() + f"{parser.prog}: error: {cli.REFUSED}\n"


def test_the_loop_parser_prints_none_of_the_message_argparse_built(capsys):
    """argparse builds the message of ``error`` from the words it refused, in forms of its own."""
    with pytest.raises(SystemExit) as info:
        cli.build_parser().error(f"argument --tau: invalid float value: {HOSTILE_URL!r}")

    captured = capsys.readouterr()
    assert info.value.code == 2
    assert captured.err == _loop_refusal()
    assert captured.out == ""


@pytest.mark.parametrize("url", [PLAIN_URL, HOSTILE_URL], ids=["plain", "hostile"])
@pytest.mark.parametrize("argv_of", REFUSED_LOOP_LINES.values(), ids=REFUSED_LOOP_LINES.keys())
def test_a_refused_loop_command_line_is_reported_with_nothing_taken_from_it(capsys, argv_of, url):
    """The refusal is the usage and a fixed line, so no form of the URL can reach stderr."""
    with pytest.raises(SystemExit) as info:
        cli.main(argv_of(url))

    captured = capsys.readouterr()
    assert info.value.code == 2
    assert captured.err == _loop_refusal()
    assert captured.out == ""


def test_the_key_from_the_environment_never_reaches_the_log(tmp_path, monkeypatch, caplog):
    secret = "sk-test-nao-vaze-esta-chave"
    monkeypatch.setenv("HVK_LLM_API_KEY", secret)

    with caplog.at_level(logging.DEBUG, logger="hybrid_voice_kit"):
        in_path = _write_input(tmp_path / "entrada.wav")
        in_path.with_suffix(".txt").write_text(OPEN_QUESTION + "\n", encoding="utf-8")
        with fake_llm.FakeLlmServer(mode=500, echo_auth=True) as server:
            result = cli.run(
                in_path,
                tmp_path / "saida.wav",
                server_url=server.url,
                server_model=MODEL,
            )

    assert result.route == core.SERVER_ERROR_ROUTE
    assert secret not in caplog.text


def test_the_stub_keyword_decider_reads_the_closed_list():
    decide = stubs.keyword_decider()

    assert decide("coloca um timer de cinco minutos") == (
        "set_timer",
        stubs.KEYWORD_PROBABILITY,
    )
    assert decide("Toca minha playlist!") == ("play_music", stubs.KEYWORD_PROBABILITY)
    assert decide("qual é o status do pedido")[0] == "order_status"
    assert decide("chama o atendente")[0] == "talk_to_support"
    assert decide(OPEN_QUESTION) == ("other", stubs.OTHER_PROBABILITY)


def test_the_stub_energy_vad_keeps_the_loud_span_and_silence_is_none():
    vad = stubs.energy_vad()
    silence = np.zeros(audio_io.SAMPLE_RATE, dtype=np.float32)
    tone = np.concatenate(
        [silence[:4000], np.full(8000, 0.2, dtype=np.float32), silence[:4000]]
    )

    assert vad(silence) is None
    assert vad(np.zeros(0, dtype=np.float32)) is None
    speech = vad(tone)
    assert speech is not None
    assert np.max(speech) == pytest.approx(0.2)
    assert 0 < speech.size <= tone.size
    assert speech.size < tone.size


def test_the_stub_vad_rejects_an_unusable_frame_or_threshold():
    with pytest.raises(ValueError, match="frame_ms"):
        stubs.energy_vad(frame_ms=0.0)
    with pytest.raises(ValueError, match="threshold"):
        stubs.energy_vad(threshold=-1.0)


def test_the_stub_vad_rejects_a_nan_frame_or_threshold():
    with pytest.raises(ValueError, match="frame_ms"):
        stubs.energy_vad(frame_ms=float("nan"))
    with pytest.raises(ValueError, match="threshold"):
        stubs.energy_vad(threshold=float("nan"))


def test_the_stub_tts_rejects_a_nan_setting():
    with pytest.raises(ValueError, match="ms_per_char"):
        stubs.tone_tts(ms_per_char=float("nan"))
    with pytest.raises(ValueError, match="fade_ms"):
        stubs.tone_tts(fade_ms=float("nan"))


def test_the_stub_stt_names_a_transcript_it_cannot_read(tmp_path):
    (tmp_path / "entrada.txt").mkdir()
    stt = stubs.transcript_stage(tmp_path / "entrada.wav")

    with pytest.raises(ValueError, match="entrada.txt"):
        stt(np.zeros(1600, dtype=np.float32))


def test_the_stub_tone_length_follows_the_text():
    tts = stubs.tone_tts()

    short = tts("oi")
    long = tts("uma resposta bem mais longa do que a outra")

    assert len(long) > len(short)
    assert short.dtype == np.float32
    assert np.max(np.abs(short)) == pytest.approx(0.2, abs=1e-6)


def test_the_stub_tts_rejects_unusable_settings():
    with pytest.raises(ValueError, match="ms_per_char"):
        stubs.tone_tts(ms_per_char=0.0)
    with pytest.raises(ValueError, match="amplitude"):
        stubs.tone_tts(amplitude=0.0)
    with pytest.raises(ValueError, match="fade_ms"):
        stubs.tone_tts(fade_ms=-1.0)


def test_the_stub_wake_stage_always_fires():
    assert stubs.wake_stage()(np.zeros(16, dtype=np.float32)) is True


def test_importing_the_cli_loads_no_heavy_library():
    code = (
        "import sys\n"
        "import hybrid_voice_kit.pipeline.__main__\n"
        "import hybrid_voice_kit.pipeline.stubs\n"
        "heavy = [name for name in "
        "('ctranslate2', 'faster_whisper', 'kokoro_onnx', 'onnxruntime', 'piper', "
        "'sherpa_onnx', 'torch', 'transformers') if name in sys.modules]\n"
        "print(','.join(heavy))\n"
    )

    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )

    assert result.stdout.strip() == ""
