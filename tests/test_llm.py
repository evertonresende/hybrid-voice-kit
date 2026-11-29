"""Tests of the OpenAI-compatible text client and its loopback fake server."""

import http.client
import logging
import socket
import time
import traceback
import urllib.error
from pathlib import Path

import pytest

import fake_llm
from hybrid_voice_kit.pipeline import core, llm

TRANSCRIPT = "quantos dias tem um ano"
MODEL = "modelo-de-teste"
SECRET = "sk-test-nao-vaze-esta-chave"
"""A value that must never leave through a log line or an error."""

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


@pytest.fixture(autouse=True)
def no_proxy_environment(monkeypatch):
    """Keep every request on loopback, even on a machine with a proxy set."""
    for name in PROXY_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


@pytest.fixture
def no_key(no_proxy_environment):
    monkeypatch = no_proxy_environment
    monkeypatch.delenv(llm.API_KEY_ENV, raising=False)
    return monkeypatch


def _call(server, **kwargs):
    options = {"base_url": server.url, "model": MODEL}
    options.update(kwargs)
    return llm.chat_completion(TRANSCRIPT, **options)


def _leaks(error, secret):
    """The places where ``secret`` appears in ``error``, by name."""
    forms = {
        "str": str(error),
        "repr": repr(error),
        "traceback": "".join(traceback.format_exception(error)),
    }
    return [name for name, text in forms.items() if secret in text]


def _stages(server):
    return core.Stages(
        wake=lambda audio: True,
        vad=lambda audio: [0.0],
        stt=lambda samples: TRANSCRIPT,
        decide=lambda transcript: ("other", 0.9),
        server=server,
        tts=lambda text: [0.0],
    )


def test_the_fake_server_binds_loopback_only(no_key):
    with fake_llm.FakeLlmServer() as server:
        assert server.url.startswith("http://127.0.0.1:")


def test_the_fake_server_sees_the_path_model_and_messages(no_key):
    with fake_llm.FakeLlmServer() as server:
        reply = _call(server)

    (request,) = server.requests
    assert request["method"] == "POST"
    assert request["path"] == "/chat/completions"
    body = request["body"]
    assert body["model"] == MODEL
    assert isinstance(body["max_tokens"], int)
    assert body["messages"][0] == {"role": "system", "content": llm.SYSTEM_PROMPT}
    assert body["messages"][-1] == {"role": "user", "content": TRANSCRIPT}
    assert reply == fake_llm.REPLY


def test_the_max_tokens_flag_reaches_the_request(no_key):
    with fake_llm.FakeLlmServer() as server:
        _call(server, max_tokens=17)

    assert server.requests[0]["body"]["max_tokens"] == 17


def test_the_auth_header_is_there_when_the_key_is_set(monkeypatch):
    monkeypatch.setenv(llm.API_KEY_ENV, SECRET)

    with fake_llm.FakeLlmServer() as server:
        _call(server)

    assert server.requests[0]["headers"]["authorization"] == f"Bearer {SECRET}"


def test_no_auth_header_when_the_key_is_not_set(no_key):
    with fake_llm.FakeLlmServer() as server:
        _call(server)

    assert "authorization" not in server.requests[0]["headers"]


def test_the_key_never_appears_in_a_log_or_in_an_error(monkeypatch, caplog):
    monkeypatch.setenv(llm.API_KEY_ENV, SECRET)

    with (
        caplog.at_level(logging.DEBUG),
        fake_llm.FakeLlmServer(mode=500, echo_auth=True) as server,
        pytest.raises(llm.LlmError) as info,
    ):
        _call(server)

    assert _leaks(info.value, SECRET) == []
    assert SECRET not in caplog.text


@pytest.mark.parametrize("mode", [401, 500, fake_llm.BAD_JSON])
def test_the_key_never_appears_when_the_answer_echoes_it(monkeypatch, caplog, mode):
    monkeypatch.setenv(llm.API_KEY_ENV, SECRET)

    with (
        caplog.at_level(logging.DEBUG),
        fake_llm.FakeLlmServer(mode=mode, echo_auth=True) as server,
        pytest.raises(llm.LlmError) as info,
    ):
        _call(server)

    assert _leaks(info.value, SECRET) == []
    assert SECRET not in caplog.text


def test_the_key_never_appears_in_the_log_of_a_failed_turn(monkeypatch, caplog):
    monkeypatch.setenv(llm.API_KEY_ENV, SECRET)

    with (
        caplog.at_level(logging.DEBUG),
        fake_llm.FakeLlmServer(mode=500, echo_auth=True) as server,
    ):
        result = core.run_turn(None, _stages(llm.server_stage(server.url, MODEL)), tau=0.5)

    assert result.route == core.SERVER_ERROR_ROUTE
    assert SECRET not in caplog.text
    assert SECRET not in repr(result)


URL_MARKER = "marcador-sintetico-de-caminho"
"""A synthetic path segment of a private endpoint; never a real host or path."""


def test_a_refused_connection_logs_no_part_of_the_url(no_key, caplog):
    """A DEBUG handler sees every record of a failed turn, and none holds the URL."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    base_url = f"http://127.0.0.1:{port}/{URL_MARKER}/v1"

    with caplog.at_level(logging.DEBUG, logger="hybrid_voice_kit"):
        result = core.run_turn(None, _stages(llm.server_stage(base_url, MODEL)), tau=0.5)

    assert result.route == core.SERVER_ERROR_ROUTE
    assert caplog.records, "the failed turn logged nothing, so the check saw nothing"
    assert URL_MARKER not in caplog.text
    assert f"127.0.0.1:{port}" not in caplog.text


def test_a_key_with_a_line_break_never_reaches_the_log_of_a_turn(monkeypatch, caplog):
    monkeypatch.setenv(llm.API_KEY_ENV, "sk-test\n")

    with caplog.at_level(logging.DEBUG), fake_llm.FakeLlmServer() as server:
        result = core.run_turn(None, _stages(llm.server_stage(server.url, MODEL)), tau=0.5)

    assert result.route == core.SERVER_ERROR_ROUTE
    assert server.requests == []
    assert "sk-test" not in caplog.text


@pytest.mark.parametrize("key", ["sk-test\n", "sk-test\r", "sk-téste", "sk test"])
def test_an_invalid_key_raises_without_echoing_it(monkeypatch, caplog, key):
    monkeypatch.setenv(llm.API_KEY_ENV, key)
    visible = key.strip()

    with (
        caplog.at_level(logging.DEBUG),
        fake_llm.FakeLlmServer() as server,
        pytest.raises(llm.LlmError) as info,
    ):
        _call(server)

    assert server.requests == []
    assert "invalid characters" in str(info.value)
    assert info.value.status is None
    assert _leaks(info.value, visible) == []
    assert visible not in caplog.text


@pytest.mark.parametrize("status", [400, 500])
def test_an_http_error_raises_llm_error_with_the_status(no_key, status):
    with fake_llm.FakeLlmServer(mode=status) as server, pytest.raises(llm.LlmError) as info:
        _call(server)

    assert info.value.status == status
    assert str(status) in str(info.value)
    assert info.value.__context__ is None


REDIRECT_STATUSES = [301, 302, 303, 307, 308]
"""Every status that urllib's redirect handler answers, each one a method of its own."""


@pytest.mark.parametrize("status", REDIRECT_STATUSES)
def test_a_redirect_is_not_followed(monkeypatch, status):
    monkeypatch.setenv(llm.API_KEY_ENV, SECRET)

    with (
        fake_llm.FakeLlmServer() as target,
        fake_llm.FakeLlmServer(mode=status, redirect_to=target.url + "/steal") as source,
        pytest.raises(llm.LlmError) as info,
    ):
        _call(source)

    assert info.value.status == status
    assert len(source.requests) == 1
    assert target.requests == []


@pytest.mark.parametrize("reflected", ["path", "bearer"])
@pytest.mark.parametrize("status", REDIRECT_STATUSES)
def test_a_redirect_raises_its_status_without_reading_its_location(monkeypatch, status, reflected):
    """urllib parses ``Location`` before it asks whether to follow it, and the parse quotes it.

    The fake answers a ``Location`` with a value of the request between brackets, as a server
    that reflects the path or the bearer would. ``urlsplit`` takes the brackets for an IPv6 host
    and raises a ``ValueError`` that quotes what is inside, so the client must not read it.
    """
    monkeypatch.setenv(llm.API_KEY_ENV, SECRET)
    marker = URL_MARKER if reflected == "path" else SECRET

    with (
        fake_llm.FakeLlmServer(mode=status, redirect_to=f"http://[{marker}]/") as server,
        pytest.raises(llm.LlmError) as info,
    ):
        llm.chat_completion(TRANSCRIPT, base_url=f"{server.url}/v1/{URL_MARKER}", model=MODEL)

    assert server.requests[0]["path"] == f"/v1/{URL_MARKER}/chat/completions"
    assert server.requests[0]["headers"]["authorization"] == f"Bearer {SECRET}"
    assert info.value.status == status
    assert str(info.value) == f"the text server returned HTTP {status}"
    assert info.value.__context__ is None
    assert _leaks(info.value, marker) == []


def test_a_malformed_http_response_raises_llm_error(no_key):
    with (
        fake_llm.FakeLlmServer(mode=fake_llm.GARBAGE) as server,
        pytest.raises(llm.LlmError) as info,
    ):
        _call(server)

    assert info.value.status is None
    assert info.value.__context__ is None
    assert "GARBAGE" not in str(info.value)
    assert "GARBAGE" not in repr(info.value)


@pytest.mark.parametrize(
    "base_url",
    ["file:///tmp/socket", "ftp://127.0.0.1:1/v1", "127.0.0.1:1/v1"],
)
def test_a_base_url_that_is_not_http_raises_value_error(no_key, base_url):
    with pytest.raises(ValueError, match="http or https"):
        llm.chat_completion(TRANSCRIPT, base_url=base_url, model=MODEL)


NFKC_HOST_MARKER = "marcador-sintetico-de-host"
"""A synthetic host label of a URL that ``urlsplit`` refuses; never a real host."""


def test_a_base_url_that_urlsplit_refuses_keeps_nothing_of_its_error(no_key):
    """``urlsplit`` quotes the netloc of a host that NFKC changes, so its error must not ride along."""
    base_url = f"http://{NFKC_HOST_MARKER}℀.invalid/v1"

    with pytest.raises(ValueError, match="http or https") as info:
        llm.chat_completion(TRANSCRIPT, base_url=base_url, model=MODEL)

    assert info.value.__cause__ is None
    assert info.value.__context__ is None
    assert _leaks(info.value, NFKC_HOST_MARKER) == []


def test_a_base_url_with_credentials_is_rejected_without_echoing_them(no_key):
    with pytest.raises(ValueError, match="user information") as info:
        llm.chat_completion(
            TRANSCRIPT, base_url="http://user:senha-falsa@127.0.0.1:1/v1", model=MODEL
        )

    assert "senha-falsa" not in str(info.value)


UNENCODABLE_MARKER = "marcador-sintetico-de-encoding"
"""A synthetic path segment of a URL the request cannot encode; never a real host or path."""


@pytest.mark.parametrize(
    "path",
    [f"{UNENCODABLE_MARKER}\ue001", f"{UNENCODABLE_MARKER}\U0001f600", f"{UNENCODABLE_MARKER}\u00e9"],
    ids=["private-use", "emoji", "accent"],
)
def test_a_url_the_request_cannot_encode_raises_without_echoing_it(no_key, caplog, path):
    """``http.client`` raises ``UnicodeEncodeError`` when it encodes the request line as ASCII.

    Its message, which a traceback prints, names the rejected character in its
    escaped form and its position in the line. Its ``object`` is the request line,
    ``POST <path> HTTP/1.1``, with the path of the URL but not its host. The client
    must raise an :class:`llm.LlmError` with a fixed message, no cause and no context.
    """
    base_url = f"http://127.0.0.1:0/v1/{path}"
    character = path[-1]

    with caplog.at_level(logging.DEBUG), pytest.raises(llm.LlmError) as info:
        llm.chat_completion(TRANSCRIPT, base_url=base_url, model=MODEL)

    assert str(info.value) == "the request could not be encoded"
    assert info.value.status is None
    assert info.value.__cause__ is None
    assert info.value.__context__ is None
    for marker in (UNENCODABLE_MARKER, character, ascii(character)[1:-1]):
        assert _leaks(info.value, marker) == []
        assert marker not in caplog.text


PROXY_URL = "http:/usuario-sintetico:senha-sintetica@proxy-sintetico.invalid:3128"
"""A synthetic proxy URL with one slash after its scheme; never a real proxy.

urllib refuses it with ``ValueError("proxy URL with no authority: %r")``, which
quotes it whole, password included.
"""

PROXY_MARKERS = ("usuario-sintetico", "senha-sintetica", "proxy-sintetico")

LONG_LABEL = "a" * 64
"""A host label one character over the 63 that the IDNA codec accepts."""

OTHER_FAILURE = "the request to the text server failed"
"""The start of the message for an exception that no other clause names."""


class _RaisingOpener:
    """An opener whose ``open`` raises ``error``, for a class no other clause catches."""

    def __init__(self, error):
        self.error = error

    def open(self, request, timeout):
        raise self.error


def _proxy_with_no_authority(monkeypatch):
    monkeypatch.setenv("http_proxy", PROXY_URL)
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    return f"http://127.0.0.1:{port}/v1", PROXY_MARKERS, (f"{OTHER_FAILURE} (ValueError)",)


def _host_label_too_long(monkeypatch):
    """The IDNA codec refuses the label before any DNS query.

    By the source of ``encodings/idna.py``, it raises ``UnicodeError`` in 3.11.14,
    3.11.18 and the local 3.12.3, and ``UnicodeEncodeError`` in 3.13.9 and 3.13.18,
    which the clause of the encoding error answers. The host here is ASCII, so in
    3.13 ``Codec.encode`` raises it itself, with the whole host, the long label and
    ``.invalid``, as its ``object``, and on the path that is not ASCII it raises a new
    one over the whole original non-ASCII hostname in place of the error of ``ToASCII``. ``ToASCII``,
    which ``Codec.encode`` calls label by label for a host that is not ASCII, may raise
    one whose ``object`` is the normalized label, after ``nameprep``, not the one it
    received.
    """
    messages = (f"{OTHER_FAILURE} (UnicodeError)", "the request could not be encoded")
    return f"http://{LONG_LABEL}.invalid/v1", (LONG_LABEL,), messages


def _an_exception_of_no_other_class(monkeypatch):
    error = TypeError(f"{URL_MARKER} {SECRET}")
    monkeypatch.setattr(llm, "_opener", lambda: _RaisingOpener(error))
    return "http://127.0.0.1:1/v1", (URL_MARKER, SECRET), (f"{OTHER_FAILURE} (TypeError)",)


def _a_request_its_constructor_refuses(monkeypatch):
    """A stand-in for ``Request`` raises, so the build of the request fails inside the ``try``."""

    def refuse(*args, **kwargs):
        raise ValueError(f"{URL_MARKER} {SECRET}")

    monkeypatch.setattr(llm.urllib.request, "Request", refuse)
    return "http://127.0.0.1:1/v1", (URL_MARKER, SECRET), (f"{OTHER_FAILURE} (ValueError)",)


HTTP_STACK_ERRORS = {
    "proxy-url-with-no-authority": _proxy_with_no_authority,
    "host-label-too-long": _host_label_too_long,
    "an-exception-of-no-other-class": _an_exception_of_no_other_class,
    "a-request-its-constructor-refuses": _a_request_its_constructor_refuses,
}
"""Exceptions that no clause for a known failure catches: a ``ValueError``, a
``UnicodeError`` and a class that is neither, so that a clause for ``ValueError``
alone would not pass, and a ``ValueError`` of the ``Request`` line, the first of the
``try``. Each case returns the URL, the markers and the messages it accepts."""


@pytest.mark.parametrize("arrange", HTTP_STACK_ERRORS.values(), ids=HTTP_STACK_ERRORS.keys())
def test_any_other_exception_of_the_request_leaves_as_an_llm_error_with_its_class_only(
    no_key, arrange
):
    """Nothing of the exception leaves the client: not its message, cause nor context."""
    base_url, markers, messages = arrange(no_key)

    with pytest.raises(llm.LlmError) as info:
        llm.chat_completion(TRANSCRIPT, base_url=base_url, model=MODEL)

    assert str(info.value) in messages
    assert info.value.status is None
    assert info.value.__cause__ is None
    assert info.value.__context__ is None
    for marker in markers:
        assert _leaks(info.value, marker) == []


CALLER_MARKER = "marcador-sintetico-do-chamador"
"""A synthetic value in the exception a caller is handling when it calls the client."""

STACK_MESSAGE = f"{URL_MARKER} {SECRET}"
"""The message of each exception a stand-in of the HTTP stack raises: the path and the key."""

TIMEOUT_FAILURE = "the text server did not answer within the timeout"
UNREACHABLE_FAILURE = "the text server could not be reached"
NO_CONTENT_FAILURE = "the text server answer has no usable choices[0].message.content"


def _open_raises(make_error):
    """A call whose ``open`` raises the exception that ``make_error`` builds."""

    def call(monkeypatch):
        monkeypatch.setattr(llm, "_opener", lambda: _RaisingOpener(make_error()))
        llm.chat_completion(TRANSCRIPT, base_url="http://127.0.0.1:1/v1", model=MODEL)

    return call


def _server_answers(**options):
    """A call, with the key set, to a loopback fake that answers as ``options`` say."""

    def call(monkeypatch):
        monkeypatch.setenv(llm.API_KEY_ENV, SECRET)
        with fake_llm.FakeLlmServer(echo_auth=True, **options) as server:
            _call(server)

    return call


def _calls_with(base_url=None, key=None):
    """A call with ``base_url`` or with the key ``key``, which the client refuses."""

    def call(monkeypatch):
        if key is not None:
            monkeypatch.setenv(llm.API_KEY_ENV, key)
        llm.chat_completion(
            TRANSCRIPT, base_url=base_url or "http://127.0.0.1:1/v1", model=MODEL
        )

    return call


RAISE_SITES = {
    "http-error": (_server_answers(mode=500), llm.LlmError, "the text server returned HTTP 500"),
    "timeout-error": (_open_raises(lambda: TimeoutError(STACK_MESSAGE)), llm.LlmError, TIMEOUT_FAILURE),
    "url-error-of-a-timeout": (
        _open_raises(lambda: urllib.error.URLError(TimeoutError(STACK_MESSAGE))),
        llm.LlmError,
        TIMEOUT_FAILURE,
    ),
    "url-error": (
        _open_raises(lambda: urllib.error.URLError(STACK_MESSAGE)),
        llm.LlmError,
        UNREACHABLE_FAILURE,
    ),
    "http-exception": (
        _open_raises(lambda: http.client.HTTPException(STACK_MESSAGE)),
        llm.LlmError,
        "the text server sent an invalid HTTP response",
    ),
    "unicode-encode-error": (
        _open_raises(lambda: UnicodeEncodeError("ascii", STACK_MESSAGE + "", 0, 1, "x")),
        llm.LlmError,
        "the request could not be encoded",
    ),
    "os-error": (_open_raises(lambda: OSError(STACK_MESSAGE)), llm.LlmError, UNREACHABLE_FAILURE),
    "other-class": (
        _open_raises(lambda: TypeError(STACK_MESSAGE)),
        llm.LlmError,
        f"{OTHER_FAILURE} (TypeError)",
    ),
    "invalid-key": (
        _calls_with(key=SECRET + "\n"),
        llm.LlmError,
        "HVK_LLM_API_KEY contains invalid characters",
    ),
    "body-not-json": (
        _server_answers(mode=fake_llm.BAD_JSON),
        llm.LlmError,
        "the text server answer is not valid JSON",
    ),
    "body-with-no-choice": (
        _server_answers(mode=fake_llm.MISSING_FIELD),
        llm.LlmError,
        NO_CONTENT_FAILURE,
    ),
    "content-not-a-string": (_server_answers(reply=5), llm.LlmError, NO_CONTENT_FAILURE),
    "base-url-not-http": (
        _calls_with(base_url=f"ftp://{URL_MARKER}.invalid/v1"),
        ValueError,
        "base_url must be an http or https URL",
    ),
    "base-url-with-user-information": (
        _calls_with(base_url=f"http://{CALLER_MARKER}:{SECRET}@127.0.0.1:1/v1"),
        ValueError,
        "base_url must not embed user information",
    ),
}
"""One case per ``except`` clause of the request and per other raise site of the client: the
exception it must raise and its message. ``body-not-json`` gets the bearer back in the body."""


@pytest.mark.parametrize(("call", "kind", "message"), RAISE_SITES.values(), ids=RAISE_SITES.keys())
def test_an_error_raised_while_the_caller_handles_another_has_no_context(
    no_key, call, kind, message
):
    """``raise`` sets ``__context__`` to the exception being handled, the caller's one included.

    The caller here handles an exception that quotes the path marker and the key, as one
    raised while building the URL could. The error of the client must leave with no cause, no
    context, and nothing of that exception, nor of the one it replaces, in its traceback.
    """
    with pytest.raises(kind) as info:
        try:
            raise RuntimeError(f"{CALLER_MARKER} {STACK_MESSAGE}")
        except RuntimeError:
            call(no_key)

    assert type(info.value) is kind
    assert str(info.value) == message
    assert info.value.__cause__ is None
    assert info.value.__context__ is None
    for marker in (CALLER_MARKER, URL_MARKER, SECRET):
        assert _leaks(info.value, marker) == []


def test_a_timeout_raises_llm_error_with_no_status(no_key):
    with (
        fake_llm.FakeLlmServer(mode=fake_llm.SLOW, delay=5.0) as server,
        pytest.raises(llm.LlmError) as info,
    ):
        _call(server, timeout=0.1)

    assert info.value.status is None
    assert info.value.__context__ is None
    assert "timeout" in str(info.value)


def test_bad_json_raises_llm_error(no_key):
    with (
        fake_llm.FakeLlmServer(mode=fake_llm.BAD_JSON) as server,
        pytest.raises(llm.LlmError, match="not valid JSON"),
    ):
        _call(server)


def test_a_missing_field_raises_llm_error(no_key):
    with (
        fake_llm.FakeLlmServer(mode=fake_llm.MISSING_FIELD) as server,
        pytest.raises(llm.LlmError, match="choices"),
    ):
        _call(server)


@pytest.mark.parametrize("suffix", ["", "/"])
def test_a_base_url_with_or_without_a_trailing_slash_works(no_key, suffix):
    with fake_llm.FakeLlmServer() as server:
        reply = _call(server, base_url=server.url + suffix)

    assert reply == fake_llm.REPLY
    assert server.requests[0]["path"] == "/chat/completions"


def test_a_base_url_with_a_path_keeps_it(no_key):
    with fake_llm.FakeLlmServer() as server:
        _call(server, base_url=server.url + "/v1/")

    assert server.requests[0]["path"] == "/v1/chat/completions"


def test_the_stage_callable_sends_the_transcript_and_returns_the_reply(no_key):
    with fake_llm.FakeLlmServer(reply="uma resposta") as server:
        stage = llm.server_stage(server.url, MODEL)
        reply = stage(TRANSCRIPT)

    assert reply == "uma resposta"
    assert server.requests[0]["body"]["messages"][-1] == {
        "role": "user",
        "content": TRANSCRIPT,
    }


def test_the_server_runs_as_a_process_and_writes_its_url(no_key, tmp_path):
    """The Colab script of T23a starts the fake as a process and reads its URL."""
    import subprocess
    import sys

    ready = tmp_path / "url.txt"
    script = (
        f"import sys; sys.path.insert(0, {str(Path(__file__).resolve().parent)!r}); "
        f"import fake_llm; fake_llm.serve(seconds=5.0, ready_file={str(ready)!r})"
    )
    process = subprocess.Popen([sys.executable, "-c", script])
    try:
        for _ in range(300):
            if ready.is_file() and ready.read_text(encoding="utf-8").strip():
                break
            time.sleep(0.01)
        url = ready.read_text(encoding="utf-8").strip()
        assert url.startswith("http://127.0.0.1:")
        reply = llm.chat_completion(TRANSCRIPT, base_url=url, model=MODEL)
        assert reply == fake_llm.REPLY
    finally:
        process.terminate()
        process.wait(timeout=10)
