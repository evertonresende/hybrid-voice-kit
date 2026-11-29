"""The text server stage: OpenAI-compatible chat completions over plain urllib.

The server stage of :mod:`hybrid_voice_kit.pipeline.core` is any callable that
turns a transcript into reply text. This module builds that callable for a text
server that speaks the OpenAI chat completions format, with the standard library
only and no model on the local machine.

The API key comes from the environment variable ``HVK_LLM_API_KEY`` and from
nowhere else: it is read at request time, sent as a bearer token when present,
and never written to a log line nor to the text of an error. A caller that wants
the key out of the process environment can pass ``environ`` explicitly.

The module writes no log record at all, so neither the key nor any part of
``base_url`` can reach a log through it, at any level.

The loop logs the traceback of a failed server stage, and the exceptions of
``urllib`` and ``http.client`` quote what they refuse: a tunnel host with a
control character, a proxy URL with no authority (its password included), the
host between brackets of a malformed ``Location`` (the request path or the
bearer, when the server reflects them there). Which raise sites quote what changes between patch
releases, so the client does not enumerate them. Everything from the build of
the request to the read of its answer runs in one ``try``, and every exception
raised there becomes an :class:`LlmError` with a fixed message:

* an answer whose status is not 2xx keeps that status;
* a timeout, an unreachable server, an answer that is not valid HTTP and a
  request the stack cannot encode each have one sentence; the sentence of an
  answer that is not valid HTTP also covers the ``InvalidURL`` that
  ``http.client`` raises for a host, a port or a path it refuses;
* any other exception names only its class, as in ``the request to the text
  server failed (ValueError)``.

A body that is not JSON, or has no usable ``choices[0].message.content``, is
an :class:`LlmError` with a fixed message too. ``raise`` sets ``__context__``
to the exception being handled, so every exception this module raises goes
through ``_raise_alone``, which clears it. Each one leaves with no
``__cause__`` and no ``__context__``: not the exception it replaces (the parse
error of a body holds the body), and not one the caller is handling when it
calls the client.

The encoding error is the ``UnicodeEncodeError`` that ``http.client`` raises
when it encodes the request line as ASCII. Its ``object`` is that line:
``POST <path> HTTP/1.1``, with the path of the URL and not its host, or,
through an HTTP proxy, ``POST <URL> HTTP/1.1``, with the whole URL. No
traceback prints it. Its message, which a traceback prints, names the
rejected character in its escaped form and its position in the line.

By the source of ``encodings/idna.py`` at 3.13.9 and 3.13.18 (the same file),
the IDNA codec also raises a ``UnicodeEncodeError`` for a host name with a
label that is too long, and the same clause answers it. The error that
``Codec.encode`` delivers has the whole host name as its ``object``, on the
ASCII path and on the non-ASCII one: it checks an ASCII name itself, and for
any other name it raises a new error over the whole name in place of the one
of ``ToASCII``. That inner error of ``ToASCII`` may hold the normalized label,
after ``nameprep``, rather than the label it received.

A redirect is never followed: the default urllib handler turns a 301/302/303 on
a POST into a GET and keeps the ``Authorization`` header, which would hand the
bearer token to whatever host the redirect names. A 3xx here is an
:class:`LlmError` with that status, and its ``Location`` is never read, because
urllib's parse of a malformed one raises an error that quotes its host when
that host is between brackets. The key is also checked before it reaches a
header, because a token with a line break or a non-ASCII character would make
``http.client`` raise an exception whose message carries the raw value.
"""

import http.client
import json
import os
import ssl
import urllib.error
import urllib.parse
import urllib.request

API_KEY_ENV = "HVK_LLM_API_KEY"
"""The only place the bearer token is read from."""

SYSTEM_PROMPT = (
    "você é um assistente que responde em português do brasil, "
    "de forma curta e direta"
)
"""A short pt-BR instruction that goes before the transcript."""

DEFAULT_TIMEOUT_S = 30.0
DEFAULT_MAX_TOKENS = 256


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Turn every 3xx into an ``HTTPError`` before its ``Location`` is read.

    The ``http_error_30x`` methods of the base class parse ``Location`` before
    they ask ``redirect_request`` whether to follow it, and that parse raises a
    ``ValueError`` that quotes the host when it is between brackets and is not
    an IP address: a server that reflects the request path or the bearer there
    would put them in the error. Each of the five methods returns ``None`` here, so the error falls
    through to ``HTTPDefaultErrorHandler``: the caller sees the status, no
    request goes to the redirect target, and ``Location`` is never read. The
    base class binds the four other methods to its own ``http_error_302``, so
    each one is rebound below.
    """

    def http_error_302(self, req, fp, code, msg, headers):
        return None

    http_error_301 = http_error_303 = http_error_307 = http_error_308 = http_error_302


_ssl_context_value = None


def _ssl_context():
    global _ssl_context_value
    if _ssl_context_value is None:
        _ssl_context_value = ssl.create_default_context()
    return _ssl_context_value


def _opener():
    """A fresh opener per call, so proxy variables are read then, not at import.

    The SSL context is shared: ``build_opener`` builds a default one per call,
    and loading its CA store costs tens of milliseconds on every request.
    """
    return urllib.request.build_opener(
        urllib.request.HTTPSHandler(context=_ssl_context()), _NoRedirect()
    )


class LlmError(RuntimeError):
    """A failed call to the text server.

    ``status`` is the HTTP status when the server answered with an error, and
    ``None`` for a timeout, an unreachable server, a request the HTTP stack
    refused or a body that could not be used. The message never carries the
    API key nor any part of the URL or of the request.
    """

    def __init__(self, message, status=None):
        super().__init__(message)
        self.status = status


def chat_completion(
    transcript,
    *,
    base_url,
    model,
    timeout=DEFAULT_TIMEOUT_S,
    max_tokens=DEFAULT_MAX_TOKENS,
    environ=None,
):
    """Send one transcript to the text server and return its reply text.

    ``base_url`` may end with ``/`` or not. The request goes to
    ``{base_url}/chat/completions`` with the model and the two messages. The
    bearer token is added only when ``HVK_LLM_API_KEY`` is set in ``environ``
    (``os.environ`` by default).
    """
    url = _completions_url(base_url)
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": transcript},
        ],
        "max_tokens": max_tokens,
    }
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    key = (os.environ if environ is None else environ).get(API_KEY_ENV)
    if key:
        headers["Authorization"] = f"Bearer {_validated_key(key)}"

    try:
        request = urllib.request.Request(url, data=data, headers=headers, method="POST")
        with _opener().open(request, timeout=timeout) as response:
            body = response.read()
    except urllib.error.HTTPError as error:
        status = error.code
        error.close()
        failure = LlmError(f"the text server returned HTTP {status}", status=status)
    except TimeoutError:
        failure = LlmError("the text server did not answer within the timeout")
    except urllib.error.URLError as error:
        if isinstance(error.reason, TimeoutError):
            failure = LlmError("the text server did not answer within the timeout")
        else:
            failure = LlmError("the text server could not be reached")
    except http.client.HTTPException:
        failure = LlmError("the text server sent an invalid HTTP response")
    except UnicodeEncodeError:
        failure = LlmError("the request could not be encoded")
    except OSError:
        failure = LlmError("the text server could not be reached")
    except Exception as error:  # noqa: BLE001 - its message may quote the request
        failure = LlmError(f"the request to the text server failed ({type(error).__name__})")
    else:
        return _content(body)
    # Raised once the except clause is over, so the exception it replaces is not its context.
    _raise_alone(failure)


def _raise_alone(error):
    """Raise ``error`` with no ``__context__``.

    ``raise error`` sets ``__context__`` to the exception being handled at that
    point: the one of the ``except`` clause it runs in, or, when the client is
    called inside an ``except`` clause of its caller, the caller's exception,
    which may quote the URL or the key. So ``error`` is raised, its context is
    cleared, and it goes on with a bare ``raise``, which does not set the
    context again. Every exception this module raises goes through here.
    """
    try:
        raise error
    except BaseException:
        error.__context__ = None
        raise


def server_stage(
    base_url,
    model,
    *,
    timeout=DEFAULT_TIMEOUT_S,
    max_tokens=DEFAULT_MAX_TOKENS,
    environ=None,
):
    """Return the ``server(transcript) -> str`` stage of :class:`core.Stages`.

    ``base_url`` is checked here, before the turn runs, so a bad one is an
    error of the wiring instead of a failure of the server stage: the loop
    would otherwise turn it into the fallback reply and a zero exit status.
    """

    _completions_url(base_url)

    def server(transcript):
        return chat_completion(
            transcript,
            base_url=base_url,
            model=model,
            timeout=timeout,
            max_tokens=max_tokens,
            environ=environ,
        )

    return server


def _completions_url(base_url):
    """Return the completions URL of ``base_url``, or raise a fixed message.

    The message never carries ``base_url`` nor any part of it. ``urlsplit``
    itself raises a ``ValueError`` that quotes the netloc for a host with a
    character NFKC normalization rejects, and the CLI prints the message of the
    error it catches: a host given through Colab Secrets would reach stderr
    there. The caller gets the same fixed sentence for every bad URL instead,
    raised after the ``except`` clause and through :func:`_raise_alone`, so
    neither the error of ``urlsplit`` nor one the caller is handling is its
    context.
    """
    try:
        parts = urllib.parse.urlsplit(base_url)
    except ValueError:
        parts = None
    if parts is None or parts.scheme not in ("http", "https") or not parts.netloc:
        _raise_alone(ValueError("base_url must be an http or https URL"))
    if parts.username is not None or parts.password is not None:
        _raise_alone(ValueError("base_url must not embed user information"))
    return base_url.rstrip("/") + "/chat/completions"


def _validated_key(key):
    """Reject a token that would end up raw in an exception message.

    ``http.client`` raises ``ValueError`` for a header value with a line break
    and ``UnicodeEncodeError`` for a non-ASCII one, and both messages carry the
    value. Only visible ASCII is accepted, and the message never names the key.
    """
    if not isinstance(key, str) or any(
        not 0x21 <= ord(character) <= 0x7E for character in key
    ):
        _raise_alone(LlmError("HVK_LLM_API_KEY contains invalid characters"))
    return key


_NO_CONTENT = "the text server answer has no usable choices[0].message.content"


def _content(body):
    """Return the reply text of ``body``, or raise an :class:`LlmError` with no context.

    The parse error of a body that is not JSON holds the body: in the ``doc``
    of a ``JSONDecodeError``, or in the ``object`` of a ``UnicodeDecodeError``
    when ``json.loads`` cannot decode its bytes. A server may echo the bearer
    or the path there, so it is not the context of the :class:`LlmError`
    (:func:`_raise_alone`).
    """
    try:
        document = json.loads(body)
    except (UnicodeDecodeError, ValueError):
        _raise_alone(LlmError("the text server answer is not valid JSON"))
    try:
        content = document["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        _raise_alone(LlmError(_NO_CONTENT))
    if not isinstance(content, str):
        _raise_alone(LlmError(_NO_CONTENT))
    return content
