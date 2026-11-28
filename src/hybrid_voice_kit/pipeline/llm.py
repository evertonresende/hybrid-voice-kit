"""The text server stage: OpenAI-compatible chat completions over plain urllib.

The server stage of :mod:`hybrid_voice_kit.pipeline.core` is any callable that
turns a transcript into reply text. This module builds that callable for a text
server that speaks the OpenAI chat completions format, with the standard library
only and no model on the local machine.

The API key comes from the environment variable ``HVK_LLM_API_KEY`` and from
nowhere else: it is read at request time, sent as a bearer token when present,
and never written to a log line nor to the text of an error. A caller that wants
the key out of the process environment can pass ``environ`` explicitly.

Every failure mode that the loop must survive (a timeout, an HTTP status of 400
or more, a body that is not JSON, and a body without the expected field) raises
:class:`LlmError`, which carries the HTTP status when there is one.
"""

import json
import logging
import os
import urllib.error
import urllib.request

logger = logging.getLogger(__name__)

API_KEY_ENV = "HVK_LLM_API_KEY"
"""The only place the bearer token is read from."""

SYSTEM_PROMPT = (
    "você é um assistente que responde em português do brasil, "
    "de forma curta e direta"
)
"""A short pt-BR instruction that goes before the transcript."""

DEFAULT_TIMEOUT_S = 30.0
DEFAULT_MAX_TOKENS = 256


class LlmError(RuntimeError):
    """A failed call to the text server.

    ``status`` is the HTTP status when the server answered with an error, and
    ``None`` for a timeout, an unreachable server or a body that could not be
    used. The message never carries the API key.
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
        headers["Authorization"] = f"Bearer {key}"
    request = urllib.request.Request(url, data=data, headers=headers, method="POST")

    logger.debug("POST %s model=%s", url, model)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read()
    except urllib.error.HTTPError as error:
        raise LlmError(
            f"the text server returned HTTP {error.code}", status=error.code
        ) from None
    except TimeoutError:
        raise LlmError("the text server did not answer within the timeout") from None
    except urllib.error.URLError as error:
        if isinstance(error.reason, TimeoutError):
            raise LlmError("the text server did not answer within the timeout") from None
        raise LlmError("the text server could not be reached") from None
    except OSError:
        raise LlmError("the text server could not be reached") from None

    return _content(body)


def server_stage(
    base_url,
    model,
    *,
    timeout=DEFAULT_TIMEOUT_S,
    max_tokens=DEFAULT_MAX_TOKENS,
    environ=None,
):
    """Return the ``server(transcript) -> str`` stage of :class:`core.Stages`."""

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
    return base_url.rstrip("/") + "/chat/completions"


def _content(body):
    try:
        document = json.loads(body)
    except (UnicodeDecodeError, ValueError):
        raise LlmError("the text server answer is not valid JSON") from None
    try:
        content = document["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        raise LlmError(
            "the text server answer has no usable choices[0].message.content"
        ) from None
    if not isinstance(content, str):
        raise LlmError("the text server answer has no usable choices[0].message.content")
    return content
