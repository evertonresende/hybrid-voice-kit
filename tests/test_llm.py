"""Tests of the OpenAI-compatible text client and its loopback fake server."""

import logging

import pytest

import fake_llm
from hybrid_voice_kit.pipeline import llm

TRANSCRIPT = "quantos dias tem um ano"
MODEL = "modelo-de-teste"
SECRET = "sk-test-nao-vaze-esta-chave"
"""A value that must never leave through a log line or an error."""


@pytest.fixture
def no_key(monkeypatch):
    monkeypatch.delenv(llm.API_KEY_ENV, raising=False)
    return monkeypatch


def _call(server, **kwargs):
    options = {"base_url": server.url, "model": MODEL}
    options.update(kwargs)
    return llm.chat_completion(TRANSCRIPT, **options)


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
        fake_llm.FakeLlmServer(mode=500) as server,
        pytest.raises(llm.LlmError) as info,
    ):
        _call(server)

    assert SECRET not in str(info.value)
    assert SECRET not in caplog.text


@pytest.mark.parametrize("status", [400, 500])
def test_an_http_error_raises_llm_error_with_the_status(no_key, status):
    with fake_llm.FakeLlmServer(mode=status) as server, pytest.raises(llm.LlmError) as info:
        _call(server)

    assert info.value.status == status
    assert str(status) in str(info.value)


def test_a_timeout_raises_llm_error_with_no_status(no_key):
    with (
        fake_llm.FakeLlmServer(mode=fake_llm.SLOW, delay=0.6) as server,
        pytest.raises(llm.LlmError) as info,
    ):
        _call(server, timeout=0.1)

    assert info.value.status is None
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
