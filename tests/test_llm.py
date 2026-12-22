"""Provider switching with fake HTTP answers. No real keys and no network."""
import logging

import pytest
import requests

from retention import llm

GEMINI_OK = {"status": "completed", "steps": [
    {"type": "thought"}, {"type": "model_output", "content": [{"type": "text", "text": "from gemini"}]}]}
GROQ_OK = {"choices": [{"finish_reason": "stop", "message": {"content": "from groq"}}]}


class FakeResponse:
    def __init__(self, status_code, body=None):
        self.status_code, self.body = status_code, body

    def json(self):
        return self.body


@pytest.fixture
def web(monkeypatch):
    """Fake internet: set web.gemini / web.groq to a response or an exception."""
    class Web:
        gemini = FakeResponse(200, GEMINI_OK)
        groq = FakeResponse(200, GROQ_OK)
        calls = []

    fake = Web()
    fake.calls = []

    def post(url, **kwargs):
        name = "gemini" if "googleapis" in url else "groq"
        fake.calls.append(name)
        answer = getattr(fake, name)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(requests, "post", post)
    monkeypatch.setattr(llm.time, "sleep", lambda seconds: None)
    monkeypatch.setenv("GEMINI_API_KEY", "secret-gemini")
    monkeypatch.setenv("GROQ_API_KEY", "secret-groq")
    return fake


def test_normal_call_uses_the_primary(web):
    reply = llm.generate("s", "p")
    assert (reply.text, reply.provider, reply.switch_reason) == ("from gemini", "gemini", None)
    assert web.calls == ["gemini"]


@pytest.mark.parametrize("problem", [
    FakeResponse(429), FakeResponse(503), requests.Timeout(), requests.ConnectionError(),
])
def test_temporary_problem_retries_then_switches(web, problem):
    web.gemini = problem
    reply = llm.generate("s", "p")
    assert (reply.text, reply.provider) == ("from groq", "groq")
    assert reply.switch_reason.startswith("gemini: ")
    assert web.calls == ["gemini", "gemini", "groq"]


def test_both_failing_raises_one_clear_error(web):
    web.gemini, web.groq = FakeResponse(429), FakeResponse(503)
    with pytest.raises(llm.NoProviderAvailable, match="gemini: HTTP 429; groq: HTTP 503"):
        llm.generate("s", "p")


@pytest.mark.parametrize("status", [400, 401, 403])
def test_wrong_key_or_bad_request_does_not_switch(web, status):
    web.gemini = FakeResponse(status)
    with pytest.raises(llm.RequestRejected, match="Check GEMINI_API_KEY"):
        llm.generate("s", "p")
    assert web.calls == ["gemini"]


def test_missing_primary_key_uses_the_other_provider(web, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "")
    assert llm.generate("s", "p").switch_reason == "gemini: no key"
    assert web.calls == ["groq"]


def test_switching_can_be_turned_off(web):
    web.gemini = FakeResponse(429)
    with pytest.raises(llm.NoProviderAvailable):
        llm.generate("s", "p", only="gemini")
    assert "groq" not in web.calls


def test_logs_have_no_key_and_no_content(web, caplog):
    caplog.set_level(logging.DEBUG, logger="retention.llm")
    web.gemini = FakeResponse(429)
    llm.generate("private system", "private prompt")
    assert "switching to groq because gemini: HTTP 429" in caplog.text
    for secret in ("secret-gemini", "secret-groq", "private", "from groq"):
        assert secret not in caplog.text
