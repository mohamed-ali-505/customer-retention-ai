"""One function for every language model call: generate().

The rest of the project does not know which provider answered. Two free providers are
supported. If the first is busy or down we retry once, then use the second. A wrong key
or a bad request is our own mistake, so it is reported instead of hidden by switching.

Check both keys with one small real call each: python -m retention.llm
"""
import logging
import os
import time
from dataclasses import dataclass

import requests
from dotenv import load_dotenv

from retention.config import ROOT

log = logging.getLogger("retention.llm")

# Free-tier models, checked on the official model and pricing pages on 2026-12-22.
MODELS = {"gemini": "gemini-helium", "groq": "openai/gpt-oss-120b"}
KEY_NAMES = {"gemini": "GEMINI_API_KEY", "groq": "GROQ_API_KEY"}
TIMEOUT_SECONDS = 30
ATTEMPTS = 2
RETRY_WAIT_SECONDS = 2
MAX_TOKENS = 2000  # includes the model's hidden reasoning


class TemporaryError(Exception):
    """Rate limit, timeout or outage: worth a retry or the other provider."""


class RequestRejected(Exception):
    """Wrong key or bad request: must be fixed by a person."""


class NoProviderAvailable(Exception):
    """No key is set, or every provider failed. The caller must use its safe path."""


@dataclass
class Reply:
    text: str
    provider: str
    model: str
    seconds: float
    switch_reason: str | None = None


def post(url: str, headers: dict, body: dict) -> dict:
    try:
        response = requests.post(url, headers=headers, json=body, timeout=TIMEOUT_SECONDS)
    except requests.RequestException as error:
        # Only the error type is kept: messages could repeat parts of the request.
        raise TemporaryError(type(error).__name__) from None
    if response.status_code in (408, 429) or response.status_code >= 498:
        raise TemporaryError(f"HTTP {response.status_code}")
    if response.status_code != 200:
        raise RequestRejected(f"HTTP {response.status_code}")
    return response.json()


def call_gemini(system: str, prompt: str, key: str) -> str:
    data = post(
        "https://generativelanguage.googleapis.com/v1beta/interactions",
        {"x-goog-api-key": key},
        {
            "model": MODELS["gemini"],
            "system_instruction": system,
            "input": prompt,
            "store": False,
            "generation_config": {"max_output_tokens": MAX_TOKENS, "thinking_level": "low"},
        },
    )
    if data.get("status") != "completed":
        raise TemporaryError(f"status {data.get('status')}")
    steps = [s for s in data.get("steps", []) if s.get("type") == "model_output"]
    return "".join(c.get("text", "") for s in steps for c in s.get("content", []))


def call_groq(system: str, prompt: str, key: str) -> str:
    data = post(
        "https://api.groq.com/openai/v1/chat/completions",
        {"Authorization": f"Bearer {key}"},
        {
            "model": MODELS["groq"],
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            "max_completion_tokens": MAX_TOKENS,
            "reasoning_effort": "low",
            "include_reasoning": False,
        },
    )
    choice = data["choices"][0]
    if choice.get("finish_reason") != "stop":
        raise TemporaryError(f"finish reason {choice.get('finish_reason')}")
    return choice["message"].get("content") or ""


PROVIDERS = {"gemini": call_gemini, "groq": call_groq}


def call_with_retry(provider: str, system: str, prompt: str, key: str) -> Reply:
    for attempt in range(1, ATTEMPTS + 1):
        start = time.perf_counter()
        try:
            text = PROVIDERS[provider](system, prompt, key).strip()
            if not text:
                raise TemporaryError("empty answer")
        except TemporaryError as error:
            log.warning("provider=%s model=%s seconds=%.1f attempt=%d failed=%s",
                        provider, MODELS[provider], time.perf_counter() - start, attempt, error)
            if attempt == ATTEMPTS:
                raise
            time.sleep(RETRY_WAIT_SECONDS)
        except RequestRejected as error:
            message = f"{provider} rejected the request ({error}). Check {KEY_NAMES[provider]} in .env"
            log.error("%s", message)
            raise RequestRejected(message) from None
        else:
            seconds = round(time.perf_counter() - start, 2)
            log.info("provider=%s model=%s seconds=%.1f ok", provider, MODELS[provider], seconds)
            return Reply(text, provider, MODELS[provider], seconds)


def generate(system: str, prompt: str, only: str | None = None) -> Reply:
    """Ask the primary provider, then the fallback if the primary is unavailable.

    `only` names one provider and turns switching off. Use it for any evaluation, so that
    every answer in a run comes from the same model.
    """
    load_dotenv(ROOT / ".env")
    order = [only] if only else [os.getenv("LLM_PRIMARY") or "gemini", os.getenv("LLM_FALLBACK") or "groq"]
    unknown = set(order) - set(PROVIDERS)
    if unknown:
        raise RequestRejected(f"Unknown provider in LLM_PRIMARY or LLM_FALLBACK: {sorted(unknown)}")

    reasons = []
    for provider in dict.fromkeys(order):
        key = os.getenv(KEY_NAMES[provider])
        if not key:
            reasons.append(f"{provider}: no key")
            continue
        if reasons:
            log.warning("switching to %s because %s", provider, "; ".join(reasons))
        try:
            reply = call_with_retry(provider, system, prompt, key)
        except TemporaryError as error:
            reasons.append(f"{provider}: {error}")
            continue
        reply.switch_reason = "; ".join(reasons) or None
        return reply
    raise NoProviderAvailable("; ".join(reasons))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    for provider in PROVIDERS:
        try:
            reply = generate("Answer in Egyptian Arabic, one short sentence.",
                             "قول صباح الخير لفريق المبيعات.", only=provider)
            print(f"{provider}: OK, {reply.model}, {reply.seconds}s: {reply.text}")
        except (NoProviderAvailable, RequestRejected) as error:
            print(f"{provider}: FAILED, {error}")


if __name__ == "__main__":
    main()
