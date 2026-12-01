"""Thin wrappers around the model APIs (Claude Haiku 5.5 by default).

Every agent in the system talks to the model through `LLM.text()` or
`LLM.json()`. Keeping that surface small means the whole pipeline can be
tested offline with a fake (see tests/), and retries / JSON repair live in
exactly one place.
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
import urllib.request
from typing import Any, Protocol

# The model required for this assessment: Anthropic's Claude Haiku 5.5 (replaces the assignment's gpt-3.5-turbo).
# STORY_CLAUDE_MODEL / STORY_EFFORT override them for local experiments only (not CLAUDE_*: Claude Code itself
# sets CLAUDE_EFFORT, which would silently change this app's behavior).
CLAUDE_MODEL = os.getenv("STORY_CLAUDE_MODEL", "claude-haiku-5-5")
CLAUDE_EFFORT = os.getenv("STORY_EFFORT", "medium")  # Haiku 5.5's default, set explicitly

# Optional OpenAI fallback, used only when Claude is unavailable: gpt-3.5-turbo, then gpt-4o-mini (3.5 is retired
# for many keys). STORY_MODEL pins one OpenAI model instead.
DEFAULT_MODEL = "gpt-3.5-turbo"
FALLBACK_MODELS = ["gpt-4o-mini"]
MODEL = os.getenv("STORY_MODEL", DEFAULT_MODEL)


def openai_model_chain() -> list[str]:
    pinned = os.getenv("STORY_MODEL")
    return [pinned] if pinned else [DEFAULT_MODEL, *FALLBACK_MODELS]


class BackendUnavailable(RuntimeError):
    """This backend can't serve requests at all (no key, bad key, no credits, unreachable, no usable model).

    Unlike a transient error, retrying won't help, so FallbackLLM moves on to the next backend.
    """


class LLM(Protocol):
    def text(self, system: str, prompt: str, *, temperature: float, max_tokens: int) -> str: ...
    def json(self, system: str, prompt: str, *, temperature: float, max_tokens: int) -> dict[str, Any]: ...


def _load_dotenv(path: str = ".env") -> None:
    """Minimal .env support so the key never has to live in code."""
    if not os.path.exists(path):
        return
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def parse_json_loose(text: str) -> dict[str, Any]:
    """Parse a JSON object, tolerating code fences or chatter around it."""
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if not match:
            raise
        data = json.loads(match.group(0))
    if not isinstance(data, dict):
        raise ValueError("expected a JSON object")
    return data


class OpenAIChat:
    """LLM backed by the OpenAI chat API (or any OpenAI-compatible server, e.g. Ollama).

    Tries `models` in order: gpt-3.5-turbo first, then gpt-4o-mini if the key can't use 3.5. The first model that
    works is remembered, so later calls go straight to it.
    """

    def __init__(self, retries: int = 3, models: list[str] | None = None, base_url: str | None = None,
                 api_key: str | None = None, client: Any = None, label: str = "OpenAI"):
        _load_dotenv()
        self.label = label
        self.models = list(models or openai_model_chain())
        self._model_idx = 0
        self.retries = retries
        self.calls = 0  # simple usage counter shown in the trace
        if client is not None:  # injected by tests
            self.client = client
            return
        from openai import OpenAI  # imported lazily so tests don't need the key

        key = api_key or os.getenv("OPENAI_API_KEY", "")
        if not key or key == "sk-your-key-here":
            raise BackendUnavailable(
                "OPENAI_API_KEY is not set. Run `export OPENAI_API_KEY=sk-...` "
                "or put it in a .env file (which is git-ignored)."
            )
        self.client = OpenAI(api_key=key, base_url=base_url) if base_url else OpenAI(api_key=key)

    @property
    def model(self) -> str:
        return self.models[self._model_idx]

    def describe(self) -> str:
        return f"{self.label} {self.model}"

    def _next_model(self, why: str) -> None:
        """The current model is unusable for this key; move to the next one or give up on this backend."""
        failed = self.model
        if self._model_idx + 1 >= len(self.models):
            hint = "" if len(self.models) > 1 or os.getenv("STORY_MODEL") is None else " (unset STORY_MODEL to allow fallback)"
            raise BackendUnavailable(f"No model this key can use (tried {', '.join(self.models)}){hint}: {why}")
        self._model_idx += 1
        print(f"(Model '{failed}' isn't available to this API key; using '{self.model}' instead.)", file=sys.stderr)

    def _complete(self, system: str, prompt: str, temperature: float, max_tokens: int, json_mode: bool) -> str:
        import openai

        transient = (openai.RateLimitError, openai.APIConnectionError, openai.APITimeoutError, openai.InternalServerError)
        kwargs: dict[str, Any] = {"response_format": {"type": "json_object"}} if json_mode else {}
        attempt = 0
        while True:
            try:
                self.calls += 1
                resp = self.client.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}],
                    temperature=temperature,
                    max_tokens=max_tokens,
                    **kwargs,
                )
                return resp.choices[0].message.content or ""
            except openai.AuthenticationError as err:  # 401: wrong / revoked key
                raise BackendUnavailable(f"{self.label} rejected the API key ({err.message}).") from err
            except (openai.NotFoundError, openai.PermissionDeniedError) as err:
                # 404 "model deprecated / does not exist", 403 "project has no access to model"
                self._next_model(err.message)
                attempt = 0
            except transient as err:
                if "insufficient_quota" in (getattr(err, "type", None), getattr(err, "code", None)):  # billing, not a blip: don't retry
                    raise BackendUnavailable("OpenAI says this account has no API credits left; add credits at "
                                             "https://platform.openai.com/settings/organization/billing/") from err
                attempt += 1
                if attempt >= self.retries:
                    if isinstance(err, openai.APIConnectionError):
                        raise BackendUnavailable(
                            f"Could not reach the model server at {self.client.base_url}. Check your internet "
                            "connection, or if OPENAI_BASE_URL points at a local server (e.g. Ollama), make sure "
                            "it is running."
                        ) from err
                    raise
                time.sleep(2 ** (attempt - 1))

    def text(self, system: str, prompt: str, *, temperature: float = 0.7, max_tokens: int = 2000) -> str:
        return self._complete(system, prompt, temperature, max_tokens, json_mode=False).strip()

    def json(self, system: str, prompt: str, *, temperature: float = 0.0, max_tokens: int = 1200) -> dict[str, Any]:
        last_err: Exception | None = None
        for _ in range(2):  # one repair attempt if the model returns broken JSON
            raw = self._complete(system, prompt, temperature, max_tokens, json_mode=True)
            try:
                return parse_json_loose(raw)
            except (ValueError, json.JSONDecodeError) as err:
                last_err = err
        raise RuntimeError(f"model did not return valid JSON: {last_err}")


class AnthropicChat:
    """LLM backed by Anthropic's Messages API, using Claude Haiku 5.5.

    Haiku 5.5 fixes its own sampling (the API rejects `temperature`), so the agents' temperature hints are not sent;
    creative variety comes from the prompts, and depth is set with `effort`. Haiku 5.5 thinks adaptively before
    answering, and thinking tokens count toward `max_tokens`, so each call gets generous headroom on top of the
    agent's answer budget. Only the text blocks of the reply are returned.
    """

    THINKING_HEADROOM = 8000

    def __init__(self, model: str | None = None, effort: str | None = None, client: Any = None, max_retries: int = 3):
        _load_dotenv()
        self.model = model or CLAUDE_MODEL
        self.effort = effort or CLAUDE_EFFORT
        self.calls = 0
        if client is not None:  # injected by tests
            self.client = client
            return
        import anthropic

        key = os.getenv("ANTHROPIC_API_KEY", "")
        if not key or key == "sk-ant-your-key-here":
            raise BackendUnavailable("ANTHROPIC_API_KEY is not set. Put it in .env (git-ignored) or export it.")
        self.client = anthropic.Anthropic(api_key=key, max_retries=max_retries)  # SDK retries 429/5xx itself

    def describe(self) -> str:
        return f"Anthropic {self.model}"

    def _complete(self, system: str, prompt: str, max_tokens: int, json_mode: bool) -> str:
        import anthropic

        if json_mode:
            prompt += "\n\nRespond with only the JSON object: no code fences, no text before or after it."
        self.calls += 1
        try:
            resp = self.client.messages.create(
                model=self.model,
                max_tokens=max_tokens + self.THINKING_HEADROOM,
                system=system,
                messages=[{"role": "user", "content": prompt}],
                output_config={"effort": self.effort},
            )
        except anthropic.AuthenticationError as err:
            raise BackendUnavailable(f"Anthropic rejected the API key ({err.message}).") from err
        except (anthropic.NotFoundError, anthropic.PermissionDeniedError) as err:
            raise BackendUnavailable(f"Model '{self.model}' is not available to this API key ({err.message}).") from err
        except (anthropic.PaymentRequiredError, anthropic.EnforcedSpendLimitReachedError) as err:
            raise BackendUnavailable(f"Anthropic account can't be billed ({err.message}).") from err
        except anthropic.BadRequestError as err:
            if "credit balance" in err.message.lower():
                raise BackendUnavailable("Anthropic says this account has no API credits left; add credits at "
                                         "https://platform.claude.com/settings/billing") from err
            raise
        except anthropic.APIConnectionError as err:
            raise BackendUnavailable("Could not reach the Anthropic API. Check your internet connection.") from err
        except anthropic.CredentialsError as err:
            raise BackendUnavailable(f"No usable Anthropic credentials ({err}).") from err

        if resp.stop_reason == "refusal":
            raise RuntimeError("The model declined this request. Let's try a different story idea.")
        return "".join(block.text for block in resp.content if block.type == "text")

    def text(self, system: str, prompt: str, *, temperature: float = 0.7, max_tokens: int = 2000) -> str:
        return self._complete(system, prompt, max_tokens, json_mode=False).strip()

    def json(self, system: str, prompt: str, *, temperature: float = 0.0, max_tokens: int = 1200) -> dict[str, Any]:
        last_err: Exception | None = None
        for _ in range(2):  # one repair attempt if the model returns broken JSON
            try:
                return parse_json_loose(self._complete(system, prompt, max_tokens, json_mode=True))
            except (ValueError, json.JSONDecodeError) as err:
                last_err = err
        raise RuntimeError(f"model did not return valid JSON: {last_err}")


# ----------------------------------------------------------------- backend fallback --

def find_ollama(host: str | None = None, timeout: float = 1.0) -> tuple[str, str] | None:
    """Return (base_url, model) for a running local Ollama server with a model pulled, else None."""
    host = (host or os.getenv("OLLAMA_HOST") or "http://localhost:11434").rstrip("/")
    if not host.startswith("http"):
        host = "http://" + host
    try:
        with urllib.request.urlopen(host + "/api/tags", timeout=timeout) as resp:
            names = [m["name"] for m in json.load(resp).get("models", [])]
    except Exception:
        return None
    if not names:
        return None
    wanted = os.getenv("OLLAMA_MODEL")
    model = wanted if wanted in names else next((n for n in names if n.startswith("llama3")), names[0])
    return host + "/v1", model


def default_backends() -> list[tuple[str, Any]]:
    """The order backends are tried in: Claude Haiku 5.5 -> OpenAI (3.5 -> 4o-mini) -> local Ollama -> offline mock.

    Each entry is (name, factory); factories are called lazily so a missing key or server costs nothing until
    it's actually needed.
    """
    def ollama() -> OpenAIChat:
        found = find_ollama()
        if not found:
            raise BackendUnavailable("no local Ollama server with a model is running")
        base_url, model = found
        return OpenAIChat(models=[model], base_url=base_url, api_key="ollama", label="local Ollama")

    def mock() -> Any:
        from mock_llm import MockLLM
        return MockLLM()

    return [("Anthropic", AnthropicChat), ("OpenAI", OpenAIChat), ("local Ollama", ollama), ("offline mock", mock)]


class FallbackLLM:
    """Serves each call from the first backend that works, so the app runs with whatever is available.

    If a backend turns out to be unusable (BackendUnavailable), the same call is retried on the next one and the
    switch sticks. Agents are stateless per call, so switching mid-run is safe.
    """

    def __init__(self, backends: list[tuple[str, Any]] | None = None, announce: bool = True):
        self._pending = list(backends if backends is not None else default_backends())
        self._current: Any = None
        self._current_name = ""
        self.announce = announce
        self.switches: list[str] = []  # reasons, recorded in the trace

    @property
    def calls(self) -> int:
        return getattr(self._current, "calls", 0)

    @property
    def backend_name(self) -> str:
        return self._current_name

    def describe(self) -> str:
        cur = self._backend()
        return cur.describe() if hasattr(cur, "describe") else self._current_name

    def _backend(self) -> Any:
        while self._current is None:
            if not self._pending:
                raise RuntimeError("No model backend is available: " + "; ".join(self.switches))
            name, factory = self._pending.pop(0)
            try:
                self._current, self._current_name = factory(), name
                if self.announce:
                    print(f"(Model: {self.describe()})", file=sys.stderr)
            except BackendUnavailable as err:
                self._skip(name, str(err))
        return self._current

    def _skip(self, name: str, why: str) -> None:
        self.switches.append(f"{name}: {why}")
        nxt = self._pending[0][0] if self._pending else None
        if self.announce:
            tail = f" Falling back to {nxt}." if nxt else ""
            if nxt == "offline mock":
                tail += " (Its stories are canned: add an ANTHROPIC_API_KEY for real ones.)"
            why = why if why.rstrip().endswith((".", "/", ")")) else why + "."
            print(f"({name} unavailable: {why}{tail})", file=sys.stderr)

    def _call(self, method: str, *args: Any, **kwargs: Any) -> Any:
        while True:
            backend = self._backend()
            try:
                return getattr(backend, method)(*args, **kwargs)
            except BackendUnavailable as err:
                self._current = None
                self._skip(self._current_name, str(err))

    def text(self, system: str, prompt: str, **kwargs: Any) -> str:
        return self._call("text", system, prompt, **kwargs)

    def json(self, system: str, prompt: str, **kwargs: Any) -> dict[str, Any]:
        return self._call("json", system, prompt, **kwargs)
