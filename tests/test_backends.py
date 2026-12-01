"""Offline tests for "which model / backend actually serves the story".

A fake OpenAI client stands in for each kind of API key, raising the same SDK exceptions the real API does, so the
real OpenAIChat error handling is exercised:

  * key that can use gpt-3.5-turbo         -> stays on gpt-3.5-turbo (assignment default)
  * key that can only use gpt-4o-mini      -> 3.5 gets 404 "deprecated" -> automatically uses gpt-4o-mini
  * key with 403 "no access" to 3.5        -> same fallback
  * key with no credits / bad key / no key -> falls back to the next backend (Ollama, then the offline mock)

Run: python -m unittest discover -s tests -v
"""

import contextlib
import io
import os
import sys
import unittest
from types import SimpleNamespace
from unittest import mock

import anthropic
import openai

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import llm as llm_module  # noqa: E402
from llm import AnthropicChat, BackendUnavailable, FallbackLLM, OpenAIChat  # noqa: E402
from mock_llm import MockLLM  # noqa: E402
from pipeline import StoryPipeline  # noqa: E402

def api_error(cls, status, message, code=None):
    """Build a real openai SDK exception (right class, message, code) without needing its HTTP library,
    whose package name differs between SDK versions (httpx vs httpx2)."""
    err = cls.__new__(cls)
    Exception.__init__(err, message)
    err.message, err.status_code, err.type, err.code = message, status, code, code
    err.body = {"message": message, "type": code, "code": code}
    return err


class FakeKeyClient:
    """Mimics `OpenAI().chat.completions.create` for a key that can use only `allowed` models.

    Replies are delegated to MockLLM so the whole pipeline (intake -> plan -> write -> judge -> revise) runs.
    """

    def __init__(self, allowed=("gpt-3.5-turbo", "gpt-4o-mini"), failure=None, missing_status=404):
        self.allowed = set(allowed)
        self.failure = failure  # exception raised on every call (quota, bad key, ...)
        self.missing_status = missing_status
        self.models_called = []
        self.brain = MockLLM()
        self.base_url = "https://api.openai.com/v1"
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, *, model, messages, temperature, max_tokens, response_format=None):
        self.models_called.append(model)
        if self.failure is not None:
            raise self.failure
        if model not in self.allowed:
            if self.missing_status == 403:
                raise api_error(openai.PermissionDeniedError, 403,
                                f"Project does not have access to model `{model}`", "model_not_found")
            raise api_error(openai.NotFoundError, 404,
                            f"The model `{model}` has been deprecated", "model_not_found")
        system, prompt = messages[0]["content"], messages[1]["content"]
        if response_format:
            import json
            content = json.dumps(self.brain.json(system, prompt, temperature=temperature, max_tokens=max_tokens))
        else:
            content = self.brain.text(system, prompt, temperature=temperature, max_tokens=max_tokens)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])


def run_story(llm):
    pipeline = StoryPipeline(llm, max_rounds=2, threshold=8.0)
    result = pipeline.create("a story about Alice and her cat Bob")
    return pipeline, result


@contextlib.contextmanager
def quiet():
    with contextlib.redirect_stderr(io.StringIO()) as err:
        yield err


@mock.patch.dict(os.environ, {}, clear=False)
class ModelFallbackTests(unittest.TestCase):
    def setUp(self):
        os.environ.pop("STORY_MODEL", None)

    def test_default_chain_is_35_then_4o_mini(self):
        self.assertEqual(llm_module.openai_model_chain(), ["gpt-3.5-turbo", "gpt-4o-mini"])

    def test_key_with_35_access_stays_on_35(self):
        client = FakeKeyClient(allowed={"gpt-3.5-turbo", "gpt-4o-mini"})
        chat = OpenAIChat(client=client)
        _, result = run_story(chat)
        self.assertTrue(result.best.story)
        self.assertEqual(set(client.models_called), {"gpt-3.5-turbo"})

    def test_4o_mini_only_key_works_with_no_configuration(self):
        client = FakeKeyClient(allowed={"gpt-4o-mini"})
        chat = OpenAIChat(client=client)
        with quiet() as err:
            _, result = run_story(chat)
        self.assertTrue(result.best.story.strip())
        self.assertEqual(chat.model, "gpt-4o-mini")
        # 3.5 is tried exactly once; after that every call goes straight to 4o-mini
        self.assertEqual(client.models_called.count("gpt-3.5-turbo"), 1)
        self.assertGreater(client.models_called.count("gpt-4o-mini"), 3)
        self.assertIn("using 'gpt-4o-mini' instead", err.getvalue())

    def test_403_no_access_also_falls_back(self):
        client = FakeKeyClient(allowed={"gpt-4o-mini"}, missing_status=403)
        chat = OpenAIChat(client=client)
        with quiet():
            run_story(chat)
        self.assertEqual(chat.model, "gpt-4o-mini")

    def test_key_with_no_usable_model_is_backend_unavailable(self):
        chat = OpenAIChat(client=FakeKeyClient(allowed=set()))
        with quiet(), self.assertRaises(BackendUnavailable):
            chat.text("s", "p")

    def test_pinned_story_model_is_used_alone(self):
        with mock.patch.dict(os.environ, {"STORY_MODEL": "gpt-4o-mini"}):
            client = FakeKeyClient(allowed={"gpt-4o-mini"})
            chat = OpenAIChat(client=client)
            run_story(chat)
        self.assertEqual(set(client.models_called), {"gpt-4o-mini"})


class BackendFallbackTests(unittest.TestCase):
    def test_no_credits_falls_back_to_next_backend(self):
        quota = api_error(openai.RateLimitError, 429, "You exceeded your current quota", "insufficient_quota")
        broke = FakeKeyClient(failure=quota)
        backends = [("OpenAI", lambda: OpenAIChat(client=broke)), ("offline mock", MockLLM)]
        llm = FallbackLLM(backends)
        with quiet() as err:
            pipeline, result = run_story(llm)
        self.assertTrue(result.best.story.strip())
        self.assertEqual(llm.backend_name, "offline mock")
        self.assertEqual(len(broke.models_called), 1, "billing errors must not be retried")
        self.assertIn("no API credits", err.getvalue())
        self.assertIn("no API credits", " ".join(llm.switches))

    def test_bad_key_falls_back(self):
        bad = FakeKeyClient(failure=api_error(openai.AuthenticationError, 401, "Incorrect API key", "invalid_api_key"))
        llm = FallbackLLM([("OpenAI", lambda: OpenAIChat(client=bad)), ("offline mock", MockLLM)])
        with quiet():
            _, result = run_story(llm)
        self.assertEqual(llm.backend_name, "offline mock")

    def test_missing_key_skips_openai(self):
        with mock.patch.dict(os.environ, {"OPENAI_API_KEY": ""}), mock.patch.object(llm_module, "_load_dotenv"):
            llm = FallbackLLM([("OpenAI", OpenAIChat), ("offline mock", MockLLM)])
            with quiet():
                _, result = run_story(llm)
        self.assertEqual(llm.backend_name, "offline mock")

    def test_placeholder_key_from_env_example_counts_as_missing(self):
        with mock.patch.dict(os.environ, {"OPENAI_API_KEY": "sk-your-key-here"}), \
                mock.patch.object(llm_module, "_load_dotenv"), self.assertRaises(BackendUnavailable):
            OpenAIChat()

    def test_4o_mini_only_key_through_full_default_stack(self):
        client = FakeKeyClient(allowed={"gpt-4o-mini"})
        llm = FallbackLLM([("OpenAI", lambda: OpenAIChat(client=client)), ("offline mock", MockLLM)])
        with quiet():
            _, result = run_story(llm)
        self.assertEqual(llm.backend_name, "OpenAI")  # did NOT drop to the mock
        self.assertEqual(llm.describe(), "OpenAI gpt-4o-mini")

    def test_no_ollama_server_is_skipped(self):
        with mock.patch.object(llm_module, "find_ollama", return_value=None):
            names = [n for n, _ in llm_module.default_backends()]
            factory = dict(llm_module.default_backends())["local Ollama"]
            with self.assertRaises(BackendUnavailable):
                factory()
        self.assertEqual(names, ["Anthropic", "OpenAI", "local Ollama", "offline mock"])

    def test_everything_down_gives_clear_error(self):
        def gone():
            raise BackendUnavailable("down")
        llm = FallbackLLM([("A", gone), ("B", gone)], announce=False)
        with self.assertRaisesRegex(RuntimeError, "No model backend is available"):
            llm.text("s", "p")


class FakeAnthropicClient:
    """Mimics `anthropic.Anthropic().messages.create` and records every request it receives.

    Replies come from MockLLM, wrapped the way Haiku 5.5 answers: a (hidden) thinking block, then the text.
    """

    def __init__(self, failure=None, stop_reason="end_turn", fence_json=False):
        self.failure = failure
        self.stop_reason = stop_reason
        self.fence_json = fence_json
        self.requests = []
        self.brain = MockLLM()
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **kwargs):
        self.requests.append(kwargs)
        if self.failure is not None:
            raise self.failure
        if self.stop_reason == "refusal":
            return SimpleNamespace(stop_reason="refusal", content=[])
        system, prompt = kwargs["system"], kwargs["messages"][0]["content"]
        if "Respond with only the JSON object" in prompt:
            import json
            text = json.dumps(self.brain.json(system, prompt))
            if self.fence_json:
                text = f"```json\n{text}\n```"
        else:
            text = self.brain.text(system, prompt)
        blocks = [SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text=text)]
        return SimpleNamespace(stop_reason=self.stop_reason, content=blocks)


class ClaudeHaikuTests(unittest.TestCase):
    """The assessment requires Claude Haiku 5.5; these pin down exactly what we send to it."""

    def test_full_story_runs_on_haiku_55_with_valid_requests(self):
        client = FakeAnthropicClient()
        chat = AnthropicChat(client=client)
        _, result = run_story(chat)
        self.assertTrue(result.best.story.strip())
        self.assertGreater(len(client.requests), 3)
        for req in client.requests:
            self.assertEqual(req["model"], "claude-haiku-5-5")
            self.assertEqual(req["output_config"], {"effort": "medium"})
            # Haiku 5.5 rejects sampling params and assistant prefill; thinking must fit inside max_tokens
            for banned in ("temperature", "top_p", "top_k", "thinking"):
                self.assertNotIn(banned, req)
            self.assertEqual([m["role"] for m in req["messages"]], ["user"])
            self.assertGreaterEqual(req["max_tokens"], AnthropicChat.THINKING_HEADROOM)

    def test_default_model_and_chain(self):
        self.assertEqual(llm_module.CLAUDE_MODEL, "claude-haiku-5-5")
        self.assertEqual(llm_module.default_backends()[0][0], "Anthropic")

    def test_thinking_blocks_are_ignored_and_fenced_json_is_parsed(self):
        chat = AnthropicChat(client=FakeAnthropicClient(fence_json=True))
        _, result = run_story(chat)
        self.assertTrue(result.title)

    def test_refusal_is_reported_not_returned_as_a_story(self):
        chat = AnthropicChat(client=FakeAnthropicClient(stop_reason="refusal"))
        with self.assertRaisesRegex(RuntimeError, "declined"):
            chat.text("s", "p")

    def test_no_credits_falls_back(self):
        broke = FakeAnthropicClient(failure=api_error(
            anthropic.BadRequestError, 400, "Your credit balance is too low to access the Anthropic API.",
            "invalid_request_error"))
        llm = FallbackLLM([("Anthropic", lambda: AnthropicChat(client=broke)), ("offline mock", MockLLM)])
        with quiet() as err:
            _, result = run_story(llm)
        self.assertEqual(llm.backend_name, "offline mock")
        self.assertIn("no API credits", err.getvalue())

    def test_bad_key_and_missing_model_fall_back(self):
        for exc in (api_error(anthropic.AuthenticationError, 401, "invalid x-api-key", "authentication_error"),
                    api_error(anthropic.NotFoundError, 404, "model: claude-haiku-5-5", "not_found_error")):
            llm = FallbackLLM([("Anthropic", lambda e=exc: AnthropicChat(client=FakeAnthropicClient(failure=e))),
                               ("offline mock", MockLLM)])
            with quiet():
                run_story(llm)
            self.assertEqual(llm.backend_name, "offline mock")

    def test_other_bad_requests_are_raised_not_hidden(self):
        chat = AnthropicChat(client=FakeAnthropicClient(failure=api_error(
            anthropic.BadRequestError, 400, "messages: field required", "invalid_request_error")))
        with self.assertRaises(anthropic.BadRequestError):
            chat.text("s", "p")

    def test_missing_or_placeholder_key_is_backend_unavailable(self):
        for key in ("", "sk-ant-your-key-here"):
            with mock.patch.dict(os.environ, {"ANTHROPIC_API_KEY": key}), \
                    mock.patch.object(llm_module, "_load_dotenv"), self.assertRaises(BackendUnavailable):
                AnthropicChat()


if __name__ == "__main__":
    unittest.main()
