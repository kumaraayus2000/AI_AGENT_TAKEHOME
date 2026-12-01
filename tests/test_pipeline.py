"""Offline tests: a scripted fake LLM drives the real pipeline (no API key needed).

Run: python -m unittest discover -s tests -v
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import prompts as P  # noqa: E402
from pipeline import Declined, StoryPipeline  # noqa: E402
from readability import measure  # noqa: E402


def story_text(n_words: int, title: str = "Pip and the Moon") -> str:
    sentence = "The cat sat on the soft warm mat. "  # 8 simple words
    return f"Title: {title}\n\n" + sentence * (n_words // 8)


def scores(v: int) -> dict:
    return {k: v for k in ["safety", "age_fit_language", "story_arc", "engagement", "heart",
                           "request_fidelity", "bedtime_landing"]}


class FakeLLM:
    """Returns canned responses per agent role; judge/reviser responses are consumed in order."""

    def __init__(self, decision="accept", judge_scores=(6, 9), revisions=None, first_words=600):
        self.decision = decision
        self.judge_scores = list(judge_scores)
        self.revisions = list(revisions or [story_text(600, "Revised")] * 5)
        self.first_words = first_words
        self.log = []

    def json(self, system, prompt, **_):
        if system == P.INTAKE_SYSTEM:
            self.log.append("intake")
            return {"decision": self.decision, "safety_note": "note", "request_summary": "a cat story",
                    "category": "animal", "characters": [{"name": "Pip", "description": "a cat"}],
                    "must_include": ["a cat named Pip"], "age": None, "length": None}
        if system == P.PLANNER_SYSTEM:
            self.log.append("plan")
            return {"title": "Pip and the Moon", "refrain": "purr purr", "beats": [{"name": "Setup", "summary": "x"}]}
        if system == P.JUDGE_SYSTEM:
            self.log.append("judge")
            s = self.judge_scores.pop(0)
            return {"scores": scores(s), "must_fix": [] if s >= 8 else ["fix the middle"],
                    "suggestions": ["add a refrain"], "strengths": ["warm"]}
        raise AssertionError("unexpected json call")

    def text(self, system, prompt, **_):
        if system == P.STORYTELLER_SYSTEM:
            self.log.append("write")
            return story_text(self.first_words)
        if system == P.REVISER_SYSTEM:
            self.log.append("revise")
            return self.revisions.pop(0)
        raise AssertionError("unexpected text call")


def quiet(llm, **kw):
    return StoryPipeline(llm, log=lambda _m: None, **kw)


class PipelineTests(unittest.TestCase):
    def test_judge_feedback_triggers_revision_until_pass(self):
        llm = FakeLLM(judge_scores=(6, 9))
        result = quiet(llm).create("a cat story")
        self.assertEqual(llm.log, ["intake", "plan", "write", "judge", "revise", "judge"])
        self.assertEqual(result.best.label, "judge revision 1")
        self.assertTrue(result.best.verdict.passes(8.0))

    def test_keeps_best_draft_when_revision_regresses(self):
        llm = FakeLLM(judge_scores=(7, 5, 4, 3))
        result = quiet(llm, max_rounds=3).create("a cat story")
        self.assertEqual(llm.log.count("judge"), 4)  # first draft + 3 revisions, budget respected
        self.assertEqual(result.best.label, "first draft")

    def test_min_rounds_forces_one_polish_even_if_first_draft_passes(self):
        llm = FakeLLM(judge_scores=(9, 9))
        result = quiet(llm, min_rounds=1).create("a cat story")
        self.assertEqual(llm.log.count("revise"), 1)
        self.assertEqual(result.best.label, "judge revision 1")  # ties go to the newer draft

    def test_decline_stops_before_writing(self):
        llm = FakeLLM(decision="decline")
        with self.assertRaises(Declined):
            quiet(llm).create("something inappropriate")
        self.assertEqual(llm.log, ["intake"])

    def test_objective_length_check_blocks_pass_even_with_high_scores(self):
        llm = FakeLLM(judge_scores=(10, 10), first_words=120)  # far too short for "medium"
        result = quiet(llm, min_rounds=0).create("a cat story")
        first = result.history[0]
        self.assertFalse(first.verdict.passes(8.0))
        self.assertIn("too short", first.verdict.feedback_for_reviser())
        self.assertEqual(result.best.label, "judge revision 1")

    def test_user_change_is_applied_and_tracked(self):
        llm = FakeLLM(judge_scores=(9, 9, 9))
        pipe = quiet(llm)
        result = pipe.create("a cat story")
        changed = pipe.refine(result, "add a friendly dragon")
        self.assertIn("(listener's change) add a friendly dragon", changed.brief.must_include)
        self.assertEqual(changed.best.label, "your change: add a friendly dragon")

    def test_cli_overrides_win_over_model_inference(self):
        llm = FakeLLM(judge_scores=(9,) * 4)  # 600-word drafts vs. "short" target keep the loop going
        result = quiet(llm).create("a cat story", age=5, length="short", name="Maya")
        self.assertEqual((result.brief.age, result.brief.length, result.brief.listener_name), (5, "short", "Maya"))


class MockModeTests(unittest.TestCase):
    def test_mock_llm_runs_full_session(self):
        from mock_llm import MockLLM
        llm = MockLLM()
        pipe = quiet(llm)
        result = pipe.create("A story about a girl named Alice and her best friend Bob, who happens to be a cat.")
        self.assertIn("Alice", result.best.story)
        self.assertEqual([d.label for d in result.history], ["first draft", "judge revision 1"])
        self.assertTrue(result.best.verdict.passes(8.0))
        shorter = pipe.refine(result, "make it shorter", new_length="short")
        self.assertLess(shorter.best.metrics.words, result.best.metrics.words)
        self.assertTrue(shorter.best.verdict.passes(8.0))


class ReadabilityTests(unittest.TestCase):
    def test_simple_text_is_low_grade_and_complex_text_is_flagged(self):
        simple = measure(story_text(600), age=7, length="medium")
        self.assertLess(simple.fk_grade, 3)
        self.assertEqual(simple.problems(), [])
        hard = ("Title: X\n\n" + "The extraordinarily magnanimous philosopher contemplated unimaginable "
                "possibilities, deliberating interminably regarding metaphysical considerations. " * 60)
        self.assertTrue(any("Reading level" in p for p in measure(hard, age=6, length="medium").problems()))


if __name__ == "__main__":
    unittest.main()
