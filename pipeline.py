"""Orchestration: intake -> plan -> write -> (judge -> revise)* -> keep best draft.

The judge loop never blindly returns the latest draft: revisions can regress,
so every draft is scored and the best-scoring one wins (ties go to the newer one).
"""

from __future__ import annotations

import dataclasses
import json
import os
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import agents
from agents import Brief, Verdict
from llm import LLM
from readability import StoryMetrics, measure


@dataclass
class Draft:
    story: str
    verdict: Verdict
    metrics: StoryMetrics
    label: str


@dataclass
class StoryResult:
    request: str
    brief: Brief
    plan: dict[str, Any]
    best: Draft
    history: list[Draft] = field(default_factory=list)

    @property
    def title(self) -> str:
        first = self.best.story.strip().splitlines()[0] if self.best.story.strip() else ""
        return first[len("Title:"):].strip() if first.lower().startswith("title:") else self.plan.get("title", "")


class Declined(Exception):
    """The request can't be turned into a story for children."""


def _stderr(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


class StoryPipeline:
    def __init__(self, llm: LLM, *, max_rounds: int = 3, threshold: float = 8.0, min_rounds: int = 1,
                 log: Callable[[str], None] = _stderr, verbose: bool = False):
        self.llm = llm
        self.max_rounds = max_rounds  # max judge-driven revisions per story
        self.threshold = threshold    # average judge score needed to stop early
        self.min_rounds = min_rounds  # always let the judge improve a fresh story at least this many times
        self.log = log
        self.verbose = verbose
        self.trace: list[dict[str, Any]] = []

    # ------------------------------------------------------------ public --
    def create(self, request: str, *, age: int | None = None, length: str | None = None,
               name: str | None = None) -> StoryResult:
        self.log("  - Reading your request...")
        brief = agents.intake(self.llm, request, age=age, length=length, name=name)
        self._record("intake", dataclasses.asdict(brief))
        if brief.decision == "decline":
            raise Declined(brief.safety_note or "That one isn't a good fit for a children's bedtime story.")
        if brief.decision == "redirect":
            self.log(f"  - Making it gentle for bedtime: {brief.safety_note}")

        target = measure("", brief.age, brief.length).target_words
        self.log(f"  - Planning the story arc (strategy: {brief.category.replace('_', ' ')}, age {brief.age})...")
        story_plan = agents.plan(self.llm, brief, target)
        self._record("plan", story_plan)

        self.log(f"  - Writing \"{story_plan['title']}\"...")
        story = agents.write(self.llm, brief, story_plan, target)
        best, history = self._judge_loop(request, brief, story, "first draft", min_rounds=self.min_rounds)
        return StoryResult(request, brief, story_plan, best, history)

    def refine(self, result: StoryResult, instruction: str, new_length: str | None = None) -> StoryResult:
        """Apply a listener's change request, then let the judge polish the result."""
        brief = dataclasses.replace(
            result.brief,
            must_include=result.brief.must_include + [f"(listener's change) {instruction}"],
            length=new_length or result.brief.length,
        )
        target = measure("", brief.age, brief.length).target_words
        self.log("  - Rewriting with your change...")
        story = agents.revise(self.llm, brief, result.best.story, user_request=instruction, target_words=target)
        best, history = self._judge_loop(result.request, brief, story, f"your change: {instruction}", min_rounds=0)
        return StoryResult(result.request, brief, result.plan, best, result.history + history)

    def save_trace(self, directory: str = "runs") -> str:
        os.makedirs(directory, exist_ok=True)
        path = os.path.join(directory, time.strftime("%Y%m%d-%H%M%S") + ".json")
        with open(path, "w") as fh:
            backend = self.llm.describe() if hasattr(self.llm, "describe") else type(self.llm).__name__
            json.dump({"backend": backend, "fallbacks": getattr(self.llm, "switches", []),
                       "calls": getattr(self.llm, "calls", None), "events": self.trace}, fh, indent=2, default=str)
        return path

    # ----------------------------------------------------------- private --
    def _judge_loop(self, request: str, brief: Brief, story: str, label: str,
                    min_rounds: int) -> tuple[Draft, list[Draft]]:
        best: Draft | None = None
        history: list[Draft] = []
        for round_no in range(self.max_rounds + 1):
            metrics = measure(story, brief.age, brief.length)
            verdict = agents.judge(self.llm, request, brief, story, metrics)
            draft = Draft(story, verdict, metrics, label if round_no == 0 else f"judge revision {round_no}")
            history.append(draft)
            self._record("judge", {"label": draft.label, "story": story, "metrics": metrics.as_dict(),
                                   "verdict": dataclasses.asdict(verdict), "average": verdict.average})
            if best is None or self._rank(draft) >= self._rank(best):
                best = draft
            self._log_verdict(draft)

            if verdict.passes(self.threshold) and round_no >= min_rounds:
                break
            if round_no == self.max_rounds:
                self.log("  - Revision budget used; keeping the best-scoring draft.")
                break
            self.log("  - Revising with the judge's notes...")
            story = agents.revise(self.llm, brief, story, judge_feedback=verdict.feedback_for_reviser(),
                                  target_words=metrics.target_words)
        assert best is not None
        if best is not history[-1]:
            self.log(f"  - The '{best.label}' version scored best, so that's the one you'll hear.")
        return best, history

    def _rank(self, draft: Draft) -> tuple:
        v = draft.verdict
        return (v.passes(self.threshold), v.scores["safety"] >= 9, v.average)

    def _log_verdict(self, draft: Draft) -> None:
        v, m = draft.verdict, draft.metrics
        status = "passes" if v.passes(self.threshold) else "needs work"
        self.log(f"  - Judge ({draft.label}): {v.average}/10, {status} "
                 f"[{m.words} words, reading grade {m.fk_grade}]")
        if self.verbose:
            self.log("      scores: " + ", ".join(f"{k}={s}" for k, s in v.scores.items()))
            for item in v.metric_issues + v.must_fix:
                self.log(f"      must fix: {item}")
            for item in v.suggestions[:3]:
                self.log(f"      suggestion: {item}")

    def _record(self, kind: str, data: Any) -> None:
        self.trace.append({"t": time.time(), "kind": kind, "data": data})
