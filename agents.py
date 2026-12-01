"""One function per agent role. Each makes a single model call and normalizes the result.

gpt-3.5-turbo sometimes omits keys or returns odd types, so every JSON result is
coerced into a known shape here. The pipeline never has to second-guess the data.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

import prompts as P
from llm import LLM
from readability import StoryMetrics

SCORE_KEYS = ["safety", "age_fit_language", "story_arc", "engagement", "heart", "request_fidelity", "bedtime_landing"]

# Temperatures: analytical roles run cold so they're consistent; creative roles run warm.
T_ANALYTIC = 0.0
T_PLAN = 0.8
T_WRITE = 0.9
T_REVISE = 0.7


def _str_list(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value] if value.strip() else []
    if isinstance(value, list):
        return [str(v).strip() for v in value if str(v).strip()]
    return []


def _clamp_int(value: Any, lo: int, hi: int, default: int | None) -> int | None:
    try:
        return max(lo, min(hi, int(value)))
    except (TypeError, ValueError):
        return default


# ---------------------------------------------------------------- intake --
@dataclass
class Brief:
    decision: str
    safety_note: str
    request_summary: str
    category: str
    characters: list[dict]
    setting: str
    tone: str
    lesson: str
    must_include: list[str]
    listener_name: str | None
    age: int
    length: str

    def for_prompt(self) -> str:
        """The brief as the creative agents see it (safety bookkeeping removed)."""
        keep = ["request_summary", "characters", "setting", "tone", "lesson", "must_include"]
        return json.dumps({k: getattr(self, k) for k in keep}, indent=2)


def _clean_name(value: Any) -> str | None:
    """Small models sometimes return the *string* "null" / "none" / "unknown" instead of JSON null."""
    text = str(value or "").strip()
    return None if text.lower() in {"", "null", "none", "n/a", "unknown", "nobody"} else text


def intake(llm: LLM, request: str, age: int | None = None, length: str | None = None,
           name: str | None = None) -> Brief:
    raw = llm.json(P.INTAKE_SYSTEM, P.INTAKE_PROMPT.format(request=request), temperature=T_ANALYTIC, max_tokens=700)
    decision = raw.get("decision") if raw.get("decision") in ("accept", "redirect", "decline") else "accept"
    category = raw.get("category") if raw.get("category") in P.CATEGORIES else "adventure"
    chars = [c for c in raw.get("characters") or [] if isinstance(c, dict) and c.get("name")]
    model_length = raw.get("length") if raw.get("length") in ("short", "medium", "long") else None
    # Explicit CLI choices win over what the model inferred; inferred values win over defaults.
    return Brief(
        decision=decision,
        safety_note=str(raw.get("safety_note") or ""),
        request_summary=str(raw.get("request_summary") or request),
        category=category,
        characters=chars,
        setting=str(raw.get("setting") or ""),
        tone=str(raw.get("tone") or "cozy"),
        lesson=str(raw.get("lesson") or ""),
        must_include=_str_list(raw.get("must_include")),
        listener_name=name or _clean_name(raw.get("listener_name")),
        age=age or _clamp_int(raw.get("age"), 5, 10, None) or 7,
        length=length or model_length or "medium",
    )


# --------------------------------------------------------------- planner --
def plan(llm: LLM, brief: Brief, target_words: int) -> dict[str, Any]:
    prompt = P.PLANNER_PROMPT.format(
        brief=brief.for_prompt(), category=brief.category, strategy=P.CATEGORIES[brief.category],
        age=brief.age, words=target_words,
    )
    raw = llm.json(P.PLANNER_SYSTEM, prompt, temperature=T_PLAN, max_tokens=900)
    beats = [b for b in raw.get("beats") or [] if isinstance(b, dict)]
    return {
        "title": str(raw.get("title") or "A Bedtime Story"),
        "refrain": str(raw.get("refrain") or ""),
        "beats": beats,
        "lesson_shown_by": str(raw.get("lesson_shown_by") or ""),
        "ending_image": str(raw.get("ending_image") or ""),
    }


# ----------------------------------------------------------- storyteller --
def _listener_line(brief: Brief) -> str:
    if not brief.listener_name:
        return ""
    return (f"\nThe story is being read to {brief.listener_name}. {brief.listener_name} is NOT a character in the "
            f"story; just end with one short line said to them, like \"Goodnight, {brief.listener_name}.\"")


def write(llm: LLM, brief: Brief, story_plan: dict, target_words: int) -> str:
    prompt = P.STORYTELLER_PROMPT.format(
        brief=brief.for_prompt(), plan=json.dumps(story_plan, indent=2), strategy=P.CATEGORIES[brief.category],
        age=brief.age, listener_line=_listener_line(brief), words=target_words,
    )
    return llm.text(P.STORYTELLER_SYSTEM, prompt, temperature=T_WRITE, max_tokens=2200)


# ----------------------------------------------------------------- judge --
@dataclass
class Verdict:
    scores: dict[str, int]
    strengths: list[str]
    problems: list[str]
    must_fix: list[str]
    suggestions: list[str]
    metric_issues: list[str] = field(default_factory=list)

    @property
    def average(self) -> float:
        return round(sum(self.scores.values()) / len(self.scores), 2)

    @property
    def lowest(self) -> int:
        return min(self.scores.values())

    def passes(self, threshold: float) -> bool:
        return (
            self.scores["safety"] >= 9
            and self.lowest >= 7
            and self.average >= threshold
            and not self.must_fix
            and not self.metric_issues
        )

    def feedback_for_reviser(self) -> str:
        lines = []
        must = self.metric_issues + self.must_fix
        if must:
            lines.append("MUST FIX:")
            lines += [f"- {m}" for m in must]
        weakest = sorted(self.scores.items(), key=lambda kv: kv[1])[:3]
        lines.append("WEAKEST AREAS: " + ", ".join(f"{k} ({v}/10)" for k, v in weakest))
        if self.suggestions:
            lines.append("SUGGESTED EDITS:")
            lines += [f"- {s}" for s in self.suggestions]
        if self.strengths:
            lines.append("KEEP THESE STRENGTHS:")
            lines += [f"- {s}" for s in self.strengths]
        return "\n".join(lines)


def judge(llm: LLM, request: str, brief: Brief, story: str, metrics: StoryMetrics) -> Verdict:
    prompt = P.JUDGE_PROMPT.format(
        request=request, age=brief.age, must_include=json.dumps(brief.must_include), story=story,
        **metrics.as_dict(),
    )
    raw = llm.json(P.JUDGE_SYSTEM, prompt, temperature=T_ANALYTIC, max_tokens=1200)
    raw_scores = raw.get("scores") if isinstance(raw.get("scores"), dict) else {}
    # A missing score is treated as a 5 so a malformed review never accidentally "passes".
    scores = {k: _clamp_int(raw_scores.get(k), 1, 10, 5) for k in SCORE_KEYS}
    return Verdict(
        scores=scores,  # type: ignore[arg-type]
        strengths=_str_list(raw.get("strengths")),
        problems=_str_list(raw.get("problems")),
        must_fix=_str_list(raw.get("must_fix")),
        suggestions=_str_list(raw.get("suggestions")),
        metric_issues=metrics.problems(),
    )


# --------------------------------------------------------------- reviser --
def revise(llm: LLM, brief: Brief, story: str, *, judge_feedback: str = "", user_request: str = "",
           target_words: int) -> str:
    blocks = []
    if user_request:
        blocks.append(f"THE LISTENER ASKED FOR THIS CHANGE (highest priority):\n{user_request}")
    if judge_feedback:
        blocks.append(f"EDITOR'S REVIEW:\n{judge_feedback}")
    prompt = P.REVISER_PROMPT.format(
        brief=brief.for_prompt(), age=brief.age, listener_line=_listener_line(brief), words=target_words,
        change_block="\n" + "\n\n".join(blocks) + "\n", story=story,
    )
    return llm.text(P.REVISER_SYSTEM, prompt, temperature=T_REVISE, max_tokens=2200)


# ------------------------------------------------------- feedback gate --
def interpret_feedback(llm: LLM, title: str, message: str) -> dict[str, Any]:
    raw = llm.json(P.FEEDBACK_SYSTEM, P.FEEDBACK_PROMPT.format(title=title, message=message),
                   temperature=T_ANALYTIC, max_tokens=300)
    return {
        "intent": raw.get("intent") if raw.get("intent") in ("revise", "new_story") else "revise",
        "decision": raw.get("decision") if raw.get("decision") in ("accept", "redirect", "decline") else "accept",
        "instruction": str(raw.get("instruction") or message),
        "length": raw.get("length") if raw.get("length") in ("short", "medium", "long") else None,
        "note": str(raw.get("note") or ""),
    }


# ------------------------------------------------------------- companion --
def companion(llm: LLM, story: str) -> dict[str, Any]:
    raw = llm.json(P.COMPANION_SYSTEM, P.COMPANION_PROMPT.format(story=story), temperature=0.3, max_tokens=300)
    theme = str(raw.get("theme") or "").strip()
    if theme:
        theme = theme[0].upper() + theme[1:] + ("" if theme.endswith((".", "!")) else ".")
    return {"theme": theme, "questions": _str_list(raw.get("questions"))[:2]}
