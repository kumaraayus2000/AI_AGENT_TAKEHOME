"""Offline stand-in for the OpenAI model: `python main.py --mock`.

It answers every agent role with realistic, well-formed output (built from the
request's names), so the full app -- intake, planning, writing, the judge loop,
keep-best, the feedback loop, the companion note -- can be exercised without an
API key or network. The judge is scripted to be critical of first drafts so the
revision loop visibly runs. Stories are canned; this tests plumbing, not prose.
"""

from __future__ import annotations

import re
from typing import Any

import prompts as P

STOP = {"A", "An", "The", "Story", "About", "Tell", "Me", "Her", "His", "Who", "And", "Make", "Please", "I", "My"}

PARAGRAPHS = [
    "Once upon a time, in a little blue house at the end of Maple Lane, lived {hero}. {hero} had a best friend "
    "named {friend}, and the two of them did everything together.",
    "Every night, the moon peeked in the window. \"Goodnight, moon,\" {hero} would say. \"Goodnight, moon,\" "
    "{friend} would say back. Tap, tap, tap went the rain on the roof.",
    "One evening, something was wrong. The little night-light by the door was gone! Without it, the hallway "
    "looked long and dark. \"We have to find it,\" said {hero}.",
    "First they looked under the bed. They found a sock, a crayon, and a very dusty button. But no night-light. "
    "\"Tap, tap, tap,\" said the rain. \"Keep looking.\"",
    "Next they looked in the toy box. They found a wooden duck and a ball that went boing. But no night-light. "
    "{friend} sighed a soft little sigh.",
    "Then {friend} had an idea. \"What if we follow the glow?\" They turned off every lamp and waited. Far away, "
    "in the kitchen, something twinkled.",
    "There it was, behind the cookie jar! A tiny mouse had borrowed it to read a bedtime book to her babies. "
    "\"Oh,\" said the mouse. \"I am so sorry. It was just so dark in our hole.\"",
    "{hero} thought for a moment. Then {hero} smiled. \"We can share,\" said {hero}. \"It can glow for you first, "
    "and then for us.\" The mouse clapped her tiny paws.",
    "So they set the night-light right in the middle of the hallway, where its glow reached the mouse hole and "
    "the bedroom door. Everyone could see, and everyone was happy.",
    "Back in bed, {hero} snuggled under the soft quilt. {friend} curled up close and warm. The rain went tap, tap, "
    "tap, slower and slower.",
    "\"Goodnight, moon,\" whispered {hero}. \"Goodnight, moon,\" whispered {friend}. And down the hall, a tiny "
    "voice whispered it too.",
    "The night-light glowed. The house was quiet. And soon, very soon, everyone in the little blue house was fast "
    "asleep.",
]


class MockLLM:
    def __init__(self) -> None:
        self.calls = 0
        self.hero, self.friend = "Pip", "Moss"
        self.revisions = 0

    # -- helpers -------------------------------------------------------------
    def _names_from(self, request: str) -> None:
        names = [w for w in re.findall(r"\b[A-Z][a-z]+\b", request) if w not in STOP]
        if names:
            self.hero = names[0]
        if len(names) > 1:
            self.friend = names[1]

    def _story(self, words: int, extra: str = "") -> str:
        paras = [p.format(hero=self.hero, friend=self.friend) for p in PARAGRAPHS]
        intro, middle, ending = paras[:3], paras[3:9], paras[9:]
        if extra:
            middle = middle[:3] + [extra] + middle[3:]
        body = list(intro)
        n = lambda ps: sum(len(p.split()) for p in ps)  # noqa: E731
        i = 0
        while n(body) + n(ending) < words and i < 4 * len(middle):  # repeat middle beats for longer stories
            body.append(middle[i % len(middle)])
            i += 1
        return f"Title: {self.hero}, {self.friend}, and the Missing Night-Light\n\n" + "\n\n".join(body + ending)

    @staticmethod
    def _target(prompt: str) -> int:
        match = re.search(r"about (\d+) words", prompt)
        return int(match.group(1)) if match else 600

    # -- LLM protocol --------------------------------------------------------
    def text(self, system: str, prompt: str, **_: Any) -> str:
        self.calls += 1
        if system == P.STORYTELLER_SYSTEM:
            return self._story(int(self._target(prompt) * 0.6))  # deliberately short: the judge must catch it
        if system == P.REVISER_SYSTEM:
            self.revisions += 1
            change = re.search(r"HIGHEST PRIORITY\):\n(.+)", prompt, re.IGNORECASE)
            wants_new_content = change and not re.search(r"\b(shorter|longer)\b", change.group(1), re.I)
            extra = (f"Just then, something new happened: {change.group(1).rstrip('.').lower()}. "
                     f"\"Well, hello!\" laughed {self.hero}.") if wants_new_content else ""
            return self._story(self._target(prompt), extra)
        raise ValueError("MockLLM: unknown text role")

    def json(self, system: str, prompt: str, **_: Any) -> dict[str, Any]:
        self.calls += 1
        if system == P.INTAKE_SYSTEM:
            request = prompt.split('"""')[1] if '"""' in prompt else prompt
            self._names_from(request)
            scary = any(w in request.lower() for w in ("monster", "kill", "scary", "blood", "fight"))
            return {
                "decision": "redirect" if scary else "accept",
                "safety_note": "the monster will be friendly and nobody gets hurt" if scary else "",
                "request_summary": f"A cozy story about {self.hero} and {self.friend}.",
                "category": "friendship",
                "characters": [{"name": self.hero, "description": "kind and curious"},
                               {"name": self.friend, "description": "loyal best friend"}],
                "setting": "a little blue house", "tone": "cozy", "lesson": "sharing makes things better",
                "must_include": [self.hero, self.friend], "listener_name": None, "age": None, "length": None,
            }
        if system == P.PLANNER_SYSTEM:
            return {"title": f"{self.hero}, {self.friend}, and the Missing Night-Light", "refrain": "Goodnight, moon",
                    "beats": [{"name": n, "summary": "..."} for n in
                              ["Setup", "Problem", "Try 1", "Try 2", "Big moment", "Resolution", "Cozy wind-down"]],
                    "lesson_shown_by": "offering to share the night-light", "ending_image": "everyone asleep"}
        if system == P.JUDGE_SYSTEM:
            first = self.revisions == 0
            base = 6 if first else 9
            return {
                "strengths": ["warm refrain", "gentle problem"],
                "problems": ["middle drags"] if first else [],
                "scores": {k: base for k in ["safety", "age_fit_language", "story_arc", "engagement", "heart",
                                             "request_fidelity", "bedtime_landing"]} | {"safety": 10},
                "must_fix": ["The middle search scenes feel rushed; give each try a funny detail."] if first else [],
                "suggestions": ["Let the mouse say the refrain at the end."],
            }
        if system == P.FEEDBACK_SYSTEM:
            message = prompt.split('"""')[1] if '"""' in prompt else prompt
            new = message.lower().startswith(("tell me a different", "new story", "another story"))
            return {"intent": "new_story" if new else "revise", "decision": "accept", "instruction": message,
                    "length": "short" if "shorter" in message.lower() else None, "note": ""}
        if system == P.COMPANION_SYSTEM:
            return {"theme": "Sharing can turn a problem into a friendship.",
                    "questions": ["Why do you think the mouse borrowed the night-light?",
                                  "What is something you could share with a friend?"]}
        raise ValueError("MockLLM: unknown json role")
