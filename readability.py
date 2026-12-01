"""Deterministic story metrics.

LLM judges are bad at counting words and estimating reading level, so we
measure those in code and hand the numbers to the judge (and enforce them
ourselves) instead of trusting the model's impression.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass

LENGTH_TARGETS = {"short": 350, "medium": 600, "long": 900}  # words
LENGTH_TOLERANCE = 0.30  # +/-30% of target is acceptable


def count_syllables(word: str) -> int:
    word = re.sub(r"[^a-z]", "", word.lower())
    if not word:
        return 0
    if len(word) <= 3:
        return 1
    word = re.sub(r"(?:[^laeiouy]es|ed|[^laeiouy]e)$", "", word)
    word = re.sub(r"^y", "", word)
    return max(1, len(re.findall(r"[aeiouy]{1,2}", word)))


def max_grade_for_age(age: int) -> float:
    """Highest Flesch-Kincaid grade we accept for a read-aloud story at this age."""
    return min(5.5, max(2.5, age - 2.5))


@dataclass
class StoryMetrics:
    words: int
    sentences: int
    avg_sentence_len: float
    fk_grade: float
    target_words: int
    max_grade: float

    def problems(self) -> list[str]:
        """Hard, objective issues that must be fixed regardless of the judge's opinion."""
        issues = []
        low = int(self.target_words * (1 - LENGTH_TOLERANCE))
        high = int(self.target_words * (1 + LENGTH_TOLERANCE))
        if self.words < low:
            issues.append(
                f"The story is too short ({self.words} words). Expand it to about {self.target_words} words "
                "by deepening scenes (more dialogue, sensory detail, one more try in the middle), not by padding."
            )
        elif self.words > high:
            issues.append(f"The story is too long ({self.words} words). Tighten it to about {self.target_words} words.")
        if self.fk_grade > self.max_grade:
            issues.append(
                f"Reading level is too high (grade {self.fk_grade:.1f}, target <= {self.max_grade:.1f}). "
                f"Use shorter sentences (now ~{self.avg_sentence_len:.0f} words each) and simpler words."
            )
        return issues

    def as_dict(self) -> dict:
        return asdict(self)


def measure(story: str, age: int, length: str) -> StoryMetrics:
    body = strip_title(story)
    words = re.findall(r"[A-Za-z']+", body)
    sentences = [s for s in re.split(r"[.!?]+", body) if re.search(r"[A-Za-z]", s)]
    n_words = max(1, len(words))
    n_sent = max(1, len(sentences))
    syllables = sum(count_syllables(w) for w in words)
    grade = 0.39 * (n_words / n_sent) + 11.8 * (syllables / n_words) - 15.59
    return StoryMetrics(
        words=len(words),
        sentences=len(sentences),
        avg_sentence_len=round(n_words / n_sent, 1),
        fk_grade=round(grade, 1),
        target_words=LENGTH_TARGETS.get(length, LENGTH_TARGETS["medium"]),
        max_grade=max_grade_for_age(age),
    )


def strip_title(story: str) -> str:
    lines = story.strip().splitlines()
    if lines and lines[0].lower().startswith("title:"):
        lines = lines[1:]
    return "\n".join(lines).strip()
