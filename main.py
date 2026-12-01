"""Bedtime Story Studio: turns any bedtime-story request into a judged, revised story for ages 5-10.

Run:  python main.py                      (interactive)
      python main.py "a story about a shy octopus" --age 6 --length short -v

Before submitting the assignment, describe here in a few sentences what you would have built next if you spent 2 more hours on this project:

With two more hours I would build a small evaluation harness. It would hold a fixed set of about 30 varied requests
(vague, scary-but-redirectable, multi-character, one-word, adversarial), run the pipeline on each, and log
judge scores and readability over time, so prompt changes are measured rather than eyeballed. Then I would
calibrate the judge: hand-label about 15 stories and tune the rubric until its scores track those labels, and
check pairwise "A vs B, which is better?" judging against the absolute scores I use now. Pairwise is usually more
reliable with small, fast models like Haiku. Finally, I'd add a "story bible" so a child can ask for "another Pip and
Moss story" tomorrow and get the same characters, plus text-to-speech with a slow, soothing voice.
"""

from __future__ import annotations

import argparse
import sys
import textwrap

import agents
import llm as llm_module
from llm import AnthropicChat, FallbackLLM
from mock_llm import MockLLM
from pipeline import Declined, StoryPipeline, StoryResult

EXAMPLE_REQUEST = "A story about a girl named Alice and her best friend Bob, who happens to be a cat."
DONE_WORDS = {"", "done", "no", "nope", "n", "quit", "exit", "thanks", "thank you", "goodnight", "good night"}


def print_story(result: StoryResult) -> None:
    story = result.best.story.strip()
    lines = story.splitlines()
    title = result.title
    body = "\n".join(lines[1:]).strip() if lines and lines[0].lower().startswith("title:") else story
    print("\n" + "=" * 70)
    print(f"  {title}")
    print("=" * 70 + "\n")
    for para in body.split("\n"):
        print(textwrap.fill(para, width=78) if para.strip() else "")
    print()


def print_companion(llm, result: StoryResult) -> None:
    try:
        note = agents.companion(llm, result.best.story)
    except Exception:  # nice-to-have; never let it break bedtime
        return
    if note["theme"] or note["questions"]:
        print("-" * 70)
        print("For grown-ups")
        if note["theme"]:
            print(textwrap.fill(note["theme"], width=78))
        for q in note["questions"]:
            print(textwrap.fill(f"  * {q}", width=78, subsequent_indent="    "))
        print("-" * 70)


def new_story(pipeline: StoryPipeline, request: str, args: argparse.Namespace) -> StoryResult | None:
    try:
        return pipeline.create(request, age=args.age, length=args.length, name=args.name)
    except Declined as why:
        print(f"\nI can't tell that one as a bedtime story ({why}). How about a different idea?")
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Bedtime stories for ages 5-10, improved by an LLM judge.")
    parser.add_argument("request", nargs="?", help="what the story should be about (prompted if omitted)")
    parser.add_argument("--age", type=int, choices=range(5, 11), metavar="5-10", help="listener's age (default: 7)")
    parser.add_argument("--length", choices=["short", "medium", "long"], help="~350 / ~600 / ~900 words")
    parser.add_argument("--name", help="the listener's name, woven gently into the story")
    parser.add_argument("--max-rounds", type=int, default=3, help="max judge-driven revisions (default: 3)")
    parser.add_argument("--threshold", type=float, default=8.0, help="average judge score to accept (default: 8.0)")
    parser.add_argument("--no-feedback", action="store_true", help="skip the 'any changes?' loop")
    parser.add_argument("--mock", action="store_true", help="run fully offline with a scripted fake model")
    parser.add_argument("--strict", action="store_true",
                        help="Claude only: fail instead of falling back to OpenAI, local Ollama or the offline mock")
    parser.add_argument("-v", "--verbose", action="store_true", help="show judge scores and notes")
    args = parser.parse_args()

    if args.mock:
        llm = MockLLM()
        print("(Mock mode: offline scripted model, for testing the app's flow)", file=sys.stderr)
    elif args.strict:
        try:
            llm = AnthropicChat()
        except RuntimeError as err:
            sys.exit(str(err))
    else:
        # Claude Haiku 5.5 -> OpenAI -> local Ollama -> offline mock: runs with whatever is available
        llm = FallbackLLM()
    if llm_module.CLAUDE_MODEL != "claude-haiku-5-5":
        print(f"(Testing override: STORY_CLAUDE_MODEL={llm_module.CLAUDE_MODEL} instead of claude-haiku-5-5)", file=sys.stderr)
    pipeline = StoryPipeline(llm, max_rounds=args.max_rounds, threshold=args.threshold, verbose=args.verbose)

    request = args.request
    result: StoryResult | None = None
    try:
        while result is None:
            if not request:
                request = input("What kind of story do you want to hear? ").strip() or EXAMPLE_REQUEST
            result = new_story(pipeline, request, args)
            request = None
        print_story(result)

        while not args.no_feedback:
            msg = input("Want anything changed? (e.g. 'make it funnier', 'add a dragon', or Enter to finish) ").strip()
            if msg.lower().strip(".!") in DONE_WORDS:
                break
            fb = agents.interpret_feedback(llm, result.title, msg)
            if fb["decision"] == "decline":
                print(f"Let's keep it bedtime-friendly. {fb['note']} Try a different change?")
                continue
            if fb["decision"] == "redirect" and fb["note"]:
                print(f"(Keeping it gentle: {fb['note']})")
            if fb["intent"] == "new_story":
                fresh = new_story(pipeline, fb["instruction"], args)
                if fresh:
                    result = fresh
            else:
                result = pipeline.refine(result, fb["instruction"], new_length=fb["length"])
            print_story(result)

        print_companion(llm, result)
        print("Sweet dreams!")
    except (KeyboardInterrupt, EOFError):
        print("\nSweet dreams!")
    except RuntimeError as err:
        sys.exit(str(err))
    finally:
        if pipeline.trace:
            print(f"(Full trace of every prompt result and judge score: {pipeline.save_trace()})", file=sys.stderr)


if __name__ == "__main__":
    main()
