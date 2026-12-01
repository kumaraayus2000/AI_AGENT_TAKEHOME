# Bedtime Story Studio: Hippocratic AI Coding Assignment

A small multi-agent system that turns any bedtime-story request into a story for ages 5 to 10. An LLM judge
reviews each draft and drives revisions, and code checks the length and reading level. Every agent runs on
Anthropic's **Claude Haiku 5.5** (`claude-haiku-5-5`), which the assessment instructions require in place of the
original assignment's `gpt-3.5-turbo`.

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export ANTHROPIC_API_KEY=sk-ant-...    # or: cp .env.example .env and edit it (.env is git-ignored)

python main.py                          # interactive
python main.py "A story about a girl named Alice and her best friend Bob, who happens to be a cat." -v
python main.py "a shy octopus who wants to join the band" --age 5 --length short --name Maya
python main.py "a story about Alice and her cat Bob" --mock -v   # full app offline, no key needed
python -m unittest discover -s tests -v # offline tests with a fake LLM, no key needed
```

> **Model:** every call goes to `claude-haiku-5-5` through the official `anthropic` SDK. Haiku 5.5 sets its own
> sampling (the API rejects `temperature`), so variety comes from the prompts (category strategies, a planned arc)
> and depth from `effort` (`medium`, the model's default, set explicitly). It thinks before answering, and only the
> final text blocks are used.
>
> **If Claude can't be reached** (no key, bad key, no credits, offline), the app keeps running on the next backend
> that works: OpenAI (`gpt-3.5-turbo`, then `gpt-4o-mini`) if `OPENAI_API_KEY` is set, then a local
> [Ollama](https://ollama.com) model if one is running, then the offline mock. Every switch is printed and recorded
> in the run trace (`"backend"`, `"fallbacks"`).
>
> * `--strict`: Claude only. Fail with the error instead of falling back.
> * `STORY_EFFORT=low|medium|high`: change the effort level; `STORY_CLAUDE_MODEL=...` swaps the model for experiments.
> * `OLLAMA_MODEL=llama3.2` / `OLLAMA_HOST=...`: choose the local fallback model / server.
>
> `--mock` swaps in a scripted offline model (`mock_llm.py`) that exercises every step of the flow. Its stories are
> canned, so it tests the plumbing, not the prose.

`-v` prints the judge's scores, must-fix items, and suggestions for every round. Each run also writes a full
trace (brief, plan, every draft, every score) to `runs/<timestamp>.json`.

## Block diagram

```mermaid
flowchart TD
    U(["User: story request<br/>+ optional age / length / name"]) --> I

    subgraph Create["Create a story"]
        I["1. Intake + safety agent<br/>(JSON)<br/>accept / redirect / decline<br/>category, characters, must-include"]
        I -- decline --> X(["Friendly: let's try another idea"])
        I -- "accept / redirect (softened)" --> PL
        PL["2. Planner agent<br/>(JSON)<br/>category-specific arc strategy<br/>title, refrain, 6-7 beats, ending image"]
        PL --> W["3. Storyteller agent<br/>writes from brief + plan + style rules"]
    end

    W --> M
    subgraph Loop["Judge loop (max 3 revisions)"]
        M["4a. Metrics (code, not LLM)<br/>word count, Flesch-Kincaid grade,<br/>sentence length vs. age targets"]
        M --> J["4b. LLM judge<br/>(JSON)<br/>critique first, then 7 scores (1-10)<br/>must_fix + suggestions"]
        J --> D{"Pass?<br/>safety ≥ 9, every score ≥ 7,<br/>avg ≥ 8, no must-fix,<br/>metrics in range"}
        D -- no --> R["5. Reviser agent<br/>rewrites using judge notes<br/>keeps strengths"]
        R --> M
        D -- "yes / budget used" --> B["Keep best-scoring draft<br/>(revisions can regress)"]
    end

    B --> S([Story shown to user])
    S --> F{"User: 'any changes?'"}
    F -- "change request" --> G["6. Feedback gate<br/>(JSON)<br/>revise vs. new story,<br/>same safety policy"]
    G -- revise --> R2["Reviser applies user change<br/>(added to must-include so the<br/>judge enforces it)"]
    R2 --> M
    G -- new story --> I
    F -- done --> C["7. Companion agent<br/>'For grown-ups': theme +<br/>2 talk-about-it questions"]
    C --> E([Sweet dreams])
```

<details><summary>Plain-text version of the diagram</summary>

```
 User request ──► [1 Intake + Safety] ──decline──► friendly refusal
                        │ accept / redirect (softened)
                        ▼
                  [2 Planner: category arc strategy]
                        ▼
                  [3 Storyteller]
                        ▼
        ┌──► [4a Code metrics] ──► [4b LLM Judge] ──► pass? ──yes──► keep BEST draft ──► User
        │                                              │ no                           │
        └────────────── [5 Reviser] ◄──────────────────┘                     change request
                              ▲                                                       ▼
                              └────── revise ◄──── [6 Feedback gate] ──new story──► [1 Intake]
                                                                         done ──► [7 Companion note]
```
</details>

## How it works and why

| Component | What it does | Why |
|---|---|---|
| **Intake + safety** (`agents.intake`) | Turns free text into a structured brief: category, characters, setting, tone, lesson, *must-include* details, age, length. Decides accept / **redirect** / decline. | Kids ask for "a monster that eats everyone". Refusing that would be a bad product, so the request is **redirected** into a gentle version that keeps what the child asked for. Only truly inappropriate requests are declined. |
| **Category strategies** (`prompts.CATEGORIES`) | 8 categories (adventure, friendship, animal, fantasy/magic, funny, calming, overcoming fears, learning). Each has its own arc recipe, e.g. rule-of-three escalation for comedy, small brave steps for fears, a slowing lullaby rhythm for calming stories. | One generic "write a story" prompt makes the same story every time. Tailored strategies give each kind of story its own shape. |
| **Planner** | Writes the arc before the prose: a hero who wants something, 6-7 beats ending in a cozy wind-down, a **refrain** kids can join in on, a lesson *shown by an action*, and a final sleepy image. | Separating planning from writing gives a small, fast model much better structure than asking for both at once. |
| **Storyteller** | Writes from the brief + plan with explicit read-aloud style rules. | The style rules keep it age-appropriate; the category strategy and plan give each story its own shape. |
| **Code metrics** (`readability.py`) | Word count and Flesch-Kincaid grade, with targets by age and length. | LLMs can't count words or estimate reading level reliably, so code measures them, the numbers are given to the judge, and failures become must-fix items the judge can't wave through. |
| **LLM judge** | A strict "editor + child-safety expert". It **critiques before scoring** (strengths and problems first), uses **anchored 1-10 scales** ("most first drafts score 6-8"), and scores 7 dimensions: safety, age-fit language, story arc, engagement, heart, request fidelity, bedtime landing. It also checks every must-include item. | Critique first keeps the scores grounded. The anchors work against LLM judges' habit of scoring everything 9/10. The judge sees only the request and the story, not the planner's reasoning, so it judges what a child would actually hear. |
| **Reviser + keep-best** | Rewrites the whole story using the must-fix items, the weakest dimensions, and suggested edits, while being told what to *keep*. Every draft is scored, and the **best** one is returned (ties go to the newer draft). At least one polish round always runs. | Revision loops can make a story worse; keeping the best draft means more rounds never hurt the result. |
| **User feedback loop** | "Make it funnier" / "add a dragon" / "shorter" / "tell me a different one". A gate classifies the message (revise vs. new story) with the same safety policy. The change goes into must-include, so the judge **checks it was applied** and later judge-driven revisions can't quietly undo it. | Lets the child shape the story while keeping the same quality and safety bar. |
| **Companion note** | After the final story: one line on the theme + 2 open-ended questions for a grown-up to ask. | A small bedtime extra for parents. |

**Engineering details:** every JSON response is normalized to a known shape (a missing judge score counts as 5, so
a malformed review can never pass), transient API errors are retried with backoff (by the Anthropic SDK), broken JSON gets one repair
attempt, and the API key only comes from the environment or `.env`.

## Files

```
main.py           CLI: arguments, story display, feedback loop (+ the "what I'd build next" note)
pipeline.py       orchestration: create(), refine(), judge loop, keep-best, trace
agents.py         one function per agent role + output normalization
prompts.py        every system prompt and category strategy, readable top to bottom
readability.py    word count / Flesch-Kincaid metrics and age targets
llm.py            Claude Haiku 5.5 client, fallback chain (OpenAI / Ollama / mock), JSON parsing, .env loading
mock_llm.py       scripted offline model for --mock
tests/            offline tests driving the real pipeline with a scripted fake LLM
```

## What I'd build next

See the docstring at the top of `main.py`: an evaluation set of ~30 varied requests with score tracking, judge
calibration against hand-labeled stories (plus pairwise A-vs-B judging), a persistent "story bible" for recurring
characters, and slow, soothing text-to-speech.

---

# Original assignment

> The recruiter's instructions supersede the model rule below: *"use Anthropic's Claude Haiku 5.5 instead of
> GPT-3.5 Turbo. This requirement supersedes any references to GPT-3.5 Turbo in the assignment materials."*

## Instructions
The attached code is a simple python script skeleton. Your goal is to take any simple bedtime story request and use prompting to tell a story appropriate for ages 5 to 10.
- Incorporate a LLM judge to improve the quality of the story
- Provide a block diagram of the system you create that illustrates the flow of the prompts and the interaction between judge, storyteller, user, and any other components you add
- Do not change the openAI model that is being used. 
- Please use your own openAI key, but do not include it in your final submission.
- Otherwise, you may change any code you like or add any files

---

## Rules
- This assignment is open-ended
- You may use any resources you like with the following restrictions
   - They must be resources that would be available to you if you worked here (so no other humans, no closed AIs, no unlicensed code, etc.)
   - Allowed resources include but not limited to Stack overflow, random blogs, chatGPT et al
   - You have to be able to explain how the code works, even if chatGPT wrote it
- DO NOT PUSH THE API KEY TO GITHUB. OpenAI will automatically delete it

---

## What does "tell a story" mean?
It should be appropriate for ages 5-10. Other than that it's up to you. Here are some ideas to help get the brain-juices flowing!
- Use story arcs to tell better stories
- Allow the user to provide feedback or request changes
- Categorize the request and use a tailored generation strategy for each category

---

## How will I be evaluated
Good question. We want to know the following:
- The efficacy of the system you design to create a good story
- Are you comfortable using and writing a python script
- What kinds of prompting strategies and agent design strategies do you use
- Are the stories your tool creates good?
- Can you understand and deconstruct a problem
- Can you operate in an open-ended environment
- Can you surprise us

---

## Other FAQs
- How long should I spend on this? 
No more than 2-3 hours
- Can I change what the input is? 
Sure
- How long should the story be?
You decide