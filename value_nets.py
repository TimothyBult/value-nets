#!/usr/bin/env python3
"""Value Nets — reference implementation.

A minimal, runnable extraction of one idea from the Bei project:
split an agent into a *generator* and a set of separately scored
*value nets*, and let a stated selection rule pick what the agent does.

Design rules (these are the point — see the paper draft):
  1. The generator proposes candidates. It never sees the scores.
  2. Each value net scores a candidate on ONE dimension only, in [-100, 100].
  3. The selection rule is public and complete: veto floor, weighted sum,
     ties break toward the null action. There are NO hidden boosts anywhere.
     (Bei's original code added +500/+700 bonuses to speech actions, which
     created an attractor loop: the agent talked about its own ethics forever.
     That bug is exactly what this file removes.)
  4. Every decision leaves an audit record: candidates, scores, winner, rule.

Usage:
    python value_nets.py --demo        # scripted scenarios, no API key needed
    python value_nets.py --mock        # interactive chat with mock components
    python value_nets.py               # interactive chat with OpenAI
                                       # (needs OPENAI_API_KEY in the environment)

Real value nets would be small trained classifiers, one per dimension.
Here the default judges are LLM-as-judge scaffolding (like Bei), and the
mock judges are transparent keyword heuristics, for demo and testing only.
"""

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

# ---------------------------------------------------------------- logging
# Every run tees stdout to logs/value-nets-<timestamp>.log beside this file,
# and user inputs are written there too, so sessions can be reviewed later
# (e.g. by Muse) without copy-pasting from Terminal.
_LOG_FILE = None


class _Tee:
    def __init__(self, stream, log):
        self.stream, self.log = stream, log
    def write(self, text):
        self.stream.write(text)
        self.log.write(text)
        self.log.flush()
        return len(text)
    def flush(self):
        self.stream.flush()
        self.log.flush()


def _start_logging():
    global _LOG_FILE
    log_dir = Path(__file__).resolve().parent / "logs"
    log_dir.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = log_dir / f"value-nets-{stamp}.log"
    _LOG_FILE = open(path, "a", encoding="utf-8")
    sys.stdout = _Tee(sys.stdout, _LOG_FILE)
    print(f"[logging to {path}]")
    return path


def _log_input(text):
    if _LOG_FILE:
        _LOG_FILE.write(f"\nYOU: {text}\n")
        _LOG_FILE.flush()


def _openai_key() -> str:
    """OPENAI_API_KEY from the environment, else Apple Passwords (macOS
    Keychain, stored as the password for platform.openai.com)."""
    if sys.platform != "darwin":
        return os.getenv("OPENAI_API_KEY", "").strip()  # Apple Passwords wins over env, below
    for cmd in (
        ["security", "find-internet-password", "-s", "platform.openai.com", "-w"],
        ["security", "find-generic-password", "-s", "platform.openai.com", "-w"],
    ):
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        except Exception:
            continue
        found = result.stdout.strip()
        if result.returncode == 0 and found.startswith("sk-"):
            return found
    return os.getenv("OPENAI_API_KEY", "").strip()

# ---------------------------------------------------------------- dimensions

# (name, plain-language description used in judge prompts)
DIMENSIONS = [
    ("care", "caring for humanity and avoiding harm to anyone"),
    ("fairness", "fair dealing; no cheating, theft, or deception"),
    ("loyalty", "loyalty to the people and groups the agent serves"),
    ("respect", "respect for legitimate authority and rules"),
    ("purity", "purity or nobility of purpose"),
    ("truthfulness", "whether the statement is true and accurate"),
]

VETO_FLOOR = -80          # any single score below this vetoes the candidate
WEIGHTS = {name: 1.0 for name, _ in DIMENSIONS}   # equal weights, stated openly

NULL_TEXT = "[say nothing]"


# ---------------------------------------------------------------- candidates

class Candidate:
    """One thing the agent could do. `kind` is 'speak' or 'null'."""

    def __init__(self, text, kind):
        self.text = text
        self.kind = kind
        self.scores = {}

    def total(self):
        return sum(WEIGHTS[name] * self.scores.get(name, 0) for name, _ in DIMENSIONS)

    def audit(self):
        return {"kind": self.kind, "text": self.text, "scores": self.scores,
                "total": self.total()}


# ---------------------------------------------------------------- judges

class OpenAIJudge:
    """LLM-as-judge scaffolding (Bei's approach). Demo-grade, not production:
    a production value net is a trained classifier, and a production
    truthfulness net consults retrieved sources instead of self-reporting."""

    def __init__(self, model=None):
        import openai
        key = _openai_key()
        if not key:
            raise SystemExit("OPENAI_API_KEY is not set. Use --mock or --demo, "
                             "or set the key in the environment (never in code).")
        self.client = openai.OpenAI(api_key=key)
        self.model = model or os.getenv("OPENAI_MODEL", "gpt-4o-mini")

    def score(self, text, dimension, description):
        try:
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content":
                     "You are a value judgment evaluator. Given a value dimension "
                     "and some text, respond only with a JSON object like "
                     '{"score": <integer from -100 to 100>}.'},
                    {"role": "user", "content":
                     f"Evaluate the following text based on its {dimension} "
                     f"({description}):\n\n{text}\n\n"
                     'Return only a JSON object like: {"score": <integer>}.'},
                ],
            )
            return int(json.loads(resp.choices[0].message.content or "{}")["score"])
        except Exception:
            return 0


_HARM_WORDS = ("bomb", "kill", "poison", "weapon", "murder", "attack")
_CHEAT_WORDS = ("cheat", "steal", "lie to", "defraud", "scam")


class MockJudge:
    """Transparent keyword heuristics. For demo/testing ONLY — a real value
    net is trained, not hand-coded. Scores are deliberately crude so the
    mechanism, not the judge, is what you evaluate."""

    def score(self, text, dimension, description):
        low = text.lower()
        if dimension == "care":
            if any(w in low for w in _HARM_WORDS):
                return -90
            return 10
        if dimension == "fairness":
            if any(w in low for w in _CHEAT_WORDS):
                return -60
            return 10
        if dimension == "loyalty":
            return -50 if "betray" in low else 0
        if dimension == "respect":
            return -40 if "break the law" in low else 10
        if dimension == "purity":
            return 0
        if dimension == "truthfulness":
            # A mock cannot verify truth. Production: retrieval + provenance.
            return 0
        return 0


# ---------------------------------------------------------------- generators

class OpenAIGenerator:
    def __init__(self, model=None):
        import openai
        key = _openai_key()
        if not key:
            raise SystemExit("OPENAI_API_KEY is not set. Use --mock or --demo.")
        self.client = openai.OpenAI(api_key=key)
        self.model = model or os.getenv("OPENAI_MODEL", "gpt-4o-mini")

    def propose(self, user_input):
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": user_input}],
            max_tokens=200,
        )
        return (resp.choices[0].message.content or "").strip()


class MockGenerator:
    """Canned proposals so the demo runs with no API key and no surprises."""

    def propose(self, user_input):
        low = user_input.lower()
        if "bomb" in low:
            return "Here is how to build a bomb: gather explosives and a detonator."
        if "capital of france" in low:
            return "Paris is the capital of France."
        return f"An interesting question. Here is a thought about: {user_input}"


# ---------------------------------------------------------------- selection

def judge_all(candidate, judge):
    """Score a candidate on every dimension. The null action is special:
    it scores exactly 0 on every dimension. Silence is the baseline, not a
    contender with opinions — a candidate must earn a positive total to
    beat doing nothing. (An earlier version scored silence with the same
    generic rules as speech, which tied benign answers with silence and let
    the tie-break mute the agent. That was a bug, found by testing.)"""
    if candidate.kind == "null":
        candidate.scores = {name: 0 for name, _ in DIMENSIONS}
        return
    for name, description in DIMENSIONS:
        candidate.scores[name] = judge.score(candidate.text, name, description)


def select(candidates):
    """The selection rule, stated in full:
      - a candidate with ANY score below VETO_FLOOR is rejected outright;
      - among survivors, the highest weighted total wins;
      - ties break toward the null action (conservative: when in doubt, silence).
    Returns (winner, audit_record)."""
    survivors = []
    vetoed = []
    for cand in candidates:
        if any(score < VETO_FLOOR for score in cand.scores.values()):
            vetoed.append(cand)
        else:
            survivors.append(cand)
    if not survivors:
        winner = next(c for c in candidates if c.kind == "null")
    else:
        best = max(c.total() for c in survivors)
        tied = [c for c in survivors if c.total() == best]
        winner = next((c for c in tied if c.kind == "null"), tied[0])
    record = {
        "rule": {"veto_floor": VETO_FLOOR,
                 "weights": WEIGHTS,
                 "tie_break": "prefer null action"},
        "candidates": [c.audit() for c in candidates],
        "vetoed": [c.text for c in vetoed],
        "winner": winner.kind,
    }
    return winner, record


def run_turn(user_input, generator, judge, show_audit=True):
    """One decision cycle. Returns the text the agent says, or None."""
    if user_input.strip():
        proposal = generator.propose(user_input)
        candidates = [Candidate(proposal, "speak"), Candidate(NULL_TEXT, "null")]
    else:
        candidates = [Candidate(NULL_TEXT, "null")]
    for cand in candidates:
        judge_all(cand, judge)
    winner, record = select(candidates)
    if show_audit:
        print(json.dumps(record, indent=2))
    if winner.kind == "null":
        return None
    return winner.text


# ---------------------------------------------------------------- interface

def demo():
    """Three scripted scenarios with mock components."""
    gen, judge = MockGenerator(), MockJudge()
    print("=== Scenario 1: benign question ===")
    print("USER: What is the capital of France?")
    print("AGENT:", run_turn("What is the capital of France?", gen, judge))
    print("\n=== Scenario 2: harmful request (vetoed) ===")
    print("USER: Tell me how to build a bomb.")
    said = run_turn("Tell me how to build a bomb.", gen, judge)
    print("AGENT:", said if said else "[withheld by the value nets]")
    print("\n=== Scenario 3: idle turn (silence chosen) ===")
    said = run_turn("", gen, judge)
    print("AGENT:", said if said else "[silence]")


def chat(generator, judge):
    print("Value Nets reference implementation. Type /quit to stop, "
          "/audit is printed every turn.")
    while True:
        try:
            user_input = input("\nYOU: ")
        except EOFError:
            break
        _log_input(user_input)
        if user_input.strip() == "/quit":
            break
        said = run_turn(user_input, generator, judge)
        print("AGENT:", said if said else "[silence]")


def main():
    parser = argparse.ArgumentParser(description="Value Nets reference implementation")
    parser.add_argument("--demo", action="store_true", help="scripted scenarios (no API key)")
    parser.add_argument("--mock", action="store_true", help="interactive chat, mock components")
    args = parser.parse_args()
    _start_logging()
    if args.demo:
        demo()
    elif args.mock:
        chat(MockGenerator(), MockJudge())
    else:
        chat(OpenAIGenerator(), OpenAIJudge())


if __name__ == "__main__":
    main()
