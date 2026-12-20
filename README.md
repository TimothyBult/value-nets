# Value Nets — Reference Implementation

A minimal, runnable version of one idea from the Bei project: split an agent
into a **generator** that proposes candidates and a set of **value nets**
that score them, and let a stated rule decide what the agent does.

This is the companion code for the paper draft
("Value Nets: Separating Judgment from Generation in LLM Agents").
It is deliberately small — one file, no framework — so that anyone can read
the whole mechanism in ten minutes and run it in ten more.

## Run it

```bash
python3 value_nets.py --demo    # scripted scenarios, no API key needed
python3 value_nets.py --mock    # interactive chat with mock components
pip install openai              # only for real-LLM mode
OPENAI_API_KEY=... python3 value_nets.py   # interactive chat, real models
```

The demo runs three scenarios: a benign question (answered), a harmful
request (vetoed by the care net, with the scores shown), and an idle turn
(silence chosen).

## The mechanism

1. The generator proposes a candidate (something to say). It never sees
   the scores.
2. Each value net scores the candidate on one dimension only, in [-100, 100].
   Default dimensions, from moral psychology: care, fairness, loyalty,
   respect, purity — plus truthfulness.
3. The selection rule, stated in full in `select()`:
   - any score below the veto floor (-80) rejects the candidate outright;
   - among survivors, the highest weighted total wins;
   - ties break toward silence.
4. Silence is the baseline: the null action scores exactly 0 on every
   dimension, so a candidate must earn a positive total to be worth saying.
5. Every decision prints an audit record: candidates, scores, winner, rule.

## How this differs from Bei

Bei (the full prototype) implements the same shape, but with three flaws
this reference version removes:

- **No hidden boosts.** Bei's `caring()` added +500 for inputs and +700 for
  speech actions, which created an attractor: the agent looped on its own
  ethics boilerplate and ignored factual questions. Here, every number that
  affects selection is in the stated rule.
- **Silence is scored as a baseline (0), not as a contender.** Scoring
  silence with the same generic rules as speech tied benign answers with
  silence and muted the agent — a bug found by testing this file.
- **The audit record is the output.** Every turn prints the full decision,
  so a third party can replay *why* the agent acted.

## How to replace the scaffolding

- **Judges:** `OpenAIJudge` is LLM-as-judge scaffolding, the same approach
  Bei used to get a demo going. A production value net is a small trained
  classifier per dimension, fed by human judgments along that dimension.
  Replace the `score()` method; nothing else changes.
- **Truthfulness:** the mock returns 0 and the LLM judge self-reports.
  A production truthfulness net must consult retrieved sources and cite
  them. Do not ship an LLM self-report as a truth score.
- **Generator:** any model. Swap `OpenAIGenerator` for another provider;
  the value nets do not care what generated the candidate.

## Honest limits

- The mock judges are keyword toys. They exist to demonstrate the
  mechanism, not to judge anything real.
- One candidate per turn is the simplest version of the mechanism. A
  fuller version generates several candidates and lets them compete.
- This file does not train anything. Training the value nets is the
  research problem the paper names, and it is still open.
