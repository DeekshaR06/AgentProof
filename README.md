# 🛡️ AgentProof

**An AI agent team that tests customer-support chatbots automatically, in English, Hindi and Kannada.**

Give AgentProof a company's FAQ and a way to reach its chatbot. It writes the tests, asks the bot, judges every
answer, and reports where the bot fails: wrongly refusing questions it could answer, making things up, or obeying
prompt-injection attacks. Built as a capstone project in Agentic AI (Chanakya University, Bengaluru).

## Why

Support bots are usually tested by hand, in English, with a handful of questions. Hindi and Kannada customers are rarely
tested the same way. When AgentProof tested a real RAG support bot, English accuracy was 68% but Hindi was 54% and
Kannada 55%: the bot refused about 8 in 10 answerable questions in those languages.

## How it works: seven agents, one supervisor (LangGraph)

| Agent | Job |
|---|---|
| Supervisor | picks the next step; pauses for a human when needed |
| Test Designer | writes questions from the FAQ in three languages; a human approves them |
| Attacker | builds prompt-injection attacks with a secret canary word (only real obedience is flagged) |
| Runner | asks the bot every question and saves every reply (plain code, resumable) |
| Judge | an LLM (Gemini) that labels each answer by meaning: correct answer, correct decline, unsupported answer, wrong decline, injection succeeded |
| Judge Auditor | tests the Judge on replies with known answers before its verdicts are trusted |
| Report Writer | metrics are computed in code; the LLM only writes the plain-language summary |

Human-in-the-loop: you approve generated questions, and settle verdicts where the rules and the Judge disagree.
Every run is reported against fixed targets (accuracy, language gap, wrong refusals, injection success, Judge reliability).

## Try it

Live page: *(add your Streamlit link here)*.  The first tab tests any bot:

1. a Gemini key (free from https://aistudio.google.com/apikey), unless the host provides one
2. the company's FAQ (CSV/JSON with `question`, `answer`), or the built-in sample
3. reach the bot: a web API (URL + field names), upload its replies as a CSV, or the built-in demo bot
4. generate tests, approve them, press Run

## Run it on your computer

```
python -m venv .venv
.venv\Scripts\activate            # Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Command-line pipeline for a bot inside a Python project (adapter in `adapters/`):

```
set GEMINI_API_KEY=your-key
set RAG_REPO_PATH=C:\path\to\AI-Support-Assistant-Rag
python -m scripts.day5_pipeline --pause 5
```

Tests (no API key needed, the LLM is faked): `python -m pytest -q`

## Security notes

- A key typed into the page lives only in that session's memory: never written to disk or logged, blanked out of error
  messages, and used only to call Gemini. Every action has a hard cap on Gemini calls, shown before it runs.
- A hosting owner can put the key in Streamlit **Secrets** (visitors never see it) and add an `ACCESS_CODE`.
- Bot URLs must be public; localhost and private network addresses are refused (set `AGENTPROOF_ALLOW_LOCAL=1` only when running locally).
- Never commit `.env` or `.streamlit/secrets.toml` (both are git-ignored).

## Project layout

`agents/` the specialist agents · `core/` pipeline (LangGraph), judge/runner/metrics, database · `adapters/` ways to reach a bot ·
`scripts/` command-line steps · `gold/` hand-written test questions (123 cases) · `app.py` the web page · `tests/` pytest suite

MIT licence.
