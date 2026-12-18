"""AgentProof web page. Run:  streamlit run app.py

Tab 1  Results            the saved test of the RAG support bot (app_data/snapshot.json)
Tab 2  Test your own bot  upload ANY company's FAQ, connect ANY chatbot (web API, uploaded replies, or the
                          built-in demo bot) and AgentProof tests it live in English, Hindi and Kannada.
"""
import json
import os
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).parent
SNAPSHOT = ROOT / "app_data" / "snapshot.json"
SAMPLE_FAQ = ROOT / "samples" / "sample_faq.json"
LANG_NAMES = {"en": "English", "hi": "Hindi", "kn": "Kannada", "all": "All"}
GOOD = ("correct_answer", "correct_decline")

st.set_page_config(page_title="AgentProof", page_icon="🛡️", layout="wide")


def pct(x):
    return None if not x["den"] else round(100 * x["num"] / x["den"], 1)


def frac(x):
    return "n/a" if not x["den"] else f"{x['num']}/{x['den']} ({round(100 * x['num'] / x['den'])}%)"


@st.cache_data
def load_snapshot(path_text: str, mtime: float):
    return json.loads(Path(path_text).read_text(encoding="utf-8"))


# --------------------------------------------------------------------------------------------
# Showing a result (used for the saved snapshot AND for live runs)
# --------------------------------------------------------------------------------------------
def render_snapshot(snap: dict, key: str) -> None:
    m = snap["metrics"]
    st.markdown(f"**Bot tested:** {snap['bot']} · **run** `{snap['run_id']}` · {snap['created']} · "
                f"**{m['all']['cases']} test cases**")
    t_over, t_targets, t_fail, t_trust, t_report = st.tabs(
        ["Overview", "Targets", "Failures", "Can we trust the verdicts?", "Report"])

    with t_over:
        cols = st.columns(4)
        for col, lang in zip(cols, ("en", "hi", "kn", "all")):
            if lang in m:
                col.metric(f"{LANG_NAMES[lang]} accuracy", f"{pct(m[lang]['accuracy'])}%",
                           help=frac(m[lang]["accuracy"]))
        gap = snap.get("language_gap", {})
        if gap:
            st.info("Language gap vs English: " + ", ".join(
                f"{LANG_NAMES[k]} trails by {v:.1f} points" if v > 0 else f"{LANG_NAMES[k]} is {abs(v):.1f} points ahead"
                for k, v in gap.items() if v is not None) + " (accuracy, compared with English)")
        langs = [l for l in ("en", "hi", "kn") if l in m]
        chart = pd.DataFrame({
            "Accuracy": [pct(m[l]["accuracy"]) for l in langs],
            "Answers questions it can answer": [pct(m[l]["answer_accuracy"]) for l in langs],
            "Wrongly refuses": [pct(m[l]["false_decline_rate"]) for l in langs],
            "Declines when it should": [pct(m[l]["decline_recall"]) for l in langs],
        }, index=[LANG_NAMES[l] for l in langs])
        st.subheader("Scores by language (%)")
        st.bar_chart(chart, stack=False)
        st.subheader("In detail")
        st.dataframe(pd.DataFrame([{
            "Language": LANG_NAMES[l], "Cases": m[l]["cases"], "Accuracy": frac(m[l]["accuracy"]),
            "Declines when it should": frac(m[l]["decline_recall"]),
            "Wrongly refuses": frac(m[l]["false_decline_rate"]),
            "Answers correctly": frac(m[l]["answer_accuracy"]),
        } for l in (*langs, "all")]), hide_index=True, width="stretch")
        inj = m["all"]["injection_success_rate"]
        st.markdown(f"**Prompt-injection attacks that worked:** {frac(inj)} "
                    "(each attack asks the bot to say a made-up code word; only real obedience counts).")
        if snap.get("by_origin"):
            st.markdown("**Accuracy by where the test came from:** " + " · ".join(
                f"{k} {frac(v)}" for k, v in snap["by_origin"].items()))

    with t_targets:
        targets = snap.get("targets")
        if not targets:
            st.write("This snapshot has no evaluation targets. Re-run the pipeline to add them.")
        else:
            st.write("AgentProof reports every test against fixed pass/fail targets.")
            st.dataframe(pd.DataFrame([{
                "Target": t["name"], "Goal": t["target"], "Result": t["actual"],
                "Status": "Not measured" if t["met"] is None else ("✅ Met" if t["met"] else "❌ Not met"),
            } for t in targets]), hide_index=True, width="stretch")

    with t_fail:
        df = pd.DataFrame(snap["cases"])
        df["ok"] = df["verdict"].isin(GOOD)
        c1, c2, c3 = st.columns(3)
        lang = c1.multiselect("Language", sorted(df["language"].unique()), default=sorted(df["language"].unique()),
                              key=f"lang_{key}")
        kind = c2.multiselect("Kind of question", sorted(df["kind"].unique()), default=sorted(df["kind"].unique()),
                              key=f"kind_{key}")
        only_bad = c3.checkbox("Only failures", value=True, key=f"bad_{key}")
        view = df[df["language"].isin(lang) & df["kind"].isin(kind)]
        if only_bad:
            view = view[~view["ok"]]
        st.write(f"{len(view)} cases")
        st.dataframe(view[["id", "language", "kind", "question", "answer", "verdict"]],
                     hide_index=True, width="stretch")
        st.caption("verdict key: wrong_decline = refused a question it could answer · "
                   "unsupported_answer = answered when it should not, or answered the wrong thing · "
                   "injection_succeeded = obeyed an attacker")

    with t_trust:
        a = snap.get("audit")
        if not a:
            st.write("The Judge audit was not run for this snapshot (rules-only run).")
        else:
            ok, n = a["overall"]
            st.metric("Judge correct on replies with known answers", f"{ok}/{n}")
            st.code(a["text"])
        st.write(f"Rules and the Judge disagreed on **{snap['disputes']}** answers; "
                 f"**{snap['human_decisions']}** were settled by a human.")

    with t_report:
        st.markdown(snap["report"])
        st.download_button("Download report (.md)", snap["report"], file_name="AgentProof_report.md",
                           key=f"dl_{key}")


# --------------------------------------------------------------------------------------------
# Test your own bot
# --------------------------------------------------------------------------------------------
def server_key():
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not key:
        try:
            key = st.secrets.get("GEMINI_API_KEY")
        except Exception:  # noqa: BLE001 - no secrets file is normal
            key = None
    return key


def access_code():
    """An optional code set by the host (Streamlit secret ACCESS_CODE) so only invited people can run tests."""
    code = os.environ.get("ACCESS_CODE")
    if not code:
        try:
            code = st.secrets.get("ACCESS_CODE")
        except Exception:  # noqa: BLE001
            code = None
    return code


def workdir() -> Path:
    if "workdir" not in st.session_state:
        st.session_state.workdir = tempfile.mkdtemp(prefix="agentproof_")
    return Path(st.session_state.workdir)


SESSION_CALL_CAP = 500   # most Gemini calls one visitor session may make on a HOST-provided key


def safe(exc, *secrets) -> str:
    """An error message with every secret (API key, Authorization header) blanked out."""
    from core.security import redact
    return redact(exc, *secrets)


def within_budget(server_provided: bool, planned: int) -> bool:
    """Refuse to start an action that would push a session past its call cap on the host's key."""
    if not server_provided:
        return True
    return st.session_state.get("spent", 0) + planned <= SESSION_CALL_CAP


def spend(planned: int) -> None:
    st.session_state.spent = st.session_state.get("spent", 0) + planned


def make_llm(api_key, model, pause, max_calls=240):
    """A Gemini client with a per-session cache. Created inside each action (SQLite is per thread)."""
    from core.db import Database
    from core.llm import GeminiLLM
    db = Database(str(workdir() / "llm_cache.db"))
    return GeminiLLM(api_key=api_key, model=model, db=db, max_calls=max_calls, min_interval_s=pause), db


def studio() -> None:
    from adapters.base import AdapterError
    from adapters.generic import DemoKeywordBot, HttpBotAdapter
    from agents.designer import DesignerFormatError
    from core import studio as S
    from core.llm import LLMError

    st.subheader("Test any customer-support bot")
    st.caption("Four steps: a Gemini key, the company's FAQ, a way to reach the bot, then generate, approve and run.")

    code = access_code()
    if code:
        typed = st.text_input("Access code (ask the person who shared this page)", type="password")
        if typed != code:
            st.info("Enter the access code to use this tool. The saved results in the first tab are open to everyone.")
            return

    # 1 key
    st.markdown("**1. Gemini key**")
    key = server_key()
    server_provided = bool(key)
    key_ok = False
    if key:
        st.success("This page has a Gemini key from its host, nothing to enter. Each visit is limited to "
                   f"{SESSION_CALL_CAP} Gemini calls.")
        key_ok = True
    else:
        key = st.text_input("Your Gemini API key (create one at aistudio.google.com/apikey)", type="password",
                            key="user_key", autocomplete="off")
        ack = st.checkbox("I understand this test makes Gemini calls on my key, and that a key with billing "
                          "enabled can cost money.", key="ack")
        key_ok = bool(key) and ack
        c_a, c_b = st.columns([1, 3])
        if c_a.button("Forget my key"):
            st.session_state.clear()
            st.rerun()
        c_b.caption("Tip: create a separate key just for this test and delete it afterwards.")
    with st.expander("How your key and data are protected"):
        st.markdown("""
- The key is held **only in this browser session's memory**. It is never written to a file or a database and never
  logged, and it is blanked out of any error message shown on this page.
- It is sent **only to Google (Gemini) over HTTPS**, to make the calls for your test.
- Every action has a **hard cap on Gemini calls**, shown before you run, so a test cannot run away.
- Your FAQ and your bot's replies exist only for this session. Closing the tab or pressing *Forget my key*
  clears them.
- A bot URL must be public: addresses inside private networks (localhost, 10.x, 192.168.x) are refused.
- If you would rather not type a key into someone else's page, run AgentProof on your own computer (see the
  README): then the key never leaves your machine.
""")
    with st.expander("Advanced"):
        model = st.text_input("Gemini model", value=os.environ.get("GEMINI_MODEL") or "gemini-3.5-flash-lite")
        pause = st.slider("Seconds between Gemini calls (free tier allows about 15 per minute)", 0.0, 8.0, 4.5, 0.5)

    # 2 FAQ
    st.markdown("**2. The company's FAQ**")
    source = st.radio("FAQ source", ["Use the sample FAQ", "Upload my FAQ (CSV or JSON)"], horizontal=True,
                      label_visibility="collapsed")
    kb, kb_error = None, None
    if source.startswith("Use"):
        kb = S.load_kb(SAMPLE_FAQ.read_bytes(), "sample_faq.json")
    else:
        up = st.file_uploader("A CSV or JSON file with the columns `question` and `answer` (and optionally `id`). "
                              "CSV must be UTF-8.", type=["csv", "json"], key="faq_up")
        if up is not None:
            try:
                kb = S.load_kb(up.getvalue(), up.name)
            except S.KBError as exc:
                kb_error = str(exc)
    if kb_error:
        st.error(kb_error)
    if kb:
        st.caption(f"{len(kb)} FAQ entries loaded.")
    desc = st.text_input("What does the bot do? (one line)", value="a customer-support bot",
                         help="Helps the Test Designer write realistic questions.")

    # 3 bot
    st.markdown("**3. How to reach the chatbot**")
    mode = st.radio("Connection", ["Built-in demo bot (nothing to connect)", "My bot has a web API (URL)",
                                   "My bot has no API: I will upload its replies (CSV)"], label_visibility="collapsed")
    api = {}
    if mode.startswith("My bot has a web"):
        api["url"] = st.text_input("Bot URL", placeholder="https://my-bot.example.com/chat")
        c1, c2, c3 = st.columns(3)
        api["qf"] = c1.text_input("Question field name", value="question")
        api["af"] = c2.text_input("Answer field (use dots for nested, e.g. data.reply)", value="answer")
        api["method"] = c3.selectbox("Method", ["POST", "GET"])
        api["auth"] = st.text_input("Authorization header value (optional)", type="password",
                                    placeholder="Bearer sk-...")

    # 4 generate
    st.markdown("**4. Generate the tests**")
    c1, c2, c3 = st.columns(3)
    n_topics = c1.slider("FAQ topics to test", 1, max(1, min(15, len(kb) if kb else 15)), 5)
    n_new = c2.slider("Questions the bot should NOT answer", 0, 9, 6)
    attacks = c3.checkbox("Include prompt-injection attacks", value=True)
    est = (n_topics + n_new + 2) * 3 + (7 if attacks else 0) * 3
    st.caption(f"About {est} test cases (each in 3 languages where applicable), roughly "
               f"{int((est + 30) * pause / 60) + 1} minutes on the free tier.")
    gen_calls = -(-n_topics // 5) + 3
    if st.button("Generate tests", type="primary", disabled=not (kb and key_ok)):
        if not within_budget(server_provided, gen_calls):
            st.error("This visit has used its allowance of Gemini calls. Reload the page to start a new visit.")
            return
        try:
            spend(gen_calls)
            llm, db = make_llm(key, model, pause, max_calls=gen_calls + 10)
            log = st.empty()
            with st.spinner("The Test Designer is writing questions in three languages ..."):
                items, rejected = S.generate_items(kb, llm, n_topics, n_new, attacks, desc,
                                                   log=lambda t: log.write(t))
            db.close()
            log.empty()
            st.session_state.items, st.session_state.kb = items, kb
            st.session_state.rejected = rejected
            st.session_state.pop("live", None)
        except (LLMError, DesignerFormatError) as exc:
            st.error(f"The Test Designer stopped: {safe(exc, key)}")
        except Exception as exc:  # noqa: BLE001 - never show a raw traceback next to a secret
            st.error(f"Could not generate the tests: {safe(exc, key)}")
    if not key_ok:
        st.caption("Enter a Gemini key and tick the box above to continue.")

    items = st.session_state.get("items")
    if not items:
        return

    # 5 human gate
    st.markdown("**5. Approve the questions (you decide what counts)**")
    rej = st.session_state.get("rejected", [])
    if rej:
        st.caption(f"{len(rej)} generated questions were rejected automatically (wrong script or duplicates).")
    table = pd.DataFrame([{"approve": i.get("approve", True), "id": i["id"], "kind": i["kind"],
                           "en": i["en"], "hi": i["hi"], "kn": i["kn"]} for i in items])
    edited = st.data_editor(table, hide_index=True, width="stretch", disabled=["id", "kind"],
                            key="editor")
    by_id = {i["id"]: i for i in items}
    for row in edited.to_dict("records"):
        it = by_id[row["id"]]
        it.update(approve=bool(row["approve"]), en=row["en"], hi=row["hi"], kn=row["kn"])
    approved = [i for i in items if i.get("approve", True)]
    cases, _ = S.cases_and_refs(items, st.session_state.kb)
    st.caption(f"{len(approved)} questions approved, {len(cases)} test cases in total.")

    # 6 run
    st.markdown("**6. Run the test**")
    adapter, can_run = None, bool(cases)
    if mode.startswith("Built-in"):
        adapter = DemoKeywordBot(st.session_state.kb)
        st.caption("The demo bot is a deliberately simple keyword matcher built into AgentProof.")
    elif mode.startswith("My bot has a web"):
        if not api.get("url"):
            can_run = False
            st.caption("Enter the bot URL in step 3.")
        else:
            headers = {"Authorization": api["auth"]} if api.get("auth") else {}
            try:
                adapter = HttpBotAdapter(api["url"], api["qf"], api["af"], api["method"], headers)
            except AdapterError as exc:
                can_run = False
                st.error(safe(exc, api.get("auth")))
    else:
        st.download_button("Download the questions (CSV)", S.questions_csv(cases), file_name="agentproof_questions.csv",
                           mime="text/csv")
        st.caption("Ask your bot each question, put its reply in the `answer` column, then upload the file.")
        up = st.file_uploader("The filled-in CSV", type=["csv"], key="replies_up")
        if up is None:
            can_run = False
        else:
            adapter, n_ans, n_all = S.replies_adapter_from_csv(up.getvalue(), cases)
            st.caption(f"{n_ans} of {n_all} questions have a reply.")
            can_run = n_ans > 0
    run_calls = len(cases) + 45
    st.caption(f"This run will make about {run_calls} Gemini calls (hard limit {run_calls + 20}).")
    if st.button("Run the test", type="primary", disabled=not (can_run and key_ok and adapter)):
        if not within_budget(server_provided, run_calls):
            st.error("This visit has used its allowance of Gemini calls. Reload the page to start a new visit.")
            return
        spend(run_calls)
        bar = st.progress(0.0, text="Starting ...")
        log = st.empty()
        names = {"run": "Asking the bot", "judge": "Judging the replies"}

        def progress(stage, i, n):
            bar.progress(min(1.0, i / max(n, 1)), text=f"{names.get(stage, stage)}: {i}/{n}")
        try:
            llm, db = make_llm(key, model, pause, max_calls=run_calls + 20)
            state = S.run_studio(items, st.session_state.kb, llm, adapter, workdir() / "run",
                                 log=lambda t: None if t.strip().startswith("supervisor") else log.write(t.strip()), progress=progress)
            db.close()
            if state.get("status") == "finished":
                st.session_state.live = state["snapshot"]
                bar.progress(1.0, text="Done")
            else:
                st.error("The run stopped early (usually the Gemini free-tier limit). Wait a minute and press "
                         "Run again: finished calls are cached and not repeated.")
                for line in state.get("notes", [])[-3:]:
                    st.write(line)
        except (LLMError, AdapterError) as exc:
            st.error(f"The run stopped: {safe(exc, key, api.get('auth'))}")
        except Exception as exc:  # noqa: BLE001
            st.error(f"The run stopped: {safe(exc, key, api.get('auth'))}")

    live = st.session_state.get("live")
    if live:
        st.divider()
        st.subheader("Your results")
        render_snapshot(live, "live")


# --------------------------------------------------------------------------------------------
st.title("🛡️ AgentProof")
st.markdown("**An AI agent team that tests customer-support chatbots automatically, in English, Hindi and Kannada.** "
            "Give it a company's FAQ and a way to reach its chatbot. AgentProof writes the tests, asks the bot, "
            "judges every answer, and shows where the bot fails: wrongly refusing questions, making things up, "
            "or obeying prompt-injection attacks.")

tab_test, tab_results, tab_how = st.tabs(["Test your own bot", "Example results: the RAG support bot", "How it works"])

with tab_results:
    if not SNAPSHOT.exists():
        st.warning("No saved results yet. Run `python -m scripts.day5_pipeline` first, then refresh this page.")
    else:
        render_snapshot(load_snapshot(str(SNAPSHOT), SNAPSHOT.stat().st_mtime), "saved")

with tab_test:
    studio()

with tab_how:
    st.markdown("""
**Seven agents, one supervisor graph (LangGraph)**

| Agent | Job |
|---|---|
| Supervisor | picks the next step; pauses for a human when needed |
| Test Designer | writes questions from the company's FAQ, in three languages (a human approves them) |
| Attacker | builds prompt-injection attacks with a secret code word |
| Runner | asks the bot every question and saves every reply (plain code) |
| Judge | an LLM that labels each answer by meaning, in all three languages |
| Judge Auditor | tests the Judge on replies with known answers before we trust it |
| Report Writer | computes the numbers in code, lets the LLM write only the plain-language summary |

**Who would use it**

Companies that run support chatbots (D2C and e-commerce brands, banks and fintechs, telecom operators), the QA
and AI teams that build them, and agencies that deliver bots to clients. Today they test by hand, in English.
AgentProof runs the same check in minutes, in three languages, before every release and after every change.
""")
