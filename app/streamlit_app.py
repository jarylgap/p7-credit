"""Loan Officer Copilot: Streamlit front end (spec: app/agents.md).

Tab 1 (Officer view) runs the agent graph (app/agents/graph.py) on one application and shows the
step log, the letter, the Compliance verdict and the Approve / Override step. Tab 2 (Results) shows
the audited tables and figures in report/ and figures/.

Rules kept here:
- Rule 4: nothing is trained or fitted here. The app loads files and calls the graph.
- Rule 5: every number on screen comes from a tool result (the step log, officer_view) or from an
  audited report file. The raw state is never shown; the officer's request and the asks parsed from
  it are never shown (the request appears in the log only masked, and is dropped from the stored result).
- Rule 6: the key is read by app/agents/graph.py (environment, .env or st.secrets). It is never shown
  or logged here; the app only asks whether one exists.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from app import tools as T  # noqa: E402
from app.agents import graph as G  # noqa: E402
from app.agents import templates as TP  # noqa: E402

REPORT, FIGURES = ROOT / "report", ROOT / "figures"
HIDDEN_INPUT_KEYS = {"request", "asks"}  # the officer's request and the asks parsed from it: never shown
MODES = ["Pick a validation client", "Type an application", "Question only (no application)"]
DEFAULTS = {"LIMIT_BAL": "50000", **{c: "0" for c in T.PAYC}, **{c: "20000" for c in T.BILLC},
            **{c: "2000" for c in T.PAYAC}}
STATUS_TEXT = {"awaiting_officer": "waiting for your decision", "needs_manual_review": "needs manual review, waiting for your decision",
               "final": "decided", "invalid": "the application has problems; the case stopped",
               "off_topic": "off topic", "results": "see the Results tab"}

st.set_page_config(page_title="Loan Officer Copilot", layout="centered")


# ====================================================================== helpers
def esc(text) -> str:
    """Escape '$' so text is not rendered as LaTeX."""
    return str(text).replace("$", "\\$")


def clean(obj, drop=()):
    """Display copy of a log block: officer request and asks dropped, protected words masked."""
    if isinstance(obj, dict):
        return {k: clean(v, drop) for k, v in obj.items() if k not in drop}
    if isinstance(obj, (list, tuple)):
        return [clean(v, drop) for v in obj]
    if isinstance(obj, str):
        return "".join("[protected]" if T._word_banned(t) else t for t in _split_words(obj))
    return obj


def _split_words(s: str):
    import re
    return [t for t in re.split(r"([A-Za-z_]+)", s) if t != ""]


@st.cache_resource(show_spinner="Loading the frozen model...")
def load_once() -> dict:
    """Load the frozen model, the checked scorecard file and the client list once. Never trains."""
    T.load_bundle()
    T.pay_ratio_cap()
    return {"clients": T.list_validation_clients()}


@st.cache_data(show_spinner=False)
def read_csv(name: str) -> pd.DataFrame:
    return pd.read_csv(REPORT / name)


def mode_banner() -> bool:
    demo = G.get_api_key() is None
    if demo:
        st.warning("DEMO MODE: no API key was found. " + TP.DEMO_NOTE.replace("Demo mode: no API key found. ", "") +
                   " Every number still comes from Python tools.")
    else:
        st.success(TP.LLM_NOTE)
    return demo


# ====================================================================== officer view
def show_step_log(log: list) -> None:
    st.subheader("Step log")
    st.caption("Each step: agent, tool, inputs, outputs, verdict and time.")
    for e in log:
        label = f"{e['step']}. {e['agent']} | {e['tool'] or 'no tool'} | {clean(e['verdict'])[:90]}"
        with st.expander(label, expanded=False):
            st.markdown(f"**Agent:** {e['agent']}  \n**Tool:** {e['tool'] or 'none'}  \n"
                        f"**Verdict:** {esc(clean(e['verdict']))}  \n**Time:** {e['time']}")
            st.caption("Inputs")
            st.json(clean(e["inputs"], HIDDEN_INPUT_KEYS), expanded=False)
            st.caption("Outputs")
            st.json(clean(e["outputs"], HIDDEN_INPUT_KEYS), expanded=False)


def show_group_gap(gg: dict) -> None:
    rows = [{"group_var": r["group_var"], "group": r["group"], "n": r["display"]["n"],
             "small_n_flag": "small n (under 300)" if r["small_n_flag"] else "",
             "reference_n300": r["reference_group_n300"],
             "approval_gap_vs_best_n300": r["display"]["approval_gap_vs_best_n300"],
             "eo_gap_vs_best_n300": r["display"]["eo_gap_vs_best_n300"],
             "approval_rate": r["display"]["approval_rate"],
             "approval_gap_vs_best": r["display"]["approval_gap_vs_best"],
             "eo_gap_vs_best": r["display"]["eo_gap_vs_best"]} for r in gg["rows"]]
    with st.expander("Group gaps (officer context only; never in the letter)", expanded=False):
        st.caption(f"Source: {gg['source']}. {gg['note']} Columns with n>=300 references come first; "
                   "rows with fewer than 300 clients are flagged.")
        st.dataframe(pd.DataFrame(rows), hide_index=True)


def show_case(res: dict, final: dict | None) -> None:
    view = res.get("officer_view")
    st.markdown(f"**Case status:** {STATUS_TEXT.get(res['status'] if not final else 'final', res['status'])}")
    if res["status"] in ("invalid", "off_topic", "results"):
        st.info(esc(res.get("message", "")))
        show_step_log((final or res)["log"])
        return
    sc = res["scoring"]
    pred, score = sc["predict"], sc["score"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Model decision", pred["decision"])
    c2.metric("Calibrated PD (information)", pred["display"]["pd"])
    c3.metric("Points (information)", score["display"].get("score", "not defined"))
    st.caption("The decision follows the raw score rule; the PD and the points are information only.")

    st.subheader("Draft letter")
    st.text(res["draft"]["text"])

    st.subheader("Compliance verdict")
    comp = res["compliance"]
    (st.success if comp["passed"] else st.error)(esc(clean(comp["verdict"])))
    if res["status"] == "needs_manual_review":
        st.warning(TP.MANUAL_REVIEW)
    for v in res.get("vetoes", []):
        with st.expander(f"Veto in round {v['round']}: {', '.join(v['codes'])}", expanded=False):
            st.write(esc(clean(v["verdict"])))
            st.caption("Vetoed draft (never sent)")
            st.text(v["vetoed_text"])

    st.subheader("Officer notes")
    for w in view["warnings"]:
        st.warning(esc(w))
    if view["plateau_note"]:
        st.info(esc(view["plateau_note"]))
    if view["pd_note"]:
        st.info(esc(view["pd_note"]))
    st.caption(view["mode_note"])
    show_group_gap(view["group_gap"])

    st.subheader("Human approval")
    if final:
        f = final["final"]
        st.success(f"Recorded: {f['action']}. Model decision: {f['model_decision']}. Final decision: {f['final_decision']}.")
        if f["comment"]:
            st.caption("Officer comment recorded.")
        st.caption("Final letter")
        st.text(f["letter"])
    else:
        st.write("The letter is not final until you press a button.")
        if st.button("Approve", key="approve_btn"):
            st.session_state["final"] = G.officer_decision(res, "approve")
            st.rerun()
        comment = st.text_area("Override comment (required)", key="override_comment",
                               help="Do not name sex, age, education or marital status.")
        if st.button("Override", key="override_btn"):
            try:
                st.session_state["final"] = G.officer_decision(res, "override", comment)
                st.rerun()
            except ValueError as e:  # the only place a matched word may be shown
                st.error(str(e))
    show_step_log((final or res)["log"])


def officer_tab() -> None:
    info = load_once()
    mode = st.radio("Input", MODES, key="input_mode")
    client_id, fields = None, None
    if mode == MODES[0]:
        client_id = st.selectbox("Validation client ID", info["clients"], key="client_id")
    elif mode == MODES[1]:
        st.caption("Raw application fields. Empty or invalid fields are reported, never guessed.")
        fields = {}
        for k in T.RAW_FIELDS:
            fields[k] = st.text_input(k, value=DEFAULTS[k], key=f"f_{k}")
    request = st.text_area("Officer request (optional)", key="request_text")
    if st.button("Run", type="primary", key="run_btn"):
        res = G.run_case(request, fields=fields, client_id=client_id, llm="auto")
        for k in HIDDEN_INPUT_KEYS:  # the request is kept out of the stored result (the log holds it masked)
            res.pop(k, None)
        st.session_state["result"] = res
        st.session_state.pop("final", None)
    res = st.session_state.get("result")
    if res:
        show_case(res, st.session_state.get("final"))


# ====================================================================== results tab
def results_tab() -> None:
    st.caption("Only audited files in report/ and figures/ are shown. Test-set numbers were produced once, in G4.")

    def table(title: str, name: str, note: str = "", order=None) -> None:
        st.subheader(title)
        path = REPORT / name
        if not path.exists():
            st.error(f"Missing file report/{name}; it is needed for this table.")
            return
        df = read_csv(name)
        df = order(df) if order else df
        st.caption(f"Source: report/{name}. {note}".strip())
        st.dataframe(df, hide_index=True)

    def baseline_first(df):
        return df.assign(_b=~df["model"].str.contains("baseline")).sort_values("_b", kind="stable").drop(columns="_b")

    def n300_first(df):
        lead = ["split", "model", "version", "group_var", "group", "n", "small_n_flag"]
        n300 = [c for c in df.columns if c.endswith("_n300")]
        return df[lead + n300 + [c for c in df.columns if c not in lead + n300]]

    table("Test results (scorecard baseline first)", "results_test.csv", "Baseline first.", baseline_first)
    table("Fairness table", "fairness_table.csv",
          "Columns with n>=300 references first; small_n_flag marks groups under 300 clients. No gap has a confidence interval.",
          n300_first)
    table("Expected loss", "expected_loss.csv", "Cost: missed default 5 : rejected good client 1.")
    table("Example decisions", "example_decisions.csv")
    table("Cautions for reading the results", "g4_report_cautions.csv")
    for fname, title in [("calibration_plot.png", "Calibration plot"), ("shap_global_importance.png", "SHAP global importance")]:
        st.subheader(title)
        if (FIGURES / fname).exists():
            st.image(str(FIGURES / fname), caption=f"figures/{fname}")
        else:
            st.error(f"Missing file figures/{fname}.")


# ====================================================================== page
st.title("Loan Officer Copilot")
mode_banner()
tab_officer, tab_results = st.tabs(["Officer view", "Results"])
with tab_officer:
    officer_tab()
with tab_results:
    results_tab()
