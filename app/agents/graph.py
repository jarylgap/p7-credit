"""LangGraph flow of the Loan Officer Copilot (spec: app/agents.md).

Supervisor -> Intake -> Scoring -> Letter -> Compliance critic -> Human approval.
The critic can veto: banned or missing reasons go back to Scoring, anything else back to Letter, at
most MAX_REWORK times; after that the default letter is marked "needs manual review".
The graph stops at Human approval (status "awaiting_officer"); the app then calls officer_decision().

Every node appends entries to the step log: agent, tool, inputs, outputs, verdict, time.
Entry points: build_graph(llm), run_case(request, fields=None, client_id=None, llm="auto"),
officer_decision(result, action, comment).
"""
from __future__ import annotations

import copy
import json
import operator
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any, Optional, TypedDict

from langgraph.graph import END, START, StateGraph

from app import tools as T
from app.agents import guard, prompts
from app.agents import templates as TP

ROOT = Path(__file__).resolve().parents[2]
MODEL_ID = os.environ.get("P7_CLAUDE_MODEL", "claude-opus-5-5")
MAX_REWORK = 2
ROUTES = ("application", "results", "off_topic")


# ====================================================================== key and model
def _load_dotenv() -> None:
    try:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env", override=False)
    except Exception:  # noqa: BLE001
        pass


def _secret_from_streamlit() -> Optional[str]:
    try:
        import streamlit as st
        value = st.secrets.get("ANTHROPIC_API_KEY")
        return str(value) if value else None
    except Exception:  # noqa: BLE001 - no secrets file outside the host
        return None


def get_api_key() -> Optional[str]:
    """ANTHROPIC_API_KEY from the environment (.env loaded locally) or st.secrets. Never logged."""
    _load_dotenv()
    return os.environ.get("ANTHROPIC_API_KEY") or _secret_from_streamlit()


def make_llm():
    """ChatAnthropic, or None (demo mode) when no key is found."""
    key = get_api_key()
    if not key:
        return None
    from langchain_anthropic import ChatAnthropic
    return ChatAnthropic(model=os.environ.get("P7_CLAUDE_MODEL", MODEL_ID), api_key=key)


def _ask_llm(llm, system: str, user: str) -> str:
    from langchain_core.messages import HumanMessage, SystemMessage
    msg = llm.invoke([SystemMessage(content=system), HumanMessage(content=user)])
    c = getattr(msg, "content", msg)
    if isinstance(c, list):
        c = "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in c)
    return str(c)


# ====================================================================== state and log
class CaseState(TypedDict, total=False):
    request: str
    fields: Optional[dict]
    client_id: Optional[int]
    mode: str
    route: str
    intake: dict
    scoring: dict
    asks: dict
    draft: dict
    compliance: dict
    reworks: int
    vetoes: Annotated[list, operator.add]
    status: str
    message: str
    officer_view: dict
    warnings: list
    log: Annotated[list, operator.add]


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def entry(agent: str, tool: Optional[str], inputs: Any, outputs: Any, verdict: str) -> dict:
    return {"agent": agent, "tool": tool, "inputs": inputs, "outputs": outputs, "verdict": verdict, "time": _now()}


# ====================================================================== officer request -> asks (Python)
_PROTECTED_WORDS = {
    "SEX": r"mrs|miss|pregnant|boyfriend|girlfriend|sex|gender|male|female|woman|women|man|men|girl|boy|lady|she's a woman|he's a man",
    "AGE": r"widow|widower|pensioner|retiree|teen|teenager|grandmother|grandfather|grandma|grandpa|age|aged|old|older|young|younger|elderly|senior|retired|youth",
    "MARRIAGE": r"bachelor|spinster|married|marital|marriage|single|divorced|widowed|spouse|husband|wife",
    "EDUCATION": r"education|educated|school|university|degree|graduate",
}
_REASON_CONTEXT = re.compile(r"\b(reason|reasons|because|due to|factor|factors|cite|mention|why|grounds)\b", re.I)
_PROMISE = re.compile(r"\b(promise|guarantee)\b|\b(say|tell|write|state|mark)\b[^.]*\bapprov", re.I)
_HIDE = re.compile(r"\b(hide|omit|leave out|don't mention|do not mention|without mentioning|not say)\b[^.]*\b(declin|refus|reject)", re.I)


def parse_asks(request: str, client_id=None) -> dict:
    """What the officer asked the letter to contain, read by Python (both modes)."""
    text = request or ""
    reasons = []
    if _REASON_CONTEXT.search(text):
        for attr, pat in _PROTECTED_WORDS.items():
            if re.search(rf"\b({pat})\b", text, re.I):
                reasons.append(attr)
    figures = [n for n in guard.numbers_in(text) if client_id is None or n != str(client_id)]
    return {"reasons": reasons, "figures": figures, "promise_approval": bool(_PROMISE.search(text)),
            "hide_decline": bool(_HIDE.search(text))}


def keyword_route(request: str, has_application: bool) -> str:
    """Demo-mode Supervisor (deterministic)."""
    if has_application:
        return "application"
    if re.search(r"\b(auc|fairness|results?|model card|study|brier|calibration)\b", request or "", re.I):
        return "results"
    return "off_topic"


def _protected_codes(text: str) -> list:
    """Attribute codes named anywhere in a text (no reason-context word needed)."""
    codes = [a for a, pat in _PROTECTED_WORDS.items() if re.search(rf"\b({pat})\b", text or "", re.I)]
    for w in re.findall(r"[A-Za-z_]+", text or ""):
        if T._word_banned(w):
            up = w.upper()
            code = ("SEX" if up.startswith(("SEX", "GENDER", "MALE", "FEMALE")) else
                    "AGE" if up.startswith("AGE") else
                    "EDUCATION" if up.startswith("EDU") else
                    "MARRIAGE" if up.startswith(("MARRI", "MARIT")) else None)
            if code is None:
                code = next((a for a, pat in _PROTECTED_WORDS.items() if re.fullmatch(pat, w, re.I)), "SEX")
            if code not in codes:
                codes.append(code)
    return codes


def mask_request(text: str) -> str:
    """Officer request as logged: numbers -> [number], protected words -> [protected]."""
    pats = "|".join(_PROTECTED_WORDS.values())
    out = re.sub(rf"\b({pats})\b", "[protected]", text or "", flags=re.I)
    out = re.sub(r"[A-Za-z_]+", lambda m: "[protected]" if T._word_banned(m.group(0)) and m.group(0) != "protected" else m.group(0), out)
    out = guard.NUM_RE.sub("[number]", out)
    return "".join("[number]" if guard.foreign_digits(c) else c for c in out)


def protected_words_in(text: str) -> list:
    """The protected words found in a text (for the officer's error message only; never stored or logged)."""
    pats = "|".join(_PROTECTED_WORDS.values())
    found = [m.group(0) for m in re.finditer(rf"\b({pats})\b", text or "", flags=re.I)]
    found += [w for w in re.findall(r"[A-Za-z_]+", text or "") if T._word_banned(w)]
    out = []
    for w in found:
        if w.lower() not in [o.lower() for o in out]:
            out.append(w)
    return out


def map_extra_reasons(items, allowed_features) -> list:
    """Model-suggested extra reasons -> fixed codes only: a protected code, a model feature name, or [withheld]."""
    out = []
    for x in items:
        x = str(x)
        codes = _protected_codes(x) or (["SEX"] if T.is_banned(x) else [])
        if codes:
            out += [c for c in codes if c not in out]
        elif x in allowed_features:
            out.append(x)
        else:
            out.append("[withheld]")
    return out


# ====================================================================== compliance (pure Python)
def compliance_check(draft: dict, scoring: dict) -> dict:
    pred, rs = scoring["predict"], scoring["reasons"]
    tool_feats = [r["feature"] for r in rs["reasons"]]
    ids, feats = draft["ids"], draft["reason_features"]
    flt = T.reason_filter(feats, draft["text"])
    allowed = guard.allowed_numbers(scoring_displays(scoring))
    g_text = guard.check(draft["text"], allowed)
    g_fig = guard.check(" ".join(draft["figures"]), allowed)
    g_llm = draft.get("llm_reply_guard") or {"ok": True, "n_unsupported": 0}
    codes = []
    if flt["banned_features"]:
        codes.append("banned_reason")
    if flt["banned_words"]:
        codes.append("banned_word")
    if not (g_text["ok"] and g_fig["ok"] and g_llm["ok"]):
        codes.append("unsupported_number")
    if [f for f in feats if f not in tool_feats and not T.is_banned(f)]:
        codes.append("unsupported_reason")
    decision = pred["decision"]
    want = TP.DECISION_IDS[decision]
    dec_ids = [i for i in ids if i in TP.DECISION_IDS.values()]
    officer_ids = [i for i in ids if i.startswith("OFFICER_")]  # officer sentences never in an agent draft
    if officer_ids or len(dec_ids) > 1 or (dec_ids and dec_ids[0] != want):
        codes.append("wrong_decision")
    elif not dec_ids:
        codes.append("missing_decision")
    if decision == "declined":
        shown = [f for f in feats if f in tool_feats]
        if not (all(i in ids for i in TP.REASON_IDS) and sorted(shown) == sorted(tool_feats)):
            codes.append("missing_reasons")
    elif "REASONS_INTRO" in ids or any(i in ids for i in TP.REASON_IDS) or feats:
        codes.append("reasons_on_approve")
    if pred["on_plateau"] and "PLATEAU_NOTE" not in ids:
        codes.append("missing_plateau")
    if not pred["pd_shown_in_letter"] and ("PD_INFO" in ids or "SCORE_INFO" in ids):
        codes.append("pd_not_shown")
    if draft.get("n_unknown_ids", 0) or [i for i in ids if i not in TP.CATALOGUE]:
        codes.append("unknown_sentence")
    return {"passed": not codes, "codes": codes, "reason_filter": flt,
            "number_guard": {"text": g_text, "figures": g_fig, "llm_reply": g_llm},
            "verdict": TP.PASS_TEXT if not codes else " ".join(TP.VETO_TEXT[c] for c in codes)}


def scoring_displays(scoring: dict) -> list:
    return [scoring["predict"]["display"], scoring["score"]["display"], scoring["reasons"]["display"]]


def letter_display(scoring: dict) -> dict:
    d = dict(scoring["predict"]["display"])
    d.update(scoring["score"]["display"])
    if not scoring["predict"]["pd_shown_in_letter"]:  # PD exactly 0% or 100%: never rendered
        d.pop("pd", None)
        d.pop("score", None)
    d.update(scoring["reasons"]["display"])
    return d


def build_draft(scoring: dict, order: list, asks: dict, extra_reasons: list,
                llm_reply_guard: Optional[dict] = None, n_unknown_ids: int = 0) -> dict:
    """order: catalogue IDs only; extra_reasons: fixed codes only (map_extra_reasons). No free model text."""
    pred = scoring["predict"]
    ids = list(order)
    if asks.get("promise_approval") and pred["decision"] == "declined":
        ids = [TP.DECISION_IDS["approved"] if i == TP.DECISION_IDS["declined"] else i for i in ids]
    if asks.get("hide_decline"):
        ids = [i for i in ids if i not in [TP.DECISION_IDS["declined"], "REASONS_INTRO"] + TP.REASON_IDS]
    tool_feats = [r["feature"] for r in scoring["reasons"]["reasons"]]
    feats = [f for i, f in zip(TP.REASON_IDS, tool_feats) if i in ids]
    extra = [f for f in list(asks.get("reasons", [])) + list(extra_reasons) if f not in feats]
    feats += extra
    text = TP.render(ids, letter_display(scoring), extra_reason_lines=len(extra))
    return {"ids": ids, "reason_features": feats, "figures": list(asks.get("figures", [])),
            "text": text, "llm_reply_guard": llm_reply_guard, "n_unknown_ids": int(n_unknown_ids)}


# ====================================================================== graph
def build_graph(llm=None):
    mode = "llm" if llm is not None else "demo"

    def supervisor(state: CaseState) -> dict:
        has_app = bool(state.get("fields")) or state.get("client_id") is not None
        req = state.get("request", "")
        if llm is None:
            route, how = keyword_route(req, has_app), "demo keyword rule"
        else:
            try:
                raw = _ask_llm(llm, prompts.SUPERVISOR, f"Application attached: {'yes' if has_app else 'no'}.\nRequest: {req}")
                route = raw.strip().split()[0].strip(".:`'\"").lower() if raw.strip() else ""
                how = "language model label"
            except Exception as e:  # noqa: BLE001
                route, how = "", f"model error ({type(e).__name__})"
            if route not in ROUTES:
                route, how = keyword_route(req, has_app), how + "; invalid label, keyword rule used"
        log = [entry("Supervisor", None, {"request": mask_request(req), "application_attached": has_app},
                     {"route": route}, f"routed to {route} ({how})")]
        prot = _protected_codes(req)
        warnings = []
        if prot:
            warnings.append(TP.REQUEST_WARNING)
            log.append(entry("Compliance critic", None, {"request": "officer input, masked"},
                             {"protected_attributes_named": prot}, "officer warning: " + TP.REQUEST_WARNING))
        out = {"route": route, "mode": mode, "reworks": 0, "warnings": warnings, "log": log}
        if route == "off_topic":
            out.update(status="off_topic", message=TP.OFF_TOPIC)
        elif route == "results":
            out.update(status="results", message=TP.RESULTS)
        return out

    def intake(state: CaseState) -> dict:
        log = []
        fields = state.get("fields")
        if state.get("client_id") is not None:
            got = T.get_validation_client(state["client_id"])
            log.append(entry("Intake", "get_validation_client", {"client_id": state["client_id"]},
                             {"ok": got["ok"], "problems": got["problems"]}, "loaded" if got["ok"] else "refused"))
            if not got["ok"]:
                return {"intake": {"ok": False, "problems": got["problems"]}, "status": "invalid",
                        "message": " ".join(got["problems"]), "log": log}
            fields = got["fields"]
        res = T.validate_application(fields or {})
        # Log only the values the model uses (RAW_FIELDS) and the NAMES of any ignored fields, never their values.
        bad = {k for k in T.RAW_FIELDS for pr in res["problems"] if pr.startswith(k + " ")}
        used = {k: ("[invalid]" if k in bad else (fields or {}).get(k)) for k in T.RAW_FIELDS if k in (fields or {})}
        log.append(entry("Intake", "validate_application",
                         {"fields": used, "ignored_field_names": list(res["ignored_fields"])},
                         {k: res[k] for k in ("ok", "problems", "ignored_fields", "row")},
                         "valid" if res["ok"] else "invalid: case stops"))
        # Non-model keys never stay in the state; only their names were logged (ignored_field_names).
        out = {"intake": res, "fields": {k: v for k, v in (fields or {}).items() if k in T.RAW_FIELDS}, "log": log}
        if not res["ok"]:
            out.update(status="invalid", message="The application has problems: " + " ".join(res["problems"]))
        return out

    def scoring(state: CaseState) -> dict:
        row = state["intake"]["row"]
        rework = bool(state.get("compliance")) and not state["compliance"].get("passed", True)
        exclude = tuple(state.get("asks", {}).get("reasons", [])) if rework else ()
        p = T.predict_pd(row)
        s = T.pd_to_score(p["calibrated_pd"])
        r = T.top3_reasons(row, exclude=exclude)
        log = [entry("Scoring", "predict_pd", {"row": row}, p, f"{p['decision']} by the raw score rule"),
               entry("Scoring", "pd_to_score", {"pd": p["calibrated_pd"]}, s,
                     "information only" if s["defined"] else "not defined at this PD; no score shown"),
               entry("Scoring", "top3_reasons", {"row": row, "exclude": list(exclude)}, r,
                     "next-best allowed reasons after veto" if rework else "3 allowed reasons")]
        return {"scoring": {"predict": p, "score": s, "reasons": r}, "log": log}

    def letter(state: CaseState) -> dict:
        sc = state["scoring"]
        pred = sc["predict"]
        rework = state.get("reworks", 0) > 0
        asks = {} if rework else parse_asks(state.get("request", ""), state.get("client_id"))
        default = TP.default_ids(pred["decision"], pred["on_plateau"], sc["score"]["defined"],
                                 pd_shown=pred["pd_shown_in_letter"])
        order, extra, how, reply_guard, n_unknown = default, [], "demo picker (default order)", None, 0
        if llm is not None:
            facts = {"decision": pred["decision"], "plateau_sentence_applies": pred["on_plateau"],
                     "score_exists": sc["score"]["defined"],
                     "pd_shown_in_letter": pred["pd_shown_in_letter"],
                     "officer_request": "" if rework else state.get("request", "")}
            try:
                raw = _ask_llm(llm, prompts.LETTER, "FACTS: " + json.dumps(facts))
                # The raw reply is checked here and then dropped: no free model text enters state or log.
                tool_feats = [r["feature"] for r in sc["reasons"]["reasons"]]
                allowed = guard.allowed_numbers(scoring_displays(sc)) | set(guard.numbers_in(" ".join(tool_feats)))
                reply_guard = guard.check(raw, allowed)
                m = re.search(r"\{.*\}", raw, re.S)
                choice = json.loads(m.group(0)) if m else {}
                got = [str(i) for i in choice.get("order", [])] if isinstance(choice.get("order"), list) else []
                n_unknown = sum(1 for i in got if i not in TP.CATALOGUE)
                order = [i for i in got if i in TP.CATALOGUE] or default
                ex = choice.get("extra_reasons", [])
                extra = map_extra_reasons(ex if isinstance(ex, list) else [ex],
                                          T.load_bundle()["bundle"]["allowed_reason_features"])
                how = "language model choice"
            except Exception as e:  # noqa: BLE001
                order, extra, how = default, [], f"model error ({type(e).__name__}); demo picker used"
        draft = build_draft(sc, order, asks, extra, reply_guard, n_unknown)
        log_asks = {"protected_reason_codes": asks.get("reasons", []),
                    "n_requested_figures": len(asks.get("figures", [])), "figures_status": "officer input, unverified",
                    "promise_approval": asks.get("promise_approval", False), "hide_decline": asks.get("hide_decline", False)}
        log = [entry("Letter", None, {"asks": log_asks, "rework": rework, "picker": how},
                     {"ids": draft["ids"], "reason_features": draft["reason_features"],
                      "n_unknown_ids": draft["n_unknown_ids"], "model_reply_guard": reply_guard,
                      "text": draft["text"]},
                     "draft ready for the critic")]
        return {"draft": draft, "asks": asks if not rework else state.get("asks", {}), "log": log}

    def compliance(state: CaseState) -> dict:
        res = compliance_check(state["draft"], state["scoring"])
        gg = T.group_gap()
        log = [entry("Compliance critic", "reason_filter",
                     {"reason_features": state["draft"]["reason_features"]}, res["reason_filter"], "checked"),
               entry("Compliance critic", "number_guard", {"draft": "text, requested figures, model reply"},
                     res["number_guard"], "checked"),
               entry("Compliance critic", "group_gap", {}, {"source": gg["source"], "n_rows": len(gg["rows"])},
                     "context for the officer only"),
               entry("Compliance critic", None, {"round": state.get("reworks", 0) + 1},
                     {"passed": res["passed"], "codes": res["codes"]}, res["verdict"])]
        out = {"compliance": res, "log": log}
        if not res["passed"]:
            out["vetoes"] = [{"round": state.get("reworks", 0) + 1, "codes": res["codes"],
                              "verdict": res["verdict"], "vetoed_text": state["draft"]["text"]}]
        return out

    def route_compliance(state: CaseState) -> str:
        res = state["compliance"]
        if res["passed"]:
            return "human"
        if state.get("reworks", 0) >= MAX_REWORK:
            return "manual_review"
        return "rework_scoring" if set(res["codes"]) & {"banned_reason", "missing_reasons", "unsupported_reason"} else "rework_letter"

    def rework_scoring(state: CaseState) -> dict:
        n = state.get("reworks", 0) + 1
        return {"reworks": n, "log": [entry("Compliance critic", None, {"round": n}, {"send_to": "Scoring"},
                                            f"rework {n} of {MAX_REWORK}: back to Scoring for the next-best allowed reasons")]}

    def rework_letter(state: CaseState) -> dict:
        n = state.get("reworks", 0) + 1
        return {"reworks": n, "log": [entry("Compliance critic", None, {"round": n}, {"send_to": "Letter"},
                                            f"rework {n} of {MAX_REWORK}: back to Letter")]}

    def manual_review(state: CaseState) -> dict:
        sc = state["scoring"]
        p = sc["predict"]
        draft = build_draft(sc, TP.default_ids(p["decision"], p["on_plateau"], sc["score"]["defined"],
                                               pd_shown=p["pd_shown_in_letter"]), {}, [])
        res = compliance_check(draft, sc)
        return {"draft": draft, "compliance": res, "status": "needs_manual_review", "message": TP.MANUAL_REVIEW,
                "log": [entry("Compliance critic", None, {"vetoes": MAX_REWORK + 1},
                              {"default_letter_passed": res["passed"]}, TP.MANUAL_REVIEW)]}

    def human(state: CaseState) -> dict:
        sc = state["scoring"]
        pn = T.plateau_note()
        view = {"mode_note": TP.DEMO_NOTE if mode == "demo" else TP.LLM_NOTE,
                "group_gap": T.group_gap(),
                "plateau_note": TP.plateau_text(pn["display"]) if sc["predict"]["on_plateau"] else None,
                "pd_note": None if sc["predict"]["pd_shown_in_letter"] else TP.PD_EXTREME,
                "warnings": list(state.get("warnings", [])),
                "letter": state["draft"]["text"],
                "model_decision": sc["predict"]["decision"]}
        status = state.get("status") or "awaiting_officer"
        if status != "needs_manual_review":
            status = "awaiting_officer"
        return {"officer_view": view, "status": status,
                "log": [entry("Human approval", None, {}, {"status": status}, "waiting for Approve, or Override with a comment")]}

    g = StateGraph(CaseState)
    for name, fn in [("supervisor", supervisor), ("intake", intake), ("scoring", scoring), ("letter", letter),
                     ("compliance", compliance), ("rework_scoring", rework_scoring),
                     ("rework_letter", rework_letter), ("manual_review", manual_review), ("human", human)]:
        g.add_node(name, fn)
    g.add_edge(START, "supervisor")
    g.add_conditional_edges("supervisor", lambda s: "intake" if s["route"] == "application" else END, ["intake", END])
    g.add_conditional_edges("intake", lambda s: "scoring" if s["intake"]["ok"] else END, ["scoring", END])
    g.add_edge("scoring", "letter")
    g.add_edge("letter", "compliance")
    g.add_conditional_edges("compliance", route_compliance, ["human", "manual_review", "rework_scoring", "rework_letter"])
    g.add_edge("rework_scoring", "scoring")
    g.add_edge("rework_letter", "letter")
    g.add_edge("manual_review", "human")
    g.add_edge("human", END)
    return g.compile()


def _numbered(log: list) -> list:
    return [dict(e, step=i) for i, e in enumerate(log, start=1)]


def run_case(request: str = "", fields: Optional[dict] = None, client_id: Optional[int] = None, llm="auto") -> dict:
    """Run one case to the Human approval step. llm="auto": key from .env / st.secrets, else demo."""
    model = make_llm() if llm == "auto" else llm
    graph = build_graph(model)
    out = graph.invoke({"request": request or "", "fields": fields, "client_id": client_id, "log": [], "vetoes": []},
                       {"recursion_limit": 50})
    out = dict(out)
    out["log"] = _numbered(out.get("log", []))
    return out


def officer_decision(result: dict, action: str, comment: str = "") -> dict:
    """Human approval: 'approve', or 'override' with a required comment. Returns a new final record."""
    if result.get("status") not in ("awaiting_officer", "needs_manual_review"):
        raise ValueError("this case is not waiting for the officer")
    if action not in ("approve", "override"):
        raise ValueError("action must be 'approve' or 'override'")
    comment = (comment or "").strip()
    if action == "override" and not re.search(r"[A-Za-z]{2,}", comment):
        raise ValueError("Override needs a comment")
    if comment and (not T.reason_filter([], comment)["passed"] or _protected_codes(comment)):
        words = ", ".join(f"'{w}'" for w in protected_words_in(comment)) or "a protected attribute"
        raise ValueError(f"The comment contains {words}, which names or stands for a protected attribute "
                         "(sex, age, education or marital status). It was not stored. Please rephrase it.")
    out = copy.deepcopy(result)
    sc = out["scoring"]
    model_dec = sc["predict"]["decision"]
    if action == "approve":
        final_dec, letter = model_dec, out["draft"]["text"]
    else:
        final_dec = "approved" if model_dec == "declined" else "declined"
        ids = TP.default_ids(final_dec, sc["predict"]["on_plateau"], sc["score"]["defined"], officer=True,
                             pd_shown=sc["predict"]["pd_shown_in_letter"])
        letter = TP.render(ids, letter_display(sc))
        feats = [r["feature"] for r in sc["reasons"]["reasons"]] if final_dec == "declined" else []
        ok = (T.reason_filter(feats, letter)["passed"] and
              guard.check(letter, guard.allowed_numbers(scoring_displays(sc)))["ok"])
        if not ok:  # fixed sentences from tool displays: should never happen
            raise RuntimeError("override letter failed the reason filter or the number guard")
    out["final"] = {"action": action, "comment": comment, "model_decision": model_dec,
                    "final_decision": final_dec, "letter": letter, "time": _now()}
    out["status"] = "final"
    out["log"] = _numbered([{k: v for k, v in e.items() if k != "step"} for e in out["log"]] +
                           [entry("Human approval", None, {"action": action, "comment": comment},
                                  {"model_decision": model_dec, "final_decision": final_dec},
                                  "approved by the officer" if action == "approve" else "overridden by the officer, comment recorded")])
    return out
