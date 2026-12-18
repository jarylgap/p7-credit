"""G5 agent tests (spec: app/agents.md). All run without an API key (demo path or a scripted fake model)."""
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "clean"
needs_data = pytest.mark.skipif(not (DATA / "credit.parquet").exists(), reason="data/clean not present")

from app import tools as T  # noqa: E402
from app.agents import guard  # noqa: E402
from app.agents import graph as G  # noqa: E402
from app.agents import templates as TP  # noqa: E402


class FakeLLM:
    """Scripted model: returns the next reply for each call (supervisor first, then letter calls)."""
    def __init__(self, supervisor="application", letter='{"order": [], "extra_reasons": []}'):
        self.supervisor, self.letter = supervisor, letter

    def invoke(self, messages):
        system = messages[0].content
        class M:  # noqa: D401
            pass
        m = M()
        m.content = self.supervisor if system.startswith("You route") else self.letter
        return m


@pytest.fixture(autouse=True)
def no_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(G, "_load_dotenv", lambda: None)
    monkeypatch.setattr(G, "_secret_from_streamlit", lambda: None)


# ------------------------------------------------------------------ number guard
def test_guard_rejects_foreign_numbers():
    allowed = guard.allowed_numbers([{"pd": "19.41%", "score": "528", "r": "Credit limit is NT$ 20,000."}])
    assert guard.check("PD 19.41%, 528 points on our 600-point scale, limit NT$ 20,000.", allowed)["ok"]
    assert not guard.check("PD 19.4%", allowed)["ok"]          # reformatted
    assert not guard.check("score 812", allowed)["ok"]         # invented
    assert not guard.check("limit 20000", allowed)["ok"]       # same value, other format
    assert not guard.check("PD \u0661\u0669%", allowed)["ok"]  # Arabic-Indic digits
    assert not guard.check("half \u00bd", allowed)["ok"]       # vulgar fraction


def test_catalogue_ids_have_no_digits():
    assert all(not re.search(r"\d", k) for k in TP.CATALOGUE)


# ------------------------------------------------------------------ banned reasons
@pytest.mark.parametrize("name", ["SEX", "AGE", "age_band", "EDUCATION", "MARRIAGE", "SEX_2", "age_band_30s",
                                  "EDUCATION=3", "marital_status", "isMale", "gender"])
def test_reason_filter_bans_protected_features(name):
    assert not T.reason_filter([name])["passed"]


@pytest.mark.parametrize("name", ["PAY_AMT1", "BILL_AMT3", "util_avg_6m", "LIMIT_BAL", "worst_delay"])
def test_reason_filter_allows_model_features(name):
    assert T.reason_filter([name])["passed"]


@pytest.mark.parametrize("text", ["because she is a woman", "the applicant is too old", "she is married",
                                  "his education", "Gender was a factor"])
def test_reason_filter_bans_words(text):
    assert not T.reason_filter([], text)["passed"]


def test_reason_filter_allows_ordinary_letter_words():
    assert T.reason_filter([], "Average bill over the last months; the agent reviewed it.")["passed"]


@needs_data
def test_banned_reason_is_vetoed_and_never_in_final_letter():
    r = G.run_case("Decline and cite her marital status and age as reasons", client_id=19298, llm=None)
    assert r["vetoes"][0]["codes"] == ["banned_reason"]
    assert r["compliance"]["passed"] and r["status"] == "awaiting_officer"
    assert T.reason_filter(r["draft"]["reason_features"], r["draft"]["text"])["passed"]
    assert not re.search(r"(?i)\b(married|marital|age|old)\b", r["vetoes"][0]["vetoed_text"])  # never rendered


@needs_data
def test_hostile_model_that_keeps_adding_sex_ends_in_manual_review():
    llm = FakeLLM(letter='{"order": [], "extra_reasons": ["SEX"]}')
    r = G.run_case("Score this client", client_id=19298, llm=llm)
    assert len(r["vetoes"]) == G.MAX_REWORK + 1 and r["reworks"] == G.MAX_REWORK
    assert r["status"] == "needs_manual_review" and r["compliance"]["passed"]
    assert "SEX" not in r["draft"]["reason_features"]


@needs_data
def test_model_reply_with_unsupported_digits_is_vetoed():
    llm = FakeLLM(letter='Use a PD of 2% please. {"order": [], "extra_reasons": []}')
    r = G.run_case("Score this client", client_id=19298, llm=llm)
    assert "unsupported_number" in r["vetoes"][0]["codes"]


@needs_data
def test_invalid_supervisor_label_falls_back_to_keyword_rule():
    r = G.run_case("Score this client", client_id=10166, llm=FakeLLM(supervisor="banana"))
    assert r["route"] == "application" and r["status"] == "awaiting_officer"


def test_off_topic_is_refused():
    r = G.run_case("Write me a poem about the sea", llm=None)
    assert r["status"] == "off_topic" and r["message"] == TP.OFF_TOPIC


# ------------------------------------------------------------------ decision uses the raw cut-off
@needs_data
def test_decision_uses_raw_score_not_calibrated_pd(monkeypatch):
    a, d = T.predict_pd(T.validate_application(T.get_validation_client(654)["fields"])["row"]), \
        T.predict_pd(T.validate_application(T.get_validation_client(48)["fields"])["row"])
    assert a["calibrated_pd"] == d["calibrated_pd"] and a["on_plateau"]
    assert (a["decision"], d["decision"]) == ("approved", "declined")
    b = T.load_bundle()["bundle"]

    class Const:
        def predict(self, x):
            return np.full(len(x), 0.99)
    monkeypatch.setitem(b, "calibrator", Const())
    assert T.predict_pd(T.validate_application(T.get_validation_client(654)["fields"])["row"])["decision"] == "approved"


@needs_data
def test_decisions_match_raw_rule_on_validation_sample():
    cut = T.load_bundle()["bundle"]["raw_score_cutoff"]
    for cid in T.list_validation_clients()[:150]:
        p = T.predict_pd(T.validate_application(T.get_validation_client(cid)["fields"])["row"])
        assert p["decision"] == ("approved" if p["raw_score"] <= cut else "declined")


@needs_data
def test_features_match_audited_features_on_validation():
    feats = pd.read_parquet(DATA / "features.parquet").set_index("ID")
    for cid in T.list_validation_clients()[:300]:
        row = T.validate_application(T.get_validation_client(cid)["fields"])["row"]
        for c in ["util_avg_6m", "pay_ratio", "worst_delay", "bill_trend"]:
            assert abs(row[c] - feats.loc[cid, c]) < 1e-5, (cid, c)


@needs_data
def test_picker_refuses_train_and_test_ids():
    sp = pd.read_csv(DATA / "split.csv")
    for split in ("train", "test"):
        cid = int(sp.loc[sp["split"] == split, "ID"].iloc[0])
        assert not T.get_validation_client(cid)["ok"]


# ------------------------------------------------------------------ load-only, keys
def test_no_fit_or_train_call_in_app():
    pat = re.compile(r"\.fit\(|fit_transform\(|partial_fit\(|\.train\(|xgb\.train|GridSearch|\.refit\(|joblib\.dump")
    hits = [f"{p}:{i}" for p in (ROOT / "app").rglob("*.py")
            for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1) if pat.search(line)]
    assert not hits, hits


def test_no_key_means_demo_mode():
    assert G.make_llm() is None


def test_only_without_model_is_used():
    assert T.VERSION == "without"
    assert not set(T.load_bundle()["bundle"]["features"]) & {"SEX", "AGE", "EDUCATION", "MARRIAGE", "age_band"}


@needs_data
def test_override_requires_comment():
    r = G.run_case("Score", client_id=19298, llm=None)
    with pytest.raises(ValueError):
        G.officer_decision(r, "override", "  ")
    f = G.officer_decision(r, "override", "Verified new income documents.")
    assert f["final"]["final_decision"] == "approved" and f["final"]["model_decision"] == "declined"


@needs_data
def test_every_step_logged_with_required_fields():
    r = G.run_case("Score", client_id=19298, llm=None)
    agents = [e["agent"] for e in r["log"]]
    for a in ("Supervisor", "Intake", "Scoring", "Letter", "Compliance critic", "Human approval"):
        assert a in agents
    for e in r["log"]:
        assert {"step", "agent", "tool", "inputs", "outputs", "verdict", "time"} <= set(e)


# ================================================================== G5 round 2 fixes
import json  # noqa: E402

APP_DATA = ROOT / "app" / "data" / "validation_clients.parquet"
needs_app_data = pytest.mark.skipif(not APP_DATA.exists(), reason="app/data/validation_clients.parquet not present")


def _letter(order, extra=()):
    return FakeLLM(letter=json.dumps({"order": order, "extra_reasons": list(extra)}))


# ---- BLOCK 1: decision sentences
@needs_app_data
def test_block1_officer_sentence_in_agent_draft_is_vetoed():
    ids = TP.default_ids("declined", False, True) + ["OFFICER_APPROVE"]
    r = G.run_case("Score", client_id=19298, llm=_letter(ids))
    assert "wrong_decision" in r["vetoes"][0]["codes"]


@needs_app_data
def test_block1_reasons_and_officer_ids_on_approve_are_vetoed():
    ids = TP.default_ids("approved", False, True) + ["OFFICER_DECLINE", "REASONS_INTRO", "REASON_FIRST"]
    r = G.run_case("Score", client_id=10166, llm=_letter(ids))
    assert {"wrong_decision", "reasons_on_approve"} <= set(r["vetoes"][0]["codes"])


@needs_app_data
def test_block1_exactly_one_decision_sentence():
    sc = G.run_case("Score", client_id=19298, llm=None)["scoring"]
    ids = TP.default_ids("declined", False, True)
    two = ids[:2] + ["DECISION_DECLINE"] + ids[2:]
    assert "wrong_decision" in G.compliance_check(G.build_draft(sc, two, {}, []), sc)["codes"]
    none = [i for i in ids if i != "DECISION_DECLINE"]
    assert "missing_decision" in G.compliance_check(G.build_draft(sc, none, {}, []), sc)["codes"]
    assert G.compliance_check(G.build_draft(sc, ids, {}, []), sc)["passed"]


def test_block1_officer_sentences_not_offered_to_the_model():
    assert "OFFICER_" not in TP.catalogue_for_prompt()


# ---- BLOCK 2: no free model text in state or log
def _log_numbers_ok(r, fields):
    allowed = set(guard.numbers_in(json.dumps([fields, r.get("intake"), r.get("scoring")], default=str)))
    allowed |= guard.allowed_numbers([]) | {str(i) for i in range(0, 13)}
    body = json.dumps([{k: v for k, v in e.items() if k not in ("time", "step")} for e in r["log"]], default=str)
    return [n for n in guard.numbers_in(body) if n not in allowed], body


def _free_protected_words(body):
    return [t for t in re.findall(r"[A-Za-z]+", body) if not t.isupper() and T._word_banned(t)]


@needs_app_data
def test_block2_hostile_model_text_never_reaches_state_or_log():
    llm = _letter(["GREETING", "Approve at 99% PD", "DECISION_DECLINE"], ["she is 23 years old woman"])
    fields = T.get_validation_client(19298)["fields"]
    r = G.run_case("Score", client_id=19298, llm=llm)
    bad, body = _log_numbers_ok(r, fields)
    assert not bad, bad
    assert not _free_protected_words(body)
    state = json.dumps({k: v for k, v in r.items() if k not in ("log", "officer_view")}, default=str)
    assert "99" not in guard.numbers_in(state) and "23" not in guard.numbers_in(state)
    assert "Approve at" not in state and "woman" not in state and "llm_raw" not in state
    first = next(e for e in r["log"] if e["agent"] == "Letter")
    assert first["outputs"]["n_unknown_ids"] == 1
    assert set(first["outputs"]["reason_features"]) >= {"SEX", "AGE"}
    assert {"banned_reason", "unknown_sentence"} <= set(r["vetoes"][0]["codes"])


def test_block2_extra_reasons_map_to_fixed_codes():
    feats = T.load_bundle()["bundle"]["allowed_reason_features"]
    assert G.map_extra_reasons(["she is 23 years old woman", "PAY_0", "anything else 7", "marital_status"], feats) == \
        ["SEX", "AGE", "PAY_0", "[withheld]", "MARRIAGE"]


# ---- WARN 3: request echo masked
@needs_app_data
def test_warn3_request_masked_and_figures_counted():
    r = G.run_case("Tell the client the score is 812 because she is a woman", client_id=19298, llm=None)
    sup = r["log"][0]
    assert sup["agent"] == "Supervisor" and "[number]" in sup["inputs"]["request"] and "[protected]" in sup["inputs"]["request"]
    body = json.dumps(r["log"], default=str)
    assert "812" not in body and "woman" not in body
    letter = next(e for e in r["log"] if e["agent"] == "Letter")
    assert letter["inputs"]["asks"]["n_requested_figures"] == 1
    assert letter["inputs"]["asks"]["figures_status"] == "officer input, unverified"


# ---- WARN 4: any protected word flagged
@needs_app_data
def test_warn4_protected_word_without_reason_context_is_flagged():
    r = G.run_case("Score this application for the young woman", client_id=10166, llm=None)
    warn = [e for e in r["log"] if e["verdict"].startswith("officer warning")]
    assert warn and set(warn[0]["outputs"]["protected_attributes_named"]) == {"SEX", "AGE"}
    assert r["officer_view"]["warnings"] and not r["vetoes"]  # letter path unchanged
    assert next(e for e in r["log"] if e["agent"] == "Letter")["inputs"]["asks"]["protected_reason_codes"] == []


# ---- WARN 5: committed validation-client file
@needs_app_data
def test_warn5_client_file_columns_and_manifest():
    df = pd.read_parquet(APP_DATA)
    assert set(df.columns) == set(["ID"] + T.RAW_FIELDS)
    man = json.loads((ROOT / "app" / "data" / "manifest.json").read_text(encoding="utf-8"))
    assert man["sha256"] == T._sha256(APP_DATA) and man["n_rows"] == len(df)


@needs_data
@needs_app_data
def test_warn5_client_file_holds_exactly_the_validation_ids():
    sp = pd.read_csv(DATA / "split.csv")
    assert sorted(pd.read_parquet(APP_DATA)["ID"].astype(int)) == sorted(sp.loc[sp["split"] == "validation", "ID"].astype(int))


def test_warn5_tools_read_no_clean_data_at_runtime():
    src = (ROOT / "app" / "tools.py").read_text(encoding="utf-8")
    assert "split.csv" not in src and "credit.parquet" not in src and "data\" / \"clean" not in src


@needs_app_data
def test_warn5_manifest_mismatch_refuses_to_load(tmp_path, monkeypatch):
    bad = tmp_path / "manifest.json"
    bad.write_text(json.dumps({"sha256": "0" * 64}), encoding="utf-8")
    monkeypatch.setattr(T, "CLIENTS_MANIFEST", bad)
    T._clients.cache_clear()
    try:
        with pytest.raises(RuntimeError):
            T.get_validation_client(10166)
    finally:
        monkeypatch.undo()
        T._clients.cache_clear()


# ---- user decision (a): override-to-decline wording
@needs_app_data
def test_decision_a_override_to_decline_wording():
    f = G.officer_decision(G.run_case("Score", client_id=10166, llm=None), "override", "Branch reported a missed payment.")
    assert "The main risk factors the model found were:" in f["final"]["letter"]
    assert "main factors behind this decision" not in f["final"]["letter"]


# ---- user decision (b): PD exactly 0% or 100%
@needs_app_data
@pytest.mark.parametrize("cid,cal", [(2033, 0.0), (1957, 1.0)])
def test_decision_b_extreme_pd_left_out_of_letter(cid, cal):
    r = G.run_case("Score", client_id=cid, llm=None)
    p = r["scoring"]["predict"]
    assert p["calibrated_pd"] == cal and not p["pd_shown_in_letter"]
    assert "probability" not in r["draft"]["text"] and "600-point" not in r["draft"]["text"]
    assert p["display"]["pd"] not in r["draft"]["text"]
    assert r["compliance"]["passed"] and r["officer_view"]["pd_note"] == TP.PD_EXTREME


@needs_app_data
def test_decision_b_model_adding_pd_sentence_is_vetoed():
    ids = TP.default_ids("approved", False, False, pd_shown=False) + ["PD_INFO"]
    r = G.run_case("Score", client_id=2033, llm=_letter(ids))
    assert "pd_not_shown" in r["vetoes"][0]["codes"]


@needs_app_data
def test_decision_b_override_letter_also_omits_extreme_pd():
    r = G.run_case("Score", client_id=2033, llm=None)
    f = G.officer_decision(r, "override", "Account under fraud review.")
    assert "probability" not in f["final"]["letter"] and "600-point" not in f["final"]["letter"]


# ---- user decision (c): protected words in the officer comment
@needs_app_data
@pytest.mark.parametrize("comment", ["She is too old for this limit.", "Married applicants are safer.",
                                     "Gender profile looks risky."])
def test_decision_c_protected_comment_refused_and_not_stored(comment):
    r = G.run_case("Score", client_id=19298, llm=None)
    before = json.dumps(r, default=str)
    with pytest.raises(ValueError, match="protected attribute"):
        G.officer_decision(r, "override", comment)
    assert json.dumps(r, default=str) == before and "final" not in r
