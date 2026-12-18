"""Python tools for the Loan Officer Copilot (spec: app/agents.md, "Tools").

Every number the app shows is computed here (CLAUDE.md rule 5). Nothing is fitted: the model,
calibrator and cut-off come from models/model.joblib ("without" version only), the scorecard file is
SHA-256 checked against the bundle, the pay_ratio cap comes from the audited report/cleaning_log.csv,
group gaps are read from the audited report/fairness_table.csv, and the client picker reads only
app/data/validation_clients.parquet (validation rows, raw inputs, SHA-256 checked via manifest.json). Each tool returns a plain dict
whose "display" block holds the Python-formatted strings that letters may quote.
"""
from __future__ import annotations

import hashlib
import math
import re
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.reasons import is_banned
from src.reasons import top3_reasons as _src_top3

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models" / "model.joblib"
SCORECARD = ROOT / "models" / "scorecard.joblib"
CLEANING_LOG = ROOT / "report" / "cleaning_log.csv"
FAIRNESS = ROOT / "report" / "fairness_table.csv"
MODEL_CARD = ROOT / "report" / "model_card.json"
CLIENTS = ROOT / "app" / "data" / "validation_clients.parquet"  # picker: validation rows only
CLIENTS_MANIFEST = ROOT / "app" / "data" / "manifest.json"

VERSION = "without"  # the only version the app uses (user decision G5)
PLATEAU_TOL = 1e-6   # same tolerance as G3/G4 (model_card.json calibrated_pd_plateau.tolerance)
PAYC = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
BILLC = [f"BILL_AMT{i}" for i in range(1, 7)]
PAYAC = [f"PAY_AMT{i}" for i in range(1, 7)]
RAW_FIELDS = ["LIMIT_BAL"] + PAYC + BILLC + PAYAC
PROTECTED_FIELDS = ["SEX", "AGE", "age_band", "EDUCATION", "MARRIAGE"]
PAY_CODES = set(range(-2, 10))  # data dictionary: -2, -1, 0, 1..9

# Words in letter text that name or stand for a protected attribute (besides src.reasons.is_banned).
BANNED_WORDS = {"widow", "widower", "pensioner", "retiree", "teen", "teenager", "bachelor", "spinster",
                "mrs", "miss", "grandmother", "grandfather", "grandma", "grandpa", "pregnant", "boyfriend",
                "girlfriend", "sex", "gender", "male", "female", "man", "men", "woman", "women", "husband", "wife",
                "age", "aged", "old", "older", "young", "younger", "elderly", "senior", "youth",
                "married", "marital", "marriage", "single", "divorced", "widowed", "spouse",
                "education", "educated", "school", "university", "graduate", "degree"}
_AGE_ALLOWED = {"agent", "agents", "agency", "agenda"}  # start with "age" but name no attribute


# ---------------------------------------------------------------------------- loading (no fitting)
def _sha256(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


@lru_cache(maxsize=1)
def load_bundle() -> dict:
    art = joblib.load(MODEL)
    sc_sha = _sha256(SCORECARD)
    if sc_sha != art["scorecard_sha256"]:
        raise RuntimeError("models/scorecard.joblib SHA-256 does not match models/model.joblib")
    b = art["versions"][VERSION]
    return {"bundle": b, "scorecard_sha256": sc_sha, "model_sha256": _sha256(MODEL)}


@lru_cache(maxsize=1)
def pay_ratio_cap() -> float:
    log = pd.read_csv(CLEANING_LOG)
    row = log[(log.iloc[:, 0] == "cap") & (log.iloc[:, 1] == "pay_ratio")]
    m = re.search(r"=\s*([0-9.]+)", str(row.iloc[0, 2]))
    return float(m.group(1))


@lru_cache(maxsize=1)
def plateau_card() -> dict:
    import json
    card = json.loads(MODEL_CARD.read_text(encoding="utf-8"))
    return card["versions"][VERSION]["cutoff"]["calibrated_pd_plateau"]


# ---------------------------------------------------------------------------- formatting
def fmt_pct(x: float) -> str:
    return f"{100 * float(x):.2f}%"


def fmt_int(x: float) -> str:
    return f"{int(round(float(x))):,}"


# ---------------------------------------------------------------------------- tools
def validate_application(fields: dict) -> dict:
    """Check raw fields; build the model row (row-wise features; pay_ratio cap from the audited log)."""
    problems, ignored, vals = [], [], {}
    fields = dict(fields or {})
    for k in fields:
        if k in PROTECTED_FIELDS:
            ignored.append(k)
        elif k not in RAW_FIELDS and k != "ID":
            ignored.append(k)
    for k in RAW_FIELDS:
        if k not in fields or fields[k] is None or (isinstance(fields[k], str) and not fields[k].strip()):
            problems.append(f"{k} is missing.")
            continue
        try:
            v = float(str(fields[k]).replace(",", ""))
        except ValueError:
            problems.append(f"{k} is not a number.")
            continue
        if not math.isfinite(v):
            problems.append(f"{k} is not a finite number.")
            continue
        if k == "LIMIT_BAL" and v <= 0:
            problems.append("LIMIT_BAL must be greater than zero.")
        if k in PAYC and (v != int(v) or int(v) not in PAY_CODES):
            problems.append(f"{k} must be a whole number from -2 to 9.")
        if k in PAYAC and v < 0:
            problems.append(f"{k} must be zero or more.")
        vals[k] = v
    out = {"tool": "validate_application", "ok": not problems, "problems": problems,
           "ignored_fields": sorted(ignored), "row": None}
    if problems:
        return out
    lim = vals["LIMIT_BAL"]
    B = np.array([vals[c] for c in BILLC], float)
    P = np.array([vals[c] for c in PAYC], float)
    row = dict(vals)
    row["util_avg_6m"] = float(B.mean() / lim)
    row["pay_ratio"] = float(min(sum(vals[c] for c in PAYAC) / max(B.sum(), 1.0), pay_ratio_cap()))
    row["worst_delay"] = float(max(P.max(), 0))
    x = np.arange(1, 7, dtype=float)
    xc = x - x.mean()
    row["bill_trend"] = float((B[::-1] @ xc) / (xc @ xc) / lim)
    for c in PAYC:
        row[c] = int(row[c])
    if "ID" in fields:
        row["ID"] = int(fields["ID"])
    out["row"] = row
    return out


def _frame(row: dict) -> pd.DataFrame:
    feats = load_bundle()["bundle"]["features"]
    return pd.DataFrame([{f: row[f] for f in feats}])


def predict_pd(row: dict) -> dict:
    """Raw score -> decision vs frozen raw_score_cutoff; calibrated PD is display-only."""
    import xgboost as xgb
    b = load_bundle()["bundle"]
    X = _frame(row)
    raw = float(b["booster"].predict(xgb.DMatrix(X[b["features"]]))[0])
    cal = float(b["calibrator"].predict(np.array([raw]))[0])
    cut = float(b["raw_score_cutoff"])
    pc = float(b["pd_at_cutoff_display_only"])
    decision = "approved" if raw <= cut else "declined"
    plateau = abs(cal - pc) <= PLATEAU_TOL
    pd_shown = 0.0 < cal < 1.0  # user decision: PD exactly 0% or 100% is left out of the client letter
    return {"tool": "predict_pd", "version": VERSION, "raw_score": raw, "raw_score_cutoff": cut,
            "decision": decision, "decision_rule": "approve if raw XGBoost PD <= raw_score_cutoff",
            "calibrated_pd": cal, "pd_at_cutoff_display_only": pc, "on_plateau": plateau,
            "pd_shown_in_letter": pd_shown,
            "display": {"pd": fmt_pct(cal), "pd_at_cutoff": fmt_pct(pc)}}


def pd_to_score(pd_value: float) -> dict:
    """600-point scale (600 at odds 50:1, PDO 20) via src.scorecard.pd_to_score. None at PD 0 or 1."""
    from src.scorecard import pd_to_score as _p2s
    p = float(pd_value)
    if not 0.0 < p < 1.0:
        return {"tool": "pd_to_score", "pd": p, "score": None, "defined": False, "display": {}}
    s = float(_p2s(p))
    return {"tool": "pd_to_score", "pd": p, "score": s, "defined": True, "scale": "600-point scale",
            "display": {"score": fmt_int(s)}}


def top3_reasons(row: dict, exclude: tuple = ()) -> dict:
    """3 allowed SHAP reasons (src.reasons). `exclude`: extra features to skip (rework: next-best)."""
    b = dict(load_bundle()["bundle"])
    if exclude:
        b["banned"] = list(b.get("banned", [])) + list(exclude)
    reasons = _src_top3(b, _frame(row))[0]
    out = [{"rank": r["rank"], "feature": r["feature"], "shap": float(r["shap"]),
            "raises_risk": bool(r["raises_risk"]), "sentence": r["sentence"]} for r in reasons]
    return {"tool": "top3_reasons", "reasons": out,
            "display": {f"reason_{r['rank']}": r["sentence"] for r in out}}


def _word_banned(w: str) -> bool:
    lw = w.lower()
    if lw in _AGE_ALLOWED:
        return False
    return lw in BANNED_WORDS or is_banned(w)


def reason_filter(features=(), text: str = "") -> dict:
    """Banned reason features and banned words in the letter text."""
    bad_f = [f for f in features if is_banned(f)]
    bad_w = sorted({w.lower() for w in re.findall(r"[A-Za-z_]+", text or "") if _word_banned(w)})
    return {"tool": "reason_filter", "passed": not bad_f and not bad_w,
            "banned_features": bad_f, "banned_words": bad_w}


@lru_cache(maxsize=1)
def _fairness() -> pd.DataFrame:
    return pd.read_csv(FAIRNESS)


def group_gap() -> dict:
    """Audited test-set gaps for the 'without' XGBoost; n>=300 reference columns first. Officer only."""
    df = _fairness()
    df = df[(df["model"] == "xgboost") & (df["version"] == VERSION)]
    cols = ["group_var", "group", "n", "small_n_flag", "approval_rate",
            "reference_group_n300", "approval_gap_vs_best_n300",
            "reference_group_eo_n300", "eo_gap_vs_best_n300",
            "approval_gap_vs_best", "eo_gap_vs_best"]
    rows = df[cols].to_dict("records")
    for r in rows:
        r["display"] = {k: fmt_pct(r[k]) for k in ("approval_rate", "approval_gap_vs_best_n300",
                                                   "eo_gap_vs_best_n300", "approval_gap_vs_best", "eo_gap_vs_best")}
        r["display"]["n"] = fmt_int(r["n"])
    return {"tool": "group_gap", "source": "report/fairness_table.csv (audited G4, test split)",
            "split": str(df["split"].iloc[0]) if len(df) else None, "rows": rows,
            "note": "Context for the officer only. No gap has a confidence interval; none is called significant."}


@lru_cache(maxsize=1)
def _clients() -> pd.DataFrame:
    """The committed validation-client file, SHA-256 checked against app/data/manifest.json."""
    import json
    man = json.loads(CLIENTS_MANIFEST.read_text(encoding="utf-8"))
    if _sha256(CLIENTS) != man["sha256"]:
        raise RuntimeError("app/data/validation_clients.parquet SHA-256 does not match app/data/manifest.json")
    df = pd.read_parquet(CLIENTS)
    if set(df.columns) & set(PROTECTED_FIELDS + ["default"]) or set(df.columns) != set(["ID"] + RAW_FIELDS):
        raise RuntimeError("validation_clients.parquet has unexpected columns")
    return df.set_index("ID")


def list_validation_clients() -> list:
    return sorted(int(i) for i in _clients().index)


def get_validation_client(client_id: int) -> dict:
    """Raw non-protected fields of one VALIDATION client. Any other ID is refused."""
    cid = int(client_id)
    df = _clients()
    if cid not in df.index:
        return {"tool": "get_validation_client", "ok": False, "client_id": cid,
                "problems": ["Only validation clients can be picked."], "fields": None}
    rec = df.loc[cid].to_dict()
    fields = {"ID": cid}
    fields.update({k: (int(v) if k in PAYC else float(v)) for k, v in rec.items()})
    return {"tool": "get_validation_client", "ok": True, "client_id": cid, "problems": [], "fields": fields}


def plateau_note() -> dict:
    """Fixed facts from report/model_card.json for the officer's plateau note."""
    c = plateau_card()
    return {"tool": "plateau_note", "pd": c["calibrated_pd_at_cutoff"], "n": c["n_validation_at_that_pd"],
            "rate_raw": c["approval_rate_raw_rule"], "rate_cal": c["approval_rate_if_calibrated_pd_used_as_cutoff"],
            "display": {"pd": fmt_pct(c["calibrated_pd_at_cutoff"]), "n": fmt_int(c["n_validation_at_that_pd"]),
                        "rate_raw": fmt_pct(c["approval_rate_raw_rule"]),
                        "rate_cal": fmt_pct(c["approval_rate_if_calibrated_pd_used_as_cutoff"])}}
