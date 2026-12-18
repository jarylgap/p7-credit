"""G3 (Step 6, parts 1-3): XGBoost, two versions ("without" / "with" SEX and AGE).

Train + validation rows only, loaded exactly as src/scorecard.py does (SEX/AGE only from protected.parquet,
train+validation IDs only). Test rows, test IDs and the test hash are never read here.

1. Tuning: random search (ParameterSampler, 30 configurations, seed 42; the same 30 for both versions),
   each scored by 5-fold stratified CV on TRAIN only. Selection rule fixed below (SELECTION_RULE).
   The selected configuration is refitted on all of train with early stopping on VALIDATION.
2. Calibration on validation: isotonic and Platt both fitted and logged; the one with the lower
   validation Brier is kept (CALIBRATION_RULE).
3. Cut-off on validation so the approval rate equals the matching scorecard's (read from
   report/results_baseline_val.csv); frozen. Sensitivity only: the 5:1 cost-rule cut-off.

Every fit is written to the run's trials_log.csv right after it finishes (G3-031 onwards).

    .venv\\Scripts\\python.exe -m src.model --run-dir _workspace\\runs\\20261218-1510-G3r2
"""
import argparse, csv, hashlib, json, re, subprocess, sys
from datetime import datetime
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import sklearn, xgboost as xgb, shap
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.model_selection import ParameterSampler, StratifiedKFold
from src.baseline import ROOT, SEED, LOG_COLS, metrics
from src.scorecard import load, RAW19, ENG4, cost_cutoff, COST_FN, COST_FP, CUTOFF_RULE as SC_CUTOFF_RULE
from src.calibration import Calibrator  # importable path, so model.joblib loads outside this script
from src.reasons import BANNED, is_banned, allowed_features, reasons_frame, TEMPLATED

ROUND = "G3r2"
VERSIONS = {"without": RAW19 + ENG4, "with": RAW19 + ENG4 + ["SEX", "AGE"]}  # 23 / 25
NEVER_INPUTS = ["EDUCATION", "MARRIAGE", "age_band", "util_latest", "n_months_delayed"]
TARGET_RATE = {"without": 0.541833, "with": 0.591167}  # scorecard validation approval rates (G2 round 4)
SCORECARD = ROOT / "_workspace" / "runs" / "20261218-1504-G2r4" / "scorecard.joblib"
SCORECARD_SHA256 = "069dea54a8ce37dc89abfe38f21ed310a1b12d802885050d347c83d3c26694bd"
BASELINE_VAL = ROOT / "report" / "results_baseline_val.csv"
PRIOR_LOG = ROOT / "report" / "trials_log.csv"
PRIOR_NOTES = ROOT / "report" / "trials_log_notes.csv"
OLD_G3_LOG = ROOT / "_workspace" / "runs" / "20261218-1432-G3" / "trials_log.csv"
LOG_COLS_G3 = LOG_COLS + ["cv_auc_mean", "cv_auc_sd"]

N_ITER, N_FOLDS, TIE_TOL = 30, 5, 0.0005
SPACE = {
    "max_depth": [2, 3, 4, 5, 6],
    "learning_rate": [0.01, 0.02, 0.03, 0.05, 0.1],
    "n_estimators": [100, 200, 300, 500, 800],
    "min_child_weight": [1, 5, 10, 20, 50],
    "subsample": [0.6, 0.7, 0.8, 0.9, 1.0],
    "colsample_bytree": [0.5, 0.6, 0.7, 0.8, 1.0],
    "reg_lambda": [0.1, 1.0, 5.0, 10.0, 50.0],
    "gamma": [0.0, 0.5, 1.0, 2.0],
}
FIXED = {"objective": "binary:logistic", "eval_metric": "logloss", "tree_method": "hist", "n_jobs": 4,
         "random_state": SEED}
ES_CAP, ES_ROUNDS = 2000, 50
SELECTION_RULE = (f"highest mean 5-fold CV AUC on train; among configurations within {TIE_TOL} of the best: "
                  f"smallest max_depth, then fewest n_estimators, then highest mean CV AUC, then lowest index")
REFIT_RULE = (f"selected configuration refitted on all train rows with n_estimators cap {ES_CAP} and early "
              f"stopping on validation logloss ({ES_ROUNDS} rounds); trees after best_iteration dropped")
CALIBRATION_RULE = ("isotonic (out_of_bounds clip) and Platt (logistic regression on the raw log-odds, "
                    "alpha 1e-6) both fitted on all validation rows; kept: lower validation Brier, measured "
                    "out-of-fold (5-fold stratified CV within validation, seed 42) because the in-sample "
                    "validation Brier favours the more flexible isotonic fit; in-sample Brier also logged")
DECISION_RULE = "approve if raw XGBoost PD <= raw_score_cutoff"  # both versions; calibrated PD is display-only
CALIBRATION_REPORT_RULE = ("Calibrator chosen by Brier cross-fitted (5-fold) within validation, because isotonic's "
                           "plain validation Brier is flattered (in-sample).")
CUTOFF_RULE = ("approve if the uncalibrated XGBoost PD <= t (same order as the calibrated PD, ties in the "
               "isotonic plateaus broken by the raw score); t = the n-th smallest validation PD with "
               "n = target approval rate x 6000 (the matching scorecard's validation approval rate); frozen")


# ---------------------------------------------------------------- trial log
def _check_prior():
    raw = PRIOR_LOG.read_bytes()
    lines = raw.decode("utf-8").split("\r\n")
    assert lines[-1] == "" and len(lines) == 72, len(lines)  # header + 70 rows, CRLF, trailing newline
    assert lines[0] == ",".join(LOG_COLS)
    assert [l[:6] for l in lines[1:71]] == [f"G2-{i:03d}" for i in range(1, 71)]
    old = OLD_G3_LOG.read_bytes().decode("utf-8").split("\r\n")
    assert old[0] == ",".join(LOG_COLS) and old[-1] == ""
    g3 = [l for l in old[1:-1] if l.startswith("G3-")]
    assert [l[:6] for l in g3] == [f"G3-{i:03d}" for i in range(1, 31)] and len(old) == 32
    return lines, g3


def init_log(path):
    """Header gains cv_auc_mean, cv_auc_sd; the 70 G2 rows and the 30 old G3 rows are copied byte for byte."""
    assert not path.exists(), f"{path} exists; refusing to start a second log"
    lines, g3 = _check_prior()
    text = "\r\n".join([",".join(LOG_COLS_G3)] + lines[1:71] + g3) + "\r\n"
    path.write_bytes(text.encode("utf-8"))


def log_row(path, row):
    lines = path.read_bytes().decode("utf-8").split("\r\n")
    nums = [int(m.group(1)) for l in lines if (m := re.match(r"G3-(\d{3}),", l))]
    row = dict(row, trial_id=f"G3-{max(nums) + 1:03d}")
    with open(path, "a", encoding="utf-8", newline="") as fh:
        csv.writer(fh, lineterminator="\r\n").writerow(
            ["" if row.get(c) is None else (repr(row[c]) if isinstance(row[c], float) else row[c])
             for c in LOG_COLS_G3])
    return row["trial_id"]


# ---------------------------------------------------------------- helpers
def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def configs():
    cfgs = list(ParameterSampler(SPACE, n_iter=N_ITER, random_state=SEED))
    out = []
    for c in cfgs:  # plain python types for JSON / XGBoost
        out.append({k: (int(v) if k in ("max_depth", "n_estimators", "min_child_weight") else float(v))
                    for k, v in sorted(c.items())})
    assert len({json.dumps(c, sort_keys=True) for c in out}) == N_ITER
    return out


def select(cv):
    best = max(r["cv_auc_mean"] for r in cv)
    cands = [r for r in cv if r["cv_auc_mean"] >= best - TIE_TOL]
    return min(cands, key=lambda r: (r["params"]["max_depth"], r["params"]["n_estimators"],
                                     -r["cv_auc_mean"], r["index"]))


def oof_brier(method, p, y):
    oof = np.empty(len(p))
    for a, b in StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED).split(p.reshape(-1, 1), y):
        oof[b] = Calibrator(method).fit(p[a], y[a]).predict(p[b])
    return float(brier_score_loss(y, oof))


def predict_raw(booster, X):
    return booster.predict(xgb.DMatrix(X))


def decision_stats(y, approve):
    y = np.asarray(y); approve = np.asarray(approve, bool)
    missed = int((approve & (y == 1)).sum()); wrong = int((~approve & (y == 0)).sum())
    return {"approval_rate": float(approve.mean()), "n_approved": int(approve.sum()),
            "default_rate_approved": float(y[approve].mean()), "missed_defaults": missed,
            "wrongly_declined": wrong, "cost_per_client_5to1": (COST_FN * missed + COST_FP * wrong) / len(y)}


# ---------------------------------------------------------------- per version
def run_version(v, tr, va, log_path, ts, cfgs):
    feats = VERSIONS[v]
    assert len(feats) == (23 if v == "without" else 25) and not set(feats) & set(NEVER_INPUTS)
    Xtr, ytr = tr[feats], tr["default"].to_numpy()
    Xva, yva = va[feats], va["default"].to_numpy()
    base = {"version": v, "round": ROUND, "n_features": len(feats),
            "feature_set": "raw19+util_avg_6m,pay_ratio,worst_delay,bill_trend" + ("+SEX+AGE" if v == "with" else "")}
    skf = StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED)
    folds = list(skf.split(Xtr, ytr))
    cv = []
    for i, p in enumerate(cfgs):
        aucs = []
        for a, b in folds:
            m = xgb.XGBClassifier(**FIXED, **p).fit(Xtr.iloc[a], ytr[a])
            aucs.append(roc_auc_score(ytr[b], m.predict_proba(Xtr.iloc[b])[:, 1]))
        r = {"index": i, "params": p, "cv_auc_mean": float(np.mean(aucs)), "cv_auc_sd": float(np.std(aucs, ddof=1)),
             "fold_aucs": [float(x) for x in aucs]}
        r["trial_id"] = log_row(log_path, {
            "model": "xgboost", "timestamp": ts, "cv_auc_mean": r["cv_auc_mean"], "cv_auc_sd": r["cv_auc_sd"],
            "params_json": json.dumps({**base, "stage": "cv", "config_index": i, **p, **FIXED,
                                       "cv": f"{N_FOLDS}-fold stratified on train, shuffle, seed {SEED}",
                                       "fold_aucs": [round(x, 6) for x in r["fold_aucs"]]})})
        cv.append(r)
        print(v, r["trial_id"], i, round(r["cv_auc_mean"], 5), flush=True)
    sel = select(cv)

    # refit on all train, early stopping on validation
    es = xgb.XGBClassifier(**FIXED, **{**sel["params"], "n_estimators": ES_CAP},
                           early_stopping_rounds=ES_ROUNDS).fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
    best_it = int(es.best_iteration)
    booster = es.get_booster()[: best_it + 1]
    p_va = predict_raw(booster, Xva)
    assert np.allclose(p_va, es.predict_proba(Xva)[:, 1], atol=1e-6)
    m_raw = metrics(yva, p_va)
    refit_id = log_row(log_path, {
        "model": "xgboost", "timestamp": ts, "val_auc": m_raw["auc"], "val_brier": m_raw["brier"], "val_ks": m_raw["ks"],
        "params_json": json.dumps({**base, "stage": "refit_early_stopped", "selected_cv_trial": sel["trial_id"],
                                   **sel["params"], **FIXED, "n_estimators_cap": ES_CAP,
                                   "early_stopping_rounds": ES_ROUNDS, "best_iteration": best_it,
                                   "n_trees": best_it + 1, "fit_on": "train; early stopping on validation",
                                   "uncalibrated": True})})

    cal = {}
    for method in ["isotonic", "platt"]:
        c = Calibrator(method).fit(p_va, yva)
        pc = c.predict(p_va)
        mc = metrics(yva, pc)
        ob = oof_brier(method, p_va, yva)
        tid = log_row(log_path, {
            "model": f"xgboost+{method}", "timestamp": ts, "val_auc": mc["auc"], "val_brier": mc["brier"],
            "val_ks": mc["ks"],
            "params_json": json.dumps({**base, "stage": "calibration", "method": method, "base_trial": refit_id,
                                       "fit_on": "all validation rows", "val_metrics": "in-sample on validation",
                                       "val_brier_oof_5fold": ob})})
        cal[method] = {"cal": c, "p": pc, "metrics": mc, "oof_brier": ob, "trial_id": tid}
    chosen = min(cal, key=lambda k: (cal[k]["oof_brier"], k))
    insample_choice = min(cal, key=lambda k: (cal[k]["metrics"]["brier"], k))
    pc = cal[chosen]["p"]

    # cut-off: approval rate = scorecard's, on the raw score (same order as calibrated PD)
    n_appr = int(round(TARGET_RATE[v] * len(yva)))
    ps = np.sort(p_va)
    t_raw = float(ps[n_appr - 1])
    assert ps[n_appr] > t_raw, "tie at the cut-off"
    approve = p_va <= t_raw
    assert approve.sum() == n_appr
    main_dec = decision_stats(yva, approve)
    pd_at_cut = float(cal[chosen]["cal"].predict(np.array([t_raw]))[0])
    # sensitivity: cost rule 5:1 on the calibrated PD
    cc = cost_cutoff(yva, pc)
    sens_dec = decision_stats(yva, pc <= cc["pd_cutoff"])
    assert abs(sens_dec["cost_per_client_5to1"] - cc["cost_per_client"]) < 1e-12
    return {"version": v, "features": feats, "cv": cv, "selected": sel, "booster": booster, "best_iteration": best_it,
            "refit_trial": refit_id, "p_va": p_va, "m_raw": m_raw, "cal": cal, "chosen": chosen,
            "insample_choice": insample_choice, "p_cal": pc, "t_raw": t_raw, "pd_at_cut": pd_at_cut,
            "n_approve": n_appr, "main": main_dec, "cost": cc, "sens": sens_dec}


def scorecard_val(va):
    assert sha256(SCORECARD) == SCORECARD_SHA256
    sc = joblib.load(SCORECARD)
    b = pd.read_csv(BASELINE_VAL).set_index("version")
    out = {}
    for v in ["without", "with"]:
        s = sc["versions"][v]
        p = s["model"].predict_proba(s["encoder"].transform(va[s["features"]]))[:, 1]
        m = metrics(va["default"], p)
        assert abs(m["auc"] - b.loc[v, "AUC"]) < 1e-12 and abs(m["brier"] - b.loc[v, "Brier"]) < 1e-12
        assert round(float(b.loc[v, "approval_rate"]), 6) == TARGET_RATE[v], (v, b.loc[v, "approval_rate"])
        dec = decision_stats(va["default"], p <= b.loc[v, "pd_cutoff"])
        assert abs(dec["approval_rate"] - b.loc[v, "approval_rate"]) < 1e-12
        out[v] = {"p": p, "m": m, "dec": dec, "trial_id": b.loc[v, "trial_id"], "pd_cutoff": float(b.loc[v, "pd_cutoff"])}
    return out


def results_table(res, sc, n):
    rows = []
    for v in ["without", "with"]:
        s, r = sc[v], res[v]
        rows.append({"version": v, "model": "woe_scorecard (baseline)", "row_type": "main", "trial_id": s["trial_id"],
                     "calibration": "none (logistic)", "cutoff_rule": "cost 5:1 on validation (scorecard main)",
                     "n": n, "AUC": s["m"]["auc"], "KS": s["m"]["ks"], "Brier_before_cal": s["m"]["brier"],
                     "brier_cal_in_sample": None, "brier_cal_crossfit_5fold": None, "pd_cutoff": s["pd_cutoff"],
                     "raw_score_cutoff": None, "pd_at_cutoff_display_only": None, **s["dec"]})
        mc = r["cal"][r["chosen"]]["metrics"]
        ob = r["cal"][r["chosen"]]["oof_brier"]
        rows.append({"version": v, "model": "xgboost", "row_type": "main",
                     "trial_id": f"{r['refit_trial']}+{r['cal'][r['chosen']]['trial_id']}",
                     "calibration": r["chosen"], "cutoff_rule": "approval rate = scorecard's (frozen); " + DECISION_RULE, "n": n,
                     "AUC": r["m_raw"]["auc"], "KS": r["m_raw"]["ks"], "Brier_before_cal": r["m_raw"]["brier"],
                     "brier_cal_in_sample": mc["brier"], "brier_cal_crossfit_5fold": ob, "pd_cutoff": None,
                     "raw_score_cutoff": r["t_raw"], "pd_at_cutoff_display_only": r["pd_at_cut"], **r["main"]})
        rows.append({"version": v, "model": "xgboost", "row_type": "sensitivity",
                     "trial_id": f"{r['refit_trial']}+{r['cal'][r['chosen']]['trial_id']}",
                     "calibration": r["chosen"], "cutoff_rule": "cost 5:1 on calibrated PD (sensitivity only)",
                     "n": n, "AUC": r["m_raw"]["auc"], "KS": r["m_raw"]["ks"], "Brier_before_cal": r["m_raw"]["brier"],
                     "brier_cal_in_sample": mc["brier"], "brier_cal_crossfit_5fold": ob,
                     "pd_cutoff": r["cost"]["pd_cutoff"], "raw_score_cutoff": None, "pd_at_cutoff_display_only": None,
                     **r["sens"]})
    df = pd.DataFrame(rows)
    num = ["AUC", "KS", "Brier_before_cal", "approval_rate", "default_rate_approved",
           "missed_defaults", "wrongly_declined", "cost_per_client_5to1"]
    key = lambda v, m, t: df[(df.version == v) & (df.model == m) & (df.row_type == t)].iloc[0]
    diffs = []
    for m, t in [("woe_scorecard (baseline)", "main"), ("xgboost", "main")]:
        a, b = key("with", m, t), key("without", m, t)
        diffs.append({"version": "with minus without", "model": m, "row_type": "difference (as measured)",
                      "note": ("calibrated Brier difference omitted: different calibrators (isotonic vs Platt), "
                               "not a model difference" if m == "xgboost" else None),
                      "n": n, **{c: (None if pd.isna(a[c]) or pd.isna(b[c]) else float(a[c]) - float(b[c])) for c in num}})
    for v in ["without", "with"]:
        a, b = key(v, "xgboost", "main"), key(v, "woe_scorecard (baseline)", "main")
        diffs.append({"version": v, "model": "xgboost minus scorecard", "row_type": "difference (as measured)", "n": n,
                      **{c: (None if pd.isna(a[c]) or pd.isna(b[c]) else float(a[c]) - float(b[c])) for c in num}})
    return pd.concat([df, pd.DataFrame(diffs)], ignore_index=True)


def write_report_notes(run_dir, res, plateau):
    """notes_for_report.csv = report/notes_for_report.csv byte for byte + G3 round 2 notes (numbers from this run)."""
    raw = (ROOT / "report" / "notes_for_report.csv").read_bytes()
    eol = "\r\n" if b"\r\n" in raw else "\n"
    assert raw.decode("utf-8").endswith(eol)
    c = {v: {k: (x["oof_brier"], x["metrics"]["brier"]) for k, x in r["cal"].items()} for v, r in res.items()}
    pw = plateau["without"]
    notes = [
        ("XGBoost calibration rule",
         f"{CALIBRATION_REPORT_RULE} Without: isotonic {c['without']['isotonic'][0]:.6f} vs Platt "
         f"{c['without']['platt'][0]:.6f} cross-fitted (in-sample {c['without']['isotonic'][1]:.6f} vs "
         f"{c['without']['platt'][1]:.6f}) -> {res['without']['chosen']}. With: isotonic "
         f"{c['with']['isotonic'][0]:.6f} vs Platt {c['with']['platt'][0]:.6f} cross-fitted (in-sample "
         f"{c['with']['isotonic'][1]:.6f} vs {c['with']['platt'][1]:.6f}) -> {res['with']['chosen']}; the in-sample "
         f"Brier would have picked isotonic."),
        ("XGBoost decision rule and isotonic plateau",
         f"Both XGBoost versions decide on the uncalibrated score: {DECISION_RULE}. The calibrated PD at the cut-off is "
         f"display-only. In 'without' (isotonic) {pw['n_validation_at_that_pd']} validation clients share the calibrated "
         f"PD {100 * pw['calibrated_pd_at_cutoff']:.2f}%: {pw['approved_by_raw_score']} are approved and "
         f"{pw['declined_by_raw_score']} declined by the raw score. Applying the calibrated PD as a cut-off would approve "
         f"{100 * pw['approval_rate_if_calibrated_pd_used_as_cutoff']:.2f}% instead of "
         f"{100 * pw['approval_rate_raw_rule']:.2f}%."),
        ("Calibrated Brier: with minus without",
         "The calibrated Brier is in-sample on validation (cross-fitted values reported alongside). 'With' uses Platt and "
         "'without' isotonic, so the with-minus-without calibrated Brier is not a model difference and is not cited."),
    ]
    with open(run_dir / "notes_for_report.csv", "wb") as fh:
        fh.write(raw)
    with open(run_dir / "notes_for_report.csv", "a", encoding="utf-8", newline="") as fh:
        csv.writer(fh, lineterminator=eol).writerows(notes)


def main(run_dir, resume=False):
    run_dir = Path(run_dir); run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "trials_log.csv"
    # ---- preflight (no model fits): data, targets, scorecard, templates, prior logs
    tr, va = load()
    for v, f in VERSIONS.items():
        assert all(c in tr.columns for c in f), v
        assert all(c in TEMPLATED or is_banned(c) for c in f), v
    assert [c for c in VERSIONS["with"] if is_banned(c)] == ["SEX", "AGE"]
    assert not any(is_banned(c) for c in VERSIONS["without"])
    sc = scorecard_val(va)
    cfgs = configs()
    _check_prior()
    ckpt = run_dir / "fits_checkpoint.joblib"
    if resume:  # post-processing only: reuse the logged fits, never refit
        assert ckpt.exists() and log_path.exists()
        ts, res = joblib.load(ckpt)
    else:
        ts = datetime.now().isoformat(timespec="seconds")
        init_log(log_path)
        res = {}
        for v in ["without", "with"]:
            res[v] = run_version(v, tr, va, log_path, ts, cfgs)
            joblib.dump((ts, res), ckpt)  # every fit above is already logged

    # ---- outputs
    res_df = results_table(res, sc, len(va))
    res_df.to_csv(run_dir / "results_val.csv", index=False)
    bundles = {}
    for v, r in res.items():
        bundles[v] = {"booster": r["booster"], "features": r["features"], "banned": list(BANNED),
                      "allowed_reason_features": None, "calibrator": r["cal"][r["chosen"]]["cal"],
                      "calibration_method": r["chosen"], "raw_score_cutoff": r["t_raw"],
                      "pd_at_cutoff_display_only": r["pd_at_cut"], "decision_rule": DECISION_RULE,
                      "cutoff_choice_rule": CUTOFF_RULE,
                      "target_approval_rate": TARGET_RATE[v], "val_approval_rate": r["main"]["approval_rate"],
                      "cost_rule_pd_cutoff_sensitivity": r["cost"]["pd_cutoff"],
                      "params": {**r["selected"]["params"], **FIXED}, "best_iteration": r["best_iteration"],
                      "n_trees": r["best_iteration"] + 1, "cv_trial": r["selected"]["trial_id"],
                      "refit_trial": r["refit_trial"], "calibration_trial": r["cal"][r["chosen"]]["trial_id"]}
        bundles[v]["allowed_reason_features"] = allowed_features(bundles[v])
    art = {"round": ROUND, "seed": SEED, "versions": bundles, "scorecard_path": SCORECARD.relative_to(ROOT).as_posix(),
           "scorecard_sha256": SCORECARD_SHA256, "selection_rule": SELECTION_RULE, "refit_rule": REFIT_RULE,
           "calibration_rule": CALIBRATION_RULE, "calibration_rule_report": CALIBRATION_REPORT_RULE,
           "decision_rule": DECISION_RULE, "cutoff_rule": CUTOFF_RULE, "search_space": SPACE,
           "fit_on": "XGBoost: train (CV on train), early stopping on validation; calibrator and cut-off: validation",
           "reasons_function": "src.reasons.top3_reasons(model_bundle=art['versions'][v], X_rows)"}
    joblib.dump(art, run_dir / "model.joblib")

    # ---- reasons demo: 20 declined VALIDATION clients, "with" model
    b = bundles["with"]
    declined = va.loc[res["with"]["p_va"] > b["raw_score_cutoff"]]
    samp = declined.sample(20, random_state=SEED)
    rf = reasons_frame(b, samp, ids=samp["ID"].tolist())
    rf.insert(1, "pd_calibrated", b["calibrator"].predict(predict_raw(b["booster"], samp[b["features"]])))
    rf.insert(1, "decision", "declined")
    fcols = [f"reason_{k}_feature" for k in (1, 2, 3)]
    assert len(rf) == 20 and rf[fcols].notna().all().all() and not rf[fcols].map(is_banned).any().any()
    rf.to_csv(run_dir / "reasons_val_sample.csv", index=False)
    # how often a banned input would have been in the unfiltered top 3 (all declined validation clients)
    sv = np.asarray(shap.TreeExplainer(b["booster"]).shap_values(declined[b["features"]]))
    top = np.array(b["features"])[np.argsort(-sv, axis=1, kind="stable")[:, :3]]
    n_banned_top3 = int(np.isin(top, ["SEX", "AGE"]).any(axis=1).sum())

    plateau = {}
    for v, r in res.items():
        # float32 isotonic output: adjacent plateaus differing by ~1e-8 show the same PD to the client -> tolerance 1e-6
        tie = np.abs(r["p_cal"] - r["pd_at_cut"]) <= 1e-6
        appr = r["p_va"] <= r["t_raw"]
        plateau[v] = {"calibrated_pd_at_cutoff": r["pd_at_cut"], "n_validation_at_that_pd": int(tie.sum()),
                      "tolerance": 1e-6, "n_validation_exactly_equal": int((r["p_cal"] == r["pd_at_cut"]).sum()),
                      "approved_by_raw_score": int((tie & appr).sum()), "declined_by_raw_score": int((tie & ~appr).sum()),
                      "approval_rate_raw_rule": float(appr.mean()),
                      "approval_rate_if_calibrated_pd_used_as_cutoff": float((r["p_cal"] <= r["pd_at_cut"]).mean())}
    write_report_notes(run_dir, res, plateau)

    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    card = {
        "name": "P7 XGBoost default model (G3 round 2, staged, not promoted)", "round": ROUND, "created": ts,
        "git_head": git, "code": "src/model.py, src/reasons.py", "seed": SEED,
        "libraries": {"python": sys.version.split()[0], "xgboost": xgb.__version__, "scikit-learn": sklearn.__version__,
                      "shap": shap.__version__, "numpy": np.__version__, "pandas": pd.__version__},
        "data": {"source": "UCI Default of Credit Card Clients (id 350)", "train_rows": len(tr), "validation_rows": len(va),
                 "test_rows_used": 0, "label": "default next month (Oct 2005)"},
        "intended_use": "Course project: estimate the probability of default next month and approve/decline at a frozen cut-off; reasons from src.reasons.top3_reasons.",
        "rules": {"selection": SELECTION_RULE, "refit": REFIT_RULE, "calibration": CALIBRATION_RULE,
                  "calibration_report": CALIBRATION_REPORT_RULE, "decision": DECISION_RULE, "cutoff": CUTOFF_RULE,
                  "cost_sensitivity": "approve if calibrated PD <= t; t minimises 5 x missed defaults + 1 x wrongly declined goods on validation; ties -> higher approval"},
        "banned_reason_features": list(BANNED) + ["anything derived from them: word-start match on stems SEX, AGE, EDU, MARIT, MARRI, GENDER, MALE, FEMALE (src.reasons.is_banned)"],
        "scorecard": {"path": art["scorecard_path"], "sha256": SCORECARD_SHA256},
        "versions": {}, "limitations": [
            "Validation is used three times (early stopping, calibration, cut-off), so validation metrics are optimistic; the one test pass (G4) gives the unbiased estimate.",
            "The 'with' version uses SEX and AGE as inputs; their SHAP contributions influence the decision but are never shown as reasons.",
            "One cross-section (Taiwan 2005); not validated for other periods or populations.",
            "Decisions use the uncalibrated score (raw_score_cutoff); the calibrated PD is display-only. In 'without' (isotonic) "
            "%d validation clients share the calibrated PD %.2f%% at the cut-off: %d approved, %d declined by raw score; using "
            "the calibrated PD as the cut-off would approve %.2f%% instead of %.2f%%." % (
                plateau["without"]["n_validation_at_that_pd"], 100 * plateau["without"]["calibrated_pd_at_cutoff"],
                plateau["without"]["approved_by_raw_score"], plateau["without"]["declined_by_raw_score"],
                100 * plateau["without"]["approval_rate_if_calibrated_pd_used_as_cutoff"],
                100 * plateau["without"]["approval_rate_raw_rule"]),
            "The with-minus-without calibrated Brier compares different calibrators (isotonic vs Platt) and is not a model difference."]}
    for v, r in res.items():
        card["versions"][v] = {
            "features": r["features"], "n_features": len(r["features"]), "selected_params": r["selected"]["params"],
            "cv_trial": r["selected"]["trial_id"], "cv_auc_mean": r["selected"]["cv_auc_mean"],
            "cv_auc_sd": r["selected"]["cv_auc_sd"], "best_iteration": r["best_iteration"], "refit_trial": r["refit_trial"],
            "calibration": {k: {"trial_id": c["trial_id"], "val_brier_in_sample": c["metrics"]["brier"],
                                "val_brier_oof_5fold": c["oof_brier"]} for k, c in r["cal"].items()},
            "calibration_chosen": r["chosen"], "calibration_choice_if_in_sample_brier": r["insample_choice"],
            "validation": {"auc": r["m_raw"]["auc"], "ks": r["m_raw"]["ks"], "brier_uncalibrated": r["m_raw"]["brier"],
                           "brier_cal_in_sample": r["cal"][r["chosen"]]["metrics"]["brier"],
                           "brier_cal_crossfit_5fold": r["cal"][r["chosen"]]["oof_brier"]},
            "cutoff": {"decision_rule": DECISION_RULE, "raw_score_cutoff": r["t_raw"],
                       "pd_at_cutoff_display_only": r["pd_at_cut"], "target_approval_rate": TARGET_RATE[v],
                       "validation_approval_rate": r["main"]["approval_rate"], "calibrated_pd_plateau": plateau[v]},
            "cost_rule_sensitivity": {"pd_cutoff": r["cost"]["pd_cutoff"], "approval_rate": r["sens"]["approval_rate"],
                                      "cost_per_client": r["sens"]["cost_per_client_5to1"]}}
    card["reasons_validation_demo"] = {"file": "reasons_val_sample.csv", "version": "with", "n": 20,
                                       "banned_in_returned_reasons": 0,
                                       "declined_validation_clients": int(len(declined)),
                                       "declined_with_SEX_or_AGE_in_unfiltered_top3": n_banned_top3}
    (run_dir / "model_card.json").write_text(json.dumps(card, indent=1, default=float), encoding="utf-8")
    joblib.dump({"cv": {v: r["cv"] for v, r in res.items()}}, run_dir / "cv_results.joblib")
    print(res_df.to_string())
    print(json.dumps({v: {"selected": r["selected"]["params"], "cv": r["selected"]["trial_id"],
                          "cv_auc": r["selected"]["cv_auc_mean"], "best_it": r["best_iteration"],
                          "cal": r["chosen"], "insample_choice": r["insample_choice"],
                          "briers": {k: (c["metrics"]["brier"], c["oof_brier"]) for k, c in r["cal"].items()}}
                      for v, r in res.items()}, indent=1))
    print("declined val (with):", len(declined), "with SEX/AGE in unfiltered top3:", n_banned_top3)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--resume", action="store_true", help="outputs only, from fits_checkpoint.joblib")
    a = ap.parse_args()
    main(a.run_dir, a.resume)
