"""G2 rounds 3 and 4 (Step 5): WoE scorecard, two versions ("without" / "with" SEX and AGE).

Round 3 (--round r3, reproduces G2-023..G2-046): 19 raw + 5 engineered features; IV < 0.02 dropped in both versions.
Round 4 (--round r4, user-approved changes): util_latest dropped from both versions (wrong-signed in round 3,
competes with util_avg_6m); in the "with" version only, SEX and AGE are exempt from the IV filter.

Train + validation rows only; test rows are never read. Bins, WoE, IV and the logistic regression are
fitted on train; C and the cost-rule cut-off are chosen on validation.

    .venv\\Scripts\\python.exe -m src.scorecard --round r3 --run-dir <run> --prior-log <G2r2 run>\\trials_log.csv
    .venv\\Scripts\\python.exe -m src.scorecard --round r4 --run-dir <run> --prior-log <G2r3 run>\\trials_log.csv
"""
import argparse, json
from datetime import datetime
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from src.woe import WoEEncoder
from src.baseline import (load_train_val, metrics, scorecard, write_log, ROOT, SEED,
                          C_GRIDS, TIE_TOL, SELECTION_RULE, PDO, BASE_SCORE, BASE_ODDS)

RAW19 = ["LIMIT_BAL", "PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6",
         *[f"BILL_AMT{i}" for i in range(1, 7)], *[f"PAY_AMT{i}" for i in range(1, 7)]]
ENG5 = ["util_latest", "util_avg_6m", "pay_ratio", "worst_delay", "bill_trend"]  # n_months_delayed dropped
VERSIONS = {"without": RAW19 + ENG5, "with": RAW19 + ENG5 + ["SEX", "AGE"]}
NEVER_INPUTS = ["EDUCATION", "MARRIAGE", "age_band", "n_months_delayed"]
SHAPES = {"util_latest": "special_le0", "util_avg_6m": "special_le0", "SEX": "categorical"}
MAX_BINS, INIT_BINS, MIN_BIN_FRAC, IV_MIN = 6, 20, 0.05, 0.02
BINS_RULE = (f"train-only; monotone WoE, <= {MAX_BINS} bins, >= {MIN_BIN_FRAC:.0%} rows per bin, start "
             f"{INIT_BINS} quantiles; util_*: special bin <= 0 + <= {MAX_BINS - 1} monotone bins; SEX categorical")
C_GRID = C_GRIDS["r2"]  # 1e-4 .. 100
COST_FN, COST_FP = 5, 1  # missed default : wrong decline
CUTOFF_RULE = ("approve if PD <= t; t over all distinct validation PDs; minimise 5*missed defaults + "
               "1*wrongly declined goods; ties -> higher approval rate")
# round-specific configuration; r3 values are exactly those used for G2-023..G2-046
ENG4 = [c for c in ENG5 if c != "util_latest"]
BINS_RULE_R4 = (f"train-only; monotone WoE, <= {MAX_BINS} bins, >= {MIN_BIN_FRAC:.0%} rows per bin, start "
                f"{INIT_BINS} quantiles; util_avg_6m: special bin <= 0 + <= {MAX_BINS - 1} monotone bins; SEX categorical")
ROUNDS = {
    "r3": {"versions": VERSIONS, "iv_exempt": {"without": [], "with": []}, "bins_rule": BINS_RULE,
           "fs_label": "raw19+eng5"},
    "r4": {"versions": {"without": RAW19 + ENG4, "with": RAW19 + ENG4 + ["SEX", "AGE"]},
           "iv_exempt": {"without": [], "with": ["SEX", "AGE"]}, "bins_rule": BINS_RULE_R4,
           "fs_label": "raw19+eng4"},
}
FACTOR = PDO / np.log(2)
OFFSET = BASE_SCORE - FACTOR * np.log(BASE_ODDS)


def load():
    tr, va = load_train_val("raw19_eng6")
    s = pd.read_csv(ROOT / "data" / "clean" / "split.csv")
    ids = s.loc[s["split"].isin(["train", "validation"]), "ID"].tolist()
    p = pd.read_parquet(ROOT / "data" / "clean" / "protected.parquet", columns=["ID", "SEX", "AGE"],
                        filters=[("ID", "in", ids)])
    assert len(p) == 24000
    # credit.parquet also carries SEX/AGE; drop them so the only source is protected.parquet
    tr = tr.drop(columns=["SEX", "AGE"]).merge(p, on="ID", how="left", validate="1:1")
    va = va.drop(columns=["SEX", "AGE"]).merge(p, on="ID", how="left", validate="1:1")
    assert tr[["SEX", "AGE"]].notna().all().all() and va[["SEX", "AGE"]].notna().all().all()
    return tr, va


def cost_cutoff(y, p):
    y = np.asarray(y); p = np.asarray(p)
    o = np.argsort(p, kind="mergesort"); ps, ys = p[o], y[o]
    uniq = np.unique(ps)
    # approving all rows with PD <= t: cumulative counts at the last index of each distinct PD
    idx = np.searchsorted(ps, uniq, side="right")
    bad_appr = np.concatenate([[0], np.cumsum(ys)])[idx]
    good_appr = idx - bad_appr
    cost = COST_FN * bad_appr + COST_FP * ((len(y) - y.sum()) - good_appr)
    t_all = np.concatenate([[-np.inf], uniq]); idx_all = np.concatenate([[0], idx])
    cost_all = np.concatenate([[COST_FP * (len(y) - y.sum())], cost])
    best = cost_all.min()
    k = int(np.max(np.where(cost_all == best)[0]))  # tie -> higher approval
    return {"pd_cutoff": float(t_all[k]), "approval_rate": idx_all[k] / len(y), "cost": float(best),
            "cost_per_client": float(best) / len(y)}


def pd_to_score(p):
    return OFFSET + FACTOR * np.log((1 - p) / p)


def run_version(version, tr, va, ts, rnd="r3", log_fn=None):
    cfg = ROUNDS[rnd]
    feats0 = cfg["versions"][version]
    exempt = cfg["iv_exempt"][version]
    assert not set(feats0) & set(NEVER_INPUTS)
    shapes = {k: v for k, v in SHAPES.items() if k in feats0}
    enc0 = WoEEncoder(max_bins=MAX_BINS, shapes=shapes, init_bins=INIT_BINS).fit(tr[feats0], tr["default"])
    iv = enc0.iv_
    kept = [c for c in feats0 if iv[c] >= IV_MIN or c in exempt]
    dropped = [c for c in feats0 if c not in kept]
    iv_rows = [{"version": version, "feature": c, "IV": float(iv[c]), "n_bins": len(enc0.woe_[c]),
                "status": ("kept (IV-exempt)" if iv[c] < IV_MIN else "kept") if c in kept else "dropped"}
               for c in feats0]
    # refit the encoder on the kept features only (bins are per-feature, so identical to enc0's)
    enc = WoEEncoder(max_bins=MAX_BINS, shapes={k: v for k, v in shapes.items() if k in kept},
                     init_bins=INIT_BINS).fit(tr[kept], tr["default"])
    Wtr, Wva = enc.transform(tr[kept]), enc.transform(va[kept])
    fits, trials = {}, []
    for C in C_GRID:
        lr = LogisticRegression(C=C, solver="lbfgs", max_iter=5000, random_state=SEED).fit(Wtr, tr["default"])
        m = metrics(va["default"], lr.predict_proba(Wva)[:, 1])
        fits[C] = (lr, m)
        params = {"version": version, "C": C, "penalty": "l2",
                  "feature_set": f"{cfg['fs_label']}{'+SEX+AGE' if version == 'with' else ''}",
                  "n_features_before_iv": len(feats0), "n_features": len(kept),
                  "iv_min": IV_MIN, "bins_rule": cfg["bins_rule"]}
        if rnd != "r3":  # r3 rows stay byte-identical; later rounds also record the round and exemptions
            params.update({"round": rnd, "iv_exempt": exempt, "dropped_vs_r3": ["util_latest"]})
        trials.append({"model": "woe_scorecard", "val_auc": m["auc"], "val_brier": m["brier"], "val_ks": m["ks"],
                       "timestamp": ts, "C": C, "params_json": json.dumps(params)})
    if log_fn is not None:  # log every fit of this version before any post-processing can fail
        log_fn(trials)
    best = max(m["auc"] for _, m in fits.values())
    C_best = min(C for C, (_, m) in fits.items() if m["auc"] >= best - TIE_TOL)
    lr, m = fits[C_best]
    signs = {c: float(b) for c, b in zip(kept, lr.coef_[0])}
    wrong = {c: b for c, b in signs.items() if b >= 0}
    p_va = lr.predict_proba(Wva)[:, 1]
    cut = cost_cutoff(va["default"], p_va)
    cut["score_cutoff"] = float(pd_to_score(cut["pd_cutoff"]))
    pts, meta = scorecard(enc, lr)
    t = enc.table_.merge(pts, on=["feature", "bin"])
    t["bin_label"] = [f"({lo:g}, {hi:g}]" for lo, hi in zip(t.lower_excl, t.upper_incl)]
    # check: summed points reproduce offset + factor * ln(odds good) on validation
    B = enc.bin_index(va[kept])
    total = sum(pts.set_index(["feature", "bin"]).loc[list(zip([c] * len(B), B[c]))]["points"].to_numpy()
                for c in kept)
    assert np.max(np.abs(total - pd_to_score(p_va))) < 0.01 * len(kept) + 1e-6
    return {"version": version, "features_in": feats0, "features": kept, "dropped": dropped, "iv_rows": iv_rows,
            "encoder": enc, "model": lr, "C": C_best, "metrics": m, "cutoff": cut, "coef": signs,
            "wrong_sign": wrong, "points": t, "trials": trials, "scorecard_meta": meta, "p_va": p_va}


def main(run_dir, prior_log, rnd="r3"):
    run_dir = Path(run_dir); run_dir.mkdir(parents=True, exist_ok=True)
    assert not (run_dir / "trials_log.csv").exists(), "trials_log.csv exists; refusing to append twice"
    tr, va = load()
    ts = datetime.now().isoformat(timespec="seconds")
    log_path = run_dir / "trials_log.csv"
    log_fn = lambda t: write_log(log_path, prior_log, t)  # first call copies prior_log, later calls append
    res = {v: run_version(v, tr, va, ts, rnd, log_fn) for v in ["without", "with"]}
    trials = res["without"]["trials"] + res["with"]["trials"]
    for r in res.values():
        r["trial_id"] = next(t["trial_id"] for t in r["trials"] if t["C"] == r["C"] and
                             json.loads(t["params_json"])["version"] == r["version"])
    rows = [{"version": v, "model": "woe_scorecard", "trial_id": r["trial_id"], "C": r["C"],
             "n_features": len(r["features"]), "split": "validation", "n": len(va),
             "AUC": r["metrics"]["auc"], "KS": r["metrics"]["ks"], "Brier": r["metrics"]["brier"],
             "pd_cutoff": r["cutoff"]["pd_cutoff"], "score_cutoff": r["cutoff"]["score_cutoff"],
             "approval_rate": r["cutoff"]["approval_rate"], "cost_per_client_5to1": r["cutoff"]["cost_per_client"],
             "n_wrong_sign": len(r["wrong_sign"])} for v, r in res.items()]
    pd.DataFrame(rows).to_csv(run_dir / "results_baseline_val.csv", index=False)
    pd.DataFrame([x for r in res.values() for x in r["iv_rows"]]).to_csv(run_dir / "iv_table.csv", index=False)
    pts = pd.concat([r["points"].assign(version=v) for v, r in res.items()])
    pts = pts.rename(columns={"woe": "WoE", "bin": "bin_index"})
    pts[["version", "feature", "bin_index", "bin_label", "n", "bad_rate", "WoE", "points"]].rename(
        columns={"bin_label": "bin"}).to_csv(run_dir / "scorecard_points.csv", index=False)
    art = {"seed": SEED, "round": rnd, "selection_rule": SELECTION_RULE, "cutoff_rule": CUTOFF_RULE,
           "bins_rule": ROUNDS[rnd]["bins_rule"], "iv_exempt": ROUNDS[rnd]["iv_exempt"],
           "c_grid": C_GRID, "iv_min": IV_MIN, "pdo": PDO, "base_score": BASE_SCORE, "base_odds": BASE_ODDS,
           "fit_on": "train (bins, WoE, IV, LR); C and cut-off on validation", "versions": {}}
    for v, r in res.items():
        art["versions"][v] = {"encoder": r["encoder"], "model": r["model"], "features": r["features"],
                              "features_before_iv": r["features_in"], "dropped_iv": r["dropped"],
                              "excluded": [c for c in ["SEX", "AGE"] if v == "without"] + NEVER_INPUTS,
                              "C": r["C"], "trial_id": r["trial_id"], "cutoff": r["cutoff"],
                              "points": r["points"], "scorecard_meta": r["scorecard_meta"], "coef": r["coef"]}
    joblib.dump(art, run_dir / "scorecard.joblib")
    if rnd == "r4":
        write_report_notes(run_dir, Path(prior_log).parent, res, tr)
    print(json.dumps({v: {"trial": r["trial_id"], "C": r["C"], "dropped": r["dropped"], "val": r["metrics"],
                          "cutoff": r["cutoff"], "wrong_sign": r["wrong_sign"], "coef": r["coef"]}
                      for v, r in res.items()}, indent=1, default=float))
    print("trials:", trials[0]["trial_id"], "..", trials[-1]["trial_id"])


def write_report_notes(run_dir, r3_dir, res, tr):
    """notes_for_report.csv (topic, note); every number is read from the r3 artefact or this run."""
    r3 = joblib.load(r3_dir / "scorecard.joblib")["versions"]
    b_ul = r3["without"]["coef"]["util_latest"]
    ivw = {r["feature"]: r["IV"] for r in res["with"]["iv_rows"]}
    t = res["without"]["encoder"].table_
    sp = t[(t.feature == "util_avg_6m") & (t.upper_incl == 0.0)].iloc[0]
    e = res["without"]["encoder"].edges_["PAY_0"]
    b = np.digitize([-2, -1, 0, 1], e[1:-1], right=True)
    assert b[1] == b[2], "PAY_0 -1 and 0 are no longer in one bin"
    pay0_bin = t[(t.feature == "PAY_0") & (t.bin == b[1])].iloc[0]
    bill = ", ".join(f"{c} {ivw[c]:.4f}" for c in [f"BILL_AMT{i}" for i in range(1, 7)])
    assert all(c in res["with"]["dropped"] and c in res["without"]["dropped"] for c in [f"BILL_AMT{i}" for i in range(1, 7)])
    notes = [
        ("util_latest dropped",
         f"util_latest is removed from both versions in this round. In round 3 its fitted coefficient on WoE was "
         f"{b_ul:+.3f}, the opposite of the expected (negative) sign, while util_avg_6m had {r3['without']['coef']['util_avg_6m']:+.3f}; "
         f"the two utilisation measures compete for the same information, so util_avg_6m is kept and util_latest dropped."),
        ("SEX and AGE: IV exemption",
         f"On train, SEX has IV {ivw['SEX']:.3f} and AGE has IV {ivw['AGE']:.3f}, both below the 0.02 threshold. "
         f"They are exempt from the IV filter in the 'with' version only, so that a with/without comparison exists; "
         f"the 'without' version is filtered as before."),
        ("util_avg_6m special bin",
         f"The util_avg_6m <= 0 special bin holds {int(sp.n)} of {len(tr)} train rows ({sp.pct:.1%}), below the 5% minimum "
         f"bin size; it is kept because the Step 5 spec requires a separate bin for zero or negative utilisation "
         f"(train default rate in the bin {sp.bad_rate:.1%})."),
        ("PAY_0 binning",
         f"Monotone binning puts PAY_0 = -1 (paid in full) and PAY_0 = 0 (revolving credit) in the same bin "
         f"({pay0_bin.pct:.1%} of train, default rate {pay0_bin.bad_rate:.1%}), so the scorecard gives them equal points."),
        ("BILL_AMT1-6 dropped",
         f"BILL_AMT1 to BILL_AMT6 are dropped in both versions for IV < 0.02 (train IV: {bill})."),
    ]
    pd.DataFrame(notes, columns=["topic", "note"]).to_csv(run_dir / "notes_for_report.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--prior-log", required=True)
    ap.add_argument("--round", choices=list(ROUNDS), default="r3")
    a = ap.parse_args()
    main(a.run_dir, a.prior_log, a.round)
