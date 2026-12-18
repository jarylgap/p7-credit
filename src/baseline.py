"""G2: WoE logistic scorecard baseline. Uses train + validation rows only (test rows are never read).

Round 1 (reproduces G2-001..G2-010):
    .venv\\Scripts\\python.exe -m src.baseline --run-dir <run> --features raw19 --c-grid r1
Round 2 (19 raw + 6 engineered features, extended C grid, prior trials copied verbatim):
    .venv\\Scripts\\python.exe -m src.baseline --run-dir <run> --features raw19_eng6 --c-grid r2 \\
        --prior-log report\\trials_log.csv --compare <round-1 run>\\baseline_val.csv
"""
import argparse, csv, json, re
from datetime import datetime
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss, roc_curve
from src.woe import WoEEncoder

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
PROTECTED = ["SEX", "AGE", "EDUCATION", "MARRIAGE", "age_band"]  # age_band: derived from AGE
EXCLUDE = ["ID", "default"] + PROTECTED  # protected attributes excluded from the scorecard by choice
ENGINEERED = ["util_latest", "util_avg_6m", "pay_ratio", "n_months_delayed", "worst_delay", "bill_trend"]
FEATURE_SETS = {"raw19": False, "raw19_eng6": True}  # name -> join engineered features?
# Utilisation has a U-shaped default rate: binned with a single-turning-point WoE constraint.
SHAPES = {"raw19": {}, "raw19_eng6": {"util_latest": "u_shape", "util_avg_6m": "u_shape"}}
C_GRIDS = {"r1": [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 100.0],
           "r2": [0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 100.0]}
MAX_BINS, MIN_BIN_FRAC = 10, 0.05
TIE_TOL = 0.0005
SELECTION_RULE = f"highest validation AUC; among C within {TIE_TOL} of the best, the smallest C"
PDO, BASE_SCORE, BASE_ODDS = 20, 600, 50  # 600 points at good:bad odds 50:1
LOG_COLS = ["trial_id", "model", "params_json", "val_auc", "val_brier", "val_ks", "timestamp"]


def load_train_val(feature_set="raw19"):
    s = pd.read_csv(ROOT / "data" / "clean" / "split.csv")
    s = s[s["split"].isin(["train", "validation"])]
    ids = s["ID"].tolist()
    df = pd.read_parquet(ROOT / "data" / "clean" / "credit.parquet", filters=[("ID", "in", ids)])
    df = df.merge(s, on="ID", how="inner", validate="1:1")
    if FEATURE_SETS[feature_set]:
        f = pd.read_parquet(ROOT / "data" / "clean" / "features.parquet", filters=[("ID", "in", ids)])
        assert list(f.columns) == ["ID"] + ENGINEERED, list(f.columns)
        df = df.merge(f, on="ID", how="inner", validate="1:1")
    assert set(df["split"]) == {"train", "validation"} and len(df) == len(s)
    tr = df[df.split == "train"].reset_index(drop=True)
    va = df[df.split == "validation"].reset_index(drop=True)
    assert (len(tr), len(va)) == (18000, 6000), (len(tr), len(va))
    return tr, va


def ks(y, p):
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(tpr - fpr))


def metrics(y, p):
    auc = roc_auc_score(y, p)
    return {"auc": auc, "gini": 2 * auc - 1, "ks": ks(y, p), "brier": brier_score_loss(y, p)}


def scorecard(enc, lr):
    factor = PDO / np.log(2)
    offset = BASE_SCORE - factor * np.log(BASE_ODDS)
    k = len(enc.features_)
    b0 = lr.intercept_[0]
    rows = []
    for c, b in zip(enc.features_, lr.coef_[0]):
        t = enc.table_[enc.table_.feature == c]
        for _, r in t.iterrows():
            # ln(odds good) = -(b0 + sum b_j * WoE_j); points spread the intercept evenly
            pts = -(b * r.woe + b0 / k) * factor + offset / k
            rows.append({"feature": c, "bin": int(r.bin), "points": round(float(pts), 2)})
    return pd.DataFrame(rows), {"pdo": PDO, "base_score": BASE_SCORE, "base_odds": BASE_ODDS,
                                "factor": factor, "offset": offset}


def _next_trial_no(lines):
    nums = [int(m.group(1)) for l in lines[1:] if (m := re.match(r"G2-(\d{3}),", l))]
    return max(nums, default=0) + 1


def write_log(log_path, prior_log, trials):
    """Existing rows are kept byte-for-byte (line endings included); new rows are appended."""
    if log_path.exists():
        raw = log_path.read_bytes()
    elif prior_log is not None:
        raw = Path(prior_log).read_bytes()
    else:
        raw = (",".join(LOG_COLS) + "\r\n").encode()
    text = raw.decode("utf-8")
    eol = "\r\n" if "\r\n" in text else "\n"
    if not text.endswith(eol):
        text += eol
    lines = text.splitlines()
    assert lines[0] == ",".join(LOG_COLS), lines[0]
    start = _next_trial_no(lines)
    with open(log_path, "w", encoding="utf-8", newline="") as fh:
        fh.write(text)
        w = csv.writer(fh, lineterminator=eol)
        for i, t in enumerate(trials):
            t["trial_id"] = f"G2-{start + i:03d}"
            w.writerow([t[c] if not isinstance(t[c], float) else repr(t[c]) for c in LOG_COLS])
    return trials


def main(run_dir, feature_set="raw19", c_grid="r1", prior_log=None, compare=None):
    run_dir = Path(run_dir); run_dir.mkdir(parents=True, exist_ok=True)
    tr, va = load_train_val(feature_set)
    feats = [c for c in tr.columns if c not in EXCLUDE + ["split"]]
    assert not set(feats) & set(PROTECTED)
    assert len(feats) == (25 if FEATURE_SETS[feature_set] else 19), feats
    shapes = SHAPES[feature_set]
    enc = WoEEncoder(max_bins=MAX_BINS, shapes=shapes).fit(tr[feats], tr["default"])
    Wtr, Wva = enc.transform(tr[feats]), enc.transform(va[feats])

    ts = datetime.now().isoformat(timespec="seconds")
    trials, fits = [], {}
    for C in C_GRIDS[c_grid]:
        lr = LogisticRegression(C=C, solver="lbfgs", max_iter=5000, random_state=SEED)
        lr.fit(Wtr, tr["default"])
        m = metrics(va["default"], lr.predict_proba(Wva)[:, 1])
        fits[C] = (lr, m)
        trials.append({"model": "woe_logreg",
                       "params_json": json.dumps({"C": C, "penalty": "l2", "max_bins": MAX_BINS,
                                                  "min_bin_frac": MIN_BIN_FRAC, "feature_set": feature_set,
                                                  "n_features": len(feats),
                                                  "non_monotone": {k: v for k, v in shapes.items()}}),
                       "val_auc": m["auc"], "val_brier": m["brier"], "val_ks": m["ks"], "timestamp": ts})
    trials = write_log(run_dir / "trials_log.csv", prior_log, trials)

    # selection rule (fixed before running): see SELECTION_RULE
    best = max(m["auc"] for _, m in fits.values())
    C_best = min(C for C, (_, m) in fits.items() if m["auc"] >= best - TIE_TOL)
    lr, m = fits[C_best]
    trial_best = next(t["trial_id"] for t, C in zip(trials, C_GRIDS[c_grid]) if C == C_best)

    rows = [{"label": f"round2_{feature_set}" if compare else feature_set, "model": "woe_logreg",
             "feature_set": feature_set, "n_features": len(feats), "trial_id": trial_best, "C": C_best,
             "split": "validation", "n": len(va),
             "AUC": m["auc"], "Gini": m["gini"], "KS": m["ks"], "Brier": m["brier"]}]
    if compare:
        r1 = pd.read_csv(compare).iloc[0]
        rows.append({"label": "round1_raw19 (G2 PASS, run 20261218-1428-G2)", "model": r1["model"],
                     "feature_set": "raw19", "n_features": 19, "trial_id": "G2-001", "C": r1["C"],
                     "split": r1["split"], "n": r1["n"], "AUC": r1["AUC"], "Gini": r1["Gini"],
                     "KS": r1["KS"], "Brier": r1["Brier"]})
    pd.DataFrame(rows).to_csv(run_dir / "baseline_val.csv", index=False)

    tab = enc.table_.copy()
    tab["coef"] = tab.feature.map(dict(zip(enc.features_, lr.coef_[0])))
    pts, sc_meta = scorecard(enc, lr)
    tab = tab.merge(pts, on=["feature", "bin"])
    tab.to_csv(run_dir / "woe_bins.csv", index=False)
    joblib.dump({"encoder": enc, "logreg": lr, "features": feats, "feature_set": feature_set,
                 "C": C_best, "trial_id": trial_best, "c_grid": C_GRIDS[c_grid], "selection_rule": SELECTION_RULE,
                 "excluded": EXCLUDE, "shapes": dict(enc.shapes_), "max_bins": MAX_BINS,
                 "min_bin_frac": MIN_BIN_FRAC, "scorecard_points": pts, "scorecard_meta": sc_meta,
                 "seed": SEED, "fit_on": "train (bins, WoE, LR); C selected on validation"},
                run_dir / "baseline.joblib")
    print(json.dumps({"feature_set": feature_set, "C": C_best, "trial": trial_best, "val": m,
                      "trials": [t["trial_id"] for t in trials], "n_train": len(tr), "n_val": len(va),
                      "iv": enc.iv_.round(4).to_dict()}, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--features", choices=list(FEATURE_SETS), default="raw19")
    ap.add_argument("--c-grid", choices=list(C_GRIDS), default="r1")
    ap.add_argument("--prior-log", default=None, help="trials log whose rows are copied verbatim first")
    ap.add_argument("--compare", default=None, help="round-1 baseline_val.csv to add as a labelled row")
    a = ap.parse_args()
    main(a.run_dir, a.features, a.c_grid, a.prior_log, a.compare)
