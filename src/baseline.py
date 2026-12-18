"""G2: WoE logistic scorecard baseline. Uses train + validation rows only.
Run: .venv\\Scripts\\python.exe -m src.baseline --run-dir <run folder>"""
import argparse, json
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
PROTECTED = ["SEX", "AGE", "EDUCATION", "MARRIAGE"]
EXCLUDE = ["ID", "default"] + PROTECTED  # protected attributes excluded from the scorecard by choice
C_GRID = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 100.0]
PDO, BASE_SCORE, BASE_ODDS = 20, 600, 50  # 600 points at good:bad odds 50:1


def load_train_val():
    s = pd.read_csv(ROOT / "data" / "clean" / "split.csv")
    s = s[s["split"].isin(["train", "validation"])]
    ids = s["ID"].tolist()
    df = pd.read_parquet(ROOT / "data" / "clean" / "credit.parquet", filters=[("ID", "in", ids)])
    df = df.merge(s, on="ID", how="inner", validate="1:1")
    assert set(df["split"]) == {"train", "validation"} and len(df) == len(s)
    return df[df.split == "train"].reset_index(drop=True), df[df.split == "validation"].reset_index(drop=True)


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


def main(run_dir):
    run_dir = Path(run_dir); run_dir.mkdir(parents=True, exist_ok=True)
    tr, va = load_train_val()
    feats = [c for c in tr.columns if c not in EXCLUDE + ["split"]]
    enc = WoEEncoder(max_bins=10).fit(tr[feats], tr["default"])
    Wtr, Wva = enc.transform(tr[feats]), enc.transform(va[feats])

    log_path = run_dir / "trials_log.csv"
    prev = pd.read_csv(log_path) if log_path.exists() else pd.DataFrame()
    start = len(prev)
    trials, fits = [], {}
    for i, C in enumerate(C_GRID):
        lr = LogisticRegression(C=C, solver="lbfgs", max_iter=2000, random_state=SEED)
        lr.fit(Wtr, tr["default"])
        m = metrics(va["default"], lr.predict_proba(Wva)[:, 1])
        fits[C] = (lr, m)
        trials.append({"trial_id": f"G2-{start + i + 1:03d}", "model": "woe_logreg",
                       "params_json": json.dumps({"C": C, "penalty": "l2", "max_bins": 10, "min_bin_frac": 0.05,
                                                  "features": f"non-protected ({len(feats)})"}),
                       "val_auc": m["auc"], "val_brier": m["brier"], "val_ks": m["ks"],
                       "timestamp": datetime.now().isoformat(timespec="seconds")})
    pd.concat([prev, pd.DataFrame(trials)], ignore_index=True).to_csv(log_path, index=False)

    # selection rule: highest val AUC; within 0.0005 of best, take the smallest C (strongest regularisation)
    best = max(m["auc"] for _, m in fits.values())
    C_best = min(C for C, (_, m) in fits.items() if m["auc"] >= best - 0.0005)
    lr, m = fits[C_best]

    pd.DataFrame([{"model": "woe_logreg", "C": C_best, "split": "validation", "n": len(va),
                   "AUC": m["auc"], "Gini": m["gini"], "KS": m["ks"], "Brier": m["brier"]}]
                 ).to_csv(run_dir / "baseline_val.csv", index=False)
    tab = enc.table_.copy()
    tab["coef"] = tab.feature.map(dict(zip(enc.features_, lr.coef_[0])))
    pts, sc_meta = scorecard(enc, lr)
    tab = tab.merge(pts, on=["feature", "bin"])
    tab.to_csv(run_dir / "woe_bins.csv", index=False)
    joblib.dump({"encoder": enc, "logreg": lr, "features": feats, "C": C_best, "excluded": EXCLUDE,
                 "scorecard_points": pts, "scorecard_meta": sc_meta, "seed": SEED,
                 "fit_on": "train (bins, WoE, LR); C selected on validation"},
                run_dir / "baseline.joblib")
    print(json.dumps({"C": C_best, "val": m, "n_train": len(tr), "n_val": len(va),
                      "iv_top10": enc.iv_.head(10).round(4).to_dict()}, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--run-dir", required=True)
    main(ap.parse_args().run_dir)
