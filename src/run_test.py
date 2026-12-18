"""G4 (Step 6, parts 4-7): the one test pass, and its rehearsal on validation. One code path.

    .venv\\Scripts\\python.exe -m src.run_test --split validation --out _workspace\\runs\\<rehearsal run>
    .venv\\Scripts\\python.exe -m src.run_test --split test --out _workspace\\runs\\<G4 run>   (once, user's go)

The split only selects rows. Nothing is fitted here: models come from models/model.joblib (XGBoost
"without" / "with", calibrators, frozen cut-offs) and models/scorecard.joblib (SHA-256 checked against
the bundle's scorecard_sha256). Decisions:
  - scorecard: approve if scorecard PD <= its frozen pd_cutoff (chosen on validation in G2);
  - XGBoost:   approve if raw (uncalibrated) PD <= raw_score_cutoff (frozen in G3); the calibrated PD
               is display-only. Sensitivity row: approve if calibrated PD <= the frozen cost-rule cut-off.
No cut-off, calibrator or bin is chosen on the evaluated split.

Order (user rule): verify hashes -> load the chosen split's rows by ID -> compute every result in
memory -> (test only) append one line to _workspace/test_access.log -> write all files at the end.
For --split validation the access log is never written; that is asserted.
"""
import argparse, hashlib, json, os, subprocess, sys, time
from datetime import datetime
from io import BytesIO
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sklearn, shap, xgboost as xgb
from sklearn.calibration import calibration_curve
from sklearn.metrics import roc_auc_score, brier_score_loss, roc_curve
from src.reasons import is_banned, reasons_frame

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models" / "model.joblib"
SCORECARD = ROOT / "models" / "scorecard.joblib"
SPLIT = ROOT / "data" / "clean" / "split.csv"
CREDIT = ROOT / "data" / "clean" / "credit.parquet"
FEATURES = ROOT / "data" / "clean" / "features.parquet"
PROTECTED_FILE = ROOT / "data" / "clean" / "protected.parquet"
G1_META = ROOT / "_workspace" / "runs" / "20261218-1407-G1" / "run_meta.json"
ACCESS_LOG = ROOT / "_workspace" / "test_access.log"
PROTECTED = ["SEX", "AGE", "age_band", "EDUCATION", "MARRIAGE"]
N_BOOT, N_CAL_BINS, SMALL_N, PLATEAU_TOL = 1000, 10, 300, 1e-6
COST_FN, COST_FP = 5, 1
VERSIONS = ["without", "with"]
CHOSEN = "without"  # chosen XGBoost model for SHAP (global plot, reasons, example decisions)
GROUPS = {"sex": ("SEX", {1: "male", 2: "female"}),
          "age_band": ("age_band", {"20s": "20s", "30s": "30s", "40s": "40s", "50+": "50+"}),
          "education": ("EDUCATION", {1: "1 graduate school", 2: "2 university", 3: "3 high school", 4: "4 other"})}
OUTPUTS = ["results_test.csv", "calibration_plot.png", "fairness_table.csv", "expected_loss.csv",
           "shap_global_importance.png", "reasons_declined.csv", "example_decisions.csv", "run_summary.json"]
EXAMPLE_RULE = {"approved": "approved client with the median raw score among approved clients (lower middle; ties -> lowest ID)",
                "borderline": "client whose raw score is closest to raw_score_cutoff (ties -> lowest ID)",
                "declined": "declined client with the median raw score among declined clients (lower middle; ties -> lowest ID)"}


def sha256_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def sha256_ids(ids):
    return hashlib.sha256(",".join(map(str, sorted(int(i) for i in ids))).encode()).hexdigest()


def _log_state():
    return (ACCESS_LOG.exists(), sha256_file(ACCESS_LOG) if ACCESS_LOG.exists() else None,
            ACCESS_LOG.stat().st_mtime_ns if ACCESS_LOG.exists() else None)


# ------------------------------------------------------------------ checks and loading
def code_hashes(root=ROOT):
    return {"run_test_py_sha256": sha256_file(root / "src" / "run_test.py"),
            "reasons_py_sha256": sha256_file(root / "src" / "reasons.py")}


def preconditions(split, allow_second_test_run=False, access_log=None, root=None):
    """Checks that run before the test ID check and before any data row is read.
    test: (a) abort if the access log exists and is non-empty, unless allow_second_test_run (user approval in
    chat only; the override is written to the log at once); (b) abort if `git status --porcelain -- src models`
    is non-empty. validation: neither aborts (rehearsals run uncommitted code); the git state is recorded."""
    access_log = Path(access_log or ACCESS_LOG); root = Path(root or ROOT)
    info = {"allow_second_test_run": bool(allow_second_test_run), "override_line": None}
    if allow_second_test_run and split != "test":
        raise SystemExit("ABORT: --allow-second-test-run is only meaningful with --split test")
    prior = access_log.exists() and access_log.stat().st_size > 0
    info["access_log_had_entries"] = prior
    if split == "test" and prior:
        if not allow_second_test_run:
            raise SystemExit(f"ABORT: {access_log} already has an entry; the test set is used once. "
                             "A second run needs the user's approval in chat and --allow-second-test-run.")
        line = "\t".join([datetime.now().isoformat(timespec="seconds"), "SECOND_TEST_RUN_OVERRIDE",
                          "--allow-second-test-run used (user approval in chat required)"]) + "\n"
        with open(access_log, "a", encoding="utf-8") as fh:
            fh.write(line)
        info["override_line"] = line.strip()
    st = subprocess.run(["git", "status", "--porcelain", "--", "src", "models"], cwd=root,
                        capture_output=True, text=True, check=True).stdout.strip()
    info["git_status_src_models"] = st.splitlines()
    if split == "test" and st:
        raise SystemExit(f"ABORT: uncommitted changes in src/ or models/:\n{st}")
    info["git_head"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True,
                                      check=True).stdout.strip()
    info.update(code_hashes(root))
    return info


def check_test_ids():
    """Recompute SHA-256 over the sorted test IDs in split.csv (IDs only; no data row is read) and compare
    with the frozen hash from G1. Runs for both splits; aborts on mismatch."""
    frozen = json.loads(G1_META.read_text(encoding="utf-8"))["frozen"]["test_id_sha256"]
    s = pd.read_csv(SPLIT, usecols=["ID", "split"])
    got = sha256_ids(s.loc[s["split"] == "test", "ID"])
    if got != frozen:
        raise SystemExit(f"ABORT: test ID hash mismatch ({got} != frozen {frozen})")
    return s, frozen


def load_models():
    art = joblib.load(MODEL)
    sc_sha = sha256_file(SCORECARD)
    assert sc_sha == art["scorecard_sha256"], f"scorecard SHA-256 {sc_sha} != bundle {art['scorecard_sha256']}"
    sc = joblib.load(SCORECARD)
    return art, sc, sha256_file(MODEL), sc_sha


def load_rows(split_df, split, subset_n=None):
    """Rows of the chosen split only, selected by ID filter. Protected values come from protected.parquet."""
    ids = sorted(int(i) for i in split_df.loc[split_df["split"] == split, "ID"])
    if subset_n is not None:
        assert split == "validation", "subset only for validation (tests)"
        ids = ids[:subset_n]
    other = set(split_df.loc[split_df["split"] != split, "ID"].astype(int))
    assert not set(ids) & other
    flt = [("ID", "in", ids)]
    c = pd.read_parquet(CREDIT, filters=flt).drop(columns=[x for x in PROTECTED if x != "age_band"], errors="ignore")
    f = pd.read_parquet(FEATURES, filters=flt)
    p = pd.read_parquet(PROTECTED_FILE, columns=["ID"] + PROTECTED, filters=flt)
    df = c.merge(f, on="ID", how="inner", validate="1:1").merge(p, on="ID", how="inner", validate="1:1")
    df = df.sort_values("ID").reset_index(drop=True)
    for part in (c, f, p):
        assert sorted(part["ID"].astype(int)) == ids, "rows read do not match the chosen split's IDs"
    assert len(df) == len(ids) and df[PROTECTED].notna().all().all()
    return df, ids


# ------------------------------------------------------------------ metrics
def ks(y, p):
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(tpr - fpr))


def safe_auc(y, p):
    return float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan")


def decision_stats(y, approve):
    y = np.asarray(y); approve = np.asarray(approve, bool)
    missed = int((approve & (y == 1)).sum()); wrong = int((~approve & (y == 0)).sum())
    return {"approval_rate": float(approve.mean()), "n_approved": int(approve.sum()),
            "default_rate_approved": float(y[approve].mean()) if approve.any() else float("nan"),
            "missed_defaults": missed, "wrongly_declined": wrong,
            "cost_5to1": COST_FN * missed + COST_FP * wrong,
            "cost_per_client_5to1": (COST_FN * missed + COST_FP * wrong) / len(y)}


def score_all(df, art, sc):
    """Per model: ranking score (for AUC/KS), PD (for Brier/calibration), approve mask. No fitting."""
    out = {}
    for v in VERSIONS:
        s = sc["versions"][v]
        p = s["model"].predict_proba(s["encoder"].transform(df[s["features"]]))[:, 1]
        out[f"scorecard_{v}"] = {"version": v, "model": "woe_scorecard (baseline)", "rank": p, "pd": p,
                                 "approve": p <= s["cutoff"]["pd_cutoff"], "cutoff": float(s["cutoff"]["pd_cutoff"]),
                                 "cutoff_rule": "approve if scorecard PD <= pd_cutoff (frozen, cost 5:1 on validation in G2)",
                                 "trial_id": s["trial_id"]}
    for v in VERSIONS:
        b = art["versions"][v]
        raw = b["booster"].predict(xgb.DMatrix(df[b["features"]]))
        cal = b["calibrator"].predict(raw)
        out[f"xgboost_{v}"] = {"version": v, "model": "xgboost", "rank": raw, "pd": cal, "pd_uncal": raw,
                               "approve": raw <= b["raw_score_cutoff"], "cutoff": float(b["raw_score_cutoff"]),
                               "cutoff_rule": "approve if raw XGBoost PD <= raw_score_cutoff (frozen; approval rate = scorecard's on validation)",
                               "calibration": b["calibration_method"],
                               "trial_id": f"{b['refit_trial']}+{b['calibration_trial']}"}
    return out


# ------------------------------------------------------------------ result blocks
def results_table(y, S, art, split, boot):
    brier_basis = ("calibrated PD, in-sample on validation (calibrator fitted on these rows)" if split == "validation"
                   else "calibrated PD, out-of-sample")
    rows = []
    order = ["scorecard_without", "scorecard_with", "xgboost_without", "xgboost_with"]  # baseline first
    for k in order:
        m = S[k]
        rows.append({"split": split, "version": m["version"], "model": m["model"], "row_type": "main",
                     "trial_id": m["trial_id"], "calibration": m.get("calibration", "none (logistic)"),
                     "cutoff_rule": m["cutoff_rule"], "cutoff": m["cutoff"], "n": len(y),
                     "AUC": safe_auc(y, m["rank"]), "KS": ks(y, m["rank"]), "Brier": float(brier_score_loss(y, m["pd"])),
                     "brier_basis": "scorecard PD" if m["model"].startswith("woe") else brier_basis,
                     "Brier_uncalibrated": float(brier_score_loss(y, m["pd_uncal"])) if "pd_uncal" in m else None,
                     **decision_stats(y, m["approve"])})
    for v in VERSIONS:  # cost-rule 5:1 sensitivity, frozen cut-off from G3 (never chosen here)
        m, b = S[f"xgboost_{v}"], art["versions"][v]
        t = b.get("cost_rule_pd_cutoff_sensitivity")
        base = {"split": split, "version": v, "model": "xgboost", "row_type": "sensitivity", "trial_id": m["trial_id"],
                "calibration": m["calibration"], "n": len(y), "AUC": safe_auc(y, m["rank"]), "KS": ks(y, m["rank"]),
                "Brier": float(brier_score_loss(y, m["pd"])), "brier_basis": brier_basis,
                "Brier_uncalibrated": float(brier_score_loss(y, m["pd_uncal"]))}
        if t is None:
            rows.append({**base, "cutoff_rule": "cost 5:1 sensitivity: n/a (no frozen cut-off stored)"})
        else:
            rows.append({**base, "cutoff_rule": "approve if calibrated PD <= frozen cost-rule 5:1 cut-off (G3, validation); sensitivity only",
                         "cutoff": float(t), **decision_stats(y, m["pd"] <= t)})
    df = pd.DataFrame(rows)
    num = ["AUC", "KS", "approval_rate", "default_rate_approved", "missed_defaults", "wrongly_declined",
           "cost_per_client_5to1"]
    main = df[df.row_type == "main"].set_index(["version", "model"])
    diffs = []
    for v in VERSIONS:
        a, b = main.loc[(v, "xgboost")], main.loc[(v, "woe_scorecard (baseline)")]
        diffs.append({"split": split, "version": v, "model": "xgboost minus scorecard", "row_type": "difference (as measured)",
                      "n": len(y), **{c: float(a[c]) - float(b[c]) for c in num},
                      "Brier": float(a["Brier"]) - float(b["Brier"]),
                      "AUC_diff_ci95_low": boot[v]["ci95"][0], "AUC_diff_ci95_high": boot[v]["ci95"][1],
                      "AUC_diff_boot_mean": boot[v]["mean"], "AUC_diff_share_draws_le_0": boot[v]["share_le_0"],
                      "bootstrap": f"{N_BOOT} paired draws of clients (same draws for all models), seed {SEED}; percentile CI",
                      "note": "AUC of XGBoost on the raw score (calibration is monotone)"})
    for mod in ["woe_scorecard (baseline)", "xgboost"]:
        a, b = main.loc[("with", mod)], main.loc[("without", mod)]
        d = {"split": split, "version": "with minus without", "model": mod, "row_type": "difference (as measured)",
             "n": len(y), **{c: float(a[c]) - float(b[c]) for c in num}}
        if mod == "xgboost":
            d["Brier_uncalibrated"] = float(a["Brier_uncalibrated"]) - float(b["Brier_uncalibrated"])
            d["note"] = "calibrated Brier difference omitted: different calibrators (isotonic vs Platt), not a model difference"
        else:
            d["Brier"] = float(a["Brier"]) - float(b["Brier"])
        diffs.append(d)
    return pd.concat([df, pd.DataFrame(diffs)], ignore_index=True)


def bootstrap_auc_diff(y, S):
    rng = np.random.default_rng(SEED)
    n = len(y)
    d = {v: [] for v in VERSIONS}
    skipped = 0
    for _ in range(N_BOOT):
        i = rng.integers(0, n, n)
        yi = y[i]
        if len(np.unique(yi)) < 2:
            skipped += 1
            continue
        for v in VERSIONS:
            d[v].append(roc_auc_score(yi, S[f"xgboost_{v}"]["rank"][i]) - roc_auc_score(yi, S[f"scorecard_{v}"]["rank"][i]))
    out = {}
    for v in VERSIONS:
        a = np.array(d[v])
        out[v] = {"ci95": [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))], "mean": float(a.mean()),
                  "share_le_0": float((a <= 0).mean()), "n_draws": int(len(a)), "skipped_single_class": skipped}
    return out


def fairness_table(df, y, S, split):
    rows = []
    for k in ["scorecard_without", "scorecard_with", "xgboost_without", "xgboost_with"]:
        m = S[k]
        for gv, (col, labels) in GROUPS.items():
            g_rows = []
            for code, lab in labels.items():
                msk = (df[col] == code).to_numpy()
                yy, ap, pdv = y[msk], m["approve"][msk], m["pd"][msk]
                n = int(msk.sum())
                g_rows.append({
                    "split": split, "model": m["model"], "version": m["version"], "group_var": gv, "group": lab, "n": n,
                    "n_defaults": int(yy.sum()), "default_rate": float(yy.mean()) if n else float("nan"),
                    "approval_rate": float(ap.mean()) if n else float("nan"),
                    "tpr_repaid": float(ap[yy == 0].mean()) if (yy == 0).any() else float("nan"),
                    "approved_rate_among_defaulters": float(ap[yy == 1].mean()) if (yy == 1).any() else float("nan"),
                    "mean_pd": float(pdv.mean()) if n else float("nan"),
                    "auc": safe_auc(yy, m["rank"][msk]) if n else float("nan"),
                    "small_n_flag": n < SMALL_N})
            g = pd.DataFrame(g_rows)
            g["approval_gap_vs_best"] = g["approval_rate"] - g["approval_rate"].max()
            g["eo_gap_vs_best"] = g["tpr_repaid"] - g["tpr_repaid"].max()
            g["defaulter_approval_gap_vs_lowest"] = g["approved_rate_among_defaulters"] - g["approved_rate_among_defaulters"].min()
            big = g[g["n"] >= SMALL_N]  # reference groups with n >= 300 (same order as GROUPS; ties -> first)
            for ref_col, gap_col, col, pick in [
                    ("reference_group_n300", "approval_gap_vs_best_n300", "approval_rate", "idxmax"),
                    ("reference_group_eo_n300", "eo_gap_vs_best_n300", "tpr_repaid", "idxmax"),
                    ("reference_group_defaulter_n300", "defaulter_approval_gap_vs_lowest_n300",
                     "approved_rate_among_defaulters", "idxmin")]:
                vals = big[col].dropna()
                if vals.empty:  # no group with n >= 300 (only possible on small subsets)
                    g[ref_col], g[gap_col] = None, float("nan")
                else:
                    r = big.loc[getattr(vals, pick)()]
                    g[ref_col], g[gap_col] = r["group"], g[col] - r[col]
            g["calibration_in_the_large"] = g["mean_pd"] - g["default_rate"]
            g["pd_basis"] = "scorecard PD" if m["model"].startswith("woe") else "calibrated PD"
            rows.append(g)
    cols = ["split", "model", "version", "group_var", "group", "n", "small_n_flag", "n_defaults", "default_rate",
            "approval_rate", "approval_gap_vs_best", "tpr_repaid", "eo_gap_vs_best", "approved_rate_among_defaulters",
            "defaulter_approval_gap_vs_lowest", "mean_pd", "calibration_in_the_large", "pd_basis", "auc",
            "reference_group_n300", "approval_gap_vs_best_n300", "reference_group_eo_n300", "eo_gap_vs_best_n300",
            "reference_group_defaulter_n300", "defaulter_approval_gap_vs_lowest_n300"]
    return pd.concat(rows, ignore_index=True)[cols]


def expected_loss(y, S, art, split):
    rows = []
    for k in ["scorecard_without", "scorecard_with", "xgboost_without", "xgboost_with"]:
        m = S[k]
        d = decision_stats(y, m["approve"])
        rows.append({"split": split, "model": m["model"], "version": m["version"], "row_type": "main", "n": len(y),
                     "cutoff_rule": m["cutoff_rule"], **d})
    for v in VERSIONS:
        t = art["versions"][v].get("cost_rule_pd_cutoff_sensitivity")
        if t is not None:
            rows.append({"split": split, "model": "xgboost", "version": v, "row_type": "sensitivity", "n": len(y),
                         "cutoff_rule": "calibrated PD <= frozen cost-rule 5:1 cut-off (sensitivity)",
                         **decision_stats(y, S[f"xgboost_{v}"]["pd"] <= t)})
    df = pd.DataFrame(rows).rename(columns={"wrongly_declined": "rejected_good_clients"})
    df["cost_weights"] = "missed default 5 : rejected good client 1"
    return df


def calibration_figure(y, S, split):
    fig, ax = plt.subplots(figsize=(6.5, 6))
    ax.plot([0, 1], [0, 1], ls="--", c="grey", lw=1, label="perfect calibration")
    for k, lab in [("scorecard_without", "Scorecard without sex/age"), ("scorecard_with", "Scorecard with sex/age"),
                   ("xgboost_without", "XGBoost without (calibrated)"), ("xgboost_with", "XGBoost with (calibrated)")]:
        fy, fx = calibration_curve(y, S[k]["pd"], n_bins=N_CAL_BINS, strategy="quantile")
        ax.plot(fx, fy, marker="o", lw=1.5, label=lab)
    ax.set_xlabel("Mean predicted PD (10 quantile bins)")
    ax.set_ylabel("Observed default rate")
    ax.set_title(f"Calibration on {split} (n = {len(y):,})")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    return fig


def shap_global(df, art):
    b = art["versions"][CHOSEN]
    sv = np.asarray(shap.TreeExplainer(b["booster"]).shap_values(df[b["features"]]))
    imp = pd.Series(np.abs(sv).mean(axis=0), index=b["features"]).sort_values()
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.barh(imp.index, imp.values, color="#3b6ea5")
    ax.set_xlabel("Mean |SHAP value| (log-odds)")
    ax.set_title(f"XGBoost '{CHOSEN}' - global importance (n = {len(df):,})")
    fig.tight_layout()
    return fig, imp


def reasons_blocks(df, y, S, art):
    fcols = [f"reason_{k}_feature" for k in (1, 2, 3)]
    out = {}
    for v in VERSIONS:  # every declined client, both versions; "without" is written, "with" is checked
        b, m = art["versions"][v], S[f"xgboost_{v}"]
        dec = ~m["approve"]
        rf = reasons_frame(b, df.loc[dec], ids=df.loc[dec, "ID"].tolist())
        rf.insert(1, "version", v)
        rf.insert(2, "decision", "declined")
        rf.insert(3, "raw_score", m["rank"][dec])
        rf.insert(4, "pd_calibrated", m["pd"][dec])
        assert len(rf) == int(dec.sum()) and rf[fcols].notna().all().all()
        n_banned = int(rf[fcols].map(is_banned).to_numpy().sum())
        assert n_banned == 0, f"banned feature in reasons ({v})"
        out[v] = {"frame": rf, "n_declined": int(dec.sum()), "n_banned": n_banned,
                  "feature_counts": pd.Series(rf[fcols].to_numpy().ravel()).value_counts().to_dict()}
    return out


def example_decisions(df, y, S, art):
    b, m = art["versions"][CHOSEN], S[f"xgboost_{CHOSEN}"]
    raw, ids, t = m["rank"], df["ID"].to_numpy(), b["raw_score_cutoff"]

    def median_pick(mask):
        idx = np.where(mask)[0]
        o = idx[np.lexsort((ids[idx], raw[idx]))]  # by raw score, ties -> lowest ID
        return int(o[(len(o) - 1) // 2])
    dist = np.abs(raw - t)
    picks = {"approved": median_pick(m["approve"]), "declined": median_pick(~m["approve"]),
             "borderline": int(np.lexsort((ids, dist))[0])}
    rows = []
    for case in ["approved", "borderline", "declined"]:
        i = picks[case]
        r = reasons_frame(b, df.iloc[[i]], ids=[int(ids[i])]).iloc[0].to_dict()
        rows.append({"case": case, "ID": int(ids[i]), "version": CHOSEN, "selection_rule": EXAMPLE_RULE[case],
                     "raw_score": float(raw[i]), "raw_score_cutoff": float(t), "pd_calibrated": float(m["pd"][i]),
                     "pd_at_cutoff_display_only": float(b["pd_at_cutoff_display_only"]),
                     "decision": "approved" if m["approve"][i] else "declined", "observed_default": int(y[i]),
                     **{k: v for k, v in r.items() if k != "ID"}})
    ex = pd.DataFrame(rows)
    assert not ex[[f"reason_{k}_feature" for k in (1, 2, 3)]].map(is_banned).to_numpy().any()
    return ex


def plateau_info(S, art):
    out = {}
    for v in VERSIONS:
        m, b = S[f"xgboost_{v}"], art["versions"][v]
        c = float(b["pd_at_cutoff_display_only"])
        tie = np.abs(m["pd"] - c) <= PLATEAU_TOL
        out[v] = {"pd_at_cutoff_display_only": c, "tolerance": PLATEAU_TOL, "n_within_tol": int(tie.sum()),
                  "approved_by_raw_score": int((tie & m["approve"]).sum()),
                  "declined_by_raw_score": int((tie & ~m["approve"]).sum()),
                  "approval_rate_raw_rule": float(m["approve"].mean()),
                  "approval_rate_if_calibrated_pd_used_as_cutoff": float((m["pd"] <= c).mean())}
    return out


# ------------------------------------------------------------------ driver
def run(split, out, subset_n=None, allow_second_test_run=False):
    assert split in ("validation", "test")
    out = Path(out)
    T = {}; t0 = time.perf_counter()
    # 0. preconditions first (access log, clean src/ and models/ for test), before anything else
    pre = preconditions(split, allow_second_test_run)
    log_before = _log_state()
    existing = [o for o in OUTPUTS if (out / o).exists()]
    assert not existing, f"refusing to overwrite outputs in {out}: {existing}"

    # 1. checks (no data row read yet)
    split_df, frozen = check_test_ids()
    art, sc, model_sha, sc_sha = load_models()
    T["checks_and_load_models_s"] = time.perf_counter() - t0

    # 2. rows of the chosen split only
    t = time.perf_counter()
    df, ids = load_rows(split_df, split, subset_n)
    y = df["default"].to_numpy().astype(int)
    split_ids = set(split_df.loc[split_df["split"] == split, "ID"].astype(int))
    assert set(df["ID"].astype(int)) <= split_ids
    T["load_rows_s"] = time.perf_counter() - t

    # 3. compute everything in memory
    t = time.perf_counter(); S = score_all(df, art, sc); T["score_s"] = time.perf_counter() - t
    t = time.perf_counter(); boot = bootstrap_auc_diff(y, S); T["bootstrap_s"] = time.perf_counter() - t
    t = time.perf_counter()
    R = {"results_test.csv": results_table(y, S, art, split, boot),
         "fairness_table.csv": fairness_table(df, y, S, split),
         "expected_loss.csv": expected_loss(y, S, art, split),
         "calibration_plot.png": calibration_figure(y, S, split)}
    T["tables_s"] = time.perf_counter() - t
    t = time.perf_counter(); R["shap_global_importance.png"], imp = shap_global(df, art); T["shap_global_s"] = time.perf_counter() - t
    t = time.perf_counter(); rs = reasons_blocks(df, y, S, art); T["reasons_s"] = time.perf_counter() - t
    R["reasons_declined.csv"] = rs[CHOSEN]["frame"]
    R["example_decisions.csv"] = example_decisions(df, y, S, art)
    plateau = plateau_info(S, art)
    git_head = pre["git_head"]
    assert code_hashes() == {k: pre[k] for k in ("run_test_py_sha256", "reasons_py_sha256")}, "code changed during run"
    git_dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    summary = {
        "split": split, "created": datetime.now().isoformat(timespec="seconds"), "seed": SEED, "subset_n": subset_n,
        "n_rows": len(df), "n_defaults": int(y.sum()), "ids_read_count": len(ids), "ids_read_sha256": sha256_ids(ids),
        "ids_read_all_in_split": set(ids) <= split_ids, "ids_read_in_other_splits": len(set(ids) - split_ids),
        "test_id_sha256_frozen": frozen, "test_id_check": "ok", "split_csv_sha256": sha256_file(SPLIT),
        "model_sha256": model_sha, "scorecard_sha256": sc_sha, "git_head": git_head, "git_dirty_files": git_dirty.splitlines(),
        "run_test_py_sha256": pre["run_test_py_sha256"], "reasons_py_sha256": pre["reasons_py_sha256"],
        "git_status_src_models": pre["git_status_src_models"], "preconditions": pre,
        "libraries": {"python": sys.version.split()[0], "xgboost": xgb.__version__, "scikit-learn": sklearn.__version__,
                      "shap": shap.__version__, "numpy": np.__version__, "pandas": pd.__version__},
        "decision_rules": {"scorecard": "approve if scorecard PD <= frozen pd_cutoff",
                           "xgboost": art["decision_rule"] + " (calibrated PD display-only)"},
        "cutoffs": {k: m["cutoff"] for k, m in S.items()},
        "approval_rates": {k: float(m["approve"].mean()) for k, m in S.items()},
        "auc": {k: safe_auc(y, m["rank"]) for k, m in S.items()},
        "bootstrap_auc_diff_xgb_minus_scorecard": boot, "plateau": plateau,
        "reasons": {v: {k: x for k, x in r.items() if k != "frame"} for v, r in rs.items()},
        "chosen_model_for_shap": CHOSEN, "shap_global_mean_abs": imp.sort_values(ascending=False).to_dict(),
        "fitted_anything": False,
    }
    T["compute_total_s"] = time.perf_counter() - t0

    # 4. test only: log the access, after the computation finished without errors
    if split == "test":
        line = "\t".join([datetime.now().isoformat(timespec="seconds"), f"git={git_head}", f"model_sha256={model_sha}",
                          f"scorecard_sha256={sc_sha}", f"test_id_sha256={frozen}",
                          f"run_test_py_sha256={pre['run_test_py_sha256']}", f"reasons_py_sha256={pre['reasons_py_sha256']}",
                          f"second_run_override={'yes' if pre['override_line'] else 'no'}"]) + "\n"
        with open(ACCESS_LOG, "a", encoding="utf-8") as fh:
            fh.write(line)
        summary["test_access_log_line"] = line.strip()
    else:
        assert _log_state() == log_before, "test_access.log touched during a validation run"
    summary["test_access_log_written"] = split == "test"

    # 5. write all files at the end
    t = time.perf_counter()
    out.mkdir(parents=True, exist_ok=True)
    for name, obj in R.items():
        if name.endswith(".png"):
            obj.savefig(out / name, dpi=150); plt.close(obj)
        else:
            obj.to_csv(out / name, index=False)
    T["write_s"] = time.perf_counter() - t
    T["total_s"] = time.perf_counter() - t0
    summary["timings_s"] = {k: round(v, 3) for k, v in T.items()}
    summary["outputs_sha256"] = {n: sha256_file(out / n) for n in OUTPUTS if n != "run_summary.json"}
    (out / "run_summary.json").write_text(json.dumps(summary, indent=1, default=float), encoding="utf-8")
    if split == "validation":
        assert _log_state() == log_before, "test_access.log touched during a validation run"
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["validation", "test"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--allow-second-test-run", action="store_true",
                    help="only for a second test run the user approved in chat; written to test_access.log")
    a = ap.parse_args()
    s = run(a.split, a.out, allow_second_test_run=a.allow_second_test_run)
    print(json.dumps({k: s[k] for k in ["split", "n_rows", "approval_rates", "auc", "bootstrap_auc_diff_xgb_minus_scorecard",
                                        "plateau", "timings_s", "test_access_log_written"]}, indent=1, default=float))
