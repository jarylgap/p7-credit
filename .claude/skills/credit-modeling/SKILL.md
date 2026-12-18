---
name: credit-modeling
description: How P7 builds the WoE logistic scorecard baseline, the calibrated XGBoost model, the single test pass, fairness tables and top-3 SHAP decline reasons. Used by ml-modeler for gates G2-G4. Not for data cleaning or the app.
---
# Credit modelling (G2–G4)

Inputs: `data/clean/credit.parquet`, `data/clean/split.csv`. Code in `src/`. Seed 42.

**Trial log.** Every configuration tried (baseline and XGBoost) is one row in the run folder's `trials_log.csv`: `trial_id, model, params_json, val_auc, val_brier, val_ks, timestamp`. Never delete rows. The auditor counts them.

**Features (from 2026-12-18):** the 19 raw non-protected features from `credit.parquet` plus
the 6 engineered features from `data/clean/features.parquet` (joined on `ID`) = 25. Protected
values come only from `data/clean/protected.parquet` and only for fairness measurement.
Utilisation (`util_latest`, `util_avg_6m`) has a U-shaped default rate: in the scorecard it is
binned and the bins may be non-monotone; never enter it as a straight line.

## G2 — WoE scorecard baseline
- Bin each feature on **train** only (monotonic or quantile bins, min 5% per bin), compute WoE/IV on train, apply to validation.
- Logistic regression on WoE features; tune `C` on validation. Log each trial.
- Scorecard points: PDO 20, base score 600 at odds 50:1. Save the bin table.
- Output `baseline_val.csv`: AUC, Gini, KS, Brier on validation.

## G3 — XGBoost main model
- Tune on train, select on validation (small grid or random search ≤ 30 trials, all logged). Early stopping on validation is allowed.
- Calibrate on validation (isotonic or Platt via `CalibratedClassifierCV(cv="prefit")` or equivalent). Choose the decision cut-off on validation (state the rule, e.g. max-F1 or cost-weighted).
- Stage `model.joblib` (model + calibrator + cut-off + feature list + scorecard) and `model_card.json` in the run folder.

## G4 — the one test pass
One script `src/run_test.py`, run once. Before touching any test row it reads the frozen hash from
the key `frozen.test_id_sha256` in `_workspace/runs/20261218-1407-G1/run_meta.json` (not the
manifest's `test_ids_sha256`), recomputes SHA-256 over the sorted test IDs from
`data/clean/split.csv` joined by commas, and aborts if they differ. It then appends a line to
`_workspace/test_access.log` (timestamp, git hash, model SHA-256, `test_id_sha256`) and computes in a single run:
- Baseline vs XGBoost on test: AUC, Gini, KS, Brier, with bootstrap 95% CI (1,000 resamples, seed 42) on the AUC difference → `test_metrics.csv`.
- Fairness by SEX, AGE band (<30, 30–39, 40–49, 50+), EDUCATION: approval rate, TPR, FPR, AUC, calibration per group; ratios versus the best group → `test_fairness.csv`. Groups are used for measuring only, never as model inputs for decisions shown to users.
- SHAP reasons for each declined test client: top 3 features with positive contribution to default risk, **excluding SEX, AGE, EDUCATION, MARRIAGE and any column derived from them (one-hot, binned, interactions)**. Map each to a fixed plain-language sentence → `test_reasons.csv`.
If a bug is found after the test is opened, fix it, then rerun G4 only with the user's approval; the second run is logged and reported as such.
