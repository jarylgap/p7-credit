---
name: credit-modeling
description: How P7 builds the WoE logistic scorecard (Step 5), the calibrated XGBoost models (Step 6, parts 1-3), and the single test pass with fairness, expected loss and SHAP example reasons (Step 6, parts 4-7). Used by ml-modeler for gates G2-G4. Not for data cleaning or the app.
---
# Credit modelling (G2–G4) — follows Steps 5 and 6 of `P7_Claude_Code_Prompts.md`

Inputs: `data/clean/credit.parquet`, `data/clean/features.parquet`, `data/clean/split.csv`, and
for the "with" versions `data/clean/protected.parquet` (SEX, AGE only). Code in `src/`. Seed 42.
Load train+validation exactly as `src/baseline.py` does; G2 and G3 never read test rows.

**Trial log.** Every configuration fitted (scorecard and XGBoost, every version, every CV fold
setting) is one row in the run folder's `trials_log.csv`: `trial_id, model, params_json, val_auc,
val_brier, val_ks, timestamp` (CV trials may add `cv_auc_mean, cv_auc_sd`). Start from the latest
log (all earlier rows byte-identical), append new rows, never delete. Earlier unpromoted runs'
trials (G2-011..G2-022, G3-001..G3-030) stay in the log and are marked superseded in
`trials_log_notes.csv`. The auditor counts them.

**Feature sets.** `without` = 19 raw non-protected + 6 engineered (one of the near-duplicate pair
n_months_delayed / worst_delay dropped: keep worst_delay), before the IV filter. `with` = the same
+ SEX and AGE. EDUCATION and MARRIAGE are never model inputs. Whatever the version, no reason
shown to a user may name SEX, AGE, EDUCATION, MARRIAGE or anything derived from them (rule 10).

## G2 — WoE scorecard (Step 5) → `src/scorecard.py`
- Bin each variable on **train** only: monotone WoE, **at most 6 bins**, min 5% per bin.
- **Utilisation special bin:** `util_latest` and `util_avg_6m` get a separate bin for utilisation
  ≤ 0 (zero or negative bill); the remaining values are binned monotone, ≤ 5 more bins. This keeps
  the high risk at ≤ 0 without breaking monotonicity. Note it in the report.
- WoE and IV on train; **drop variables with IV < 0.02**; logistic regression on WoE; tune `C` on
  validation (rule fixed in code). Check every coefficient has the expected sign; report any that do not.
- Points: 600 at odds 50:1, PDO 20.
- Two versions: **with** and **without** sex and age.
- Scorecard cut-off: chosen on validation by the cost rule (missed default 5 : wrong decline 1);
  its validation approval rate is the target for XGBoost.
- Outputs (run folder): `results_baseline_val.csv` (AUC, KS, Brier, approval rate on validation,
  per version), `iv_table.csv`, `scorecard_points.csv`, `scorecard.joblib` (both versions).

## G3 — XGBoost (Step 6, parts 1–3) → `src/model.py`
1. Tune on **train with 5-fold stratified CV** (seed 42), ≤ 30 configurations per version, all
   logged; select by mean CV AUC (rule fixed in code). Refit the selected configuration on train with
   **early stopping on validation**. Two versions: with and without sex and age.
2. Calibrate each on validation: fit **isotonic and Platt**, keep the one with the better
   validation Brier (log both).
3. Cut-off on validation so the **approval rate equals the matching scorecard's** (with ↔ with,
   without ↔ without); freeze it. Sensitivity only: the cost-rule cut-off (5:1) as one extra row.
- Stage `model.joblib` (both XGBoost versions + calibrators + cut-offs + feature lists + the
  scorecard path and SHA-256), `model_card.json`, `results_val.csv`.

## G4 — the one test pass (Step 6, parts 4–7) → `src/run_test.py`, run once
`src/run_test.py --split {validation,test} --out <folder>`: one code path for both. Models are
loaded from `models/model.joblib` and `models/scorecard.joblib` (SHA-256 checked against the
bundle's `scorecard_sha256`); nothing is fitted.
1. **Rehearsal first** (user rule): `--split validation --out <scratch run folder>`. Same functions,
   same outputs. It must not read test rows and must not write `test_access.log`. Audited before G4.
2. **Test run** only after the rehearsal passes and the user says go. Before touching any test row it
   reads `frozen.test_id_sha256` from `_workspace/runs/20261218-1407-G1/run_meta.json`, recomputes
   SHA-256 over the sorted test IDs from `data/clean/split.csv` joined by commas, and aborts if they
   differ.
3. **Compute everything in memory first; write files only at the end; append one line to
   `_workspace/test_access.log`** (timestamp, git hash, model SHA-256, scorecard SHA-256,
   `test_id_sha256`) **only after the computation finished without errors** (user rule). Outputs:
- **All 4 models** (scorecard / XGBoost × with / without): AUC, KS, Brier, approval rate; baseline
  first in every table; calibration plot (PNG 150 dpi); bootstrap 95% CI (1,000 draws, seed 42) for
  the AUC difference XGBoost − scorecard → `results_test.csv`. Cost-rule cut-off as a sensitivity row.
- **Fairness** for all 4 models by sex, age band (20s, 30s, 40s, 50+) and education: approval rate,
  approval-rate gap, equal-opportunity gap (TPR gap among clients who repaid), calibration within
  each group → `fairness_table.csv`. Protected values come from `protected.parquet`.
- **Expected loss** at the cut-off: missed defaults vs rejected good clients, per model.
- **SHAP** (TreeExplainer) on the chosen XGBoost model: global importance plot; **top 3 reasons for
  every declined client** (`reasons_declined.csv`, the same function the app's reason tool calls),
  and three example clients (one approved, one borderline, one declined) with their reasons →
  `example_decisions.csv`. Reasons never name SEX, AGE, EDUCATION, MARRIAGE or anything derived
  from them (one-hot, binned, interactions).
If a bug is found after the test is opened, fix it, then rerun G4 only with the user's approval;
the second run is logged and reported as such.
