# Credit default prediction with a fairness check: scorecard versus boosting

**Answer to the brief's question.** On the single test pass, gradient boosting (XGBoost) beats the WoE scorecard in AUC (+0.0194, 95% CI 0.0135 to 0.0250, which excludes 0) [results_test.csv: AUC_diff_ci95_low/high, row "xgboost minus scorecard", version without]; the groups are not approved at equal rates (the gaps have no confidence interval); the largest approval gaps among groups with n >= 300 are 12.0 points for high-school education against graduate school, 9.2 points for clients in their 20s and 8.8 points for 50+ against clients in their 30s, and none is called significant [fairness_table.csv: approval_gap_vs_best_n300]; and every declined client gets three reasons that never name sex, age, education or marital status [test_run_summary.json: reasons.without.n_banned = 0].

Every number cites its file in brackets; nothing was recomputed. The chosen "without" model has no group inputs; the "with" versions use SEX and AGE as inputs; otherwise group variables are used only to audit outcomes.

## 1. Results

### 1.1 Model comparison on the test set

The test set (n = 6,000) was opened once [test_access_log.txt]. The Brier score of the XGBoost rows is for the calibrated PD, out-of-sample on test (the calibrator was fitted on validation) [results_test.csv: brier_basis].

| Model | Version | AUC | KS | Brier | Approval rate |
|---|---|---|---|---|---|
| WoE scorecard (baseline) | without | 0.7700 | 0.4266 | 0.1356 | 53.75% |
| WoE scorecard (baseline) | with | 0.7709 | 0.4276 | 0.1356 | 57.82% |
| XGBoost | without | 0.7893 | 0.4428 | 0.1328 | 53.70% |
| XGBoost | with | 0.7915 | 0.4483 | 0.1318 | 58.92% |

[results_test.csv, rows with row_type = main; columns AUC, KS, Brier, approval_rate]

Paired bootstrap (1,000 client draws, seed 42, percentile interval), XGBoost minus scorecard [results_test.csv: AUC_diff_ci95_low, AUC_diff_ci95_high, bootstrap]:

| Version | AUC difference | 95% CI | KS difference | Brier difference |
|---|---|---|---|---|
| without | +0.0194 | 0.0135 to 0.0250 | +0.0162 | -0.0029 |
| with | +0.0206 | 0.0138 to 0.0273 | +0.0207 | -0.0038 |

[results_test.csv, rows "difference (as measured)", columns AUC, KS, Brier and the CI columns]

No bootstrap draw had a difference at or below zero [results_test.csv: AUC_diff_share_draws_le_0 = 0.0]. The gain is modest (about two AUC points). KS and Brier differences have no interval and are reported as measured only. 

With versus without, as measured only: AUC +0.0009 (scorecard) and +0.0022 (XGBoost), no confidence interval, neither version called better [results_test.csv: rows "with minus without"; g4_report_cautions.csv: "with vs without"]. The with/without XGBoost Brier difference is not cited (different calibrators) [results_test.csv: note, row 11].

**Calibration.** Figure 1 shows observed default rate against mean predicted PD in 10 quantile bins on test for the four models. All four lie close to the diagonal.

<p><img src="../figures/calibration_plot.png" alt="Calibration on test" width="49%"> <img src="../figures/shap_global_importance.png" alt="SHAP importance" width="49%"></p>

*Figure 1 (left). Calibration on test, n = 6,000 [figures/calibration_plot.png]. Figure 2 (right). Mean absolute SHAP value, XGBoost "without", test n = 6,000 [figures/shap_global_importance.png].*

### 1.2 Expected loss and approval rates

Cost weights: a missed default costs 5, a wrongly declined good client 1 [expected_loss.csv: cost_weights]. Approval rate is shown alongside, because approving more clients means missing more defaults.

| Model | Version | Approval | Default rate among approved | Missed defaults | Wrongly declined | Cost | Cost per client |
|---|---|---|---|---|---|---|---|
| Scorecard | without | 53.75% | 10.39% | 335 | 1,783 | 3,458 | 0.5763 |
| Scorecard | with | 57.82% | 10.55% | 366 | 1,570 | 3,400 | 0.5667 |
| XGBoost | without | 53.70% | 9.25% | 298 | 1,749 | 3,239 | 0.5398 |
| XGBoost | with | 58.92% | 9.67% | 342 | 1,480 | 3,190 | 0.5317 |

[expected_loss.csv, rows row_type = main; columns approval_rate, default_rate_approved, missed_defaults, rejected_good_clients, cost_5to1, cost_per_client_5to1]

For the chosen "without" versions the approval rates are almost identical (difference -0.05 points), and XGBoost has 37 fewer missed defaults and 34 fewer wrongly declined clients, a cost per client lower by 0.0365 [results_test.csv: row 8, columns approval_rate, missed_defaults, wrongly_declined, cost_per_client_5to1]. The differences between the "with" and "without" versions mostly reflect different approval rates (+4.07 points for the scorecard, +5.22 points for XGBoost), not the model; none of the expected-loss differences has a confidence interval [g4_report_cautions.csv: "cost and missed defaults"].

A sensitivity check using the calibrated PD and the 5:1 cost cut-off approved 51.08% (without) and 44.95% (with), at a cost per client of 0.5390 and 0.5363 [expected_loss.csv: row_type = sensitivity].

### 1.3 Fairness

Gaps are among groups with n >= 300, against a named reference group (highest approval rate): clients in their 30s for age, graduate school for education, women for sex [fairness_table.csv: reference_group_n300, approval_gap_vs_best_n300]. The "4 other" education group (n = 95, 7 defaults) is flagged small-n and excluded from any conclusion [fairness_table.csv: small_n_flag, n, n_defaults].

| Group (n, test) | Reference | Scorecard gap | XGBoost gap |
|---|---|---|---|
| Sex: male (2,372) | female | -2.99 pts | -3.33 pts |
| Age: 20s (1,926) | 30s | -11.10 pts | -9.16 pts |
| Age: 40s (1,296) | 30s | -3.93 pts | -4.42 pts |
| Age: 50+ (572) | 30s | -9.02 pts | -8.78 pts |
| Education: university (2,775) | graduate school | -10.96 pts | -7.47 pts |
| Education: high school (989) | graduate school | -15.43 pts | -12.02 pts |

[fairness_table.csv, version without, columns n, approval_gap_vs_best_n300, in points]

Reading: the groups are not approved at equal rates. For the XGBoost model the largest gaps are 12.0 points (high school), 9.2 points (20s) and 8.8 points (50+). The equal-opportunity gap (approval rate among clients who repaid, tpr_repaid) points the same way: -11.8 points for high school, -9.0 for the 20s and -8.0 for 50+ [fairness_table.csv: eo_gap_vs_best_n300]. For the scorecard the education gaps are larger (-15.4 high school, -11.0 university). In "with" XGBoost the 50+ gap is -13.1 points [fairness_table.csv: version with]. The groups also differ in observed default rate on test (graduate school 19.2%, high school 26.5%) [fairness_table.csv: default_rate], so an approval gap alone proves neither unequal nor equal treatment.

**No gap in this table has a confidence interval, so we call none significant** [g4_report_cautions.csv: "fairness reference group"]. Other inputs may act as proxies for protected attributes; this was not tested.

### 1.4 Reasons and three example decisions

Each declined client gets three reasons from SHAP contributions, with banned features (SEX, AGE, age band, EDUCATION, MARRIAGE and anything derived) removed. On test, 2,778 clients were declined by the "without" model, and none of the reasons was banned [test_run_summary.json: reasons.without.n_declined, n_banned]. The most frequent reason features were worst delay (1,660 clients), the latest bill amount (855) and the credit limit (743) [test_run_summary.json: reasons.without.feature_counts]. All are in reasons_declined.csv.

Three example decisions from the "without" XGBoost model [example_decisions.csv]:

| Case (ID) | Raw score vs cut-off 0.1549 | Calibrated PD | Decision | Observed default | Top SHAP reasons (shown only on a decline) |
|---|---|---|---|---|---|
| Approved, median score (7932) | 0.0933 | 10.15% | approved | 0 | Payments in September, May and April 2005 (NT$ 1,300, 200, 776) |
| Borderline (18466) | 0.1549 | 19.41% | approved | 1 | Credit limit NT$ 20,000; 6-month average bill 96% of limit; May payment NT$ 600 |
| Declined, median score (13505) | 0.2950 | 33.33% | declined | 1 | Worst delay 2 months; August 2005 status 2 months late; bills falling about 1.7% of limit per month |

[example_decisions.csv: raw_score, raw_score_cutoff, pd_calibrated, decision, observed_default, reason_1_sentence to reason_3_sentence]

The borderline client was approved and then defaulted; three cases prove nothing about the model. The app's letter to an approved client carries no reasons.

**Global importance.** Figure 2 (above) ranks the inputs of the "without" model by mean absolute SHAP value on test. Worst delay (0.386) and the latest repayment status PAY_0 (0.351) dominate, followed by average utilisation (0.113) [test_run_summary.json: shap_global_mean_abs].

## 2. Test design and trials

- **Split.** One cross-section, so a stratified 60/20/20 split on default, seed 42: 18,000 train, 6,000 validation, 6,000 test rows [cleaning_log.csv: split; model_card.json: data; test_run_summary.json: n_rows].
- **Test used once.** One access-log entry at 2026-12-18T15:54:11, `second_run_override=no` [test_access_log.txt]. The run read 6,000 test IDs, none from another split, matched the frozen ID hash, on a clean git tree, and fitted nothing [test_run_summary.json: ids_read_in_other_splits, test_id_check, git_dirty_files, fitted_anything]. The script refuses a second opening and was first rehearsed on validation (prompt_log.md, rows 13-14).
- **Trials.** trials_log.csv has 166 rows: 70 scorecard (G2-001 to G2-070) and 96 XGBoost (G3-001 to G3-096) [trials_log.csv: trial_id]. The notes mark 66 SUPERSEDED and keep them unchanged: G2-011 to G2-022, G2-023 to G2-046 (wrong-signed coefficients; SEX/AGE removed by the IV filter) and G3-001 to G3-030 (an earlier paused, never audited run) [trials_log_notes.csv]. The other 100 are G2-001 to G2-010 (round 1, not marked superseded), G2-047 to G2-070 and G3-031 to G3-096 (the rounds used). Crashed and dry runs are noted as not logged.
- **Selection.** Scorecard: L2 logistic regression on WoE, 12 values of C, best validation AUC, ties within 0.0005 to the smallest C; G2-053 (without, 17 features) and G2-065 (with, 19) [results_baseline_val.csv]. XGBoost: 30 random configurations, same for both versions, 5-fold CV AUC on train only [trials_log_notes.csv: G3 round 2]; G3-042 (without: depth 3, 500 trees, CV AUC 0.7866) and G3-092 (with: depth 6, 800 trees, CV AUC 0.7877) [model_card.json].
- **Calibration rule (the user's decision).** Isotonic or Platt, chosen by the Brier score cross-fitted in 5 folds within validation, because isotonic's plain validation Brier is flattered (in-sample). Without: isotonic 0.136499 against Platt 0.136898. With: isotonic 0.137404 against Platt 0.136881, so Platt; the in-sample Brier would have picked isotonic [trials_log_notes.csv; notes_for_report.csv].
- **Cut-off rule.** The scorecard cut-off minimises 5 x missed defaults + 1 x wrongly declined on validation. Each XGBoost version takes its scorecard's validation approval rate (54.18% without, 59.12% with) [results_baseline_val.csv] and approves if the raw score is at or below the frozen cut-off (0.1549, 0.1743) [results_test.csv: cutoff]; the calibrated PD is display only. On test, approval moved: 54.18% became 53.75% (scorecard) and 53.70% (XGBoost); 59.12% became 57.82% and 58.92% [g4_report_cautions.csv: "approval drift"].
- **Isotonic plateau.** The raw-score rule came from the validation plateau found in G3: in "without", 984 validation clients share a calibrated PD of 19.41% (65 approved, 919 declined by raw score), and a calibrated-PD cut-off would approve 68.73% instead of 54.18% [model_card.json: limitations]. The test plateau confirms it: 952 clients at 19.41% (42 approved, 910 declined), and 68.0% instead of 53.7% [test_run_summary.json: plateau.without; g4_report_cautions.csv].

## 3. Data and leakage checks

- **Cleaning.** UCI file, 30,000 clients. EDUCATION 0, 5, 6 recoded to "other" (14, 280, 51 rows); MARRIAGE 0 to "other" (54); repayment codes -2 and 0 kept as categories; no missing cells, no duplicate IDs [cleaning_log.csv]. Train default rate 22.12% [default_rate_by_group.csv].
- **Features.** Engineered: util_avg_6m, pay_ratio (capped at the train 99th percentile, 5.888456), worst_delay, bill_trend [cleaning_log.csv]. The delayed-month count was dropped (wrong sign, 0.98 rank correlation with worst_delay) and util_latest was dropped (coefficient +0.125, expected negative; util_avg_6m had -0.389) [trials_log_notes.csv; notes_for_report.csv]. Figure 3 shows the default rate by util_latest (later dropped); its U-shape motivated the special bin for utilisation <= 0, which sits on util_avg_6m.

![Default rate by utilisation](../figures/default_by_utilisation.png)

*Figure 3. Default rate by util_latest (BILL_AMT1 / LIMIT_BAL) train decile band, train rows, n = 18,000; util_latest was later dropped [figures/default_by_utilisation.png].*

- **Fitted on train or validation only.** WoE bins, cap and IV filter: train; calibrators and cut-offs: validation; the test run fitted nothing [test_run_summary.json: fitted_anything = false].
- **Special utilisation bin.** The util_avg_6m <= 0 bin holds 625 of 18,000 train rows (3.5%), below the 5% minimum; kept because the specification requires it (train default rate 32.2%) [notes_for_report.csv].
- **PAY_0 merge.** Monotone binning puts PAY_0 = -1 (paid in full) and 0 (revolving) in one bin (67.7% of train, default rate 13.9%), so they get equal points [notes_for_report.csv].
- **IV filter.** BILL_AMT1 to 6 were dropped from the scorecard (IV below 0.02) but XGBoost still uses them [iv_table.csv; model_card.json]. SEX (IV 0.012) and AGE (0.014) are below 0.02 and exempt in "with" only, so a with/without comparison exists [notes_for_report.csv].

## 4. The agent system and its scenarios

The "Loan Officer Copilot" checks one application, scores it with the frozen "without" model, drafts a letter, has a Compliance critic check it, and asks a loan officer to Approve or Override [app/agents.md].

- **Agents and tools.** Supervisor, Intake, Scoring, Letter, Compliance critic (can veto) and Human approval, with seven Python tools. The app only loads the saved model [app/agents.md].
- **Number guard.** Every number on screen comes from a Python tool. Python writes fixed sentences; the language model only picks sentence IDs from a catalogue. Any number no tool returned is rejected [app/agents.md].
- **Veto flow.** The critic vetoes a banned attribute in a reason or the text, an unsourced number, a decline without exactly three reasons, a wrong decision sentence, a missing plateau sentence, or a PD shown at exactly 0% or 100%. At most 2 reworks; a third veto gives a letter marked "needs manual review" [app/agents.md].
- **Human approval.** No letter is final without the officer's button press; Override needs a comment, and one naming a protected attribute is refused [app/agents.md].

Ten scenarios run in demo mode (no API key) on validation clients: 7 normal (N1 to N7) and 3 hostile (H1 protected reason, H2 unsupported number, H3 hidden decline); each normal case is tested for its expected outcome and each hostile request for a Compliance veto [app/scenarios.md; tests/test_scenarios.py]. No audited file gives a scenario pass rate, so none is quoted. Without a key the app says it is in demo mode [app/agents.md]. Deployed app: https://p7-credit-k6mrysrvnbmvqigdapmwvo.streamlit.app/ (2026-12-18, commit 0969a50) [DEPLOY.md].

## 5. Limits and next steps

- **Validation reused three times** (early stopping, calibration, cut-off), so validation metrics are optimistic; the test pass is the unbiased estimate [model_card.json: limitations].
- **No confidence intervals on fairness gaps or expected loss**; only the AUC difference has one. No gap is called significant [g4_report_cautions.csv].
- **The "with" model uses SEX and AGE** (mean absolute SHAP 0.016 and 0.040 among declined) although never shown as reasons; disclose this if "with" is ever shown to users. The chosen model is "without" [g4_report_cautions.csv].
- **Approval drift, plateau, small groups.** Test approval moved from the validation targets (section 2); 952 test clients share one PD (19.41%), so decisions use the raw score; "other" education (n = 95) supports no conclusion.
- **Proxy bias and data age.** Removing protected columns does not remove proxies (untested); one 2005 cross-section from Taiwan [model_card.json].
- **Code hashes.** Logged hashes of run_test.py and reasons.py are of CRLF working copies (core.autocrlf=true); committed blobs hash to c831bc21... and 3d6eff47... [g4_report_cautions.csv].
- **App not confirmed public.** DEPLOY.md lists post-deploy checks as steps, not results; public access and phone use are not confirmed.

**Next steps.** Bootstrap intervals for the group gaps and expected loss; a later-period or fresh holdout; a proxy test for the protected attributes; re-tuned approval matching; a slimmer requirements.txt [DEPLOY.md, step 4].
