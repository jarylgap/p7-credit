# Prompt log — P7 credit scoring with fairness (Claude Code, 18 Dec 2026)

The user's prompts in order, shortened; the user's own wording is kept for decisions. Commit hashes are from `git log`.
Every result reached `report/` only after the leakage-auditor passed it.

| # | Gate | User prompt (summary) | Outcome |
|---|---|---|---|
| 1 | Setup | Set up the Python project: folders, CLAUDE.md with 10 rules (no look-ahead; stratified 60/20/20, test used once; seed 42; app only loads the model; numbers only from Python tools; keys in .env; PNG 150 dpi and CSV; fit on train/validation only; log every trial; no sex, age or marital status as a reason), venv with 16 packages, .gitignore, .env.example, git. Use `py`; reuse p3-hrp's app pattern later. | Scaffold, `a123104` |
| 2 | Setup | Commit with my own identity (jarylgap), local config only; show it first. | Local identity set |
| 3 | Harness | Build a producer–reviewer harness: data-engineer, ml-modeler, leakage-auditor (can block), agent-engineer, app-builder, report-writer; show agents and workflow first. | Design shown |
| 4 | Harness | agent-engineer drafts app/agents.md; ban EDUCATION as a reason too; Streamlit Community Cloud; no hard-lock hook; max 2 audit rounds; keep it lean. | `6e611d4` |
| 5 | G1 | Run G1 (download, clean, dictionary, split). | PASS, `b519a18` |
| 6 | G2 | Commit and run G2; the G4 ledger must read the same test-hash key. | PASS, `8e01fab` |
| 7 | G1 | Compare G1 with Steps 3 and 4: add cleaning log, 6 engineered features, separate protected table, default rate by group, utilisation figure. | G1 round 2 PASS, `3b77637` |
| 8 | G1/G2 | Engineered features are model inputs; rerun G2 and G3 keeping all trials; guard the split against overwrite; age_band protected; bin utilisation. | G1 round 3 PASS, `2fedc66` |
| 9 | G2/G3 | Align G2 and G3 with Steps 5 and 6 exactly (with/without sex and age, 5-fold CV, isotonic vs Platt, approval-rate cut-off, 4 models on test, fairness incl. equal-opportunity gap, SHAP for 3 examples); utilisation monotone with a special bin for ≤ 0. | Specs updated |
| 10 | G2 | Drop util_latest (wrong sign); exempt SEX and AGE from the IV filter in "with" only; keep both: top-3 reasons for every declined client and 3 example decisions. | G2 PASS, `73a5d2f` |
| 11 | G3 | Run G3; each XGBoost version matches its own scorecard's approval rate (54.18% / 59.12%); stop before G4. | Round 1 BLOCK (calibration rule changed without approval) |
| 12 | G3 | Keep the cross-fitted calibration choice and state it; decide on the uncalibrated score; label Brier; extend the banned list. From now on, ask me before changing any rule I specified. | Round 2 PASS, `c08d6a8` |
| 13 | G4 | Rehearse run_test.py on validation through the same code path; compute in memory, write at the end, log test access only after success. | Rehearsal audited on validation (no verdict file kept; commit `2590bbb` message) |
| 14 | G4 | Refuse a dirty tree and a second opening; add fairness gaps vs the best group with n ≥ 300; then run the test once. | Test opened once 15:54, `2590bbb`; PASS, `95db585` |
| 15 | G5 | Draft app/agents.md: Supervisor, Intake, Scoring, Letter, Compliance critic (veto), human approval; default "without"; numbers only from tools. | Draft approved with 6 decisions |
| 16 | G5 | Decision on the uncalibrated score; no-key demo mode; 10 scenarios incl. 3 hostile. | Round 1 BLOCK (critic decision check; LLM text in log) |
| 17 | G5 | Fix both blocks; override wording "the main risk factors the model found"; no PD in letters at 0%/100%; refuse protected words in comments. | Round 2 PASS, `daa3106` |
| 18 | G6 | Build the Streamlit app with demo mode and the 10 scenarios; stop before deploying. | PASS + re-check, `0969a50` |
| 19 | G6 | Deployed by the user: https://p7-credit-k6mrysrvnbmvqigdapmwvo.streamlit.app/ | `5ee8c17` |
| 20 | G7 | Draft the 5-page report, README and this prompt log from audited files only. | This gate |
