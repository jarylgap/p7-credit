---
name: leakage-audit
description: The leakage-auditor's checklist per gate (G1-G7) and its verdict format for P7. Used only by leakage-auditor when reviewing a producer's output. Not for building anything.
---
# Leakage audit

Start from "this is wrong" and look for evidence. Run read-only checks; cite file:line or command output for each finding.

## Always (every gate)
- CLAUDE.md rules 1–10. Seeds = 42. No secrets in files.
- Nothing written to `report/` or `models/` by the producer directly.

## Gate checks
- **G1 data:** no feature uses Oct 2005 info; label not in features; split stratified, 60/20/20, disjoint IDs, covers all rows; test-ID hash in manifest matches `split.csv`; dictionary flags SEX, AGE, EDUCATION, MARRIAGE as protected.
- **G2 scorecard:** WoE bins/IV from train only; ≤6 bins, monotone, utilisation ≤0 special bin; IV<0.02 dropped; `C` chosen on validation; with/without versions; scorecard cut-off on validation; every trial logged and earlier rows unchanged.
- **G3 XGBoost:** 5-fold CV on train only for tuning; early stopping, calibrator choice (isotonic vs Platt by Brier) and approval-rate-matched cut-off on validation only; no test path or test IDs anywhere in G2–G3 code; `trials_log.csv` row count = fits actually run, earlier rows unchanged (incl. superseded G2-011..022, G3-001..030).
- **G4 test:** rehearsal on validation passed first and wrote no test_access.log; `_workspace/test_access.log` has exactly one entry, written only after the computation finished (or a second one approved by the user and disclosed); model SHA-256 in the log = staged model; `src/run_test.py` reads `frozen.test_id_sha256` from the G1 `run_meta.json`, aborts on mismatch, and the logged hash equals it; no tuning after the test was opened; CIs present; all 4 models; fairness covers SEX, AGE bands, EDUCATION incl. equal-opportunity gap; SHAP reasons for 3 example clients.
- **Reasons (G4, G5, G6):** no reason names or derives from SEX, AGE, EDUCATION, MARRIAGE (check one-hot names, bins, interactions, and the sentence text). Exactly 3 reasons per declined client.
- **G5/G6 app:** no fit/train/refit in `app/`; every displayed number traces to a Python tool; the LLM cannot emit digits (guard + test); demo mode works without a key; keys not in code.
- **G7 report:** every number in the text matches a cell in an audited CSV; figures PNG at 150 dpi; no claim beyond the data.

## Verdict (return exactly this JSON)
```json
{"gate": "G3", "verdict": "PASS|BLOCK|NEEDS-INFO",
 "findings": [{"rule": "8", "severity": "block|warn", "evidence": "src/train.py:42 fits calibrator on X_test", "fix": "fit on validation"}],
 "checks_not_run": []}
```
BLOCK if any finding has severity `block`. NEEDS-INFO if a needed check could not be run.
