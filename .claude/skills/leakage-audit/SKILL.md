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
- **G2 baseline:** WoE bins and IV computed from train rows only (check the code's data source); `C` chosen on validation; every trial logged.
- **G3 XGBoost:** hyperparameters, early stopping, calibrator and cut-off use train/validation only; no test path or test IDs anywhere in G2–G3 code; `trials_log.csv` row count = trials actually run (count loops/grid in code and logs).
- **G4 test:** `_workspace/test_access.log` has exactly one entry (or a second one approved by the user and disclosed); model SHA-256 in the log = staged model; `src/run_test.py` reads `frozen.test_id_sha256` from the G1 `run_meta.json`, aborts on mismatch, and the logged hash equals it; no tuning after the test was opened; CIs present; fairness covers SEX, AGE bands, EDUCATION.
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
