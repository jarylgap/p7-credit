---
name: p7-orchestrator
description: Runs the P7 credit-scoring harness - data, WoE scorecard, calibrated XGBoost, the one test pass, fairness, SHAP reasons, agents, Streamlit app and report - with every result passing the leakage-auditor before it reaches report/ or models/. Use when asked to run or redo a P7 gate (G1-G7) or a P7 deliverable (split, scorecard, XGBoost, test results, fairness, reasons, agents, app, deploy, report). Not for general questions or small unrelated edits.
---
# P7 orchestrator

**Mode:** subagent delegation. The main session runs gates in order, calls each agent with `subagent_type`, and keeps state in files. Gates depend on each other, so they run one at a time.

## Gates
| Gate | Producer | Promoted after PASS |
|---|---|---|
| G1 data | data-engineer | `report/data_dictionary.csv`, split frozen |
| G2 scorecard | ml-modeler | `report/results_baseline_val.csv`, `iv_table.csv`, `scorecard_points.csv`, `trials_log.csv` |
| G3 XGBoost | ml-modeler | `models/model.joblib`, `report/results_val.csv`, `trials_log.csv` |
| G4 test (once) | ml-modeler | `report/results_test.csv`, `fairness_table.csv`, `example_decisions.csv`, figures |
| G5 agents | agent-engineer | `app/agents/` (after user approves `app/agents.md`) |
| G6 app | app-builder | app ready; deploy only after user says go |
| G7 report | report-writer | `report/report.md`, `figures/*.png` |

## Loop per gate
1. Create `_workspace/runs/<YYYYMMDD-HHMM>-G<n>/`. Call the producer with the gate, the run folder and any prior findings.
2. Call `leakage-auditor` with the gate and run folder. Save its JSON as `verdict.json` in the run folder.
3. PASS → the main session copies the outputs to `report/`, `models/` or `figures/`, and commits only if the user asks.
   BLOCK or NEEDS-INFO → send the findings back to the same producer (one rework). Audit again.
   **At most 2 audit rounds.** If still not PASS, stop and bring the findings to the user.
4. Write `run_meta.json`: gate, round, agents, verdict, files promoted, SHA-256 of the promoted files.

## User-specified rules
Producers never change a rule the user specified (thresholds, selection or calibration rules,
bins, file names). They propose the change and stop; the orchestrator asks the user. Every
producer prompt says so.

## Stop points (ask the user)
- Before G4 runs (the test set is opened once).
- After the `app/agents.md` draft in G5.
- Before deploying in G6.

## Errors
- Retry a failed agent call once only if the error is transient. Usage limit, auth or permission errors: stop and report.
- Never fill a missing result by guessing. Mark the gate blocked and say which files are missing.
- Re-running a gate uses a new run folder; earlier runs are kept.

## Test scenarios
- Normal: G1 → auditor PASS → `data_dictionary.csv` promoted, `split.csv` hash recorded.
- Error: G3 calibrator fitted on test → BLOCK (rule 8) → ml-modeler fixes → round 2 PASS. A second BLOCK goes to the user.
