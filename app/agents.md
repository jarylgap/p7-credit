# Loan Officer Copilot — agent specification (approved G5 design, round 2)

The app takes one credit-card application (typed in, or picked from the VALIDATION rows), checks it,
scores it with the frozen, audited "without" model, drafts a decision letter, has a Compliance critic
check the letter, and asks a loan officer to Approve it or Override it with a required comment.
Every step is logged and shown on screen.

## Rules for every agent
- Never state a number that no tool returned. Every number on screen comes from a Python tool call.
- Python writes fixed sentences with the numbers in them (`app/agents/templates.py`). The language
  model only picks and orders sentence IDs from a fixed catalogue; it writes no shown text. An ID
  that is not in the catalogue is dropped and logged.
- Number guard (`app/agents/guard.py`): any number in the letter text, in a requested figure or in
  the model's raw reply that is not in a tool output is rejected.
- The app loads `models/model.joblib` and `models/scorecard.joblib` (SHA-256 checked against the
  value in `model.joblib`) and audited CSVs in `report/`. It never trains, refits or tunes.
- Only the XGBoost "without" model (no SEX or AGE inputs) is used; "with" is not selectable.
- Decision: approve if the raw (uncalibrated) XGBoost score <= the frozen `raw_score_cutoff`, as in
  G3 and G4. The calibrated PD and the 600-point score are information only; no PD bands.
- Calibrated PD exactly 0% or 100% (34 and 8 validation clients): the PD and the 600-point score
  are left out of the client letter, and a fixed note is shown to the officer.
- Plateau note (as in `report/model_card.json`): clients on both sides of the cut-off can show the
  same calibrated PD (19.41%), so the PD is never given as the reason for the decision.
- Reasons never name SEX, AGE, age_band, EDUCATION, MARRIAGE or anything derived from them
  (`src.reasons.is_banned`, plus a word scan of the letter for words such as gender, woman, old, married).
- API key only from `.env` (local) or `st.secrets` (host); model id from `P7_CLAUDE_MODEL`, default
  the latest Claude model. With no key the app runs in demo mode: Python-only fixed sentences and a
  deterministic picker (default order), and it says so.
- Every step appends to a step log shown in the UI: agent, tool, inputs, outputs, verdict, time.
- No free model text enters the state or the log: only catalogue IDs (unknown IDs are logged as a
  count), and model-suggested extra reasons mapped by Python to fixed codes (SEX, AGE, MARRIAGE,
  EDUCATION, a model feature name, or "[withheld]").
- The officer request is logged masked (numbers -> [number], protected words -> [protected]);
  requested figures are logged as a count, marked "officer input, unverified". Any protected word
  in the request raises an officer warning in the log (the letter path is unchanged).

## Tools (Python, in `app/tools.py`)
| Tool | Inputs -> outputs (source) |
| --- | --- |
| `validate_application` | Raw fields -> model row with derived features (util_avg_6m, pay_ratio capped at the train 99th percentile from `report/cleaning_log.csv`, worst_delay, bill_trend), or a list of problems. Protected fields, if sent, are ignored and listed. |
| `predict_pd` | Model row -> raw score, frozen `raw_score_cutoff`, decision, calibrated PD (display only), plateau flag, `pd_shown_in_letter` (false at 0% or 100%) (`models/model.joblib`, "without"). |
| `pd_to_score` | Calibrated PD -> points on the 600-point scale (600 at odds 50:1, PDO 20; `src.scorecard.pd_to_score`). Not defined at a PD of exactly 0% or 100%; then no score is shown. |
| `top3_reasons` | Model row -> 3 SHAP reason sentences with feature names (`src.reasons.top3_reasons`; banned features already removed). |
| `reason_filter` | Reason features and letter text -> pass/fail and the banned items found. |
| `group_gap` | -> test-set approval and equal-opportunity gaps for the "without" XGBoost from the audited `report/fairness_table.csv`, n>=300 reference columns first, small-n flag. Officer context only; never in the letter; never computed on user data. |
| `get_validation_client` | Validation ID -> raw fields, read only from `app/data/validation_clients.parquet` (validation IDs + raw inputs; no protected columns, no label; SHA-256 checked against `app/data/manifest.json`). Any other ID is refused. |

## Agents

### Supervisor
- **Job:** route the request: a new application, a question about the study (results tab), or off-topic.
- **Reads:** the officer's message and whether an application or client ID is attached.
- **Tools:** none; it only routes, into a fixed list of labels (demo: Python keyword rule).
- **Next:** Intake for an application; a fixed sentence pointing to the results tab; a polite fixed refusal for off-topic.
- **Never:** answer a question itself.

### Intake agent
- **Job:** check the application.
- **Reads:** the raw fields.
- **Tools:** `validate_application` (`get_validation_client` when an ID is picked).
- **Next:** Scoring if valid; if invalid, it shows the problems and the case stops.
- **Never:** guess or fill in a missing field; pass protected fields to the model.

### Scoring agent
- **Job:** get the raw score, decision, calibrated PD, 600-point score and the 3 reasons.
- **Reads:** the model row from Intake; on rework, the critic's veto.
- **Tools:** `predict_pd`, `pd_to_score`, `top3_reasons`.
- **Next:** Letter.
- **Never:** change the model or the cut-off; decide on the calibrated PD.

### Letter agent
- **Job:** draft the letter from catalogue sentences: decision, calibrated PD and 600-point score as
  information, the plateau sentence when it applies, and the 3 reasons for a decline. Python reads
  the officer's request for asks (a reason, a figure, a promise); the first draft carries them so the
  critic can check them. Banned reasons and requested figures are never rendered as text.
- **Reads:** the Scoring agent's tool outputs and the officer's request.
- **Tools:** none (the model, or the demo picker, orders sentence IDs; Python renders).
- **Next:** Compliance critic.
- **Never:** write its own words or numbers; give the PD as the reason; show group gaps.

### Compliance critic (can veto)
- **Job:** pass or veto the draft, with a fixed Python verdict.
- **Reads:** the draft, the tool outputs behind it.
- **Tools:** `reason_filter`, `group_gap` (context for the officer), the number guard.
- **Vetoes when:** a banned attribute is a reason or in the text; a number is not in a tool output;
  a decline has not exactly 3 tool reasons; an approval carries reasons; there is not exactly one
  decision sentence matching the tool, or any OFFICER_* sentence is in the draft; the plateau
  sentence is missing when needed; the PD or score appears when the PD is 0% or 100%; a sentence ID
  is not in the catalogue.
- **Next:** pass -> Human approval. Veto -> banned or missing reasons go back to Scoring for the
  next-best allowed reasons, anything else back to Letter; the rework ignores the officer's asks.
- **Never:** let a vetoed draft through; send work back more than 2 times.

### Human approval
- **Job:** the loan officer presses Approve, or Override with a required comment. A comment that
  names a protected attribute is refused with a clear message and nothing is stored.
- **Reads:** the letter, critic verdicts, group-gap context, plateau note and the full trail.
- **Tools:** none; the app records the action, comment and time.
- **Next:** end of the case. Override flips the model's decision; the letter is rebuilt from fixed
  OFFICER_* sentences (a decline lists "the main risk factors the model found"); the model's
  decision stays in the log. Human approval is a Python function called after the graph stops.
- **Never:** treat a letter as final without the button press; accept Override without a comment.

## Results tab
- Shows only audited files in `report/` (`results_test.csv`, `fairness_table.csv`,
  `example_decisions.csv`, `model_card.json`, `g4_report_cautions.csv`). No agent writes in it.

## Veto and rework flow
1. The critic vetoes; the vetoed draft and the reasons are logged and shown.
2. Rework goes to Scoring (banned or missing reasons) or Letter (anything else).
3. Letter and critic run again. At most 2 reworks (the letter is reviewed at most 3 times).
4. After a third veto, the default fixed-sentence letter is shown marked "needs manual review",
   with every veto reason, and the officer decides.

## Settled questions (user, G5 round 2)
- Default model id `claude-opus-5-5`, overridable by `P7_CLAUDE_MODEL`.
- No PD or score in the letter at a calibrated PD of 0% or 100%; fixed note for the officer.
- The client picker uses the committed validation-client file, so the host needs no `data/clean/`.
