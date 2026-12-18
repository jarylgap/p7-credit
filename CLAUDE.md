# CLAUDE.md — p7-credit

Financial ML course project: credit default prediction on the UCI "Default of Credit Card
Clients" dataset (Taiwan, 30,000 clients), ending in a deployed Streamlit app with a
multi-agent (LangGraph) layer.

## Environment
- Windows. Run Python as `py`, never `python`. Inside the project use the venv:
  `.venv\Scripts\python.exe` (or activate `.venv\Scripts\Activate.ps1` first).
- Dependencies are pinned in `requirements.txt`.

## Rules (non-negotiable)

1. **No look-ahead.** Never use information from the future when building features or labels.
2. **Splits.** Every train/test split is ordered in time where the data has a time axis. This
   dataset is one cross-section (features Apr–Sep 2005, label Oct 2005), so the split is a
   **stratified 60/20/20 train/validation/test** split. The **test set is used exactly once**,
   at the end.
3. **Seeds.** Every random seed is fixed to `42`.
4. **Model artefacts.** The trained model is saved to `models/`; the app only loads it. The app
   never retrains.
5. **Numbers in the app.** Inside the app, every number shown comes from a Python tool call,
   never from an LLM. (Pattern: Python writes fixed sentences with the numbers; the LLM only
   picks among them — reused from jarylgap/p3-hrp.)
6. **Secrets.** API keys live only in `.env` (git-ignored) or the host's secrets store.
7. **Outputs.** Figures go to `figures/` as PNG at 150 dpi; result tables go to `report/` as CSV.

## Project-specific rules

8. **Fit only on train/validation.** WoE bins, scalers, calibrators, encoders and the decision
   cut-off are fitted on train or validation data only, never on test.
9. **Trial log.** Every hyperparameter configuration tried is recorded in
   `report/trials_log.csv`.
10. **Fair explanations.** No explanation shown to a user may name sex, age or marital status
    (`SEX`, `AGE`, `MARRIAGE`) as a reason.

## Layout
- `data/raw/` — untouched downloads (git-ignored) · `data/clean/` — processed parquet (git-ignored)
- `notebooks/` — exploration · `src/` — reusable pipeline code · `tests/` — pytest
- `models/` — saved model artefacts · `app/` — Streamlit + agents (load-only)
- `figures/` — PNG 150 dpi · `report/` — CSV tables, trials log, write-up
