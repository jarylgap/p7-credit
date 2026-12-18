# Deploy checklist (Streamlit Community Cloud)

**Deployed 2026-12-18:** https://p7-credit-k6mrysrvnbmvqigdapmwvo.streamlit.app/ (from commit 0969a50).

Deploying publishes the app. The user does steps 1 to 7 at share.streamlit.io after giving the go-ahead.

1. Repo `jarylgap/p7-credit`, branch `main`. Everything below must be committed and pushed first.
2. Main file path: `app/streamlit_app.py`.
3. Python version: 3.12 (Advanced settings; the models were built with 3.12.10).
4. Dependencies: the root `requirements.txt` (pinned, reused as is). Size note: it also lists packages the app
   does not import (ucimlrepo, seaborn, pytest). The heavy ones the app does need are xgboost, shap (pulls numba),
   scikit-learn, langgraph and langchain-anthropic. Expect a slow first build. Optional later: a slimmer file.
5. Secrets (host Settings > Secrets, never in the repo, never in chat):
   ```toml
   ANTHROPIC_API_KEY = "paste the key here"      # optional: without it the app runs in demo mode
   P7_CLAUDE_MODEL = "claude-opus-5-5"           # optional: overrides the default model id
   ```
6. Files the app reads at run time (all tracked in git; `data/clean/` and `_workspace/` are NOT needed):
   - `models/model.joblib`, `models/scorecard.joblib` (SHA-256 checked against each other)
   - `app/data/validation_clients.parquet`, `app/data/manifest.json` (SHA-256 checked)
   - `report/`: `cleaning_log.csv`, `model_card.json`, `fairness_table.csv`, `results_test.csv`,
     `expected_loss.csv`, `example_decisions.csv`, `g4_report_cautions.csv`
   - `figures/calibration_plot.png`, `figures/shap_global_importance.png`
   - code: `app/` (`streamlit_app.py`, `tools.py`, `agents/`), `src/__init__.py`, `src/reasons.py`, and lazily
     `src/scorecard.py` with `src/baseline.py` and `src/woe.py` (imported for `pd_to_score`; their data loaders never run)
   - `.streamlit/config.toml` (theme and server settings only)
7. After deploy, check WITHOUT a key set: the demo banner shows, pick client 19298, press Run, see 3 reasons and
   the Pass verdict; check the Results tab; open the URL on a phone.
8. Before pushing (do this before step 1): confirm no key in the repo or its history:
   `git log -p --all | grep -E "sk-an[t]-[A-Za-z0-9_-]{20,}"` must return nothing (the `[t]` keeps this line from
   matching itself); `.env` is git-ignored.

Local run: `.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py`
