---
name: credit-app
description: How P7 builds the LangGraph multi-agent system and the Streamlit app, reusing the p3-hrp app structure, number guard, no-key demo mode and deploy checklist. Used by agent-engineer (G5) and app-builder (G6). Not for model training.
---
# Credit app (G5–G6)

**Reference repo:** https://github.com/jarylgap/p3-hrp. Read its app structure, `agents.md`, number-guard code, demo mode and deploy checklist first (via `gh` if logged in, else the web-fetch agent). Copy the patterns, not the content.

## Rules
- The app loads `models/model.joblib` and audited CSVs from `report/`. It never trains or refits.
- **Number guard:** Python tools compute every number and write fixed sentences that contain them. The LLM only picks sentence IDs and orders them; it never writes digits. A post-check rejects any LLM output with a digit not in the tool output.
- **Reasons:** exactly 3 per declined client, from the SHAP reason sentences. Never SEX, AGE, EDUCATION, MARRIAGE or anything derived from them.
- **Demo mode:** with no `ANTHROPIC_API_KEY`, the app runs with a deterministic picker (first-ranked sentences) and says it is in demo mode.
- Keys only from `.env` locally or `st.secrets` on the host.

## G5 — agents (agent-engineer)
1. Draft a short `app/agents.md` in p3-hrp's structure (roles, tools, handoffs, guard). Stop; the user approves.
2. Build in `app/agents/` with LangGraph and `langchain-anthropic` (default model: the latest Claude model). Tests in `tests/test_agents.py` for the guard and the banned reasons.

## G6 — Streamlit app (app-builder)
- `app/streamlit_app.py`: client input or pick a test client → score, decision, 3 reasons, scorecard points.
- `tests/test_app.py`: app imports without a key, no fit/train call anywhere in `app/`.
- Deploy to Streamlit Community Cloud following the p3-hrp checklist (requirements pinned, secrets set in the host, main file path). Deploying is public: stop and get the user's go-ahead first.
