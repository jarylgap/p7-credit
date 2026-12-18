# p7-credit — Credit Default Prediction

Financial machine learning course project. Predicts next-month default (October 2005) for
30,000 credit card clients in Taiwan from their April–September 2005 history
([UCI dataset 350](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)),
and serves the model in a Streamlit web app with a multi-agent explanation layer.

**Deployed app:** https://p7-credit-k6mrysrvnbmvqigdapmwvo.streamlit.app/

## Setup (Windows)

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
py -m pip install -r requirements.txt
copy .env.example .env   # then add your ANTHROPIC_API_KEY
```

## Structure

| Folder | Contents |
| --- | --- |
| `data/raw`, `data/clean` | raw download and processed data (not committed) |
| `notebooks/` | exploration and experiments |
| `src/` | data loading, features, training, evaluation |
| `models/` | saved model artefacts (the app only loads these) |
| `app/` | Streamlit app and LangGraph agents |
| `tests/` | pytest tests |
| `figures/` | PNG figures, 150 dpi |
| `report/` | CSV result tables, `trials_log.csv`, write-up |

## Method in brief

- Stratified 60/20/20 train/validation/test split, seed 42; test used once, at the end.
- All preprocessing (WoE bins, scalers, calibrators, cut-off) fitted on train/validation only.
- Every hyperparameter trial logged in `report/trials_log.csv`.
- Explanations never cite sex, age or marital status.

See `CLAUDE.md` for the full project rules.
