"""Top-3 plain-language reasons for a credit decision (rule 5 and rule 10).

`top3_reasons(model_bundle, X_rows)` computes SHAP values (TreeExplainer) on the *uncalibrated* XGBoost
booster, ranks the features that push the default risk UP (largest positive SHAP first), drops every
banned feature (SEX, AGE, age_band, EDUCATION, MARRIAGE and anything derived from them), and returns
exactly 3 reasons per row. If fewer than 3 allowed features push risk up, the next-best allowed
features (highest SHAP) fill the list and are labelled "did not raise the estimated risk".

Every sentence is a fixed template filled by Python; all numbers are formatted here, never by an LLM.
The app's reason tool and G4 (reasons_declined.csv, example_decisions.csv) call this same function.

model_bundle: dict with at least "booster" (xgboost.Booster, the early-stopped trees) and "features"
(input column order). Optional "banned" (extra banned names; the base list below always applies).
"""
import re
import numpy as np
import pandas as pd

# Explicit banned list (rule 10). Matching is by name token, so one-hot / binned / interaction columns
# derived from these (e.g. SEX_2, age_band_30s, EDUCATION=3, PAY_0*SEX, AGE_bin) are banned as well.
BANNED = ("SEX", "AGE", "age_band", "EDUCATION", "MARRIAGE")
# Banned word stems (case-insensitive). A column is banned if any of its words STARTS with a stem; words
# are split at non-alphanumerics and camelCase (is_male, isMale -> "male"; marital_status -> "marital").
# Word-start matching (not raw substring) keeps PAY_AMT*, BILL_AMT*, util_avg_6m, "average", "page",
# "schedule", "reduced" allowed while catching AGE, age_band, EDU, MARITAL, Married, gender, male, female.
BANNED_STEMS = ("SEX", "AGE", "EDU", "MARIT", "MARRI", "GENDER", "MALE", "FEMALE")
# Long stems with no collision risk are also matched as plain substrings (e.g. "clientgender", "ismarried").
_SUBSTRING_STEMS = ("SEX", "GENDER", "FEMALE", "MARIT", "MARRI", "EDUCATION")

_MONTH_PAY = {"PAY_0": "September", "PAY_2": "August", "PAY_3": "July", "PAY_4": "June", "PAY_5": "May",
              "PAY_6": "April"}
_MONTH_AMT = {1: "September", 2: "August", 3: "July", 4: "June", 5: "May", 6: "April"}
BILL_COLS = [f"BILL_AMT{i}" for i in range(1, 7)]


def is_banned(name, extra=()):
    """True if the column is a protected attribute or derived from one (word-start match on BANNED_STEMS)."""
    n = str(name)
    if n in BANNED or n in set(extra):
        return True
    words = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", n)  # camelCase -> separate words
    tokens = [t for t in re.split(r"[^A-Za-z0-9]+", words.upper()) if t]
    if any(t.startswith(b) for t in tokens for b in BANNED_STEMS):
        return True
    up = n.upper()
    return any(b in up for b in _SUBSTRING_STEMS)


def _months(k):
    return f"{k} month{'s' if k != 1 else ''}"


def _pay_status(code):
    code = int(code)
    if code == -2:
        return "no credit used"
    if code == -1:
        return "paid in full"
    if code == 0:
        return "revolving credit (minimum payment made)"
    return f"payment {_months(code)} late"


def describe(feature, row):
    """Fixed sentence describing the client's value of `feature` (numbers formatted in Python)."""
    v = row[feature]
    if feature in _MONTH_PAY:
        return f"Repayment status in {_MONTH_PAY[feature]} 2005: {_pay_status(v)}."
    if feature == "LIMIT_BAL":
        return f"Credit limit is NT$ {float(v):,.0f}."
    m = re.fullmatch(r"BILL_AMT([1-6])", feature)
    if m:
        return f"Bill statement for {_MONTH_AMT[int(m.group(1))]} 2005 was NT$ {float(v):,.0f}."
    m = re.fullmatch(r"PAY_AMT([1-6])", feature)
    if m:
        return f"Amount paid in {_MONTH_AMT[int(m.group(1))]} 2005 was NT$ {float(v):,.0f}."
    if feature == "util_avg_6m":
        return f"Average bill over the last 6 months was {float(v):.0%} of the credit limit."
    if feature == "util_latest":
        return f"The September 2005 bill was {float(v):.0%} of the credit limit."
    if feature == "pay_ratio":
        if all(c in row.index for c in BILL_COLS) and float(row[BILL_COLS].sum()) < 1:
            return "Bills over the last 6 months totalled zero or less."
        return f"Payments over the last 6 months covered {float(v):.0%} of the billed amounts."
    if feature == "worst_delay":
        k = int(v)
        return ("No payment in the last 6 months was late." if k == 0 else
                f"The worst repayment delay in the last 6 months was {_months(k)}.")
    if feature == "n_months_delayed":
        return f"Payments were late in {int(v)} of the last 6 months."
    if feature == "bill_trend":
        x = float(v)
        if x == 0:
            return "Bills stayed flat over the last 6 months."
        return (f"Bills {'rose' if x > 0 else 'fell'} over the last 6 months by about {abs(x):.1%} "
                f"of the credit limit per month.")
    raise KeyError(f"no reason template for feature {feature!r}")


TEMPLATED = (list(_MONTH_PAY) + ["LIMIT_BAL"] + BILL_COLS + [f"PAY_AMT{i}" for i in range(1, 7)] +
             ["util_avg_6m", "util_latest", "pay_ratio", "worst_delay", "n_months_delayed", "bill_trend"])

_EXPLAINERS = {}


def _explainer(booster):
    import shap
    key = id(booster)
    if key not in _EXPLAINERS:
        _EXPLAINERS[key] = (booster, shap.TreeExplainer(booster))
    return _EXPLAINERS[key][1]


def allowed_features(model_bundle):
    extra = tuple(model_bundle.get("banned", ()))
    return [f for f in model_bundle["features"] if not is_banned(f, extra)]


def top3_reasons(model_bundle, X_rows):
    """List (one per row of X_rows) of 3 dicts: rank, feature, value, shap, raises_risk, sentence."""
    feats = list(model_bundle["features"])
    X = pd.DataFrame(X_rows).reset_index(drop=True)
    Xf = X[feats]
    allowed = allowed_features(model_bundle)
    if len(allowed) < 3:
        raise ValueError(f"only {len(allowed)} allowed features; 3 reasons impossible")
    for f in allowed:  # fail loudly before computing anything if a template is missing
        if f not in TEMPLATED:
            raise KeyError(f"no reason template for feature {f!r}")
    sv = np.asarray(_explainer(model_bundle["booster"]).shap_values(Xf))
    assert sv.shape == Xf.shape, sv.shape
    idx = np.array([feats.index(f) for f in allowed])
    out = []
    for i in range(len(X)):
        s = sv[i, idx]
        order = np.lexsort((np.arange(len(idx)), -s))  # largest SHAP first; ties -> feature order
        reasons = []
        for r, j in enumerate(order[:3], start=1):
            f = allowed[j]
            up = bool(s[j] > 0)
            sent = describe(f, X.iloc[i]) + (" This raised the estimated risk." if up else
                                             " This did not raise the estimated risk.")
            reasons.append({"rank": r, "feature": f, "value": X.iloc[i][f], "shap": float(s[j]),
                            "raises_risk": up, "sentence": sent})
        assert len(reasons) == 3 and not any(is_banned(x["feature"]) for x in reasons)
        out.append(reasons)
    return out


def reasons_frame(model_bundle, X_rows, ids=None):
    """Wide table: one row per client, reason_{1..3}_{feature,shap,sentence}."""
    res = top3_reasons(model_bundle, X_rows)
    rows = []
    for k, reasons in enumerate(res):
        d = {"ID": ids[k]} if ids is not None else {}
        for x in reasons:
            d[f"reason_{x['rank']}_feature"] = x["feature"]
            d[f"reason_{x['rank']}_shap"] = x["shap"]
            d[f"reason_{x['rank']}_raises_risk"] = x["raises_risk"]
            d[f"reason_{x['rank']}_sentence"] = x["sentence"]
        rows.append(d)
    return pd.DataFrame(rows)
