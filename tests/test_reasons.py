"""Rule 10: reasons never name SEX, AGE, age_band, EDUCATION, MARRIAGE or derived columns; always 3 reasons.

Synthetic data only (no project rows): the banned columns are made the strongest predictors on purpose.
"""
import numpy as np
import pandas as pd
import pytest
import xgboost as xgb

from src.reasons import top3_reasons, reasons_frame, is_banned, allowed_features, TEMPLATED, BANNED

SEED = 42
ALLOWED = ["PAY_0", "LIMIT_BAL", "util_avg_6m", "pay_ratio", "worst_delay", "bill_trend", "PAY_AMT1"]
BANNED_COLS = ["SEX", "AGE", "age_band_30s", "EDUCATION_2", "MARRIAGE", "AGE_x_PAY_0"]


def _fit(features, strong):
    rng = np.random.default_rng(SEED)
    n = 3000
    X = pd.DataFrame({c: rng.normal(size=n) for c in features})
    X["PAY_0"] = rng.integers(-2, 9, size=n) if "PAY_0" in features else 0
    X["worst_delay"] = rng.integers(0, 9, size=n) if "worst_delay" in features else 0
    X = X[features]
    z = 3.0 * X[strong].sum(axis=1) + 0.3 * X[[c for c in features if c not in strong]].sum(axis=1)
    y = (z + rng.normal(size=n) > 0).astype(int)
    m = xgb.XGBClassifier(n_estimators=60, max_depth=3, learning_rate=0.2, random_state=SEED,
                          tree_method="hist").fit(X, y)
    return {"booster": m.get_booster(), "features": features}, X


@pytest.fixture(scope="module")
def strong_banned():
    return _fit(ALLOWED + BANNED_COLS, strong=BANNED_COLS)


def test_banned_names():
    for c in list(BANNED) + BANNED_COLS + ["sex", "Age_band", "EDUCATION=3", "PAY_0*SEX"]:
        assert is_banned(c), c
    for c in TEMPLATED:
        assert not is_banned(c), c


MODEL_FEATURES = (["LIMIT_BAL", "PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
                  + [f"BILL_AMT{i}" for i in range(1, 7)] + [f"PAY_AMT{i}" for i in range(1, 7)]
                  + ["util_avg_6m", "pay_ratio", "worst_delay", "bill_trend"])


def test_banned_tokens_extended():
    for c in ["EDU", "edu_level", "MARITAL", "marital_status", "Married", "is_male", "isMale", "gender",
              "FEMALE", "female_flag", "age_band", "AGE", "Age", "sex_2", "clientGender", "EDUCATION_3"]:
        assert is_banned(c), c


def test_no_collision_with_allowed_features():
    # every non-protected model input and every templated feature must stay allowed
    for c in MODEL_FEATURES + TEMPLATED:
        assert not is_banned(c), c
    for c in ["PAY_AMT1", "BILL_AMT6", "util_avg_6m", "average_bill", "page_count", "schedule_flag",
              "reduced_limit", "amount_total", "usage_ratio", "mileage"]:
        assert not is_banned(c), c


def test_never_banned_always_three(strong_banned):
    bundle, X = strong_banned
    res = top3_reasons(bundle, X.iloc[:500])
    assert len(res) == 500
    for reasons in res:
        assert len(reasons) == 3
        assert len({r["feature"] for r in reasons}) == 3
        for r in reasons:
            assert not is_banned(r["feature"]) and r["feature"] in ALLOWED
            assert all(b.lower() not in r["sentence"].lower() for b in ["sex", "gender", "education", "marri"])
    # sanity: without the filter the banned columns would dominate the ranking
    import shap
    sv = shap.TreeExplainer(bundle["booster"]).shap_values(X.iloc[:500])
    top = np.array(X.columns)[np.argsort(-sv, axis=1)[:, :3]]
    assert np.isin(top, BANNED_COLS).mean() > 0.5


def test_extra_banned_from_bundle(strong_banned):
    bundle, X = strong_banned
    b2 = dict(bundle, banned=["PAY_0"])
    assert "PAY_0" not in allowed_features(b2)
    for reasons in top3_reasons(b2, X.iloc[:200]):
        assert len(reasons) == 3 and all(r["feature"] != "PAY_0" for r in reasons)


def test_three_when_few_push_up():
    bundle, X = _fit(["SEX", "AGE", "LIMIT_BAL", "pay_ratio", "bill_trend"], strong=["SEX", "AGE"])
    res = top3_reasons(bundle, X.iloc[:300])
    for reasons in res:
        assert [r["rank"] for r in reasons] == [1, 2, 3]
        assert {r["feature"] for r in reasons} == {"LIMIT_BAL", "pay_ratio", "bill_trend"}
        shaps = [r["shap"] for r in reasons]
        assert shaps == sorted(shaps, reverse=True)
        for r in reasons:
            assert r["sentence"].endswith("raised the estimated risk." if r["raises_risk"] else
                                          "did not raise the estimated risk.")


def test_fewer_than_three_allowed_raises():
    bundle, X = _fit(["SEX", "AGE", "LIMIT_BAL", "pay_ratio"], strong=["SEX"])
    with pytest.raises(ValueError):
        top3_reasons(bundle, X.iloc[:5])


def test_frame(strong_banned):
    bundle, X = strong_banned
    f = reasons_frame(bundle, X.iloc[:10], ids=list(range(10)))
    assert f.shape[0] == 10
    assert not f[[f"reason_{k}_feature" for k in (1, 2, 3)]].map(is_banned).any().any()
