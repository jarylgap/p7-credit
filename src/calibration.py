"""Calibrator used by src/model.py (G3): maps the uncalibrated XGBoost PD to a calibrated PD.

Kept in its own module so the pickled object in model.joblib resolves to src.calibration.Calibrator.
"""
import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

SEED = 42


def platt_fit(p, y):
    z = np.log(np.clip(p, 1e-12, 1 - 1e-12) / (1 - np.clip(p, 1e-12, 1 - 1e-12))).reshape(-1, 1)
    return LogisticRegression(alpha=1e-6, solver="lbfgs", max_iter=5000, random_state=SEED).fit(z, y)


class Calibrator:
    """Maps the uncalibrated XGBoost PD to a calibrated PD (fitted on validation)."""
    def __init__(self, method):
        self.method = method

    def fit(self, p, y):
        if self.method == "isotonic":
            self.m_ = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(p, y)
        else:
            self.m_ = platt_fit(p, y)
        return self

    def predict(self, p):
        p = np.asarray(p, float)
        if self.method == "isotonic":
            return self.m_.predict(p)
        z = np.log(np.clip(p, 1e-12, 1 - 1e-12) / (1 - np.clip(p, 1e-12, 1 - 1e-12))).reshape(-1, 1)
        return self.m_.predict_proba(z)[:, 1]
