"""WoE binning fitted on train only. Quantile bins, min 5% of rows per bin, then a shape constraint by merging.

Shapes (per feature):
  "monotone" (default, round-1 behaviour): WoE monotone in x, direction = sign of Spearman corr.
  "u_shape": risk may fall then rise (one turning point). WoE must be non-decreasing up to the
             highest-WoE (lowest-risk) bin and non-increasing after it. Used for utilisation,
             whose default rate is U-shaped. Adjacent violators are merged as in "monotone".

Round-3 (Step 5) rules, used through fit_feature_capped / WoEEncoder(init_bins=...):
  "monotone_capped": start from `init_bins` quantile bins, merge bins < 5% of rows, enforce monotone
             WoE, then merge the adjacent pair with the closest WoE until <= max_bins bins remain.
  "special_le0": a separate bin for x <= 0, then "monotone_capped" on x > 0 with <= max_bins - 1 bins
             (the 5% minimum is measured against all rows). Used for utilisation.
  "categorical": one bin per distinct value (e.g. SEX with 2 levels).
Round-1 / round-2 callers (no init_bins) are unchanged.
"""
import numpy as np
import pandas as pd

MIN_FRAC = 0.05
EPS = 0.5  # additive smoothing on good/bad counts per bin


def _stats(x, y, edges):
    b = np.digitize(x, edges[1:-1], right=True)  # bin index 0..k-1 for intervals (e_i, e_{i+1}]
    k = len(edges) - 1
    n = np.bincount(b, minlength=k)
    bad = np.bincount(b, weights=y, minlength=k)
    return n, bad


def _woe(n, bad, tot_good, tot_bad):
    good = n - bad
    return np.log(((good + EPS) / (tot_good + EPS * len(n))) / ((bad + EPS) / (tot_bad + EPS * len(n))))


SHAPES = ("monotone", "u_shape")
SHAPES_CAPPED = ("monotone_capped", "special_le0", "categorical")


def _u_violations(w):
    """Indices j where the pair (j, j+1) breaks the single-peak WoE shape (peak = argmax WoE)."""
    t = int(np.argmax(w))
    d = np.diff(w)
    return np.array([j for j in range(len(d)) if (j < t and d[j] < 0) or (j >= t and d[j] > 0)], dtype=int)


def fit_feature(x, y, max_bins=10, shape="monotone"):
    """Return edges (with -inf/inf) for one feature, fitted on train x, y."""
    if shape not in SHAPES:
        raise ValueError(f"unknown shape {shape!r}")
    x = np.asarray(x, float); y = np.asarray(y, float)
    qs = np.unique(np.quantile(x, np.linspace(0, 1, max_bins + 1)[1:-1]))
    edges = np.concatenate([[-np.inf], qs, [np.inf]])
    N, TB = len(x), y.sum(); TG = N - TB
    # 1) merge bins below MIN_FRAC into the smaller neighbour
    while len(edges) > 2:
        n, _ = _stats(x, y, edges)
        i = int(np.argmin(n))
        if n[i] >= MIN_FRAC * N:
            break
        if i == 0: drop = 1
        elif i == len(n) - 1: drop = i
        else: drop = i if n[i - 1] <= n[i + 1] else i + 1
        edges = np.delete(edges, drop)
    if shape == "u_shape":
        # 2b) enforce a single-peak WoE (risk falls then rises); merge the closest violating pair
        while len(edges) > 2:
            n, bad = _stats(x, y, edges)
            w = _woe(n, bad, TG, TB)
            viol = _u_violations(w)
            if len(viol) == 0:
                break
            j = viol[np.argmin(np.abs(np.diff(w))[viol])]
            edges = np.delete(edges, j + 1)
        return edges
    # 2) enforce monotonic WoE (direction = sign of Spearman corr with default)
    rho = pd.Series(x).corr(pd.Series(y), method="spearman")
    sign = -1.0 if (np.isnan(rho) or rho >= 0) else 1.0  # risk rises with x -> WoE must fall
    while len(edges) > 2:
        n, bad = _stats(x, y, edges)
        w = _woe(n, bad, TG, TB)
        d = np.diff(w) * sign
        viol = np.where(d < 0)[0]
        if len(viol) == 0:
            break
        j = viol[np.argmin(np.abs(np.diff(w))[viol])]  # merge the closest violating pair
        edges = np.delete(edges, j + 1)
    return edges


def _merge_small(x, y, edges, min_n):
    while len(edges) > 2:
        n, _ = _stats(x, y, edges)
        i = int(np.argmin(n))
        if n[i] >= min_n:
            break
        if i == 0: drop = 1
        elif i == len(n) - 1: drop = i
        else: drop = i if n[i - 1] <= n[i + 1] else i + 1
        edges = np.delete(edges, drop)
    return edges


def _monotone_capped(x, y, edges, TG, TB, max_bins, min_n):
    edges = _merge_small(x, y, edges, min_n)
    rho = pd.Series(x).corr(pd.Series(y), method="spearman")
    sign = -1.0 if (np.isnan(rho) or rho >= 0) else 1.0  # risk rises with x -> WoE must fall
    while len(edges) > 2:
        n, bad = _stats(x, y, edges)
        w = _woe(n, bad, TG, TB)
        viol = np.where(np.diff(w) * sign < 0)[0]
        if len(viol) == 0:
            break
        j = viol[np.argmin(np.abs(np.diff(w))[viol])]
        edges = np.delete(edges, j + 1)
    while len(edges) - 1 > max_bins:  # cap: merging adjacent bins keeps the order monotone
        n, bad = _stats(x, y, edges)
        j = int(np.argmin(np.abs(np.diff(_woe(n, bad, TG, TB)))))
        edges = np.delete(edges, j + 1)
    return edges


def fit_feature_capped(x, y, max_bins=6, shape="monotone_capped", init_bins=20, min_frac=MIN_FRAC):
    """Round-3 binning. Returns edges (with -inf/inf); bins are (e_i, e_{i+1}]."""
    if shape not in SHAPES_CAPPED:
        raise ValueError(f"unknown shape {shape!r}")
    x = np.asarray(x, float); y = np.asarray(y, float)
    N, TB = len(x), y.sum(); TG = N - TB
    if shape == "categorical":
        u = np.unique(x)
        return np.concatenate([[-np.inf], (u[:-1] + u[1:]) / 2, [np.inf]])
    if shape == "special_le0":
        m = x > 0
        xs, ys = x[m], y[m]
        qs = np.unique(np.quantile(xs, np.linspace(0, 1, init_bins + 1)[1:-1]))
        e = np.concatenate([[0.0], qs[qs > 0], [np.inf]])  # first rest-bin starts at (0, ...]
        # the rest is binned on x > 0 only; WoE uses the full-sample good/bad totals
        e = _monotone_capped(xs, ys, np.concatenate([[-np.inf], e[1:]]), TG, TB, max_bins - 1, min_frac * N)
        return np.concatenate([[-np.inf, 0.0], e[1:]])
    qs = np.unique(np.quantile(x, np.linspace(0, 1, init_bins + 1)[1:-1]))
    edges = np.concatenate([[-np.inf], qs, [np.inf]])
    return _monotone_capped(x, y, edges, TG, TB, max_bins, min_frac * N)


class WoEEncoder:
    def __init__(self, max_bins=10, shapes=None, init_bins=None):
        self.max_bins = max_bins
        self.init_bins = init_bins  # None: round-1/2 binning; int: round-3 fit_feature_capped
        self.shapes = dict(shapes or {})  # feature -> shape; features not listed use "monotone"

    def fit(self, X, y):
        y = np.asarray(y, float)
        TB = y.sum(); TG = len(y) - TB
        self.features_, self.edges_, self.woe_, rows = list(X.columns), {}, {}, []
        unknown = set(self.shapes) - set(self.features_)
        if unknown:
            raise ValueError(f"shapes given for features not in X: {sorted(unknown)}")
        default = "monotone" if self.init_bins is None else "monotone_capped"
        self.shapes_ = {c: self.shapes.get(c, default) for c in self.features_}
        for c in self.features_:
            x = X[c].to_numpy(float)
            if self.init_bins is None:
                e = fit_feature(x, y, self.max_bins, self.shapes_[c])
            else:
                e = fit_feature_capped(x, y, self.max_bins, self.shapes_[c], self.init_bins)
            n, bad = _stats(x, y, e)
            w = _woe(n, bad, TG, TB)
            good = n - bad
            dg = (good + EPS) / (TG + EPS * len(n)); db = (bad + EPS) / (TB + EPS * len(n))
            iv_bin = (dg - db) * w
            self.edges_[c], self.woe_[c] = e, w
            for i in range(len(n)):
                rows.append({"feature": c, "shape": self.shapes_[c], "bin": i, "lower_excl": e[i], "upper_incl": e[i + 1],
                             "n": int(n[i]), "pct": n[i] / len(y), "bad": int(bad[i]),
                             "bad_rate": bad[i] / n[i], "woe": w[i], "iv_bin": iv_bin[i],
                             "iv_feature": iv_bin.sum()})
        self.table_ = pd.DataFrame(rows)
        self.iv_ = self.table_.groupby("feature")["iv_bin"].sum().sort_values(ascending=False)
        return self

    def bin_index(self, X):
        return pd.DataFrame({c: np.digitize(X[c].to_numpy(float), self.edges_[c][1:-1], right=True)
                             for c in self.features_}, index=X.index)

    def transform(self, X):
        B = self.bin_index(X)
        return pd.DataFrame({c: self.woe_[c][B[c].to_numpy()] for c in self.features_}, index=X.index)
