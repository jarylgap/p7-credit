"""WoE binning fitted on train only. Quantile bins, min 5% of rows per bin, monotonic WoE by merging."""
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


def fit_feature(x, y, max_bins=10):
    """Return edges (with -inf/inf) for one feature, fitted on train x, y."""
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


class WoEEncoder:
    def __init__(self, max_bins=10):
        self.max_bins = max_bins

    def fit(self, X, y):
        y = np.asarray(y, float)
        TB = y.sum(); TG = len(y) - TB
        self.features_, self.edges_, self.woe_, rows = list(X.columns), {}, {}, []
        for c in self.features_:
            x = X[c].to_numpy(float)
            e = fit_feature(x, y, self.max_bins)
            n, bad = _stats(x, y, e)
            w = _woe(n, bad, TG, TB)
            good = n - bad
            dg = (good + EPS) / (TG + EPS * len(n)); db = (bad + EPS) / (TB + EPS * len(n))
            iv_bin = (dg - db) * w
            self.edges_[c], self.woe_[c] = e, w
            for i in range(len(n)):
                rows.append({"feature": c, "bin": i, "lower_excl": e[i], "upper_incl": e[i + 1],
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
