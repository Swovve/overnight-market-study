"""Statistics used by the hypothesis tests, written out so each step is visible.

* ols_cluster: least squares with standard errors clustered on one or two
  dimensions (Cameron, Gelbach and Miller 2011 for the two-way case).
* holm: Holm step-down adjustment for a family of p-values.
* paired_t and bootstrap_mean_ci: for the per-stock before/after comparison.
"""

from __future__ import annotations

import numpy as np
from scipy import stats as sps


def _cluster_meat(X: np.ndarray, resid: np.ndarray, groups: np.ndarray) -> tuple[np.ndarray, int]:
    """Sum of outer products of each cluster's score total, and the cluster count."""
    _, inverse = np.unique(groups, return_inverse=True)
    n_groups = int(inverse.max()) + 1
    sums = np.zeros((n_groups, X.shape[1]))
    np.add.at(sums, inverse, X * resid[:, None])
    return sums.T @ sums, n_groups


def ols_cluster(y, X, names: list[str], clusters: list) -> dict:
    """OLS of y on X with cluster-robust standard errors.

    clusters is a list of one or two arrays of group labels. With two, the
    variance is V(first) + V(second) - V(intersection). Each piece carries the
    usual small-sample factor G/(G-1) * (N-1)/(N-K). p-values use a t
    distribution with (smallest number of clusters - 1) degrees of freedom.
    """
    y = np.asarray(y, dtype=float)
    X = np.asarray(X, dtype=float)
    n, k = X.shape
    bread = np.linalg.pinv(X.T @ X)
    beta = bread @ X.T @ y
    resid = y - X @ beta

    def variance(groups) -> tuple[np.ndarray, int]:
        meat, g = _cluster_meat(X, resid, np.asarray(groups))
        factor = (g / (g - 1)) * ((n - 1) / (n - k)) if g > 1 else np.nan
        return factor * bread @ meat @ bread, g

    if len(clusters) == 1:
        cov, g_min = variance(clusters[0])
    elif len(clusters) == 2:
        a, b = np.asarray(clusters[0]).astype(str), np.asarray(clusters[1]).astype(str)
        cov_a, g_a = variance(a)
        cov_b, g_b = variance(b)
        cov_ab, _ = variance(np.char.add(np.char.add(a, "|"), b))
        cov = cov_a + cov_b - cov_ab
        g_min = min(g_a, g_b)
        if np.any(np.diag(cov) <= 0):  # rare: fall back to the larger one-way variance
            cov = cov_a if np.trace(cov_a) >= np.trace(cov_b) else cov_b
    else:
        raise ValueError("clusters must hold one or two arrays")

    se = np.sqrt(np.diag(cov))
    dof = max(g_min - 1, 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = beta / se
    p = 2 * sps.t.sf(np.abs(t), dof)
    crit = sps.t.ppf(0.975, dof)
    out = {"n": int(n), "k": int(k), "clusters": int(g_min), "dof": int(dof), "terms": {}}
    for i, name in enumerate(names):
        out["terms"][name] = {
            "coef": float(beta[i]), "se": float(se[i]), "t": float(t[i]), "p": float(p[i]),
            "ci_low": float(beta[i] - crit * se[i]), "ci_high": float(beta[i] + crit * se[i]),
        }
    return out


def holm(p_values: dict[str, float]) -> dict[str, float]:
    """Holm step-down adjusted p-values, keyed like the input."""
    items = sorted(p_values.items(), key=lambda kv: (np.inf if np.isnan(kv[1]) else kv[1]))
    m = len(items)
    adjusted, running = {}, 0.0
    for i, (name, p) in enumerate(items):
        if np.isnan(p):
            adjusted[name] = float("nan")
            continue
        running = max(running, min(1.0, (m - i) * p))
        adjusted[name] = float(running)
    return adjusted


def paired_t(differences) -> dict:
    """One-sample t-test that the mean of per-stock differences is zero."""
    d = np.asarray(differences, dtype=float)
    d = d[np.isfinite(d)]
    n = len(d)
    if n < 3:
        return {"n": n, "mean": float("nan"), "se": float("nan"), "t": float("nan"), "p": float("nan"),
                "ci_low": float("nan"), "ci_high": float("nan")}
    mean, se = float(d.mean()), float(d.std(ddof=1) / np.sqrt(n))
    t = mean / se if se > 0 else float("nan")
    crit = sps.t.ppf(0.975, n - 1)
    return {"n": n, "mean": mean, "se": se, "t": float(t), "p": float(2 * sps.t.sf(abs(t), n - 1)),
            "ci_low": mean - crit * se, "ci_high": mean + crit * se}


def bootstrap_mean_ci(differences, resamples: int = 10_000, seed: int = 20261206) -> dict:
    """Percentile 95% interval for the mean, resampling stocks with replacement."""
    d = np.asarray(differences, dtype=float)
    d = d[np.isfinite(d)]
    if len(d) < 3:
        return {"ci_low": float("nan"), "ci_high": float("nan"), "resamples": 0}
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(d), size=(resamples, len(d)))
    means = d[draws].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return {"ci_low": float(low), "ci_high": float(high), "resamples": resamples}
