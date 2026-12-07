"""Evaluation protocols and statistics for Phase 2.

  * repeated nested cross-validation (E1)
  * blocked "unseen configuration" splits (E2)
  * conformal CV+ prediction intervals (E3)
  * corrected resampled t-test (Nadeau & Bengio 2003), Friedman test, Holm correction
"""
import time

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import KFold, RepeatedKFold

from ..metrics import compute_metrics


# ---------------------------------------------------------------- E1: nested CV

def outer_splits(n, p2, seed):
    nc = p2["nested_cv"]
    rkf = RepeatedKFold(n_splits=nc["outer_folds"], n_repeats=nc["outer_repeats"], random_state=seed)
    return list(rkf.split(np.arange(n)))


def nested_cv_one_model(name, fit_fn, X, y, splits, cfg, p2, seed, log=print):
    """Run one model through every outer fold. Tuning (if any) happens inside fit_fn on the outer-train part."""
    k = p2["nested_cv"]["outer_folds"]
    rows, oof = [], []
    for i, (tr, te) in enumerate(splits):
        t0 = time.perf_counter()
        model = fit_fn(X[tr], y[tr], cfg, p2, seed + i)  # inner seed differs per fold
        fit_s = time.perf_counter() - t0
        pred = model.predict(X[te])
        rows.append({"model": name, "repeat": i // k, "fold": i % k, "fit_s": fit_s, **compute_metrics(y[te], pred)})
        oof += [{"model": name, "repeat": i // k, "row": int(r), "y": float(y[r]), "pred": float(p)}
                for r, p in zip(te, pred)]
        log(f"  {name:10s} fold {i + 1:2d}/{len(splits)}  RMSE={rows[-1]['RMSE']:.4f}  ({fit_s:.1f}s)")
    return pd.DataFrame(rows), pd.DataFrame(oof)


def corrected_ttest(a, b, n_train, n_test):
    """Nadeau & Bengio (2003) corrected resampled t-test on paired per-fold scores a, b.

    Returns (mean difference a-b, t statistic, two-sided p-value). The variance is inflated by
    (1/J + n_test/n_train) to account for overlapping training sets across folds.
    """
    d = np.asarray(a) - np.asarray(b)
    J = len(d)
    var = np.var(d, ddof=1)
    if var == 0:
        return float(d.mean()), 0.0, 1.0
    t = d.mean() / np.sqrt((1.0 / J + n_test / n_train) * var)
    p = 2 * stats.t.sf(abs(t), df=J - 1)
    return float(d.mean()), float(t), float(p)


def holm(pvals):
    """Holm-Bonferroni adjusted p-values (same order as input)."""
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adj[idx] = min(1.0, running)
    return adj


def friedman(long_df, metric="RMSE"):
    """Friedman test over folds (blocks) x models, plus average rank of each model (1 = best)."""
    wide = long_df.pivot_table(index=["repeat", "fold"], columns="model", values=metric)
    ranks = wide.rank(axis=1, ascending=(metric != "R2"))
    chi2, p = stats.friedmanchisquare(*[wide[c].to_numpy() for c in wide.columns])
    return ranks.mean().sort_values(), float(chi2), float(p)


def nemenyi_cd(k, n, alpha=0.05):
    """Critical difference of the Nemenyi post-hoc test (Demsar 2006) for k models on n blocks."""
    q = stats.studentized_range.ppf(1 - alpha, k, np.inf) / np.sqrt(2)
    return float(q * np.sqrt(k * (k + 1) / (6.0 * n)))


# ---------------------------------------------------------------- E2: unseen configurations

def level_blocks(values, min_rows=12):
    """Group the sorted distinct levels of one feature into contiguous blocks holding >= min_rows rows.

    Returns a list of lists of levels. The first and last block lie at the edge of the observed range
    (extrapolation); the others are interior (interpolation between seen levels).
    """
    counts = pd.Series(values).value_counts().sort_index()
    blocks, cur, n = [], [], 0
    for level, c in counts.items():
        cur.append(level)
        n += c
        if n >= min_rows:
            blocks.append(cur)
            cur, n = [], 0
    if cur:  # leftover small block -> merge into the previous one
        if blocks:
            blocks[-1] += cur
        else:
            blocks.append(cur)
    return blocks


# ---------------------------------------------------------------- E3: conformal CV+

def cv_plus(make_model, X_tr, y_tr, X_te, alpha=0.1, K=10, seed=0):
    """CV+ prediction intervals (Barber, Candes, Ramdas, Tibshirani 2021).

    make_model() returns a fresh unfitted estimator. Fits K models, each without one fold, and uses the
    out-of-fold residuals. Guaranteed coverage >= 1 - 2*alpha under exchangeability (~1 - alpha in practice).
    Returns (point prediction = mean of the K fold models, lower, upper).
    """
    n = len(y_tr)
    kf = KFold(K, shuffle=True, random_state=seed)
    resid = np.empty(n)
    fold_of = np.empty(n, int)
    preds_te = []
    for k, (tr, va) in enumerate(kf.split(X_tr)):
        m = make_model().fit(X_tr[tr], y_tr[tr])
        resid[va] = np.abs(y_tr[va] - m.predict(X_tr[va]))
        fold_of[va] = k
        preds_te.append(m.predict(X_te))
    preds_te = np.vstack(preds_te)                    # K x n_te
    mu = preds_te[fold_of]                            # n x n_te : prediction for each test point by the model that did not see row i
    lo_scores = mu - resid[:, None]
    hi_scores = mu + resid[:, None]
    k_lo = int(np.floor(alpha * (n + 1)))             # k-th smallest
    k_hi = int(np.ceil((1 - alpha) * (n + 1)))
    k_lo = max(k_lo, 1)
    k_hi = min(k_hi, n)
    lower = np.sort(lo_scores, axis=0)[k_lo - 1]
    upper = np.sort(hi_scores, axis=0)[k_hi - 1]
    return preds_te.mean(axis=0), lower, upper


def interval_scores(y, lo, hi, alpha):
    """Coverage, mean width, and the interval (Winkler) score; lower width/score is better."""
    y, lo, hi = map(np.asarray, (y, lo, hi))
    cover = (y >= lo) & (y <= hi)
    width = hi - lo
    winkler = width + (2 / alpha) * ((lo - y) * (y < lo) + (y - hi) * (y > hi))
    return {"coverage": float(cover.mean()), "width": float(width.mean()), "winkler": float(winkler.mean())}
