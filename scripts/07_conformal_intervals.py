"""Phase 2 / E3: calibrated prediction intervals for ALE with conformal CV+.

The base paper gives point predictions only. A planner choosing anchor ratio / range / density needs to know
how far the real ALE may be from the prediction. We wrap several regressors in CV+ (Barber et al. 2021),
target 90% coverage, and compare with the Gaussian process' own (Bayesian) 90% interval.

Two settings:
  random CV      : repeated 5x5-fold CV (exchangeable data -> conformal guarantee applies)
  unseen config. : the edge blocks of E2 (extrapolation; exchangeability is violated -> no guarantee)

Writes: results/phase2/tables/conformal_{long,summary}.csv, results/phase2/figures/conformal_coverage.png
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.model_selection import RepeatedKFold

from src.data import FEATURES
from src.phase2.common import load_all, out
from src.phase2.evaluation import cv_plus, interval_scores, level_blocks
from src.phase2.models import fresh, make_gpr
from src.phase2.plots import plot_coverage

CP_MODELS = ["RF-Default", "ET", "GPR", "LogRidge", "TR-RF"]


def evaluate_split(Xtr, ytr, Xte, yte, alpha, K, seed):
    rows = []
    for m in CP_MODELS:
        _, lo, hi = cv_plus(lambda: fresh(m, seed), Xtr, ytr, Xte, alpha=alpha, K=K, seed=seed)
        rows.append({"model": f"{m} CV+", **interval_scores(yte, lo, hi, alpha)})
    gp = make_gpr(seed).fit(Xtr, ytr)
    mu, sd = gp.predict(Xte, return_std=True)
    z = norm.ppf(1 - alpha / 2)
    rows.append({"model": "GPR native", **interval_scores(yte, mu - z * sd, mu + z * sd, alpha)})
    return rows


def main():
    cfg, p2, df, X, y = load_all()
    c = p2["conformal"]
    alpha, K, seed = c["alpha"], c["inner_folds"], p2["seed"]
    tdir, fdir = out(p2, "tables"), out(p2, "figures")
    rows = []

    rkf = RepeatedKFold(n_splits=c["outer_folds"], n_repeats=c["outer_repeats"], random_state=seed)
    for i, (tr, te) in enumerate(rkf.split(X)):
        print(f"random CV fold {i + 1}", flush=True)
        for r in evaluate_split(X[tr], y[tr], X[te], y[te], alpha, K, seed + i):
            rows.append({"setting": "random CV", "split": i, "n_test": len(te), **r})

    for f in p2["loo_level"]["features"]:
        j = FEATURES.index(f)
        blocks = level_blocks(X[:, j], min_rows=12)
        for b in (0, len(blocks) - 1):
            te = np.isin(X[:, j], blocks[b])
            print(f"unseen {f} block {blocks[b]}", flush=True)
            for r in evaluate_split(X[~te], y[~te], X[te], y[te], alpha, K, seed):
                rows.append({"setting": "unseen config.", "split": f"{f}:{b}", "n_test": int(te.sum()), **r})

    long_df = pd.DataFrame(rows)
    long_df.to_csv(tdir / "conformal_long.csv", index=False)
    # weight each split by its number of test rows so coverage is a per-row rate
    summ = (long_df.assign(cw=lambda d: d.coverage * d.n_test, ww=lambda d: d.width * d.n_test,
                           sw=lambda d: d.winkler * d.n_test)
            .groupby(["setting", "model"])[["cw", "ww", "sw", "n_test"]].sum())
    summ = pd.DataFrame({"coverage": summ.cw / summ.n_test, "width": summ.ww / summ.n_test,
                         "winkler": summ.sw / summ.n_test, "n_rows": summ.n_test}).reset_index()
    summ.to_csv(tdir / "conformal_summary.csv", index=False)
    print(f"\n=== {int((1 - alpha) * 100)}% prediction intervals ===")
    print(summ.round(4).to_string(index=False))
    plot_coverage(summ, alpha, fdir / "conformal_coverage.png")
    print("\nSaved to results/phase2/.")


if __name__ == "__main__":
    main()
