"""Phase 2 / E0: two evaluation pitfalls in the ALE literature, quantified.

(a) Single-split variance. The base paper (and later work) reports one 80/20 (or 70/15/15) split with ~16-22
    test rows. We repeat the default-RF experiment on many random 80/20 splits and show how widely test R2 varies.
(b) Target leakage. The UCI file has a 6th column, the standard deviation of ALE over simulation runs. It is a
    by-product of the target, not a design parameter known before simulation. Some later studies use it as an
    input. We measure how much it inflates scores under identical repeated CV.

Writes: results/phase2/tables/split_variance.csv, leakage_ablation.csv, results/phase2/figures/split_variance.png
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedKFold, train_test_split

from src.metrics import compute_metrics
from src.paper_reference import METRICS as PAPER
from src.phase2.common import load_all, load_raw_with_std, out
from src.phase2.models import MODELS
from src.phase2.plots import plot_split_variance
from src.tuning import make_pipeline as rf_pipeline

N_SPLITS = 200


def main():
    cfg, p2, df, X, y = load_all()
    seed = p2["seed"]
    tdir, fdir = out(p2, "tables"), out(p2, "figures")

    # ---- (a) single-split variance
    rows = []
    for s in range(N_SPLITS):
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=s)
        m = rf_pipeline({}, seed).fit(Xtr, ytr)
        rows.append({"split_seed": s, **compute_metrics(yte, m.predict(Xte))})
    sv = pd.DataFrame(rows)
    sv.to_csv(tdir / "split_variance.csv", index=False)
    q = sv[["RMSE", "R2", "MAE"]].quantile([0.025, 0.5, 0.975])
    print(f"Default RF over {N_SPLITS} random 80/20 splits (quantiles):\n{q.round(3).to_string()}")
    print(f"min R2 = {sv.R2.min():.3f}, max R2 = {sv.R2.max():.3f}")
    plot_split_variance(sv.R2.to_numpy(),
                        [("paper RF-RS", PAPER["RS"]["R2"], "#F58518"), ("paper RF-GS", PAPER["GS"]["R2"], "#4C78A8"),
                         ("paper RF-BO", PAPER["BO"]["R2"], "#54A24B")],
                        fdir / "split_variance.png")

    # ---- (b) leakage ablation
    Xr, sd, yr = load_raw_with_std(cfg)
    Xleak = np.column_stack([Xr, sd])
    lk = p2["leakage"]
    rkf = RepeatedKFold(n_splits=lk["folds"], n_repeats=lk["repeats"], random_state=seed)
    rows = []
    for i, (tr, te) in enumerate(rkf.split(Xr)):
        for name in ["RF-Default", "SVR", "GBR"]:
            fit = MODELS[name][0]
            for label, XX in [("4 design features", Xr), ("+ std of ALE (leaky)", Xleak)]:
                mdl = fit(XX[tr], yr[tr], cfg, p2, seed + i)
                rows.append({"model": name, "inputs": label, "fold": i, **compute_metrics(yr[te], mdl.predict(XX[te]))})
    la = pd.DataFrame(rows)
    summ = la.groupby(["model", "inputs"])[["RMSE", "R2", "MAPE"]].agg(["mean", "std"])
    summ.to_csv(tdir / "leakage_ablation.csv")
    print("\nLeakage ablation (repeated 5x5 CV):\n", summ.round(4).to_string())
    print("\nSaved to results/phase2/.")


if __name__ == "__main__":
    main()
