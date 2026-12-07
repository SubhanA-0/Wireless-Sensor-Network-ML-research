"""Phase 2 / E1: repeated nested cross-validation of the base paper's tuned RF and alternative models.

Outer loop: 5-fold CV repeated 5 times (25 test folds, every row is tested 5 times).
Inner loop: each model's own tuning (5-fold CV on the outer-training part only).
Per-model results are cached in results/phase2/cache/, so an interrupted run resumes where it stopped.

Usage:
    python scripts/05_nested_cv.py              # all models
    python scripts/05_nested_cv.py --quick      # skip the slow RF-GS (400-point grid)
    python scripts/05_nested_cv.py --force      # ignore the cache
Writes: results/phase2/tables/nested_{long,summary,pairwise,ranks}.csv, results/phase2/figures/nested_*.png
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.metrics import METRIC_NAMES
from src.phase2.common import cache_dir, load_all, out
from src.phase2.evaluation import corrected_ttest, friedman, holm, nemenyi_cd, nested_cv_one_model, outer_splits
from src.phase2.models import MODELS
from src.phase2.plots import FAMILY_COLORS, plot_cd, plot_nested_box


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="skip RF-GS")
    ap.add_argument("--force", action="store_true", help="recompute even if cached")
    ap.add_argument("--models", nargs="*", help="subset of models to run")
    args = ap.parse_args()

    cfg, p2, df, X, y = load_all()
    seed = p2["seed"]
    splits = outer_splits(len(y), p2, seed)
    names = args.models or list(MODELS)
    if args.quick or not p2["nested_cv"]["include_grid_search"]:
        names = [n for n in names if n != "RF-GS"]
    cdir, tdir, fdir = cache_dir(p2), out(p2, "tables"), out(p2, "figures")

    longs, oofs = [], []
    for name in names:
        f_long, f_oof = cdir / f"nested_{name}.csv", cdir / f"nested_oof_{name}.csv"
        if f_long.exists() and not args.force:
            print(f"[cache] {name}")
        else:
            print(f"[run] {name}", flush=True)
            l, o = nested_cv_one_model(name, MODELS[name][0], X, y, splits, cfg, p2, seed,
                                       log=lambda s: print(s, flush=True))
            l.to_csv(f_long, index=False)
            o.to_csv(f_oof, index=False)
        longs.append(pd.read_csv(f_long))
        oofs.append(pd.read_csv(f_oof))
    long_df = pd.concat(longs, ignore_index=True)
    oof_df = pd.concat(oofs, ignore_index=True)
    long_df.to_csv(tdir / "nested_long.csv", index=False)

    # ---- summary: mean +- std over the 25 outer folds, plus pooled out-of-fold R2 per repeat
    summ = long_df.groupby("model")[METRIC_NAMES + ["fit_s"]].agg(["mean", "std"])
    pooled = (oof_df.groupby(["model", "repeat"])
              .apply(lambda d: 1 - ((d.y - d.pred) ** 2).sum() / ((d.y - d.y.mean()) ** 2).sum())
              .groupby("model").agg(["mean", "std"]))
    summ[("pooled_R2", "mean")] = pooled["mean"]
    summ[("pooled_R2", "std")] = pooled["std"]
    summ[("family", "")] = [MODELS[m][1] for m in summ.index]
    summ = summ.loc[[n for n in names if n in summ.index]]
    summ.to_csv(tdir / "nested_summary.csv")
    print("\n=== Nested CV (mean over 25 outer folds) ===")
    print(summ.xs("mean", axis=1, level=1)[["RMSE", "MAE", "R2", "MAPE", "pooled_R2", "fit_s"]].round(4).to_string())

    # ---- pairwise corrected t-tests against two references: the paper's model and the proposed model
    n = len(y)
    n_test = n // p2["nested_cv"]["outer_folds"]
    n_train = n - n_test
    wide = long_df.pivot_table(index=["repeat", "fold"], columns="model", values="RMSE")
    rows = []
    for ref in [r for r in ("RF-GS", "RF-BO", "TR-RF") if r in wide]:
        others = [m for m in wide.columns if m != ref]
        res = [corrected_ttest(wide[m], wide[ref], n_train, n_test) for m in others]
        adj = holm([r[2] for r in res])
        wins = [(wide[m] < wide[ref]).mean() for m in others]
        for m, (d, t, p), pa, w in zip(others, res, adj, wins):
            rows.append({"reference": ref, "model": m, "mean_RMSE_diff(model-ref)": d, "t": t, "p": p,
                         "p_holm": pa, "folds_model_better": w})
    pw = pd.DataFrame(rows)
    pw.to_csv(tdir / "nested_pairwise.csv", index=False)
    print("\n=== Corrected resampled t-tests (RMSE) ===")
    print(pw.round(4).to_string(index=False))

    # ---- Friedman + average ranks + Nemenyi critical difference
    ranks, chi2, p = friedman(long_df, "RMSE")
    cd = nemenyi_cd(len(ranks), len(wide))
    ranks.rename("avg_rank").to_frame().to_csv(tdir / "nested_ranks.csv")
    with open(tdir / "nested_friedman.json", "w") as f:
        json.dump({"chi2": chi2, "p": p, "nemenyi_cd": cd, "n_blocks": len(wide), "k": len(ranks)}, f, indent=2)
    print(f"\nFriedman chi2={chi2:.2f}, p={p:.2e}; Nemenyi CD={cd:.2f}")
    print(ranks.round(2).to_string())

    plot_nested_box(long_df, [n for n in names if n in wide], fdir / "nested_rmse_box.png")
    plot_cd(ranks, cd, fdir / "nested_cd.png")
    print("\nSaved to results/phase2/.")


if __name__ == "__main__":
    main()
