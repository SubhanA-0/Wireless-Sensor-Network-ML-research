"""Phase 2 / E2: generalisation to UNSEEN network configurations (blocked cross-validation).

A random split (as in the base paper) tests every model on configurations whose parameter levels were all
seen during training. A network designer instead wants ALE for a configuration that was NOT simulated,
e.g. a denser network or a longer transmission range than any simulated one.

For each feature we sort its distinct levels into contiguous blocks of >= 12 rows and hold out one block at a time
(train on all other rows). The lowest and highest blocks require EXTRAPOLATION beyond the training range;
the other blocks require INTERPOLATION between seen levels. Tuning (where a model has any) uses the training rows only.

Writes: results/phase2/tables/unseen_{predictions,summary,blocks}.csv, results/phase2/figures/unseen_*.png
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data import FEATURES
from src.phase2.common import cache_dir, load_all, out
from src.phase2.evaluation import level_blocks
from src.phase2.models import MODELS
from src.phase2.plots import color, plot_unseen

E2_MODELS = ["RF-Default", "RF-BO", "ET", "GBR", "SVR", "kNN", "GPR", "LogRidge", "TR-RF"]


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def main():
    cfg, p2, df, X, y = load_all()
    seed = p2["seed"]
    tdir, fdir, cdir = out(p2, "tables"), out(p2, "figures"), cache_dir(p2)
    cache = cdir / "unseen_predictions.csv"

    if cache.exists() and "--force" not in sys.argv:
        pred = pd.read_csv(cache)
        print("[cache] unseen_predictions.csv")
    else:
        rows, block_rows = [], []
        for f in p2["loo_level"]["features"]:
            j = FEATURES.index(f)
            blocks = level_blocks(X[:, j], min_rows=12)
            for b, levels in enumerate(blocks):
                te = np.isin(X[:, j], levels)
                kind = "low edge" if b == 0 else ("high edge" if b == len(blocks) - 1 else "interior")
                block_rows.append({"feature": f, "block": b, "levels": str(levels), "n_test": int(te.sum()), "kind": kind})
                print(f"{f}: block {b} {levels} ({te.sum()} rows, {kind})", flush=True)
                for m in E2_MODELS:
                    model = MODELS[m][0](X[~te], y[~te], cfg, p2, seed)
                    for r, p in zip(np.where(te)[0], model.predict(X[te])):
                        rows.append({"feature": f, "block": b, "kind": kind, "model": m, "row": int(r),
                                     "value": X[r, j], "y": y[r], "pred": float(p)})
        pred = pd.DataFrame(rows)
        pred.to_csv(cache, index=False)
        pd.DataFrame(block_rows).to_csv(tdir / "unseen_blocks.csv", index=False)
    pred.to_csv(tdir / "unseen_predictions.csv", index=False)

    # ---- summary tables
    g = pred.groupby(["model", "feature"])
    summ = g.apply(lambda d: rmse(d.y, d.pred)).unstack("feature")[p2["loo_level"]["features"]]

    # random-split reference: pooled out-of-fold RMSE from the nested CV (E1) if available
    ref = {}
    for m in E2_MODELS:
        f_oof = cdir / f"nested_oof_{m}.csv"
        if f_oof.exists():
            o = pd.read_csv(f_oof)
            ref[m] = o.groupby("repeat").apply(lambda d: rmse(d.y, d.pred)).mean()
    summ.insert(0, "random 5-fold", pd.Series(ref))
    summ["mean unseen"] = summ[p2["loo_level"]["features"]].mean(axis=1)
    summ = summ.loc[E2_MODELS]
    summ.to_csv(tdir / "unseen_summary.csv")
    print("\n=== RMSE: random CV vs unseen configurations ===")
    print(summ.round(4).to_string())

    # extrapolation (edge blocks) vs interpolation (interior blocks), and signed bias on edges
    pred["edge"] = np.where(pred.kind == "interior", "interior", "edge")
    by_kind = pred.groupby(["model", "edge"]).apply(lambda d: rmse(d.y, d.pred)).unstack("edge")
    bias = (pred[pred.edge == "edge"].assign(err=lambda d: d.pred - d.y)
            .groupby(["model", "kind"])["err"].mean().unstack("kind"))
    kinds = pd.concat([by_kind.add_prefix("RMSE "), bias.add_prefix("bias ")], axis=1).loc[E2_MODELS]
    kinds.to_csv(tdir / "unseen_edge_vs_interior.csv")
    print("\n=== Edge (extrapolation) vs interior (interpolation) ===")
    print(kinds.round(4).to_string())

    # per-block table (useful for the discussion)
    pb = pred.groupby(["feature", "block", "kind", "model"]).apply(lambda d: rmse(d.y, d.pred)).unstack("model")[E2_MODELS]
    pb.to_csv(tdir / "unseen_per_block.csv")

    # ---- figures
    plot_unseen(summ.drop(columns="mean unseen"), ["RF-Default", "RF-BO", "GBR", "GPR", "LogRidge", "TR-RF"],
                fdir / "unseen_rmse.png")

    # predicted vs actual on the held-out highest node_density block (densest networks never seen in training)
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6))
    for ax, kind in zip(axes, ["low edge", "high edge"]):
        d = pred[(pred.feature == "node_density") & (pred.kind == kind)]
        lv = sorted(d.value.unique())
        for m in ["RF-BO", "GBR", "GPR", "TR-RF"]:
            s = d[d.model == m]
            ax.scatter(s.y, s.pred, s=12, color=color(m), label=f"{m} (RMSE {rmse(s.y, s.pred):.3f})", alpha=0.85)
        lo, hi = d[["y", "pred"]].min().min(), d[["y", "pred"]].max().max()
        ax.plot([lo, hi], [lo, hi], "k--", lw=0.8)
        ax.set_title(f"held-out node_density = {', '.join(str(int(v)) for v in lv)} (never seen in training)")
        ax.set_xlabel("actual ALE (m)")
        ax.legend(frameon=False, loc="upper left" if kind == "low edge" else "lower right")
    axes[0].set_ylabel("predicted ALE (m)")
    fig.tight_layout()
    fig.savefig(fdir / "unseen_node_density_scatter.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("\nSaved to results/phase2/.")


if __name__ == "__main__":
    main()
