"""Phase 2 / E4: explainability beyond impurity importance.

The base paper ranks features with the RF's impurity (MDI) importance, which is computed on training data and is
known to be biased (Strobl et al. 2007). We compare three views for the same Random Forest:
  * MDI (impurity) importance            -- what the paper reports
  * permutation importance on held-out folds (repeated 5x5 CV)
  * SHAP values (TreeSHAP, Lundberg & Lee 2017) incl. pairwise interaction strength

Writes: results/phase2/tables/importance_comparison.csv, shap_interactions.csv
        results/phase2/figures/importance_comparison.png, shap_summary.png, shap_dependence.png
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from scipy.stats import spearmanr
from sklearn.inspection import permutation_importance
from sklearn.model_selection import RepeatedKFold

from src.data import FEATURES
from src.paper_reference import FEATURE_IMPORTANCE as PAPER_MDI
from src.phase2.common import load_all, out
from src.phase2.models import TrendResidualRegressor
import src.phase2.plots  # noqa: F401  (shared figure style)
from src.tuning import make_pipeline as rf_pipeline


def main():
    cfg, p2, df, X, y = load_all()
    seed = p2["seed"]
    tdir, fdir = out(p2, "tables"), out(p2, "figures")

    # ---- MDI on the full data (as in the paper)
    rf = rf_pipeline({}, seed).fit(X, y)
    mdi = pd.Series(rf.named_steps["rf"].feature_importances_, index=FEATURES)

    # ---- permutation importance on held-out folds, RF and the proposed TR-RF
    perm = {"RF-Default": [], "TR-RF": []}
    rkf = RepeatedKFold(n_splits=5, n_repeats=5, random_state=seed)
    for tr, te in rkf.split(X):
        for name, est in [("RF-Default", rf_pipeline({}, seed)), ("TR-RF", TrendResidualRegressor(random_state=seed))]:
            m = est.fit(X[tr], y[tr])
            r = permutation_importance(m, X[te], y[te], scoring="neg_root_mean_squared_error",
                                       n_repeats=10, random_state=seed)
            perm[name].append(r.importances_mean)
    perm_rf = pd.DataFrame(perm["RF-Default"], columns=FEATURES)
    perm_tr = pd.DataFrame(perm["TR-RF"], columns=FEATURES)

    # ---- SHAP for the RF
    expl = shap.TreeExplainer(rf.named_steps["rf"])
    Xs = rf.named_steps["scale"].transform(X)
    sv = expl.shap_values(Xs)
    mean_abs = pd.Series(np.abs(sv).mean(axis=0), index=FEATURES)
    inter = expl.shap_interaction_values(Xs)
    inter_abs = np.abs(inter).mean(axis=0)
    pairs = [{"pair": f"{FEATURES[a]} x {FEATURES[b]}", "mean_|interaction|": 2 * inter_abs[a, b]}
             for a in range(4) for b in range(a + 1, 4)]
    pairs = pd.DataFrame(pairs).sort_values("mean_|interaction|", ascending=False)
    main_eff = pd.Series(np.diag(inter_abs), index=FEATURES)
    pairs.to_csv(tdir / "shap_interactions.csv", index=False)

    tab = pd.DataFrame({
        "paper_MDI": pd.Series(PAPER_MDI),
        "ours_MDI": mdi,
        "perm_RF_mean": perm_rf.mean(), "perm_RF_std": perm_rf.std(),
        "perm_TRRF_mean": perm_tr.mean(), "perm_TRRF_std": perm_tr.std(),
        "SHAP_mean_abs": mean_abs,
        "SHAP_main_effect": main_eff,
    }).loc[FEATURES]
    for c in ["paper_MDI", "ours_MDI", "perm_RF_mean", "perm_TRRF_mean", "SHAP_mean_abs"]:
        tab[f"rank_{c}"] = tab[c].rank(ascending=False).astype(int)
    tab.to_csv(tdir / "importance_comparison.csv")
    print(tab.round(4).to_string())
    print("\nSpearman rank agreement with the paper's MDI ranking:")
    for c in ["ours_MDI", "perm_RF_mean", "SHAP_mean_abs"]:
        print(f"  {c:15s} rho={spearmanr(tab['paper_MDI'], tab[c]).statistic:.2f}")
    print("\nSHAP interaction strength:\n", pairs.round(4).to_string(index=False))

    # ---- figures
    fig, ax = plt.subplots(figsize=(3.5, 2.9))
    norm = lambda s: s / s.sum()
    cols = {"paper MDI (reported)": norm(tab.paper_MDI), "our MDI": norm(tab.ours_MDI),
            "permutation (held-out)": norm(tab.perm_RF_mean.clip(lower=0)), "mean |SHAP|": norm(tab.SHAP_mean_abs)}
    colors = ["#B0B0B0", "#4C78A8", "#E45756", "#54A24B"]
    yy = np.arange(4)
    for i, ((lab, v), c) in enumerate(zip(cols.items(), colors)):
        ax.barh(yy + (i - 1.5) * 0.2, v.values, height=0.2, color=c, label=lab)
    ax.set_yticks(yy)
    ax.set_yticklabels(FEATURES)
    ax.invert_yaxis()
    ax.set_xlabel("normalised importance (sums to 1)")
    ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.4, -0.2))
    fig.tight_layout()
    fig.savefig(fdir / "importance_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    plt.figure()
    shap.summary_plot(sv, pd.DataFrame(X, columns=FEATURES), show=False, plot_size=(3.6, 2.6))
    plt.gcf().axes[0].tick_params(labelsize=7)
    plt.savefig(fdir / "shap_summary.png", dpi=300, bbox_inches="tight")
    plt.close("all")

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5))
    for ax, (f, c) in zip(axes, [("iterations", "node_density"), ("node_density", "iterations")]):
        j, k = FEATURES.index(f), FEATURES.index(c)
        s = ax.scatter(X[:, j], sv[:, j], c=X[:, k], cmap="viridis", s=12)
        ax.axhline(0, color="k", lw=0.5)
        ax.set_xlabel(f)
        ax.set_ylabel(f"SHAP value for {f} (m)")
        fig.colorbar(s, ax=ax, label=c)
    fig.tight_layout()
    fig.savefig(fdir / "shap_dependence.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("\nSaved to results/phase2/.")


if __name__ == "__main__":
    main()
