"""Phase 2 figures (sized for a two-column IEEE paper)."""
import matplotlib.pyplot as plt
import numpy as np

from .models import MODELS

FAMILY_COLORS = {
    "base paper": "#4C78A8",
    "other ensemble": "#F58518",
    "kernel / local": "#54A24B",
    "proposed (ablation)": "#B279A2",
    "proposed": "#E45756",
}
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7})


def color(model):
    return FAMILY_COLORS[MODELS[model][1]] if model in MODELS else "#7F7F7F"


def _save(fig, path):
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_nested_box(long_df, order, path=None):
    fig, ax = plt.subplots(figsize=(7.0, 2.6))
    data = [long_df.loc[long_df.model == m, "RMSE"].to_numpy() for m in order]
    bp = ax.boxplot(data, patch_artist=True, widths=0.55, medianprops={"color": "k"}, showfliers=False)
    for patch, m in zip(bp["boxes"], order):
        patch.set_facecolor(color(m))
        patch.set_alpha(0.85)
    for i, d in enumerate(data, start=1):
        ax.scatter(np.random.default_rng(i).normal(i, 0.06, len(d)), d, s=4, color="k", alpha=0.5, zorder=3)
        ax.scatter([i], [d.mean()], marker="D", s=14, color="white", edgecolor="k", zorder=4)
    ax.set_xticks(range(1, len(order) + 1))
    ax.set_xticklabels(order, rotation=0)
    ax.set_ylabel("test RMSE (m)")
    ax.set_title("Repeated nested CV: RMSE on 25 outer test folds (diamond = mean)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in FAMILY_COLORS.values()]
    ax.legend(handles, FAMILY_COLORS.keys(), ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.12), frameon=False)
    _save(fig, path)


def plot_cd(ranks, cd, path=None):
    """Average-rank plot with the Nemenyi critical difference (Demsar 2006), drawn as a horizontal dot plot."""
    ranks = ranks.sort_values()
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    y = np.arange(len(ranks))[::-1]
    ax.hlines(y, 1, ranks.values, color="#DDDDDD", lw=1)
    ax.scatter(ranks.values, y, color=[color(m) for m in ranks.index], s=30, zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels(ranks.index)
    best = ranks.values[0]
    ax.axvspan(best, best + cd, color="#E45756", alpha=0.12, label=f"within CD of best (CD={cd:.2f})")
    ax.set_xlabel("average rank by RMSE (1 = best)")
    ax.set_title("Friedman average ranks")
    ax.legend(loc="lower right", frameon=False)
    _save(fig, path)


def plot_unseen(summary, models, path=None):
    """Bar chart: RMSE under random CV vs blocked (unseen-configuration) splits, per held-out feature."""
    feats = [c for c in summary.columns if c != "random 5-fold"]
    cols = ["random 5-fold"] + feats
    fig, ax = plt.subplots(figsize=(7.0, 2.5))
    w = 0.8 / len(models)
    x = np.arange(len(cols))
    for i, m in enumerate(models):
        ax.bar(x - 0.4 + w * (i + 0.5), summary.loc[m, cols].values, width=w, color=color(m),
               edgecolor="white", lw=0.3, label=m, alpha=0.95 if m == "TR-RF" else 0.8,
               hatch="//" if MODELS.get(m, ("", ""))[1] == "proposed (ablation)" else None)
    ax.set_xticks(x)
    ax.set_xticklabels(["random\n5-fold CV"] + [f"unseen\n{f}" for f in feats])
    ax.set_ylabel("RMSE (m)")
    ax.set_title("Interpolation (random CV) vs extrapolation to unseen configurations (blocked CV)")
    ax.legend(ncol=len(models), loc="upper center", bbox_to_anchor=(0.5, -0.22), frameon=False)
    _save(fig, path)


def plot_extrapolation_curve(df_curve, feature, path=None):
    """Prediction along one feature for models trained without its highest block."""
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    for m, d in df_curve.groupby("model"):
        ax.plot(d[feature], d["pred"], color=color(m), lw=1.5, label=m)
    ax.set_xlabel(feature)
    ax.set_ylabel("predicted ALE (m)")
    _save(fig, path)


def plot_coverage(cov_df, alpha, path=None):
    """Coverage vs mean width of 90% intervals for each method, random CV and unseen configurations."""
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5), sharey=True)
    for ax, setting in zip(axes, ["random CV", "unseen config."]):
        d = cov_df[cov_df.setting == setting]
        for k, (_, r) in enumerate(d.sort_values("width").iterrows()):
            base = r["model"].split(" ")[0]
            mk = "s" if "native" in r["model"] else "o"
            ax.scatter(r["width"], r["coverage"], color=color(base), marker=mk, s=40, edgecolor="k", lw=0.4)
            ax.annotate(r["model"], (r["width"], r["coverage"]), fontsize=6, xytext=(4, -6 if k % 2 else 3), textcoords="offset points")
        ax.axhline(1 - alpha, color="k", ls="--", lw=0.8)
        ax.set_xlabel("mean interval width (m)")
        ax.set_title(setting)
    axes[0].set_ylabel("empirical coverage")
    _save(fig, path)


def plot_split_variance(r2_values, paper_points, path=None):
    """Histogram of test R2 over many random 80/20 splits, with the published single-split numbers marked."""
    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    ax.hist(r2_values, bins=30, color="#4C78A8", alpha=0.85, edgecolor="white")
    lo, hi = np.percentile(r2_values, [2.5, 97.5])
    ax.axvspan(lo, hi, color="#4C78A8", alpha=0.08)
    for label, v, c in paper_points:
        ax.axvline(v, color=c, ls="--", lw=1)
        ax.text(v, ax.get_ylim()[1] * 0.92, label, rotation=90, fontsize=6, ha="right", va="top")
    ax.set_xlabel("test R$^2$ of RF (one random 80/20 split)")
    ax.set_ylabel("number of splits")
    ax.set_title(f"{len(r2_values)} random splits: 95% of R$^2$ in [{lo:.2f}, {hi:.2f}]")
    _save(fig, path)
