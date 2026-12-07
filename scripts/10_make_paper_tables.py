"""Build the LaTeX tables of the Phase 2 paper from results/phase2/tables, and copy the figures into paper/figures.

Every number in the paper's tables comes from here; run after scripts 05-09.
Writes: paper/tables/*.tex, paper/figures/*.png, paper/numbers.tex (macros used in the text)
"""
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.config import ROOT
from src.paper_reference import METRICS as PAPER

T = ROOT / "results" / "phase2" / "tables"
F = ROOT / "results" / "phase2" / "figures"
PT, PF = ROOT / "paper" / "tables", ROOT / "paper" / "figures"
ORDER = ["RF-Default", "RF-GS", "RF-RS", "RF-BO", "ET", "GBR", "SVR", "kNN", "GPR", "LogRidge", "TR-RF"]
FAMILY_SHORT = {"base paper": "Base", "other ensemble": "Ens.", "kernel / local": "Kern.",
                "proposed (ablation)": "Abl.", "proposed": "Prop."}


def bold_best(vals, fmt, lower=True):
    best = min(vals) if lower else max(vals)
    return [("\\textbf{" + fmt.format(v) + "}") if v == best else fmt.format(v) for v in vals]


def sci(x):
    m, e = f"{x:.1e}".split("e")
    return f"{m}\\times10^{{{int(e)}}}"


def pfmt(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def nested_table(macros):
    s = pd.read_csv(T / "nested_summary.csv", header=[0, 1], index_col=0)
    ranks = pd.read_csv(T / "nested_ranks.csv", index_col=0)["avg_rank"]
    pw = pd.read_csv(T / "nested_pairwise.csv")
    fr = json.loads((T / "nested_friedman.json").read_text())
    models = [m for m in ORDER if m in s.index]
    ref = "RF-GS" if "RF-GS" in s.index else "RF-BO"
    pref = pw[pw.reference == ref].set_index("model")
    rm = [s.loc[m, ("RMSE", "mean")] for m in models]
    rm_s = bold_best(rm, "{:.3f}")
    mae_s = bold_best([s.loc[m, ("MAE", "mean")] for m in models], "{:.3f}")
    r2_s = bold_best([s.loc[m, ("pooled_R2", "mean")] for m in models], "{:.3f}", lower=False)
    mape_s = bold_best([100 * s.loc[m, ("MAPE", "mean")] for m in models], "{:.1f}")
    rk_s = bold_best([ranks[m] for m in models], "{:.2f}")
    lines = []
    for i, m in enumerate(models):
        p ="--" if m == ref else pfmt(pref.loc[m, "p_holm"])
        lines.append(f"{m} & {rm_s[i]}\\,$\\pm$\\,{s.loc[m, ('RMSE', 'std')]:.3f} & {mae_s[i]} & {r2_s[i]} & "
                     f"{mape_s[i]} & {rk_s[i]} & {p} & {s.loc[m, ('fit_s', 'mean')]:.1f} \\\\")
        if m in ("RF-BO", "GBR", "GPR"):
            lines.append("\\midrule")
    tex = (
        "\\begin{table*}[t]\n\\centering\n"
        "\\caption{Repeated nested CV (5$\\times$5 outer folds, inner 5-fold tuning). Mean over 25 outer test folds "
        "($\\pm$ s.d.\\ for RMSE); pooled $R^2$ over all out-of-fold predictions of a repetition. "
        f"Rank: Friedman average rank by RMSE ($\\chi^2={fr['chi2']:.1f}$, $p={sci(fr['p'])}$; Nemenyi CD $={fr['nemenyi_cd']:.2f}$). "
        f"$p$: corrected resampled $t$-test of RMSE vs.\\ {ref} (Holm-adjusted). Time: mean fit time per outer fold incl.\\ tuning. Best in bold.}}\n"
        "\\label{tab:nested}\n\\small\n"
        "\\begin{tabular}{lcccccccc}\n\\toprule\n"
        "Model & RMSE (m) & MAE (m) & pooled $R^2$ & MAPE (\\%) & Rank & $p$ vs.\\ " + ref + " & Time (s) \\\\\n\\midrule\n"
        + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n"
    )
    tex = tex.replace("lcccccccc", "lccccccc")
    (PT / "nested.tex").write_text(tex, encoding="utf-8")
    for m in models:
        key = m.replace("-", "").replace("RF", "Rf")
        macros[f"rmse{key}"] = f"{s.loc[m, ('RMSE', 'mean')]:.3f}"
        macros[f"rtwo{key}"] = f"{s.loc[m, ('pooled_R2', 'mean')]:.3f}"
        macros[f"rank{key}"] = f"{ranks[m]:.2f}"
        macros[f"time{key}"] = f"{s.loc[m, ('fit_s', 'mean')]:.1f}"
    macros["friedmanP"] = sci(fr['p'])
    macros["nemenyiCD"] = f"{fr['nemenyi_cd']:.2f}"


def unseen_table(macros):
    s = pd.read_csv(T / "unseen_summary.csv", index_col=0)
    k = pd.read_csv(T / "unseen_edge_vs_interior.csv", index_col=0)
    blocks = pd.read_csv(T / "unseen_blocks.csv")
    feats = ["anchor_ratio", "trans_range", "node_density", "iterations"]
    short = {"anchor_ratio": "Anchor", "trans_range": "Range", "node_density": "Density", "iterations": "Iter."}
    models = list(s.index)
    cols = ["random 5-fold"] + feats + ["mean unseen"]
    colvals = {c: bold_best(s[c].tolist(), "{:.3f}") for c in cols}
    colvals["edge"] = bold_best(k["RMSE edge"].tolist(), "{:.3f}")
    colvals["interior"] = bold_best(k["RMSE interior"].tolist(), "{:.3f}")
    lines = []
    for i, m in enumerate(models):
        lines.append(" & ".join([m] + [colvals[c][i] for c in cols] + [colvals["interior"][i], colvals["edge"][i]]) + " \\\\")
    nb = blocks.groupby("feature").size().to_dict()
    tex = (
        "\\begin{table*}[t]\n\\centering\n"
        "\\caption{RMSE (m) for unseen network configurations (blocked CV). Each column holds out contiguous blocks of "
        "levels of one parameter (" + ", ".join(f"{short[f]}: {nb[f]} blocks" for f in feats) + "). "
        "Random 5-fold: pooled out-of-fold RMSE of the nested CV (Table~\\ref{tab:nested}). "
        "Interior/edge: all held-out rows of interior (interpolation) and outermost (extrapolation) blocks. Best in bold.}\n"
        "\\label{tab:unseen}\n\\small\n"
        "\\begin{tabular}{lcccccc|cc}\n\\toprule\n"
        " & Random & \\multicolumn{4}{c}{Unseen levels of} & Mean & \\multicolumn{2}{c}{All features} \\\\\n"
        "\\cmidrule(lr){3-6}\\cmidrule(lr){8-9}\n"
        "Model & 5-fold & Anchor & Range & Density & Iter. & unseen & Interior & Edge \\\\\n\\midrule\n"
        + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n"
    )
    (PT / "unseen.tex").write_text(tex, encoding="utf-8")
    for m in models:
        key = m.replace("-", "").replace("RF", "Rf")
        macros[f"unseen{key}"] = f"{s.loc[m, 'mean unseen']:.3f}"
        macros[f"edge{key}"] = f"{k.loc[m, 'RMSE edge']:.3f}"
        macros[f"interior{key}"] = f"{k.loc[m, 'RMSE interior']:.3f}"
        macros[f"density{key}"] = f"{s.loc[m, 'node_density']:.3f}"


def conformal_table(macros):
    s = pd.read_csv(T / "conformal_summary.csv")
    lines = []
    for setting in ["random CV", "unseen config."]:
        d = s[s.setting == setting].set_index("model")
        order = [m for m in ["RF-Default CV+", "ET CV+", "GPR CV+", "LogRidge CV+", "TR-RF CV+", "GPR native"] if m in d.index]
        w = bold_best([d.loc[m, "winkler"] for m in order], "{:.3f}")
        lines.append(f"\\multicolumn{{4}}{{l}}{{\\emph{{{setting} ({int(d.n_rows.iloc[0])} test rows)}}}} \\\\")
        for i, m in enumerate(order):
            lines.append(f"{m} & {d.loc[m, 'coverage']:.3f} & {d.loc[m, 'width']:.3f} & {w[i]} \\\\")
            key = (m.replace(" CV+", "cp").replace(" native", "nat").replace("-", "").replace("RF", "Rf")
                   + ("Rand" if setting == "random CV" else "Shift"))
            macros[f"cov{key}"] = f"{d.loc[m, 'coverage']:.2f}"
            macros[f"wid{key}"] = f"{d.loc[m, 'width']:.2f}"
        if setting == "random CV":
            lines.append("\\midrule")
    tex = (
        "\\begin{table}[t]\n\\centering\n"
        "\\caption{90\\% prediction intervals: empirical coverage (target 0.90), mean width (m) and Winkler "
        "interval score (m, lower is better). CV+ with $K{=}10$.}\n\\label{tab:conformal}\n\\small\n"
        "\\begin{tabular}{lccc}\n\\toprule\nMethod & Coverage & Width & Winkler \\\\\n\\midrule\n"
        + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n"
    )
    (PT / "conformal.tex").write_text(tex, encoding="utf-8")


def importance_table(macros):
    d = pd.read_csv(T / "importance_comparison.csv", index_col=0)
    lines = []
    for f in d.index:
        lines.append(f"{f.replace('_', ' ')} & {d.loc[f, 'paper_MDI']:.3f} ({d.loc[f, 'rank_paper_MDI']}) & "
                     f"{d.loc[f, 'ours_MDI']:.3f} ({d.loc[f, 'rank_ours_MDI']}) & "
                     f"{d.loc[f, 'perm_RF_mean']:.3f}$\\pm${d.loc[f, 'perm_RF_std']:.3f} ({d.loc[f, 'rank_perm_RF_mean']}) & "
                     f"{d.loc[f, 'SHAP_mean_abs']:.3f} ({d.loc[f, 'rank_SHAP_mean_abs']}) \\\\")
    tex = (
        "\\begin{table}[t]\n\\centering\n"
        "\\caption{Feature importance of the RF (rank in brackets). MDI: impurity importance on training data "
        "(paper's method); Perm.: increase of held-out RMSE (m) when the feature is permuted, mean$\\pm$s.d.\\ over "
        "25 CV folds; SHAP: mean $|$SHAP value$|$ (m).}\n\\label{tab:importance}\n\\setlength{\\tabcolsep}{3pt}\\footnotesize\n"
        "\\begin{tabular}{lcccc}\n\\toprule\nFeature & MDI (paper) & MDI (ours) & Perm. (held-out) & SHAP \\\\\n\\midrule\n"
        + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n"
    )
    (PT / "importance.tex").write_text(tex, encoding="utf-8")
    inter = pd.read_csv(T / "shap_interactions.csv")
    macros["topInteraction"] = inter.iloc[0]["pair"].replace("_", " ").replace(" x ", "$\\times$")
    macros["topInteractionVal"] = f"{inter.iloc[0]['mean_|interaction|']:.3f}"


def e0_table(macros):
    sv = pd.read_csv(T / "split_variance.csv")
    lk = pd.read_csv(T / "leakage_ablation.csv", header=[0, 1], index_col=[0, 1])
    q = sv.R2.quantile([0.025, 0.5, 0.975])
    macros.update({"svLo": f"{q.iloc[0]:.2f}", "svMed": f"{q.iloc[1]:.2f}", "svHi": f"{q.iloc[2]:.2f}",
                   "svMin": f"{sv.R2.min():.2f}", "svMax": f"{sv.R2.max():.2f}", "svN": str(len(sv)),
                   "svRmseLo": f"{sv.RMSE.quantile(0.025):.3f}", "svRmseHi": f"{sv.RMSE.quantile(0.975):.3f}"})
    lines = []
    for m in ["RF-Default", "GBR", "SVR"]:
        a, b = lk.loc[(m, "4 design features")], lk.loc[(m, "+ std of ALE (leaky)")]
        lines.append(f"{m} & {a[('RMSE', 'mean')]:.3f} & {b[('RMSE', 'mean')]:.3f} & "
                     f"{a[('R2', 'mean')]:.3f} & {b[('R2', 'mean')]:.3f} \\\\")
        key = m.replace("-", "").replace("RF", "Rf")
        macros[f"leakRtwo{key}"] = f"{a[('R2', 'mean')]:.2f}"
        macros[f"leakRtwoLeak{key}"] = f"{b[('R2', 'mean')]:.2f}"
    tex = (
        "\\begin{table}[t]\n\\centering\n"
        "\\caption{Leakage ablation (repeated 5$\\times$5 CV, per-fold means). ``+sd'' adds the standard deviation of "
        "ALE over simulation runs as a fifth input.}\n\\label{tab:leak}\n\\small\n"
        "\\begin{tabular}{lcccc}\n\\toprule\n & \\multicolumn{2}{c}{RMSE (m)} & \\multicolumn{2}{c}{$R^2$} \\\\\n"
        "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\nModel & 4 inputs & +sd & 4 inputs & +sd \\\\\n\\midrule\n"
        + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n"
    )
    (PT / "leakage.tex").write_text(tex, encoding="utf-8")


def main():
    PT.mkdir(parents=True, exist_ok=True)
    PF.mkdir(parents=True, exist_ok=True)
    macros = {}
    for fn in (e0_table, nested_table, unseen_table, conformal_table, importance_table):
        try:
            fn(macros)
            print(f"ok: {fn.__name__}")
        except FileNotFoundError as e:
            print(f"skip {fn.__name__}: missing {e.filename}")
    with open(ROOT / "paper" / "numbers.tex", "w", encoding="utf-8") as f:
        f.write("% Auto-generated by scripts/10_make_paper_tables.py -- do not edit by hand.\n")
        for k, v in sorted(macros.items()):
            f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    for png in F.glob("*.png"):
        shutil.copy(png, PF / png.name)
    print(f"Wrote {len(list(PT.glob('*.tex')))} tables, {len(macros)} macros, copied {len(list(PF.glob('*.png')))} figures.")


if __name__ == "__main__":
    main()
