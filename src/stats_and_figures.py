"""
Comprehensive Statistical Testing & Publication-Quality Figure Generator for CRSOD.

Generates:
  - results/statistical_tests.json       (Friedman, Iman-Davenport, Nemenyi CD, Holm-Wilcoxon, Bootstrap CIs)
  - results/per_dataset_47_table.csv     (Clean 47-dataset mean AUROC & AUPRC table)
  - figures/fig1_concept.{pdf,png}
  - figures/fig2_adbench_overview.{pdf,png}
  - figures/fig3_four_types.{pdf,png}
  - figures/fig4_robustness.{pdf,png}
  - figures/fig5_ablations_sensitivity.{pdf,png}
  - figures/fig6_scalability_explainability.{pdf,png}
"""

import json
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from scipy.stats import friedmanchisquare, wilcoxon, studentized_range, f as f_dist
from statsmodels.stats.multitest import multipletests
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from pyod.models.ecod import ECOD
from pyod.models.iforest import IForest
from pyod.models.knn import KNN

from crsod import CRSOD

warnings.filterwarnings("ignore")

ROOT = "/home/antigravity/rank_slice_ad"
RES_DIR = os.path.join(ROOT, "results")
FIG_DIR = os.path.join(ROOT, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

# Publication typography and palette
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2,
    "figure.titlesize": 11.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

MODEL_COLORS = {
    "CRSOD": "#1D4ED8",     # Royal blue (primary proposed)
    "ECOD": "#D97706",      # Amber
    "COPOD": "#EA580C",     # Orange
    "HBOS": "#CA8A04",      # Ochre
    "IForest": "#059669",   # Emerald
    "INNE": "#0D9488",      # Teal
    "KNN": "#7C3AED",       # Violet
    "LOF": "#DB2777",       # Pink/magenta
    "PCA": "#475569",       # Slate
    "OCSVM": "#DC2626",     # Crimson
    "LODA": "#65A30D",      # Olive
    "GMM": "#0284C7",       # Sky blue
}


def save_fig(fig, name):
    pdf_p = os.path.join(FIG_DIR, f"{name}.pdf")
    png_p = os.path.join(FIG_DIR, f"{name}.png")
    fig.savefig(pdf_p, bbox_inches="tight")
    fig.savefig(png_p, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"  Saved {pdf_p} & {png_p}", flush=True)


def bootstrap_ci_diff(a, b, n_boot=10000, seed=42):
    rng = np.random.RandomState(seed)
    diff = np.asarray(a) - np.asarray(b)
    n = len(diff)
    idx = rng.randint(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(diff.mean()), float(lo), float(hi)


def run_statistical_analysis():
    print("\n=== RUNNING RIGOROUS STATISTICAL ANALYSIS (47 ADBENCH DATASETS) ===", flush=True)
    df = pd.read_csv(os.path.join(RES_DIR, "adbench_47_results.csv"))
    meta = pd.read_csv(os.path.join(RES_DIR, "dataset_summary.csv"))

    piv_auc = df.groupby(["dataset", "model"])["auroc"].mean().unstack()
    piv_ap = df.groupby(["dataset", "model"])["auprc"].mean().unstack()
    piv_rt = df.groupby(["dataset", "model"])["runtime_s"].mean().unstack()

    # Check completeness
    n_ds, n_models = piv_auc.shape
    print(f"Datasets: {n_ds}, Models: {n_models}, NaN entries in AUROC: {piv_auc.isna().sum().sum()}")
    # Fill any rare failed baseline NaN with 0.50 (random) ONLY for ranking safety, while logging explicitly
    nan_report = {m: int(piv_auc[m].isna().sum()) for m in piv_auc.columns if piv_auc[m].isna().sum() > 0}

    piv_auc_clean = piv_auc.fillna(0.5)
    piv_ap_clean = piv_ap.fillna(df.groupby("dataset")["anom_rate"].first(), axis=0)

    ranks_auc = piv_auc_clean.rank(axis=1, ascending=False, method="average")
    ranks_ap = piv_ap_clean.rank(axis=1, ascending=False, method="average")

    # Friedman + Iman-Davenport omnibus tests
    def omnibus(piv_mat, rank_mat):
        N, k = piv_mat.shape
        stat, p_chi2 = friedmanchisquare(*[piv_mat[c].values for c in piv_mat.columns])
        # Exact Iman-Davenport F_F
        ff = ((N - 1) * stat) / max(1e-12, N * (k - 1) - stat)
        p_ff = float(1.0 - f_dist.cdf(ff, k - 1, (k - 1) * (N - 1)))
        # Exact Nemenyi CD at alpha=0.05
        q_alpha = float(studentized_range.ppf(0.95, k, np.inf) / np.sqrt(2.0))
        cd = q_alpha * np.sqrt(k * (k + 1) / (6.0 * N))
        return {
            "N": int(N), "k": int(k),
            "friedman_chi2": float(stat), "friedman_p": float(p_chi2),
            "iman_davenport_F": float(ff), "iman_davenport_p": float(p_ff),
            "nemenyi_q_005": float(q_alpha), "nemenyi_CD_005": float(cd),
        }

    omni_auc = omnibus(piv_auc_clean, ranks_auc)
    omni_ap = omnibus(piv_ap_clean, ranks_ap)

    # Paired Wilcoxon vs CRSOD with Holm-Bonferroni correction
    def paired_tests(piv_mat):
        baselines = [c for c in piv_mat.columns if c != "CRSOD"]
        raw_ps = []
        rows = []
        x = piv_mat["CRSOD"].values
        for b in baselines:
            y = piv_mat[b].values
            diff = x - y
            mean_d, ci_lo, ci_hi = bootstrap_ci_diff(x, y)
            # Handle all-zero edge case gracefully
            if np.all(np.abs(diff) < 1e-12):
                w_stat, p_val = 0.0, 1.0
            else:
                res = wilcoxon(x, y, alternative="two-sided", zero_method="wilcox")
                w_stat, p_val = float(res.statistic), float(res.pvalue)
            wins = int(np.sum(diff > 0.002))
            ties = int(np.sum(np.abs(diff) <= 0.002))
            losses = int(np.sum(diff < -0.002))
            raw_ps.append(p_val)
            rows.append({
                "baseline": b,
                "crsod_mean": float(x.mean()),
                "baseline_mean": float(y.mean()),
                "mean_diff": mean_d,
                "ci95_lo": ci_lo,
                "ci95_hi": ci_hi,
                "wilcoxon_stat": w_stat,
                "p_raw": p_val,
                "wins": wins,
                "ties": ties,
                "losses": losses,
            })
        _, p_holm, _, _ = multipletests(raw_ps, alpha=0.05, method="holm")
        for r, ph in zip(rows, p_holm):
            r["p_holm"] = float(ph)
            r["sig_holm_005"] = bool(ph < 0.05)
        return sorted(rows, key=lambda d: d["baseline_mean"], reverse=True)

    wil_auc = paired_tests(piv_auc_clean)
    wil_ap = paired_tests(piv_ap_clean)

    # Summary table
    summary_rows = []
    for m in piv_auc_clean.columns:
        summary_rows.append({
            "model": m,
            "mean_auroc": float(piv_auc_clean[m].mean()),
            "median_auroc": float(piv_auc_clean[m].median()),
            "std_auroc": float(piv_auc_clean[m].std()),
            "avg_rank_auroc": float(ranks_auc[m].mean()),
            "mean_auprc": float(piv_ap_clean[m].mean()),
            "median_auprc": float(piv_ap_clean[m].median()),
            "avg_rank_auprc": float(ranks_ap[m].mean()),
            "mean_runtime_s": float(piv_rt[m].mean()),
            "median_runtime_s": float(piv_rt[m].median()),
            "top1_count_auroc": int((ranks_auc[m] <= 1.5).sum()),
        })
    summary_rows.sort(key=lambda d: d["avg_rank_auroc"])

    # Subgroup analysis (Continuous vs Discrete/Mixed, Dimensionality, Sample Size)
    merged = piv_auc_clean.reset_index().merge(meta, on="dataset", how="left")
    subgroups = {}
    masks = {
        "Continuous (low_card_d=0)": merged["low_card_d"] == 0,
        "Mixed/Discrete (low_card_d>0)": merged["low_card_d"] > 0,
        "Low-Dim (d<=15)": merged["d"] <= 15,
        "Med-Dim (15<d<=50)": (merged["d"] > 15) & (merged["d"] <= 50),
        "High-Dim (d>50)": merged["d"] > 50,
        "Small (n<1000)": merged["n"] < 1000,
        "Medium (1k<=n<10k)": (merged["n"] >= 1000) & (merged["n"] < 10000),
        "Large (n>=10k)": merged["n"] >= 10000,
    }
    for sname, msk in masks.items():
        sub = merged[msk]
        subgroups[sname] = {
            "count": int(len(sub)),
            "auroc_means": {c: round(float(sub[c].mean()), 4) for c in piv_auc_clean.columns},
        }

    # Save per-dataset clean CSV (ordered by dataset ID)
    order_ds = sorted(piv_auc_clean.index, key=lambda s: int(s.split("_")[0]))
    piv_auc_clean.loc[order_ds].round(4).to_csv(os.path.join(RES_DIR, "per_dataset_47_auroc.csv"))
    piv_ap_clean.loc[order_ds].round(4).to_csv(os.path.join(RES_DIR, "per_dataset_47_auprc.csv"))

    stats_out = {
        "nan_report": nan_report,
        "omnibus_auroc": omni_auc,
        "omnibus_auprc": omni_ap,
        "summary_table": summary_rows,
        "wilcoxon_auroc_vs_crsod": wil_auc,
        "wilcoxon_auprc_vs_crsod": wil_ap,
        "subgroups_auroc": subgroups,
    }
    with open(os.path.join(RES_DIR, "statistical_tests.json"), "w") as f:
        json.dump(stats_out, f, indent=2)

    print("\n--- SUMMARY TABLE (47 ADBENCH DATASETS, SORTED BY AUROC AVG RANK) ---")
    print(pd.DataFrame(summary_rows)[["model", "mean_auroc", "median_auroc", "avg_rank_auroc", "mean_auprc", "avg_rank_auprc", "mean_runtime_s"]].round(4).to_string(index=False))
    print(f"\nFriedman AUROC: chi2={omni_auc['friedman_chi2']:.2f}, Iman-Davenport F={omni_auc['iman_davenport_F']:.2f}, p={omni_auc['iman_davenport_p']:.3e}, Nemenyi CD(0.05)={omni_auc['nemenyi_CD_005']:.3f}")
    print(f"Friedman AUPRC: chi2={omni_ap['friedman_chi2']:.2f}, Iman-Davenport F={omni_ap['iman_davenport_F']:.2f}, p={omni_ap['iman_davenport_p']:.3e}, Nemenyi CD(0.05)={omni_ap['nemenyi_CD_005']:.3f}")
    print("\n--- PAIRED WILCOXON (CRSOD vs BASELINES, AUROC) ---")
    print(pd.DataFrame(wil_auc)[["baseline", "mean_diff", "ci95_lo", "ci95_hi", "p_raw", "p_holm", "wins", "ties", "losses"]].round(4).to_string(index=False))
    return piv_auc_clean, piv_ap_clean, ranks_auc, ranks_ap, stats_out


def make_fig1_concept():
    print("\nGenerating Fig 1: Concept Diagram...", flush=True)
    rng = np.random.RandomState(42)
    n_in = 1000
    x1_in = rng.uniform(-2.6, 2.6, n_in)
    x2_in = np.sin(1.4 * x1_in) + rng.normal(0, 0.11, n_in)
    # Exact marginal-preserving off-manifold anomalies drawn from P_1 x P_2 (Theorem 3)
    cand = np.column_stack([rng.choice(x1_in, 800), rng.choice(x2_in, 800)])
    off = cand[np.abs(cand[:, 1] - np.sin(1.4 * cand[:, 0])) > 0.42][:60]
    off[0] = [1.10, -0.25]  # clean interior query anomaly inside 10%-90% marginal box
    x1_out, x2_out = off[:, 0], off[:, 1]

    X = np.vstack([np.column_stack([x1_in, x2_in]), off])
    y = np.array([0] * n_in + [1] * len(off))

    crsod = CRSOD(random_state=42).fit(X)
    ecod = ECOD().fit(X)
    iforest = IForest(random_state=42).fit(X)
    X_s = StandardScaler().fit_transform(X)
    knn = KNN().fit(X_s)

    auc_crsod = roc_auc_score(y, crsod.decision_scores_)
    auc_ecod = roc_auc_score(y, ecod.decision_scores_)
    auc_if = roc_auc_score(y, iforest.decision_scores_)
    auc_knn = roc_auc_score(y, knn.decision_scores_)

    U, _, _ = crsod._transform_query(X)
    u_q = U[n_in]  # query anomaly

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.95), gridspec_kw={"width_ratios": [1.05, 1.15, 1.05]})

    # Panel (a): Original data space + marginal box showing why ECOD is blind
    ax = axes[0]
    ax.scatter(x1_in, x2_in, s=10, c="#64748B", alpha=0.42, edgecolors="none", label="Normal ($n=1000$)")
    ax.scatter(x1_out, x2_out, s=26, c="#DC2626", marker="^", alpha=0.88, label=r"Dep. anomalies ($P_1\!\otimes\!P_2$)")
    ax.scatter([x1_out[0]], [x2_out[0]], s=125, c="#FACC15", edgecolors="#991B1B", linewidths=1.5, marker="*", zorder=6, label=r"Query $\mathbf{x}^*$")
    q1_lo, q1_hi = np.quantile(x1_in, [0.1, 0.9])
    q2_lo, q2_hi = np.quantile(x2_in, [0.1, 0.9])
    rect = Rectangle((q1_lo, q2_lo), q1_hi - q1_lo, q2_hi - q2_lo, fill=False, edgecolor="#D97706", linestyle="--", linewidth=1.4, label="10%–90% marginal box")
    ax.add_patch(rect)
    ax.set_xlim(-2.9, 2.9)
    ax.set_ylim(-1.6, 1.65)
    ax.set_title("(a) Input Space: Marginal Blindness")
    ax.set_xlabel(r"Feature $X_1$")
    ax.set_ylabel(r"Feature $X_2$")
    ax.legend(loc="lower left", frameon=True, framealpha=0.93, fontsize=7.2)
    ax.text(0.03, 0.96, f"ECOD AUROC = {auc_ecod:.2f}\n(marginal blind)", transform=ax.transAxes,
            va="top", fontsize=7.9, bbox=dict(boxstyle="round,pad=0.3", fc="#FEF3C7", ec="#D97706", alpha=0.92))

    # Panel (b): Empirical Rank Space [0,1]^2 with Vertical Rank-Slice & Local 1-D Copula Density
    ax = axes[1]
    u1_in, u2_in = U[:n_in, 0], U[:n_in, 1]
    u1_out, u2_out = U[n_in:, 0], U[n_in:, 1]
    slice_half = 0.052
    in_sl = np.abs(u1_in - u_q[0]) <= slice_half
    ax.axvspan(u_q[0] - slice_half, u_q[0] + slice_half, color="#DBEAFE", alpha=0.80, zorder=0, label=r"Rank-slice $\mathcal{S}_1(\mathbf{x}^*)$")
    ax.scatter(u1_in[~in_sl], u2_in[~in_sl], s=9, c="#94A3B8", alpha=0.35, edgecolors="none")
    ax.scatter(u1_in[in_sl], u2_in[in_sl], s=18, c="#1D4ED8", alpha=0.88, edgecolors="none", label="Slice neighbors ($M$ pts)")
    ax.scatter(u1_out, u2_out, s=22, c="#DC2626", marker="^", alpha=0.82)
    ax.scatter([u_q[0]], [u_q[1]], s=130, c="#FACC15", edgecolors="#991B1B", linewidths=1.5, marker="*", zorder=6)

    # Annotate vertical gap between query star u_q[1] and the dense slice band
    sl_u2 = np.sort(u2_in[in_sl])
    y_band = float(np.percentile(sl_u2, 10))
    ax.annotate("", xy=(u_q[0] + 0.070, y_band), xytext=(u_q[0] + 0.070, u_q[1]),
                arrowprops=dict(arrowstyle="<->", color="#991B1B", lw=1.5))
    ax.text(u_q[0] + 0.088, 0.5 * (y_band + u_q[1]), r"Low $\hat{c}_{2|1}$" + "\n" + r"($\tilde{c}/\hat{c} \gg 1$)",
            color="#991B1B", fontsize=8.0, va="center", fontweight="bold")

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title(r"(b) Rank Space $[0,1]^2$: Conditional Rank-Slice")
    ax.set_xlabel(r"Mid-rank coordinate $u_1 = \hat{F}_1(X_1)$")
    ax.set_ylabel(r"Mid-rank coordinate $u_2 = \hat{F}_2(X_2)$")
    ax.legend(loc="lower left", frameon=True, framealpha=0.93, fontsize=7.3)
    ax.text(0.03, 0.96,
            r"$\hat{\xi}_{n,m}(1\!\to\!2) = %.2f$" % crsod.xi_matrix_[0, 1] + "\n" +
            r"$\hat{\xi}_{n,m}(2\!\to\!1) = %.2f$" % crsod.xi_matrix_[1, 0],
            transform=ax.transAxes, va="top", fontsize=7.8,
            bbox=dict(boxstyle="round,pad=0.3", fc="#EFF6FF", ec="#1D4ED8", alpha=0.95))

    # Panel (c): CRSOD Score Surface & Detector Comparison
    ax = axes[2]
    gx = np.linspace(-2.9, 2.9, 80)
    gy = np.linspace(-1.6, 1.65, 80)
    GX, GY = np.meshgrid(gx, gy)
    grid = np.column_stack([GX.ravel(), GY.ravel()])
    Z = crsod.decision_function(grid).reshape(GX.shape)
    cf = ax.contourf(GX, GY, Z, levels=16, cmap="YlOrRd", alpha=0.84)
    ax.scatter(x1_in, x2_in, s=5, c="#1E293B", alpha=0.32, edgecolors="none")
    ax.scatter(x1_out, x2_out, s=22, c="#1D4ED8", edgecolors="white", linewidths=0.45, marker="^", zorder=5)
    cbar = fig.colorbar(cf, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label(r"$S_{\mathrm{CRSOD}}(\mathbf{x})$", fontsize=8.5)
    ax.set_title("(c) CRSOD Score Contours")
    ax.set_xlabel(r"Feature $X_1$")
    ax.set_ylabel(r"Feature $X_2$")
    box_txt = (
        f"CRSOD:  {auc_crsod:.3f}\n"
        f"KNN:    {auc_knn:.3f}\n"
        f"IForest:{auc_if:.3f}\n"
        f"ECOD:   {auc_ecod:.3f}"
    )
    ax.text(0.03, 0.96, box_txt, transform=ax.transAxes, va="top", family="monospace",
            fontsize=7.6, bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#334155", alpha=0.93))

    fig.tight_layout(w_pad=1.5)
    save_fig(fig, "fig1_concept")


def draw_cd_diagram(ax, avg_ranks, cd, title):
    """Draw a publication-clean Demšar Critical Difference diagram on ax."""
    sorted_items = sorted(avg_ranks.items(), key=lambda kv: kv[1])
    names = [k for k, _ in sorted_items]
    ranks = [v for _, v in sorted_items]
    k = len(names)

    lowv = 1.0
    highv = float(k)
    ax.set_xlim(highv + 0.5, lowv - 0.5)  # Best rank (1) on right, worst on left (standard Demšar)
    ax.set_ylim(0, 1.0)
    ax.axis("off")

    y_axis = 0.80
    ax.plot([lowv, highv], [y_axis, y_axis], color="#1E293B", lw=1.4)
    for r in range(1, k + 1):
        ax.plot([r, r], [y_axis - 0.02, y_axis + 0.02], color="#1E293B", lw=1.0)
        ax.text(r, y_axis + 0.045, str(r), ha="center", va="bottom", fontsize=8.5, color="#334155")

    # CD bar at top left
    cd_y = 0.93
    ax.plot([highv - cd, highv], [cd_y, cd_y], color="#DC2626", lw=2.2)
    ax.plot([highv - cd, highv - cd], [cd_y - 0.018, cd_y + 0.018], color="#DC2626", lw=1.8)
    ax.plot([highv, highv], [cd_y - 0.018, cd_y + 0.018], color="#DC2626", lw=1.8)
    ax.text(highv - 0.5 * cd, cd_y + 0.028, f"CD = {cd:.2f} ($\\alpha=0.05$)", ha="center", va="bottom",
            fontsize=8.5, color="#DC2626", fontweight="bold")

    # Split labels into right side (top half best models) and left side (bottom half)
    half = (k + 1) // 2
    right_models = sorted_items[:half]
    left_models = sorted_items[half:][::-1]

    # Right labels (best ranks)
    for i, (m, r) in enumerate(right_models):
        y_lbl = 0.61 - i * 0.098
        is_ours = (m == "CRSOD")
        col = "#1D4ED8" if is_ours else "#1E293B"
        lw = 1.6 if is_ours else 0.9
        ax.plot([r, r, lowv - 0.2], [y_axis, y_lbl, y_lbl], color=col, lw=lw)
        ax.text(lowv - 0.28, y_lbl, f"{m} ({r:.2f})", ha="left", va="center",
                fontsize=8.6, fontweight="bold" if is_ours else "normal", color=col)

    # Left labels (worse ranks)
    for i, (m, r) in enumerate(left_models):
        y_lbl = 0.61 - i * 0.098
        ax.plot([r, r, highv + 0.2], [y_axis, y_lbl, y_lbl], color="#475569", lw=0.9)
        ax.text(highv + 0.28, y_lbl, f"({r:.2f}) {m}", ha="right", va="center",
                fontsize=8.4, color="#334155")

    # Maximal cliques (horizontal thick bars for models within CD)
    cliques = []
    for i in range(k):
        j = i
        while j + 1 < k and (ranks[j + 1] - ranks[i]) <= cd + 1e-9:
            j += 1
        if j > i:
            if not any(c[0] <= i and c[1] >= j for c in cliques):
                cliques.append((i, j))

    for idx_c, (ci, cj) in enumerate(cliques[:5]):
        yc = y_axis - 0.048 - idx_c * 0.025
        ax.plot([ranks[ci] - 0.06, ranks[cj] + 0.06], [yc, yc], color="#0F172A", lw=2.8, solid_capstyle="round")

    ax.set_title(title, pad=6)


def make_fig2_adbench(piv_auc, ranks_auc, stats_out):
    print("Generating Fig 2: ADBench 47-Dataset CD Diagram & Paired Scatter...", flush=True)
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.5), gridspec_kw={"width_ratios": [1.18, 1.0]})

    # Panel (a): Demšar CD diagram
    avg_ranks = ranks_auc.mean().to_dict()
    cd = stats_out["omnibus_auroc"]["nemenyi_CD_005"]
    draw_cd_diagram(axes[0], avg_ranks, cd, "(a) Critical Difference Diagram (47 ADBench Datasets, AUROC)")

    # Panel (b): Paired Scatter CRSOD vs ECOD across all 47 datasets
    ax = axes[1]
    x = piv_auc["ECOD"].values
    y = piv_auc["CRSOD"].values
    ds_names = piv_auc.index.values
    diff = y - x

    ax.plot([0.32, 1.02], [0.32, 1.02], linestyle="--", color="#64748B", lw=1.1, zorder=1)
    ax.fill_between([0.32, 1.02], [0.32, 1.02], [1.02, 1.02], color="#DBEAFE", alpha=0.25, zorder=0)

    cols = np.where(diff > 0.002, "#1D4ED8", np.where(diff < -0.002, "#DC2626", "#64748B"))
    ax.scatter(x, y, c=cols, s=44, alpha=0.88, edgecolors="white", linewidths=0.5, zorder=4)

    # Hand-verified non-overlapping callouts for key positive gains and drops
    custom_offsets = {
        "Wilt": (10, 6),
        "letter": (-48, 4),
        "vowels": (-38, 22),
        "Waveform": (22, -24),
        "skin": (-32, 14),
        "cover": (6, -16),
        "annthyroid": (10, -14),
    }
    top_pos = np.argsort(-diff)[:5]
    top_neg = np.argsort(diff)[:2]
    for idx in top_pos:
        lbl = ds_names[idx].split("_", 1)[1]
        dx, dy = custom_offsets.get(lbl, (8, 8))
        ax.annotate(lbl, (x[idx], y[idx]), xytext=(dx, dy), textcoords="offset points",
                    fontsize=7.7, fontweight="bold", color="#1E3A8A",
                    arrowprops=dict(arrowstyle="-", color="#60A5FA", lw=0.8))
    for idx in top_neg:
        lbl = ds_names[idx].split("_", 1)[1]
        dx, dy = custom_offsets.get(lbl, (8, -12))
        ax.annotate(lbl, (x[idx], y[idx]), xytext=(dx, dy), textcoords="offset points",
                    fontsize=7.5, color="#991B1B",
                    arrowprops=dict(arrowstyle="-", color="#F87171", lw=0.8))

    wins = int(np.sum(diff > 0.002))
    ties = int(np.sum(np.abs(diff) <= 0.002))
    losses = int(np.sum(diff < -0.002))
    w_row = [r for r in stats_out["wilcoxon_auroc_vs_crsod"] if r["baseline"] == "ECOD"][0]
    ax.text(0.04, 0.95,
            f"CRSOD Mean: {y.mean():.4f}\nECOD Mean:  {x.mean():.4f}\n"
            f"Win/Tie/Loss: {wins}/{ties}/{losses}\n"
            f"Paired Wilcoxon $p$ = {w_row['p_raw']:.3f}\n"
            f"95% CI: [{w_row['ci95_lo']:+.3f}, {w_row['ci95_hi']:+.3f}]",
            transform=ax.transAxes, va="top", fontsize=7.9,
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#1D4ED8", alpha=0.93))

    ax.set_xlim(0.32, 1.02)
    ax.set_ylim(0.32, 1.02)
    ax.set_xlabel("ECOD AUROC (Marginal-Only)")
    ax.set_ylabel("CRSOD AUROC (Marginal + Conditional Rank-Slice)")
    ax.set_title("(b) Paired Dataset Comparison: CRSOD vs. ECOD (47 Datasets)")

    fig.tight_layout(w_pad=1.8)
    save_fig(fig, "fig2_adbench_overview")


def make_fig3_four_types():
    p = os.path.join(RES_DIR, "adbench_4types_results.csv")
    if not os.path.exists(p):
        print("Skipping Fig 3 (adbench_4types_results.csv not found)")
        return
    print("Generating Fig 3: ADBench Four-Type Mechanism Stress Test...", flush=True)
    df = pd.read_csv(p)
    mechs = ["global", "local", "dependency", "clustered"]
    piv = df.groupby(["model", "mechanism"])["auroc"].mean().unstack()[mechs]
    piv["Mean"] = piv.mean(axis=1)
    piv["Worst"] = piv[mechs].min(axis=1)

    show = ["CRSOD", "INNE", "OCSVM", "IForest", "COPOD", "ECOD", "HBOS", "GMM", "LOF", "KNN"]
    show = [m for m in show if m in piv.index]
    sub = piv.loc[show].sort_values("Worst", ascending=False)

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.55), gridspec_kw={"width_ratios": [1.45, 1.0]})

    # Panel (a): Grouped bar chart across 4 mechanisms
    ax = axes[0]
    x = np.arange(len(mechs))
    top_bar = ["CRSOD", "KNN", "IForest", "LOF", "ECOD", "GMM"]
    top_bar = [m for m in top_bar if m in sub.index]
    w = 0.13
    for i, m in enumerate(top_bar):
        vals = [sub.loc[m, mc] for mc in mechs]
        offset = (i - (len(top_bar) - 1) / 2.0) * w
        bars = ax.bar(x + offset, vals, width=w * 0.94, label=m, color=MODEL_COLORS[m],
                      edgecolor="black" if m == "CRSOD" else "none", linewidth=0.85 if m == "CRSOD" else 0)
        if m == "CRSOD":
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.014, f"{v:.2f}", ha="center", va="bottom",
                        fontsize=7.5, fontweight="bold", color="#1D4ED8")
    ax.axhline(0.5, color="#94A3B8", linestyle=":", lw=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(["Global\n(Marginal Tails)", "Local\n(Dispersion)", "Dependency\n(Broken Copula)", "Clustered\n(Dense Shift)"])
    ax.set_ylim(0.22, 1.15)
    ax.set_ylabel("Mean AUROC (20 Real Datasets $\\times$ 3 Seeds)")
    ax.set_title("(a) Detection Accuracy Across Four Anomaly Mechanisms")
    ax.legend(ncol=6, loc="upper center", frameon=True, framealpha=0.95, fontsize=7.6, columnspacing=0.9, handlelength=1.4)

    # Panel (b): Minimax (Worst-Type) vs Mean 4-Type horizontal bar comparison
    ax = axes[1]
    y_pos = np.arange(len(sub))
    ax.barh(y_pos - 0.18, sub["Mean"].values, height=0.34, color="#94A3B8", alpha=0.72, label="4-Type Mean")
    # Plot CRSOD minimax and Baseline minimax separately for clean legend
    crsod_mask = (sub.index == "CRSOD")
    ax.barh(y_pos[crsod_mask] + 0.18, sub["Worst"].values[crsod_mask], height=0.34, color="#1D4ED8", alpha=0.95, label="CRSOD Minimax")
    ax.barh(y_pos[~crsod_mask] + 0.18, sub["Worst"].values[~crsod_mask], height=0.34, color="#EA580C", alpha=0.90, label="Baseline Minimax")
    for i, (m, row) in enumerate(sub.iterrows()):
        ax.text(row["Worst"] + 0.012, i + 0.18, f"{row['Worst']:.3f}", va="center",
                fontsize=7.8, fontweight="bold" if m == "CRSOD" else "normal",
                color="#1D4ED8" if m == "CRSOD" else "#334155")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(sub.index, fontweight="normal")
    for lbl in ax.get_yticklabels():
        if lbl.get_text() == "CRSOD":
            lbl.set_fontweight("bold")
            lbl.set_color("#1D4ED8")
    ax.invert_yaxis()
    ax.set_xlim(0.25, 1.05)
    ax.set_xlabel("AUROC")
    ax.set_title("(b) All-Round Mean vs. Worst-Case Robustness")
    ax.legend(loc="upper center", bbox_to_anchor=(0.48, -0.15), ncol=3, frameon=True, framealpha=0.95, fontsize=7.6, columnspacing=0.9)

    fig.tight_layout(w_pad=1.6)
    save_fig(fig, "fig3_four_types")


def make_fig4_robustness():
    p_w = os.path.join(RES_DIR, "invariance_warping_results.csv")
    p_n = os.path.join(RES_DIR, "noise_flooding_results.csv")
    p_c = os.path.join(RES_DIR, "contamination_missing_results.csv")
    if not (os.path.exists(p_w) and os.path.exists(p_n) and os.path.exists(p_c)):
        print("Skipping Fig 4 (Suite 3 robustness CSVs not found)")
        return
    print("Generating Fig 4: 2x2 Robustness Suite (Invariance, Noise, Contamination, Missingness)...", flush=True)
    df_w = pd.read_csv(p_w)
    df_w["abs_drop"] = df_w["auroc_drop"].abs()
    df_n = pd.read_csv(p_n)
    df_c = pd.read_csv(p_c)

    fig, axes = plt.subplots(2, 2, figsize=(12.6, 7.2))

    # Panel (a): Monotone Warping Mean Absolute AUROC Distortion
    ax = axes[0, 0]
    w_agg = df_w.groupby("model")[["abs_drop", "auroc_orig", "auroc_warped"]].mean().sort_values("abs_drop")
    y_pos = np.arange(len(w_agg))
    cols = ["#1D4ED8" if m == "CRSOD" else ("#059669" if w_agg.loc[m, "abs_drop"] < 1e-6 else "#DC2626") for m in w_agg.index]
    ax.barh(y_pos, w_agg["abs_drop"].values, color=cols, alpha=0.88)
    for i, (m, row) in enumerate(w_agg.iterrows()):
        v = row["abs_drop"]
        txt = "0.000 (Exact)" if v < 1e-6 else f"{v:.3f}"
        ax.text(v + 0.003, i, txt, va="center", fontsize=8.0,
                fontweight="bold" if m == "CRSOD" else "normal",
                color="#1D4ED8" if m == "CRSOD" else "#334155")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(w_agg.index)
    for lbl in ax.get_yticklabels():
        if lbl.get_text() == "CRSOD":
            lbl.set_fontweight("bold")
            lbl.set_color("#1D4ED8")
    ax.invert_yaxis()
    ax.set_xlim(0.0, 0.165)
    ax.set_xlabel(r"Mean Absolute Distortion $|\Delta\mathrm{AUROC}|$ Under Strict Warping")
    ax.set_title("(a) Strict Monotone Transformation Invariance (10 Datasets)")

    # Panel (b): High-D Noise Flooding
    ax = axes[0, 1]
    nf_mean = df_n.groupby(["d_noise", "model"])["auroc"].mean().unstack()
    nf_std = df_n.groupby(["d_noise", "model"])["auroc"].std().unstack()
    markers = {"CRSOD": "o", "KNN": "s", "LOF": "^", "IForest": "D", "OCSVM": "v", "ECOD": "x"}
    for m in ["CRSOD", "KNN", "LOF", "IForest", "OCSVM", "ECOD"]:
        if m not in nf_mean.columns:
            continue
        lw = 2.5 if m == "CRSOD" else 1.45
        ax.plot(nf_mean.index, nf_mean[m], marker=markers[m], markersize=5.2, lw=lw,
                color=MODEL_COLORS[m], label=m, zorder=5 if m == "CRSOD" else 3)
        ax.fill_between(nf_mean.index, nf_mean[m] - nf_std[m], nf_mean[m] + nf_std[m],
                        color=MODEL_COLORS[m], alpha=0.10)
    ax.axhline(0.5, color="#94A3B8", linestyle=":", lw=1.0)
    ax.set_xlabel("Number of Irrelevant Noise Features ($d_{\\mathrm{noise}}$)")
    ax.set_ylabel("AUROC (Nonlinear Dependency)")
    ax.set_ylim(0.43, 1.02)
    ax.set_title("(b) Robustness to Irrelevant Noise Flooding")
    ax.legend(loc="center right", ncol=2, frameon=True, framealpha=0.94, fontsize=7.9, bbox_to_anchor=(0.98, 0.62))

    # Panel (c): Training Contamination Resilience (0% to 15%)
    ax = axes[1, 0]
    cm_cont = df_c[df_c["test_type"] == "contamination"].groupby(["level", "model"])["auroc"].mean().unstack()
    cont_styles = {
        "CRSOD": ("#1D4ED8", "o", 2.5, "-"),
        "LOF": ("#DB2777", "^", 1.5, "--"),
        "KNN": ("#7C3AED", "s", 1.5, "--"),
        "IForest": ("#059669", "D", 1.5, "--"),
        "ECOD": ("#D97706", "v", 1.5, ":"),
    }
    for m, (col, mk, lw, ls) in cont_styles.items():
        if m in cm_cont.columns:
            ax.plot(cm_cont.index * 100.0, cm_cont[m], color=col, marker=mk, markersize=5.5,
                    lw=lw, linestyle=ls, label=m, zorder=5 if m == "CRSOD" else 3)
    ax.set_xlabel("Training-Set Contamination Rate (%)")
    ax.set_ylabel("Mean AUROC (7 Real Datasets $\\times$ 3 Seeds)")
    ax.set_ylim(0.67, 0.94)
    ax.set_title("(c) Training-Set Contamination Resilience")
    ax.legend(loc="lower left", ncol=2, frameon=True, framealpha=0.94, fontsize=7.9)

    # Panel (d): Native Test-Time Missing-Value Resilience
    ax = axes[1, 1]
    cm_miss = df_c[df_c["test_type"] == "missingness"].groupby(["level", "model"])["auroc"].mean().unstack()
    miss_styles = {
        "CRSOD (Native NaN)": ("#1D4ED8", "o", 2.5, "-"),
        "KNN (Med-Imp)": ("#7C3AED", "s", 1.5, "--"),
        "IForest (Med-Imp)": ("#059669", "D", 1.5, "--"),
        "ECOD (Med-Imp)": ("#D97706", "^", 1.5, ":"),
    }
    for m, (col, mk, lw, ls) in miss_styles.items():
        if m in cm_miss.columns:
            ax.plot(cm_miss.index * 100.0, cm_miss[m], color=col, marker=mk, markersize=5.5,
                    lw=lw, linestyle=ls, label=m, zorder=5 if "CRSOD" in m else 3)
    ax.set_xlabel("Test-Time Missing Cell Rate (MCAR, %)")
    ax.set_ylabel("Mean AUROC (7 Real Datasets $\\times$ 3 Seeds)")
    ax.set_ylim(0.695, 0.835)
    ax.set_title("(d) Native Missing-Value Resilience (Zero Imputation)")
    ax.legend(loc="center left", frameon=True, framealpha=0.94, fontsize=7.9, bbox_to_anchor=(0.02, 0.30))

    fig.tight_layout(w_pad=2.0, h_pad=2.2)
    save_fig(fig, "fig4_robustness")


def make_fig5_ablations():
    p_a = os.path.join(RES_DIR, "ablation_47_results.csv")
    p_s = os.path.join(RES_DIR, "sensitivity_results.csv")
    if not (os.path.exists(p_a) and os.path.exists(p_s)):
        print("Skipping Fig 5 (ablation/sensitivity CSVs not found)")
        return
    print("Generating Fig 5: Component Ablation & Hyperparameter Stability...", flush=True)
    df_a = pd.read_csv(p_a)
    df_s = pd.read_csv(p_s)

    fig = plt.figure(figsize=(13.6, 4.75))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.48, 1.0, 1.0], wspace=0.32, hspace=0.48)

    # Left tall panel: 47-Dataset Ablation
    ax_ab = fig.add_subplot(gs[:, 0])
    ab = df_a.groupby("variant")[["auroc", "auprc"]].mean().sort_values("auroc", ascending=True)
    y_pos = np.arange(len(ab))
    cols = ["#1D4ED8" if v == "CRSOD (Full)" else "#64748B" for v in ab.index]
    ax_ab.barh(y_pos, ab["auroc"].values, color=cols, alpha=0.88)
    full_val = ab.loc["CRSOD (Full)", "auroc"]
    ax_ab.axvline(full_val, color="#1D4ED8", linestyle="--", lw=1.1, alpha=0.8)
    lo_x = max(0.62, ab["auroc"].min() - 0.028)
    hi_x = min(0.95, ab["auroc"].max() + 0.036)
    for i, (v, row) in enumerate(ab.iterrows()):
        ax_ab.text(row["auroc"] + 0.002, i, f"{row['auroc']:.4f}", va="center", fontsize=7.6,
                   fontweight="bold" if v == "CRSOD (Full)" else "normal",
                   color="#1D4ED8" if v == "CRSOD (Full)" else "#1E293B")
    ax_ab.set_yticks(y_pos)
    ax_ab.set_yticklabels(ab.index, fontsize=8.0)
    for lbl in ax_ab.get_yticklabels():
        if lbl.get_text() == "CRSOD (Full)":
            lbl.set_fontweight("bold")
            lbl.set_color("#1D4ED8")
    ax_ab.set_xlim(lo_x, hi_x)
    ax_ab.set_xlabel("Mean AUROC Across All 47 ADBench Datasets")
    ax_ab.set_title("(a) Component Ablation Study (47 Datasets)")

    # Right 2x2 grid: Sensitivity Curves
    param_meta = [
        ("slice_M_mult", r"Slice Size Multiplier ($\times n^{2/3}$)", 1.0, (0, 1)),
        ("r_nn_mult", r"Neighbor Multiplier ($\times \sqrt{M}$)", 1.0, (0, 2)),
        ("max_partners", r"Partner Cap $K$", 5, (1, 1)),
        ("fwer_alpha", r"FWER Level $\alpha$", 0.05, (1, 2)),
    ]
    for idx_p, (pname, xlabel, default_v, (r_i, c_i)) in enumerate(param_meta):
        ax = fig.add_subplot(gs[r_i, c_i])
        sub = df_s[df_s["param"] == pname].groupby("value")["auroc"].mean()
        xs = np.arange(len(sub))
        ax.plot(xs, sub.values, marker="o", color="#1D4ED8", lw=2.0, markersize=5.5)
        def_pos = [i for i, v in enumerate(sub.index) if abs(float(v) - float(default_v)) < 1e-9]
        if def_pos:
            ax.scatter([def_pos[0]], [sub.values[def_pos[0]]], s=90, color="#DC2626", zorder=6, label="Locked default")
        ax.set_xticks(xs)
        ax.set_xticklabels([f"{v:g}" for v in sub.index], fontsize=8)
        ym = sub.values.mean()
        ax.set_ylim(ym - 0.04, ym + 0.04)
        span = sub.values.max() - sub.values.min()
        ax.text(0.96, 0.08, f"$\\Delta_{{\\max}} = {span:.4f}$", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=7.6,
                bbox=dict(boxstyle="round,pad=0.25", fc="#F8FAFC", ec="#94A3B8"))
        ax.set_xlabel(xlabel, fontsize=8.5)
        if c_i == 1:
            ax.set_ylabel("Mean AUROC", fontsize=8.5)
        if idx_p == 0:
            ax.set_title("(b) Sensitivity: Slice Scale $M$", fontsize=9.5)
            ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.4)
        elif idx_p == 1:
            ax.set_title("(c) Sensitivity: Smoothing Order $r$", fontsize=9.5)
        elif idx_p == 2:
            ax.set_title("(d) Sensitivity: Conditioning Cap $K$", fontsize=9.5)
        else:
            ax.set_title("(e) Sensitivity: FWER Level $\\alpha$", fontsize=9.5)

    save_fig(fig, "fig5_ablations_sensitivity")


def make_fig6_scale_explain():
    p_sc = os.path.join(RES_DIR, "scalability_results.csv")
    p_ex = os.path.join(RES_DIR, "explainability_results.csv")
    if not (os.path.exists(p_sc) and os.path.exists(p_ex)):
        print("Skipping Fig 6 (scalability/explainability CSVs not found)")
        return
    print("Generating Fig 6: Scalability & Quantitative Explainability...", flush=True)
    df_sc = pd.read_csv(p_sc)
    df_ex = pd.read_csv(p_ex)

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.35), gridspec_kw={"width_ratios": [1.22, 1.0]})

    # Panel (a): Clean Horizontal Grouped Bar Chart (Log Time) for 8 Largest Diverse ADBench Datasets
    ax = axes[0]
    ds_order = ["11_donors", "16_http", "10_cover", "13_fraud", "33_skin", "8_celeba", "3_backdoor", "32_shuttle"]
    ds_order = [d for d in ds_order if d in df_sc["dataset"].unique()]
    piv_t = df_sc.pivot(index="dataset", columns="model", values="runtime_s").loc[ds_order]
    meta_sc = df_sc.drop_duplicates("dataset").set_index("dataset").loc[ds_order]

    y_pos = np.arange(len(ds_order))
    models_show = [("CRSOD", "#1D4ED8"), ("IForest", "#059669"), ("ECOD", "#D97706"), ("HBOS", "#CA8A04")]
    h = 0.19
    for i, (m, col) in enumerate(models_show):
        vals = piv_t[m].values
        offset = (i - 1.5) * h
        bars = ax.barh(y_pos + offset, vals, height=h * 0.92, color=col, label=m,
                       edgecolor="black" if m == "CRSOD" else "none", linewidth=0.6 if m == "CRSOD" else 0, alpha=0.92)
        if m == "CRSOD":
            for b, v in zip(bars, vals):
                ax.text(v * 1.13, b.get_y() + b.get_height() / 2, f"{v:.2f}s", va="center", ha="left",
                        fontsize=7.3, fontweight="bold", color="#1D4ED8")

    y_lbls = [f"{d.split('_', 1)[1]} ({int(round(meta_sc.loc[d, 'n']/1000))}k$\\times${int(meta_sc.loc[d, 'd'])})" for d in ds_order]
    ax.set_yticks(y_pos)
    ax.set_yticklabels(y_lbls, fontsize=8.3)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlim(0.015, 65.0)
    ax.set_xlabel("Total Fit + Score Wall-Clock Time (seconds, log scale)")
    ax.set_title("(a) Full-Scale Runtime on Largest ADBench Datasets")
    ax.legend(loc="lower right", ncol=2, frameon=True, framealpha=0.95, fontsize=7.8)

    # Panel (b): Quantitative Dependency-Anomaly Feature Localization
    ax = axes[1]
    ex_agg = df_ex.groupby("method")[["top1_acc", "top3_acc", "mrr"]].mean()
    order = [
        "CRSOD (Cond-Sym Attribution)",
        "CRSOD (Cond-Target Attribution)",
        "Marginal / ECOD Attribution",
        "Random Baseline",
    ]
    order = [o for o in order if o in ex_agg.index]
    ex_agg = ex_agg.loc[order]
    short_lbls = [
        "CRSOD\n(Sym. Edge)",
        "CRSOD\n(Target Node)",
        "Marginal / ECOD\nAttribution",
        "Random\nBaseline",
    ][:len(order)]

    x = np.arange(len(order))
    w = 0.25
    metrics = [("top1_acc", "Top-1 Accuracy", "#1D4ED8"), ("top3_acc", "Top-3 Accuracy", "#059669"), ("mrr", "MRR", "#D97706")]
    for i, (col, lbl, clr) in enumerate(metrics):
        vals = ex_agg[col].values
        bars = ax.bar(x + (i - 1) * w, vals, width=w * 0.92, label=lbl, color=clr, alpha=0.9)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(short_lbls, fontsize=8.4)
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("Localization Score (10 Real Datasets)")
    ax.set_title("(b) Feature Localization on Dependency Anomalies")
    ax.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=7.8)

    fig.tight_layout(w_pad=1.8)
    save_fig(fig, "fig6_scalability_explainability")


def main():
    make_fig1_concept()
    if os.path.exists(os.path.join(RES_DIR, "adbench_47_results.csv")):
        piv_auc, piv_ap, ranks_auc, ranks_ap, stats_out = run_statistical_analysis()
        make_fig2_adbench(piv_auc, ranks_auc, stats_out)
    make_fig3_four_types()
    make_fig4_robustness()
    make_fig5_ablations()
    make_fig6_scale_explain()
    print("\nStatistical analysis & figures complete!", flush=True)


if __name__ == "__main__":
    main()
