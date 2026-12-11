"""
v4_2_06_rebuild_g3_figures_pro.py
V4.2 G3 Publication Figure Suite — Audit-Clean Pro Edition (6 Main + 5 Supplementary Figures):
  - Closes EVERY finding from the independent G3 figure audit:
    * Dynamic group counts in Figure 3A (559/422/381/320, zero hardcoding)
    * Clean two-track Figure 1 (MIMIC-IV alone -> Stage 1/2 -> Lock -> eICU/NWICU; 14 inputs; 20.3%; 75 refits/300 fits)
    * Complete union in Figure S1A (explicit 0/5 [Locked] bars for Glucose max & Hemoglobin min, clinical labels)
    * Exact data-coordinate stability shading in Figure 2A & PAC-consensus-only clarification
    * Unified 10,000-draw paired Macro-F1 CIs (seed=20261211) & exact inputs/assays terminology everywhere
    * Print-readable 2x2 high-density layouts (~7-8 pt at 180 mm double-column width)
    * Full carried-forward G0 clinical extensions: 28-day KM/Cox, DCA, CatBoost SHAP beeswarm, PR (ylim 0..1), HTE & Fairness.
  - Exports PNG (300 dpi), vector PDF, and TIFF (600 dpi) to outputs/v4_2_publication/figures/.
"""
from __future__ import annotations

import json
import os
import sys
import warnings
from pathlib import Path

os.environ["LOKY_MAX_CPU_COUNT"] = "4"
warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.special import expit, logit
from sklearn.calibration import calibration_curve
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve, roc_auc_score, roc_curve
from sklearn.model_selection import GroupKFold

PROJECT_ROOT = Path(__file__).resolve().parents[1]
V31_DATA = PROJECT_ROOT / "outputs" / "v3_1_final" / "data"
V41_ROOT = PROJECT_ROOT / "outputs" / "v4_1_strict"
V42_ROOT = PROJECT_ROOT / "outputs" / "v4_2_closure"
PUB_FIG = PROJECT_ROOT / "outputs" / "v4_2_publication" / "figures"
PUB_FIG.mkdir(parents=True, exist_ok=True)

# Print-readable Nature / BMC unified styling (~7-8 pt when scaled to 180 mm double-column)
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans", "Helvetica"],
    "font.size": 10.5,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 1.0,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 8.8,
    "legend.frameon": False,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})

PAL = {
    "navy": "#1B365D",
    "blue": "#0072B2",
    "teal": "#009E73",
    "orange": "#E69F00",
    "vermilion": "#D55E00",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "slate": "#5A6772",
    "mid_gray": "#9AA5B1",
    "bg_soft": "#F4F7FA",
}

CLINICAL_NAMES = {
    "age": "Age (years)",
    "sex_male": "Male sex",
    "creatinine_max": "Creatinine (24h max)",
    "bun_max": "BUN (24h max)",
    "potassium_max": "Potassium (24h max)",
    "sodium_min": "Sodium (24h min)",
    "chloride_max": "Chloride (24h max)",
    "bicarbonate_min": "HCO$_3^-$ (24h min)",
    "aniongap_std": "Window AG (24h derived)",
    "bilirubin_max": "Total Bilirubin (24h max)",
    "wbc_max": "WBC (24h max)",
    "hemoglobin_min": "Hemoglobin (24h min)",
    "platelets_min": "Platelets (24h min)",
    "calcium_min": "Calcium (24h min)",
    "glucose_max": "Glucose (24h max)",
    "sbp_min": "SBP (24h min)",
    "spo2_min": "SpO$_2$ (24h min)",
    "hr_max": "Heart Rate (24h max)",
    "lactate_max": "Lactate (24h max)",
    "ph_min": "Arterial pH (24h min)",
    "gcs_min": "GCS (24h min)",
    "urineoutput_24h": "24h Urine Output",
    "n_vasoactive_24h": "Vasopressor Agents (24h)",
    "mechvent_24h": "Mechanical Ventilation",
    "rrt_24h": "Renal Replacement (24h)",
    "shock_index_max": "Shock Index (24h max)",
    "mbp_min": "MAP (24h min)",
    "mbp_mean": "MAP (24h mean)",
    "sbp_mean": "SBP (24h mean)",
    "hr_mean": "Heart Rate (24h mean)",
    "hr_range": "Heart Rate Range (24h)",
    "sbp_range": "SBP Range (24h)",
    "mbp_range": "MAP Range (24h)",
    "resp_rate_max": "Resp. Rate (24h max)",
    "resp_rate_mean": "Resp. Rate (24h mean)",
    "rr_max": "Resp. Rate (24h max)",
    "rr_mean": "Resp. Rate (24h mean)",
    "temp_max": "Temperature (24h max)",
    "temp_mean": "Temperature (24h mean)",
    "temp_min": "Temperature (24h min)",
    "spo2_mean": "SpO$_2$ (24h mean)",
}


def save_fig(fig: plt.Figure, name: str) -> None:
    fig.savefig(PUB_FIG / f"{name}.png", dpi=300, bbox_inches="tight", pad_inches=0.14)
    fig.savefig(PUB_FIG / f"{name}.pdf", bbox_inches="tight", pad_inches=0.14)
    fig.savefig(PUB_FIG / f"{name}.tiff", dpi=600, bbox_inches="tight", pad_inches=0.14, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)
    print(f"  Saved {name}", flush=True)


def add_box(ax, x, y, w, h, title, body, fc="#F4F7FA", ec="#1B365D", lw=1.35, tfs=9.6, bfs=8.6):
    box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.018", facecolor=fc, edgecolor=ec, linewidth=lw)
    ax.add_patch(box)
    ax.text(x + w / 2, y + h - 0.022, title, ha="center", va="top", fontsize=tfs, fontweight="bold", color="#102A43")
    ax.text(x + w / 2, y + (h - 0.038) / 2, body, ha="center", va="center", fontsize=bfs, color="#243B53", linespacing=1.32)


def arrow(ax, x1, y1, x2, y2, color="#486581", lw=1.5):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, mutation_scale=13))


def make_figure1(df_m, df_e, df_n):
    """Figure 1: Clean Two-Track Study Architecture (MIMIC-IV Dev -> Lock -> eICU & NWICU External)."""
    fig, ax = plt.subplots(figsize=(11.8, 7.8))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.975, "Study Design: Three-Cohort 24-Hour Landmark Architecture & Strict Nested Validation",
            ha="center", va="top", fontsize=12.5, fontweight="bold", color=PAL["navy"])

    # Left column: MIMIC-IV Development Track (strictly isolated from external cohorts!)
    add_box(ax, 0.02, 0.77, 0.45, 0.16,
            f"MIMIC-IV Development Cohort (n = {len(df_m):,})",
            f"Adult CS, first qualifying ICU stay, alive at $T_{{24}}$ landmark\n"
            f"In-hospital death: {int(df_m['hosp_mortality'].sum())} ({100*df_m['hosp_mortality'].mean():.1f}%) | "
            f"28-day in-hospital death: {int(df_m['hosp_mortality_28d'].sum())} ({100*df_m['hosp_mortality_28d'].mean():.1f}%)\n"
            f"Prolonged ICU stay $\\geq$7d: {int(df_m['prolonged_icu_7d'].sum())} ({100*df_m['prolonged_icu_7d'].mean():.1f}%)",
            fc="#EBF4FF", ec=PAL["blue"], lw=1.6)

    add_box(ax, 0.02, 0.51, 0.45, 0.20,
            "Stage 1: Outcome-Blind Structure Test (MIMIC-IV Only)",
            "Input Contract 1: 22 standardized 24h physiological variables\n"
            "4 algorithms (GMM, Consensus K-Means, Ward, AE+K-Means) $\\times$ K=2–6\n"
            "75 subsample preprocessing refits (5$\\times$15) $\\times$ 4 algos = 300 fits\n"
            "B=99 same-algorithm Gaussian null (BH q<0.05; PAC for Consensus only)\n"
            "Confirmatory Winners: #1 GMM K=2 | #2 Consensus K=4",
            fc="#F8FAFC", ec=PAL["navy"], lw=1.4)

    add_box(ax, 0.02, 0.25, 0.45, 0.20,
            "Stage 2: Strict Outer-5 / Inner-5 Nested Selection",
            "Input Contract 2: 14 candidate inputs (age + 13 lab-derived, incl. AG)\n"
            "4 rankers $\\times$ 6 classifiers $\\times$ k $\\in$ {6..10} (+4, 5, 14 ref); k-col imputer only\n"
            "#1 GMM K=2 Parsimonious: 7 inputs / 7 assays (RFE+CatBoost)\n"
            "#2 Consensus K=4 Parsimonious: 8 inputs / 8 assays (SFS+Multinom. LR)\n"
            "Locked full-development pipelines frozen prior to external transport",
            fc="#F8FAFC", ec=PAL["blue"], lw=1.4)

    # Right column: Locked External Validation Track (eICU & NWICU receive locked models ONLY!)
    add_box(ax, 0.54, 0.77, 0.44, 0.16,
            f"eICU-CRD Multicenter Validation (n = {len(df_e):,}; {df_e['site_id'].nunique()} Hospitals)*",
            f"986/{len(df_e):,} with CS diagnosis recorded $\\leq$24h; alive at $T_{{24}}$\n"
            f"In-hospital death: {int(df_e['hosp_mortality'].sum())} ({100*df_e['hosp_mortality'].mean():.1f}%) | "
            f"28-day in-hospital death: {int(df_e['hosp_mortality_28d'].sum())} ({100*df_e['hosp_mortality_28d'].mean():.1f}%)\n"
            f"Prolonged ICU stay $\\geq$7d: {int(df_e['prolonged_icu_7d'].sum())} ({100*df_e['prolonged_icu_7d'].mean():.1f}%)",
            fc="#E6FFFA", ec=PAL["teal"], lw=1.6)

    add_box(ax, 0.54, 0.54, 0.44, 0.17,
            f"NWICU Independent Restricted Validation (n = {len(df_n):,})",
            f"129/{len(df_n)} lack chartevents vitals $\\rightarrow$ Lab-only Tier 2 deployment\n"
            f"Adjudicated in-hospital death: {int(df_n['hosp_mortality'].sum())} ({100*df_n['hosp_mortality'].mean():.1f}%)\n"
            f"28-day in-hospital death: {int(df_n['hosp_mortality_28d'].sum())} ({100*df_n['hosp_mortality_28d'].mean():.1f}%) | "
            f"ICU $\\geq$7d: {int(df_n['prolonged_icu_7d'].sum())} ({100*df_n['prolonged_icu_7d'].mean():.1f}%)",
            fc="#FFF5EB", ec=PAL["orange"], lw=1.6)

    add_box(ax, 0.54, 0.25, 0.44, 0.23,
            "Stage 3: External Transport, Prognostic Ablations & Utility",
            "Input Contract 3: 34 real-time vars (Tier 1) vs 15 demo+labs (Tier 2)\n"
            "eICU: Projected & local refit GMM (ARI=0.6735), 7/8-lab confusion,\n"
            "5-fold hospital-grouped recalibration, DCA & CatBoost SHAP\n"
            "Ablations A/B (10,000 hospital-cluster CIs): No consistent incremental\n"
            "mortality AUROC gain; Shared Ablation C: 34-var full vs 15-var restricted",
            fc="#F0FDF4", ec=PAL["vermilion"], lw=1.4)

    # Strict unidirectional arrows: MIMIC-IV Dev -> Stage 1 -> Stage 2 -> Locked Transport -> Stage 3
    arrow(ax, 0.245, 0.77, 0.245, 0.71, PAL["navy"])
    arrow(ax, 0.245, 0.51, 0.245, 0.45, PAL["blue"])
    # Locked models transport from Stage 1 & Stage 2 across to Stage 3 External Evaluation
    arrow(ax, 0.47, 0.35, 0.54, 0.35, PAL["vermilion"], lw=1.8)
    ax.text(0.505, 0.375, "Locked\nModels", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=PAL["vermilion"])
    # External cohorts feed ONLY into Stage 3 External Evaluation (never into Stage 1 or Stage 2!)
    arrow(ax, 0.76, 0.54, 0.76, 0.48, PAL["orange"])
    ax.annotate("", xy=(0.985, 0.37), xytext=(0.98, 0.85),
                arrowprops=dict(arrowstyle="-|>", color=PAL["teal"], lw=1.5, connectionstyle="arc3,rad=-0.12"))

    # Bottom governance note
    ax.text(0.02, 0.14,
            "Three-Input-Contract Separation: (1) 22 physiological vars for clustering; (2) 7 or 8 raw labs (zero derived AG) for bedside classification;\n"
            "(3) 34 real-time vars (Tier 1) or 15 demo+labs (Tier 2, zero discharge comorbidities) for CatBoost prognostic models.",
            ha="left", va="top", fontsize=8.4, color="#102A43", fontweight="bold")
    ax.text(0.02, 0.04,
            "*Transparency disclosure: eICU participated in an earlier exploratory V2 comparison prior to V4/V4.1/V4.2 MIMIC-IV-only selection lock.\n"
            "All three cohorts enforce strict $T_{24}$ landmarking (ICU LOS $\\geq$1d, hospital LOS >1d, alive at 24h) and adjudicated in-hospital endpoints.",
            ha="left", va="bottom", fontsize=8.1, style="italic", color=PAL["slate"])

    save_fig(fig, "Figure_1_Study_Design_and_Workflow")


def make_figure2(bench_df: pd.DataFrame):
    """Figure 2: 20-Candidate Confirmatory Clustering Benchmark (Data-Coordinate Shading & Clear PAC Scope)."""
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.4))
    algo_colors = {"GMM": PAL["vermilion"], "Consensus_KMeans": PAL["blue"], "Ward": PAL["teal"], "Autoencoder_KMeans": PAL["purple"]}
    algo_markers = {"GMM": "D", "Consensus_KMeans": "o", "Ward": "s", "Autoencoder_KMeans": "^"}

    # Panel A: Exact data-coordinate stability region [0..20] x [0.75..1.03]
    ax = axes[0]
    ax.fill_between([0, 20], 0.75, 1.03, color="#E6F4EA", alpha=0.72, zorder=0)
    ax.axhline(0.75, color=PAL["teal"], ls="--", lw=1.0, alpha=0.85)
    ax.axvline(20.0, color=PAL["teal"], ls="--", lw=1.0, alpha=0.85)
    for algo in ["GMM", "Consensus_KMeans", "Ward", "Autoencoder_KMeans"]:
        sub = bench_df[bench_df["algorithm"] == algo]
        ax.scatter(sub["unstable_pct"], sub["mean_jaccard"], s=56, c=algo_colors[algo], marker=algo_markers[algo],
                   label=algo.replace("_", " "), edgecolors="white", linewidth=0.7, zorder=3)
    for alg, kv, txt, offs in [
        ("GMM", 2, "#1 GMM K=2", (26, -12)),
        ("Consensus_KMeans", 4, "#2 Consensus K=4", (22, -22)),
        ("Consensus_KMeans", 2, "Cons. K=2 (PAC fail)", (28, 6)),
    ]:
        r = bench_df[(bench_df["algorithm"] == alg) & (bench_df["K"] == kv)].iloc[0]
        ax.scatter([r["unstable_pct"]], [r["mean_jaccard"]], s=115, facecolors="none", edgecolors=PAL["navy"], linewidths=1.5, zorder=4)
        ax.annotate(txt, xy=(r["unstable_pct"], r["mean_jaccard"]), xytext=offs, textcoords="offset points",
                    fontsize=7.9, fontweight="bold", color=PAL["navy"],
                    bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor="none", alpha=0.88),
                    arrowprops=dict(arrowstyle="->", color=PAL["slate"], lw=0.8))
    ax.set_xlabel("Unstable Patients (%)")
    ax.set_ylabel("Mean Cluster Jaccard (15 Subsamples)")
    ax.set_title("A. Full-Pipeline Stability")
    ax.set_xlim(-2, 102)
    ax.set_ylim(0.18, 1.03)
    ax.legend(loc="lower left", fontsize=7.8)

    # Panel B: Same-algorithm null reference Silhouette Z-score
    ax = axes[1]
    ks = [2, 3, 4, 5, 6]
    x = np.arange(len(ks))
    w = 0.19
    for idx_a, algo in enumerate(["GMM", "Consensus_KMeans", "Ward", "Autoencoder_KMeans"]):
        sub = bench_df[bench_df["algorithm"] == algo].sort_values("K")
        bars = ax.bar(x + (idx_a - 1.5) * w, sub["z_sil"], width=w, color=algo_colors[algo], alpha=0.88, label=algo.replace("_", " "))
        for b, (_, r) in zip(bars, sub.iterrows()):
            if r["pass_confirmatory_all"]:
                ax.scatter([b.get_x() + b.get_width() / 2], [b.get_height() + 0.35], marker="*", s=110, color=PAL["navy"], zorder=5)
    ax.axhline(0, color=PAL["slate"], lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"K={k}" for k in ks])
    ax.set_ylabel("Silhouette vs Null ($Z_{sil}$)")
    ax.set_title("B. Same-Algorithm Null (B=99)")
    ax.text(0.98, 0.96, "* Passes all confirmatory gates\n(PAC gate: Consensus K-Means only)",
            transform=ax.transAxes, ha="right", va="top", fontsize=7.6, fontweight="bold", color=PAL["navy"])

    # Panel C: Consensus PAC vs Gaussian Null PAC (with K=4 MC 95% CI)
    ax = axes[2]
    ck = bench_df[bench_df["algorithm"] == "Consensus_KMeans"].sort_values("K")
    ax.plot(ck["K"], ck["null_pac_mean"], "o--", color=PAL["slate"], lw=1.6, ms=6, label="Gaussian Null PAC (B=99)")
    ax.plot(ck["K"], ck["obs_pac"], "s-", color=PAL["blue"], lw=2.0, ms=7, label="Observed MIMIC-IV PAC")
    pac_offsets = {2: (6, -16), 3: (0, 10), 4: (0, -24), 5: (0, 11), 6: (-4, 12)}
    for _, r in ck.iterrows():
        k_int = int(r["K"])
        lbl = f"p=0.030*\n(MC CI 0.003–0.071)" if k_int == 4 else f"p={r['p_emp_pac']:.2f}"
        ox, oy = pac_offsets[k_int]
        ax.annotate(lbl, xy=(k_int, r["obs_pac"]), xytext=(ox, oy), textcoords="offset points",
                    ha="center", fontsize=7.8, fontweight="bold" if k_int == 4 else "normal",
                    color=PAL["vermilion"] if k_int == 4 else PAL["navy"],
                    bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.9))
    ax.set_xticks(ks)
    ax.set_xticklabels([f"K={k}" for k in ks])
    ax.set_ylabel("Consensus PAC ($\\downarrow$)")
    ax.set_title("C. Consensus PAC vs Null")
    ax.set_ylim(0.04, 0.58)
    ax.legend(loc="upper right", fontsize=7.8)

    fig.tight_layout(w_pad=1.8)
    save_fig(fig, "Figure_2_Confirmatory_Clustering_Benchmark")


def make_figure3(df_m, df_e, pred_m_g, pred_e_g, pred_m_k4, gmm_sum, ext):
    """Figure 3 (2x2 High-Density Print-Readable): Clinical Z-Profile (Dynamic Counts!), Missingness, Mortality & 28-Day KM Survival."""
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 9.2))

    # Panel A: MIMIC-IV Standardized Z-Profile Heatmap with 100% DYNAMIC group counts!
    ax = axes[0, 0]
    vcols = ["creatinine_max", "bun_max", "potassium_max", "bicarbonate_min", "aniongap_std", "bilirubin_max", "wbc_max", "hemoglobin_min", "sbp_min", "spo2_min", "hr_max"]
    vlabels = [CLINICAL_NAMES[c].replace(" (24h ", " (").replace(" (24h derived)", " (derived)") for c in vcols]
    g_lab = pred_m_g["full_dev_gmm_label"].values
    k4_lab = pred_m_k4["full_dev_phenotype"].values
    zmat = np.zeros((len(vcols), 6))
    for i, c in enumerate(vcols):
        mu, sd = df_m[c].mean(), df_m[c].std()
        for j in range(2):
            zmat[i, j] = (df_m.loc[g_lab == j, c].mean() - mu) / sd
        for j in range(4):
            zmat[i, 2 + j] = (df_m.loc[k4_lab == j, c].mean() - mu) / sd

    im = ax.imshow(zmat, cmap="RdBu_r", vmin=-1.1, vmax=1.1, aspect="auto")
    ax.axvline(1.5, color="black", lw=2.0)
    # 100% DYNAMIC counts directly from labels!
    x_lbls = [f"G{j+1}\n({int((g_lab==j).sum())})" for j in range(2)] + [f"P{j+1}\n({int((k4_lab==j).sum())})" for j in range(4)]
    ax.set_xticks(range(6))
    ax.set_xticklabels(x_lbls, fontsize=8.8)
    ax.set_yticks(range(len(vlabels)))
    ax.set_yticklabels(vlabels, fontsize=8.8)
    for i in range(zmat.shape[0]):
        for j in range(zmat.shape[1]):
            val = zmat[i, j]
            ax.text(j, i, f"{val:+.2f}", ha="center", va="center", fontsize=7.6, color="white" if abs(val) > 0.62 else "#102A43")
    ax.set_title("A. MIMIC-IV Clinical Z-Profiles (GMM K=2 | Consensus K=4)")
    cbar = fig.colorbar(im, ax=ax, fraction=0.042, pad=0.02)
    cbar.set_label("Mean Z-Score", fontsize=8.5)

    # Panel B: Feature Missingness Heatmap in GMM K=2 (MIMIC-IV & eICU)
    ax = axes[0, 1]
    miss_vars = ["bilirubin_max", "calcium_min", "aniongap_std", "bicarbonate_min", "spo2_min", "sbp_min", "creatinine_max", "potassium_max"]
    miss_lbls = [CLINICAL_NAMES[c].replace(" (24h ", " (").replace(" (24h derived)", "") for c in miss_vars]
    m_mat = np.zeros((len(miss_vars), 4))
    eg_lab = pred_e_g["gmm_projected_label"].values
    for i, c in enumerate(miss_vars):
        m_mat[i, 0] = 100.0 * df_m.loc[g_lab == 0, c].isna().mean()
        m_mat[i, 1] = 100.0 * df_m.loc[g_lab == 1, c].isna().mean()
        m_mat[i, 2] = 100.0 * df_e.loc[eg_lab == 0, c].isna().mean()
        m_mat[i, 3] = 100.0 * df_e.loc[eg_lab == 1, c].isna().mean()
    im2 = ax.imshow(m_mat, cmap="YlOrRd", vmin=0, vmax=40, aspect="auto")
    ax.axvline(1.5, color="black", lw=1.8)
    ax.set_xticks(range(4))
    ax.set_xticklabels([f"MIMIC G1\n({int((g_lab==0).sum())})", f"MIMIC G2\n({int((g_lab==1).sum())})",
                        f"eICU G1\n({int((eg_lab==0).sum())})", f"eICU G2\n({int((eg_lab==1).sum())})"], fontsize=8.5)
    ax.set_yticks(range(len(miss_lbls)))
    ax.set_yticklabels(miss_lbls, fontsize=8.8)
    for i in range(m_mat.shape[0]):
        for j in range(m_mat.shape[1]):
            v = m_mat[i, j]
            ax.text(j, i, f"{v:.1f}%", ha="center", va="center", fontsize=8.4, color="white" if v > 22 else "#102A43")
    ax.set_title("B. Feature Missingness (%) in #1 GMM K=2")
    cbar2 = fig.colorbar(im2, ax=ax, fraction=0.042, pad=0.02)
    cbar2.set_label("Missingness (%)", fontsize=8.5)

    # Panel C: Cross-Cohort In-Hospital Mortality with n/N & Wilson 95% CIs
    ax = axes[1, 0]
    cp_m = gmm_sum["clinical_profiles"]["MIMIC-IV_gmm_map"]
    cp_e = gmm_sum["clinical_profiles"]["eICU_gmm_projected"]
    cp_n = gmm_sum["nwicu_profiles"]["NWICU_parsimonious_pipe"]
    groups = ["MIMIC-IV\n(22-Var GMM)", "eICU\n(Projected GMM)", "NWICU\n(7-Lab Parsimonious)"]
    x = np.arange(len(groups))
    w = 0.34
    for idx_g, (gk, clr, lbl) in enumerate([("G1", PAL["sky"], "G1 (Lower Severity)"), ("G2", PAL["vermilion"], "G2 (Higher Severity)")]):
        objs = [cp_m[gk], cp_e[gk], cp_n[gk]]
        vals = [o["hosp_mort_pct"] for o in objs]
        lo = [v - o["hosp_mort_wilson_95"][0] for v, o in zip(vals, objs)]
        hi = [o["hosp_mort_wilson_95"][1] - v for v, o in zip(vals, objs)]
        bars = ax.bar(x + (idx_g - 0.5) * 0.39, vals, width=w, color=clr, edgecolor=PAL["navy"], lw=0.8, label=lbl, yerr=[lo, hi], capsize=4)
        for b, o, h_err in zip(bars, objs, hi):
            ax.text(b.get_x() + b.get_width() / 2, o["hosp_mort_pct"] + h_err + 1.3,
                    f"{o['hosp_mort_pct']:.1f}%\n({o['hosp_mort_n']}/{o['n']})", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=PAL["navy"])
    ax.set_xticks(x)
    ax.set_xticklabels(groups, fontsize=9.2)
    ax.set_ylabel("In-Hospital Mortality (%, Wilson 95% CI)")
    ax.set_ylim(0, 62)
    ax.set_title("C. GMM K=2 In-Hospital Mortality Across Cohorts")
    ax.legend(loc="upper right", fontsize=8.5)

    # Panel D: Aalen-Johansen Competing-Risk CIF for 28-Day In-Hospital Mortality (GMM K=2, MIMIC-IV & eICU)
    ax = axes[1, 1]
    days = np.arange(1, 29)
    cr_m = ext["competing_risk_cif_and_cox_28d"]["GMM_K2"]["MIMIC-IV"]
    cr_e = ext["competing_risk_cif_and_cox_28d"]["GMM_K2"]["eICU"]
    hr_m = cr_m["cause_specific_cox_overall"]["G2_vs_G1"]
    hr_e = cr_e["cause_specific_cox_overall"]["G2_vs_G1"]

    for cr_d, g_k, clr, ls, lbl in [
        (cr_m, "G1", PAL["blue"], "-", f"MIMIC-IV G1 (Day-28 CIF {cr_m['curves']['G1']['aj_cif_day28_pct']:.1f}%)"),
        (cr_m, "G2", PAL["vermilion"], "-", f"MIMIC-IV G2 ({cr_m['curves']['G2']['aj_cif_day28_pct']:.1f}%; csHR {hr_m['hr']:.2f})"),
        (cr_e, "G1", PAL["sky"], "--", f"eICU G1 ({cr_e['curves']['G1']['aj_cif_day28_pct']:.1f}%)"),
        (cr_e, "G2", PAL["orange"], "--", f"eICU G2 ({cr_e['curves']['G2']['aj_cif_day28_pct']:.1f}%; csHR {hr_e['hr']:.2f})"),
    ]:
        c_obj = cr_d["curves"][g_k]
        ax.step(days, c_obj["cif_days_1_to_28"], where="post", color=clr, lw=2.0 if ls == "-" else 1.8, ls=ls, label=lbl)
        lo_arr = np.array([np.nan if v is None else v for v in c_obj["cif_ci_lo_1_to_28"]], dtype=float)
        hi_arr = np.array([np.nan if v is None else v for v in c_obj["cif_ci_hi_1_to_28"]], dtype=float)
        valid_m = np.isfinite(lo_arr) & np.isfinite(hi_arr)
        if valid_m.any():
            ax.fill_between(days[valid_m], lo_arr[valid_m], hi_arr[valid_m], step="post", color=clr, alpha=0.10)
    ax.text(0.98, 0.05, "Competing event: alive discharge <Day 28\nWithin-cohort cause-specific log-rank p<0.0001",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=7.6, color=PAL["navy"],
            bbox=dict(boxstyle="round,pad=0.22", fc="#F4F7FA", ec="#CBD5E1"))
    ax.set_xlabel("Days from ICU Admission ($T_{24}$ Landmark to Day 28)")
    ax.set_ylabel("Cumulative Incidence of In-Hospital Death (95% CI)")
    ax.set_xlim(1, 28)
    ax.set_ylim(0.0, 0.54)
    ax.set_title("D. Competing-Risk 28-Day Mortality CIF (GMM K=2)")
    ax.legend(loc="upper left", fontsize=7.5, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")

    fig.tight_layout(h_pad=2.4, w_pad=2.0)
    save_fig(fig, "Figure_3_Clinical_Missingness_and_Mortality_Profiles")


def make_figure4(gmm_grid, k4_grid, gmm_sum, v41_nest, ext):
    """Figure 4 (2x2 High-Density Print-Readable): Feature Burden, Unified 10k Paired F1, & eICU Confusion Matrices."""
    fig, axes = plt.subplots(2, 2, figsize=(11.4, 8.8))

    # Panel A: MIMIC-IV Inner-CV Macro-F1 across k=4..10 + 14 Ref
    ax = axes[0, 0]
    ks_all = [4, 5, 6, 7, 8, 9, 10, 14]
    xpos = np.arange(len(ks_all))
    gmm_best_k = [float(gmm_grid[gmm_grid["k_features"] == k]["macro_f1"].max()) for k in ks_all]
    k4_best_k = [float(k4_grid[k4_grid["k_features"] == k]["macro_f1"].max()) for k in ks_all]
    ax.axvspan(1.5, 6.5, color="#F0F7FF", alpha=0.75, zorder=0, label="Pre-specified search (k=6–10)")
    ax.plot(xpos, gmm_best_k, "o-", color=PAL["vermilion"], lw=2.2, ms=6.5, label="#1 GMM K=2 (MIMIC inner F1)")
    ax.plot(xpos, k4_best_k, "s-", color=PAL["blue"], lw=2.2, ms=6.5, label="#2 Consensus K=4 (MIMIC inner F1)")
    ax.scatter([3], [gmm_sum["full_dev_parsimonious"]["macro_f1"]], s=140, facecolors="none", edgecolors=PAL["navy"], lw=1.8, zorder=5)
    ax.annotate("GMM Pars. (7 cols / 7 assays)\nInner F1 = 0.808", xy=(3, gmm_sum["full_dev_parsimonious"]["macro_f1"]),
                xytext=(0.3, 0.755), fontsize=8.2, color=PAL["navy"], arrowprops=dict(arrowstyle="->", color=PAL["vermilion"], lw=1.0))
    ax.scatter([4], [v41_nest["K4"]["full_dev_parsimonious"]["macro_f1"]], s=140, facecolors="none", edgecolors=PAL["navy"], lw=1.8, zorder=5)
    ax.annotate("K=4 Pars. (8 cols / 8 assays)\nInner F1 = 0.688", xy=(4, v41_nest["K4"]["full_dev_parsimonious"]["macro_f1"]),
                xytext=(0.3, 0.618), fontsize=8.2, color=PAL["navy"], arrowprops=dict(arrowstyle="->", color=PAL["blue"], lw=1.0))
    ax.set_xticks(xpos)
    ax.set_xticklabels(["4\n(ref)", "5\n(ref)", "6", "7", "8", "9", "10", "14\n(ref)"])
    ax.set_xlabel("Candidate Input Columns ($k$)")
    ax.set_ylabel("MIMIC-IV Inner 5-Fold Macro-F1")
    ax.set_ylim(0.59, 0.87)
    ax.set_title("A. Feature Burden vs MIMIC-IV Inner-CV Macro-F1")
    ax.legend(loc="lower right", fontsize=8.0)

    # Panel B: Unified 10,000-Draw Hospital-Cluster Paired Macro-F1 Comparison in eICU
    ax = axes[0, 1]
    pf_g = ext["paired_f1_10k_eicu"]["GMM_K2"]
    pf_4 = ext["paired_f1_10k_eicu"]["Consensus_K4"]
    labels = [
        "GMM K=2\nOptimal (10/10)", "GMM K=2\nParsimonious (7/7)",
        "Consensus K=4\nOptimal (10/9)", "Consensus K=4\nParsimonious (8/8)",
    ]
    vals = [pf_g["optimal_f1"], pf_g["parsimonious_f1"], pf_4["optimal_f1"], pf_4["parsimonious_f1"]]
    cis = [pf_g["optimal_ci_95"], pf_g["parsimonious_ci_95"], pf_4["optimal_ci_95"], pf_4["parsimonious_ci_95"]]
    clrs = [PAL["vermilion"], "#F4A261", PAL["blue"], PAL["sky"]]
    y_p = np.arange(4)[::-1]
    for yp, v, ci, c in zip(y_p, vals, cis, clrs):
        ax.errorbar(v, yp, xerr=[[v - ci[0]], [ci[1] - v]], fmt="o", color=c, ecolor=c, elinewidth=2.4, capsize=5, ms=7.5)
        ax.text(ci[1] + 0.008, yp, f"{v:.4f} [{ci[0]:.4f}, {ci[1]:.4f}]", va="center", fontsize=8.3, color=PAL["navy"])
    ax.axhline(1.5, color=PAL["mid_gray"], ls=":", lw=1.0)
    ax.text(0.605, 2.5, f"Paired $\\Delta$ = {pf_g['delta_pars_minus_opt']:+.4f}\n[{pf_g['delta_ci_95'][0]:+.4f}, {pf_g['delta_ci_95'][1]:+.4f}]",
            fontsize=8.2, fontweight="bold", color=PAL["vermilion"], bbox=dict(boxstyle="round,pad=0.2", fc="#FFF5EB", ec=PAL["vermilion"], lw=0.7))
    ax.text(0.605, 0.5, f"Paired $\\Delta$ = {pf_4['delta_pars_minus_opt']:+.4f}\n[{pf_4['delta_ci_95'][0]:+.4f}, {pf_4['delta_ci_95'][1]:+.4f}]",
            fontsize=8.2, fontweight="bold", color=PAL["blue"], bbox=dict(boxstyle="round,pad=0.2", fc="#EBF4FF", ec=PAL["blue"], lw=0.7))
    ax.set_yticks(y_p)
    ax.set_yticklabels(labels, fontsize=8.8)
    ax.set_xlim(0.59, 0.94)
    ax.set_xlabel("eICU Macro-F1 (10,000 Hospital-Cluster Bootstrap 95% CI)")
    ax.set_title("B. eICU Paired Parsimonious vs Optimal Trade-Off")

    # Panel C: eICU Confusion Matrix for #1 GMM K=2 (7 inputs / 7 assays)
    ax = axes[1, 0]
    cm_g = np.array(gmm_sum["eicu_external_parsimonious_single_pipe"]["confusion_matrix"])
    cm_pct = cm_g / cm_g.sum(axis=1, keepdims=True) * 100.0
    ax.imshow(cm_pct, cmap="Blues", vmin=0, vmax=100, aspect="auto")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm_g[i, j]}\n({cm_pct[i, j]:.1f}%)", ha="center", va="center",
                    fontsize=10.5, fontweight="bold", color="white" if cm_pct[i, j] > 55 else "#102A43")
    ax.set_xticks([0, 1])
    ax.set_xticklabels([f"Pred G1 (n={int(cm_g[:,0].sum())})", f"Pred G2 (n={int(cm_g[:,1].sum())})"])
    ax.set_yticks([0, 1])
    ax.set_yticklabels([f"Ref G1 (n={int(cm_g[0,:].sum())})", f"Ref G2 (n={int(cm_g[1,:].sum())})"])
    ax.set_title("C. eICU GMM 7-Lab Matrix (G2 Recall = 59.1%)")

    # Panel D: eICU Confusion Matrix for #2 Consensus K=4 (8 inputs / 8 assays)
    ax = axes[1, 1]
    cm_k4 = np.array(v41_nest["K4"]["eicu_external_parsimonious_single_pipe"]["confusion_matrix"])
    cm4_pct = cm_k4 / cm_k4.sum(axis=1, keepdims=True) * 100.0
    ax.imshow(cm4_pct, cmap="Blues", vmin=0, vmax=100, aspect="auto")
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{cm_k4[i, j]}\n({cm4_pct[i, j]:.1f}%)", ha="center", va="center",
                    fontsize=8.4, fontweight="bold" if i == j else "normal", color="white" if cm4_pct[i, j] > 55 else "#102A43")
    ax.set_xticks(range(4))
    ax.set_xticklabels([f"Pred P{c+1}" for c in range(4)])
    ax.set_yticks(range(4))
    ax.set_yticklabels([f"Ref P{c+1}" for c in range(4)])
    ax.set_title("D. eICU Consensus K=4 8-Lab Matrix (Min Recall = 57.5%)")

    fig.tight_layout(h_pad=2.4, w_pad=2.2)
    save_fig(fig, "Figure_4_Feature_Burden_and_External_Confusion")


def make_figure5(pred_e_g, gmm_sum, ext):
    """Figure 5 (2x2 High-Density Print-Readable): eICU ROC, Recalibration, DCA & CatBoost SHAP Beeswarm."""
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 9.0))
    e24 = pred_e_g["cs_dx_by_24h"].values == 1

    # Panel A: eICU External ROC (Full Base + <=24h Subgroup)
    ax = axes[0, 0]
    for col, lbl, clr in [
        ("hosp_mortality", "In-hospital mortality (All, AUC=0.737)", PAL["blue"]),
        ("hosp_mortality_28d", "28-day in-hospital mortality (All, AUC=0.752)", PAL["vermilion"]),
    ]:
        fpr, tpr, _ = roc_curve(pred_e_g[col], pred_e_g[f"{col}_full_base"])
        ax.plot(fpr, tpr, color=clr, lw=2.2, label=lbl)
        fpr2, tpr2, _ = roc_curve(pred_e_g.loc[e24, col], pred_e_g.loc[e24, f"{col}_full_base"])
        auc2 = roc_auc_score(pred_e_g.loc[e24, col], pred_e_g.loc[e24, f"{col}_full_base"])
        sn = "In-hosp" if col == "hosp_mortality" else "28-day in-hosp"
        ax.plot(fpr2, tpr2, color=clr, ls="--", lw=1.7, alpha=0.88, label=f"{sn} ($\\leq$24h dx, n=986; AUC={auc2:.3f})")
    ax.plot([0, 1], [0, 1], ":", color=PAL["mid_gray"], lw=1.0)
    ax.set_xlabel("1 - Specificity (False Positive Rate)")
    ax.set_ylabel("Sensitivity (True Positive Rate)")
    ax.set_title("A. eICU External ROC (Full Real-Time Base)")
    ax.legend(loc="lower right", fontsize=8.0)

    # Panel B: Original Locked vs Hospital-Grouped 5-Fold Fair Recalibration (Decile Points)
    ax = axes[0, 1]
    y = pred_e_g["hosp_mortality"].values
    p_orig = pred_e_g["hosp_mortality_full_base"].values
    sites = pred_e_g["site_id"].astype(str).values
    lp = logit(np.clip(p_orig, 1e-5, 1 - 1e-5))
    p_rec = np.zeros_like(p_orig)
    for tr, va in GroupKFold(n_splits=5).split(p_orig.reshape(-1, 1), y, sites):
        res = sm.GLM(y[tr], sm.add_constant(lp[tr]), family=sm.families.Binomial()).fit()
        p_rec[va] = expit(res.params[0] + res.params[1] * lp[va])
    pt_o, pp_o = calibration_curve(y, p_orig, n_bins=10, strategy="quantile")
    pt_r, pp_r = calibration_curve(y, p_rec, n_bins=10, strategy="quantile")
    c_orig = gmm_sum["outcomes"]["hosp_mortality"]["eicu_external"]["full_base"]
    c_rec = gmm_sum["outcomes"]["hosp_mortality"]["eicu_external"]["full_base_recal_gkf"]
    ax.plot([0, 1], [0, 1], "--", color=PAL["mid_gray"], lw=1.1, label="Ideal Calibration")
    ax.plot(pp_o, pt_o, "o-", color=PAL["vermilion"], lw=2.0, ms=6, label=f"Locked Original (CITL={c_orig['citl']:.3f}, Slope={c_orig['cal_slope']:.2f})")
    ax.plot(pp_r, pt_r, "s-", color=PAL["teal"], lw=2.0, ms=6, label=f"5-Fold Hospital Recal. (CITL={c_rec['citl']:.3f}, Slope={c_rec['cal_slope']:.2f})")
    ax.set_xlabel("Predicted In-Hospital Mortality (Decile Means)")
    ax.set_ylabel("Observed Mortality Proportion")
    ax.set_xlim(0, 0.85)
    ax.set_ylim(0, 0.85)
    ax.set_title("B. eICU Calibration & Fair Recalibration")
    ax.legend(loc="upper left", fontsize=8.0)

    # Panel C: Decision Curve Analysis (DCA Net Benefit)
    ax = axes[1, 0]
    dca = ext["dca_and_thresholds_eicu_p1"]["dca_curves"]
    thr = dca["thresholds"]
    ax.plot(thr, dca["treat_all"], "--", color=PAL["slate"], lw=1.4, label="Treat All")
    ax.axhline(0.0, color=PAL["mid_gray"], ls=":", lw=1.2, label="Treat None")
    ax.plot(thr, dca["recal_full"], "-", color=PAL["teal"], lw=2.2, label="Full Real-Time Base (Recalibrated)")
    ax.plot(thr, dca["orig_full"], "-.", color=PAL["blue"], lw=1.8, label="Full Real-Time Base (Original)")
    ax.plot(thr, dca["tier2_base"], ":", color=PAL["orange"], lw=2.0, label="Tier 2 Restricted Base (15 vars)")
    ax.set_xlabel("Mortality Risk Threshold Probability ($p_t$, grid 0.05–0.69)")
    ax.set_ylabel("Net Benefit")
    ax.set_xlim(0.05, 0.69)
    ax.set_ylim(-0.03, 0.30)
    ax.text(0.07, -0.024, "Treat All truncated below -0.03 (reaches -1.22 at $p_t$=0.69)", fontsize=7.4, style="italic", color=PAL["slate"],
            bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.92), zorder=5)
    ax.set_title("C. eICU Decision Curve Analysis (In-Hospital Mortality)")
    ax.legend(loc="upper right", fontsize=8.0)

    # Panel D: CatBoost Global SHAP Beeswarm (Top-12 Features, Log-Odds Scale on eICU)
    ax = axes[1, 1]
    npz = np.load(V42_ROOT / "v4_2_eicu_fullbase_shap.npz", allow_pickle=True)
    sv = npz["shap_values"]
    X_imp = npz["X_imp"]
    fnames = list(npz["features"])
    mean_abs = np.mean(np.abs(sv), axis=0)
    top12 = np.argsort(-mean_abs)[:12][::-1]
    rng = np.random.default_rng(42)
    sample_idx = rng.choice(sv.shape[0], size=min(450, sv.shape[0]), replace=False)
    for row_i, fi in enumerate(top12):
        vals_s = sv[sample_idx, fi]
        x_raw = X_imp[sample_idx, fi]
        lo_p, hi_p = np.percentile(x_raw, [5, 95])
        x_norm = np.clip((x_raw - lo_p) / max(hi_p - lo_p, 1e-6), 0, 1)
        jitter = rng.uniform(-0.24, 0.24, size=len(sample_idx))
        sc = ax.scatter(vals_s, row_i + jitter, c=x_norm, cmap="coolwarm", s=8, alpha=0.65, edgecolors="none")
    ax.axvline(0.0, color=PAL["slate"], ls="--", lw=0.9)
    ax.set_yticks(range(12))
    ax.set_yticklabels([CLINICAL_NAMES.get(fnames[i], fnames[i]) for i in top12], fontsize=8.5)
    ax.set_xlabel("SHAP Value (Log-Odds; Ranked n=1,395, Plot n=450)")
    ax.set_title("D. Locked Full-Base CatBoost SHAP (Top 12/34)")
    cb = fig.colorbar(sc, ax=ax, fraction=0.04, pad=0.02)
    cb.set_ticks([0, 1])
    cb.set_ticklabels(["Low", "High"])
    cb.set_label("Feature Value", fontsize=8.2)

    fig.tight_layout(h_pad=2.4, w_pad=2.2)
    save_fig(fig, "Figure_5_Prognostic_Discrimination_and_Calibration")


def make_figure6(gmm_sum, v41_prog):
    """Figure 6: Paired Prognostic Incremental Value Forest Plot (Exact Inputs/Assays Labels)."""
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.2), sharey=True)
    for ax_i, (out_col, out_title) in enumerate([
        ("hosp_mortality", "A. Primary 1: In-Hospital Mortality (eICU)"),
        ("hosp_mortality_28d", "B. Primary 2: 28-Day In-Hospital Mortality (eICU)"),
    ]):
        ax = axes[ax_i]
        rows = [
            ("GMM K=2 (#1): Full + GMM Posterior", gmm_sum["outcomes"][out_col]["paired_ablations"]["A_full_plus_gmm_eicu"], PAL["vermilion"]),
            ("GMM K=2 (#1): Tier 2 + 7-Input/7-Assay Prob.", gmm_sum["outcomes"][out_col]["paired_ablations"]["B_tier2_plus_pars_gmm_eicu"], PAL["vermilion"]),
            ("Consensus K=4 (#2): Full + Centroid Prob.", v41_prog["K4"]["outcomes"][out_col]["paired_ablations"]["A_full_plus_pheno_eicu"], PAL["blue"]),
            ("Consensus K=4 (#2): Tier 2 + 8-Input/8-Assay Prob.", v41_prog["K4"]["outcomes"][out_col]["paired_ablations"]["B_tier2_plus_pars_pheno_eicu"], PAL["blue"]),
            ("Consensus K=2 (Ctrl): Full + Centroid Prob.", v41_prog["K2"]["outcomes"][out_col]["paired_ablations"]["A_full_plus_pheno_eicu"], PAL["slate"]),
            ("Consensus K=2 (Ctrl): Tier 2 + 6-Input/7-Assay Prob.", v41_prog["K2"]["outcomes"][out_col]["paired_ablations"]["B_tier2_plus_pars_pheno_eicu"], PAL["slate"]),
            ("Shared Ablation C: Tier 2 Base minus Full Base", gmm_sum["outcomes"][out_col]["paired_ablations"]["C_remove_vitals_dynamics_eicu"], PAL["navy"]),
        ]
        y_pos = np.arange(len(rows))[::-1]
        ax.axvline(0.0, color="#334E68", ls="--", lw=1.1)
        ax.axhline(0.5, color=PAL["mid_gray"], ls=":", lw=0.9)
        for yp, (lbl, d, clr) in zip(y_pos, rows):
            est = d["delta_auroc"]
            lo, hi = d["hospital_cluster_ci_95"]
            ax.errorbar(est, yp, xerr=[[est - lo], [hi - est]], fmt="o", color=clr, ecolor=clr, elinewidth=2.2, capsize=4.5, ms=7.0)
            ax.text(0.018, yp, f"{est:+.4f} [{lo:+.4f}, {hi:+.4f}]", va="center", ha="left", fontsize=8.4,
                    fontweight="bold" if yp == 0 else "normal", color=PAL["navy"])
        ax.set_yticks(y_pos)
        if ax_i == 0:
            ax.set_yticklabels([r[0] for r in rows], fontsize=9.0)
        ax.set_xlim(-0.068, 0.068)
        ax.set_xlabel("$\\Delta$AUROC (Enhanced minus Base; 10,000 Hospital-Cluster CI)")
        ax.set_title(out_title)

    fig.tight_layout(w_pad=1.6)
    save_fig(fig, "Figure_6_Paired_Prognostic_Ablation_Forest")


def make_figure_s1(gmm_sum, v41_nest):
    """Figure S1: Complete Union Outer 5-Fold Feature Selection Stability (Explicit 0/5 Locked Features!)."""
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 5.2))
    for ax, title, freq_dict, locked_feats, clr in [
        (axes[0], "A. #1 GMM K=2 Parsimonious (7 Inputs / 7 Assays)", gmm_sum["outer_5fold_feature_freq_parsimonious"], set(gmm_sum["full_dev_parsimonious"]["features"].split(",")), PAL["vermilion"]),
        (axes[1], "B. #2 Consensus K=4 Parsimonious (8 Inputs / 8 Assays)", v41_nest["K4"]["outer_5fold_feature_freq_parsimonious"], set(v41_nest["K4"]["full_dev_parsimonious"]["features"].split(",")), PAL["blue"]),
    ]:
        # UNION of locked features and outer-fold selected features -> ZERO omitted 0/5 locked features!
        all_keys = sorted(set(freq_dict.keys()) | locked_feats)
        items = sorted([(k, int(freq_dict.get(k, 0))) for k in all_keys], key=lambda kv: (kv[1], kv[0] in locked_feats, kv[0]))
        labels = [CLINICAL_NAMES.get(k, k) + (" [Locked]" if k in locked_feats else "") for k, _ in items]
        vals = [v for _, v in items]
        bars = ax.barh(labels, vals, color=[clr if k in locked_feats else PAL["mid_gray"] for k, _ in items], alpha=0.88)
        for b, (k, v) in zip(bars, items):
            txt = f"{v}/5" + (" (Locked)" if (v == 0 and k in locked_feats) else "")
            ax.text(v + 0.1, b.get_y() + b.get_height() / 2, txt, va="center", fontsize=8.2,
                    fontweight="bold" if (v == 0 and k in locked_feats) else "normal", color=PAL["navy"])
        ax.set_xlim(0, 6.0)
        ax.set_xticks([0, 1, 2, 3, 4, 5])
        ax.set_xlabel("Outer Training Folds Selected (out of 5)")
        ax.set_title(title)
        ax.text(0.98, 0.04, "Colored + [Locked] = In Full-Dev Panel\nExact panel reprod.: 0/5 folds",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=7.9, color=PAL["slate"])

    fig.tight_layout(w_pad=2.4)
    save_fig(fig, "Figure_S1_Outer_Fold_Feature_Stability")


def make_figure_s2(pred_m_g, pred_m_k2, pred_e_g):
    """Figure S2: GMM K=2 vs Consensus K=2 Cross-Tab & eICU Subgroup Performance."""
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.6))
    ax = axes[0]
    ct = pd.crosstab(pred_m_g["full_dev_gmm_label"], pred_m_k2["full_dev_phenotype"]).values
    ax.imshow(ct, cmap="Purples", aspect="auto")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{ct[i, j]}\n({100.0 * ct[i, j] / ct.sum():.1f}%)", ha="center", va="center",
                    fontsize=10.5, fontweight="bold", color="white" if ct[i, j] > 0.65 * ct.max() else "#102A43")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Consensus K=2: P1", "Consensus K=2: P2"])
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["GMM K=2: G1", "GMM K=2: G2"])
    ax.set_title("A. MIMIC-IV GMM vs Consensus K=2\n(% of Total n=1,682; ARI=0.1912)")

    ax = axes[1]
    y_true = pred_e_g["gmm_projected_label"].values
    y_pred = pred_e_g["phenotype_pars"].values
    max_p = pred_e_g[["gmm_projected_post_g1", "gmm_projected_post_g2"]].values.max(axis=1)
    e24 = pred_e_g["cs_dx_by_24h"].values == 1
    strata = [
        ("All eICU\n(n=1,395)", np.ones(len(y_true), dtype=bool), PAL["navy"]),
        ("Post. $\\geq$0.80\n(n=1,243)", max_p >= 0.80, PAL["teal"]),
        ("Post. <0.80\n(n=152)", max_p < 0.80, PAL["vermilion"]),
        ("CS dx $\\leq$24h\n(n=986)", e24, PAL["blue"]),
        ("No dx $\\leq$24h\n(n=409)", ~e24, PAL["orange"]),
    ]
    f1s = [float(f1_score(y_true[m], y_pred[m], average="macro")) for _, m, _ in strata]
    bars = ax.bar([s[0] for s in strata], f1s, color=[s[2] for s in strata], alpha=0.88, width=0.58)
    for b, v in zip(bars, f1s):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=PAL["navy"])
    ax.set_ylim(0, 0.92)
    ax.set_ylabel("eICU 7-Lab Macro-F1")
    ax.set_title("B. eICU GMM 7-Lab Subgroups (Overlapping Schemes)")

    fig.tight_layout(w_pad=2.2)
    save_fig(fig, "Figure_S2_GMM_vs_Consensus_and_Uncertainty_Subgroups")


def make_figure_s3(pred_e_g, pred_n_g):
    """Figure S3: eICU Precision-Recall Curves (ylim 0..1 with Prevalence Baselines) & NWICU Tier 2 ROC."""
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.6))
    ax = axes[0]
    for col, lbl, clr in [
        ("hosp_mortality", "In-hospital mortality", PAL["blue"]),
        ("hosp_mortality_28d", "28-day in-hospital mortality", PAL["vermilion"]),
        ("prolonged_icu_7d", "Prolonged ICU $\\geq$7d (Secondary)", PAL["teal"]),
    ]:
        prec, rec, _ = precision_recall_curve(pred_e_g[col], pred_e_g[f"{col}_full_base"])
        ap = average_precision_score(pred_e_g[col], pred_e_g[f"{col}_full_base"])
        prev = float(pred_e_g[col].mean())
        ax.plot(rec, prec, color=clr, lw=2.0, label=f"{lbl} (AP={ap:.3f}, prev={prev:.2f})")
        ax.axhline(prev, color=clr, ls=":", lw=0.9, alpha=0.65)
    ax.set_xlabel("Recall (Sensitivity)")
    ax.set_ylabel("Precision (PPV)")
    ax.set_ylim(0.0, 1.03)
    ax.set_title("A. eICU Precision-Recall Curves (Full Base)")
    ax.legend(loc="upper right", fontsize=8.0)

    ax = axes[1]
    for col, lbl, clr in [
        ("hosp_mortality", "In-hosp", PAL["blue"]),
        ("hosp_mortality_28d", "28-d in-hosp", PAL["vermilion"]),
        ("prolonged_icu_7d", "ICU $\\geq$7d", PAL["teal"]),
    ]:
        fpr_b, tpr_b, _ = roc_curve(pred_n_g[col], pred_n_g[f"{col}_tier2_base"])
        fpr_e, tpr_e, _ = roc_curve(pred_n_g[col], pred_n_g[f"{col}_tier2_enh"])
        auc_b = roc_auc_score(pred_n_g[col], pred_n_g[f"{col}_tier2_base"])
        auc_e = roc_auc_score(pred_n_g[col], pred_n_g[f"{col}_tier2_enh"])
        ax.plot(fpr_b, tpr_b, color=clr, lw=2.0, ls="-", label=f"{lbl} Base ({auc_b:.3f})")
        ax.plot(fpr_e, tpr_e, color=clr, lw=1.6, ls="--", alpha=0.85, label=f"{lbl} +7-Assay ({auc_e:.3f})")
    ax.plot([0, 1], [0, 1], ":", color=PAL["mid_gray"], lw=1.0)
    ax.set_xlabel("1 - Specificity")
    ax.set_ylabel("Sensitivity")
    ax.set_title("B. NWICU Tier 2 Base (Solid) vs +7-Assay (Dashed)")
    ax.legend(loc="lower right", fontsize=7.3, ncol=1)

    fig.tight_layout(w_pad=2.2)
    save_fig(fig, "Figure_S3_Precision_Recall_and_NWICU_ROC")


def make_figure_s4(ext):
    """Figure S4: #2 Consensus K=4 Aalen-Johansen Competing-Risk 28-Day Mortality CIF (MIMIC-IV & eICU)."""
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.7), sharey=True)
    days = np.arange(1, 29)
    p_clrs = [PAL["sky"], PAL["teal"], PAL["orange"], PAL["vermilion"]]
    for ax, cohort, title in [
        (axes[0], "MIMIC-IV", "A. MIMIC-IV Consensus K=4 (Competing-Risk CIF)"),
        (axes[1], "eICU", "B. eICU Projected Consensus K=4 (Competing-Risk CIF)"),
    ]:
        cr = ext["competing_risk_cif_and_cox_28d"]["Consensus_K4"][cohort]
        cox = cr["cause_specific_cox_overall"]
        for idx_c, pk in enumerate(["P1", "P2", "P3", "P4"]):
            c_obj = cr["curves"][pk]
            hr_txt = " (Ref)" if idx_c == 0 else f" (csHR {cox[f'{pk}_vs_P1']['hr']:.2f})"
            ax.step(days, c_obj["cif_days_1_to_28"], where="post", color=p_clrs[idx_c], lw=2.1,
                    label=f"{pk} (n={c_obj['n']}, CIF {c_obj['aj_cif_day28_pct']:.1f}%){hr_txt}")
            lo_arr = np.array([np.nan if v is None else v for v in c_obj["cif_ci_lo_1_to_28"]], dtype=float)
            hi_arr = np.array([np.nan if v is None else v for v in c_obj["cif_ci_hi_1_to_28"]], dtype=float)
            valid_m = np.isfinite(lo_arr) & np.isfinite(hi_arr)
            if valid_m.any():
                ax.fill_between(days[valid_m], lo_arr[valid_m], hi_arr[valid_m], step="post", color=p_clrs[idx_c], alpha=0.08)
        ax.text(0.98, 0.05, "Competing event: alive discharge <Day 28\n4-group cause-specific log-rank p < 0.0001", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=7.9, color=PAL["navy"], bbox=dict(boxstyle="round,pad=0.22", fc="#F4F7FA", ec="#CBD5E1"))
        ax.set_xlabel("Days from ICU Admission ($T_{24}$ Landmark to Day 28)")
        ax.set_xlim(1, 28)
        ax.set_ylim(0.0, 0.62)
        ax.set_title(title)
        ax.legend(loc="upper left", fontsize=7.6, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")
    axes[0].set_ylabel("Cumulative Incidence of In-Hospital Death (95% CI)")
    fig.tight_layout(w_pad=1.8)
    save_fig(fig, "Figure_S4_Consensus_K4_28Day_Survival")


def make_figure_s5(ext):
    """Figure S5: Early Organ-Support Associations by GMM K=2 (eICU) & eICU Subgroup Predictive Performance."""
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.0))

    # Panel A: Early Organ-Support Records Stratified by GMM K=2 (Association with In-Hospital Mortality)
    ax = axes[0]
    sup_e = ext["early_support_associations_gmm_k2"]["eICU"]
    y_pos = []
    labels = []
    cur_y = 5.5
    for item in sup_e:
        for gk, clr, dy in [("G1", PAL["blue"], 0.22), ("G2", PAL["vermilion"], -0.22)]:
            obj = item[gk]
            if obj["aor"] is not None:
                ax.errorbar(obj["aor"], cur_y + dy, xerr=[[obj["aor"] - obj["ci_95"][0]], [obj["ci_95"][1] - obj["aor"]]],
                            fmt="o", color=clr, ecolor=clr, elinewidth=2.0, capsize=4, ms=6.5,
                            label=f"eICU {gk}" if cur_y == 5.5 else None)
        ax.text(6.35, cur_y, f"$P_{{int}}$ = {item['p_interaction']:.3f}", va="center", ha="left", fontsize=8.3, color=PAL["navy"])
        y_pos.append(cur_y)
        lbl_clean = item["intervention"].replace(" Record", "").replace(">=", "$\\geq$").replace("Vasoactive/Inotrope Agents Recorded", "Vasoactive/Inotropes")
        lbl_clean = lbl_clean.replace("Agentsed", "Agents")
        labels.append(lbl_clean)
        cur_y -= 2.0
    ax.axvline(1.0, color=PAL["slate"], ls="--", lw=1.0)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8.4)
    ax.set_xlim(0.3, 8.3)
    ax.set_xlabel("Adjusted OR for In-Hospital Mortality (95% CI, Descriptive)")
    ax.set_title("A. Early Support Records & Mortality by GMM K=2 (eICU)", pad=24)
    ax.legend(ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.01), fontsize=8.4, frameon=False)

    # Panel B: eICU Subgroup Predictive Performance (with 5,000 hospital-cluster 95% CIs!)
    ax = axes[1]
    subp = ext["subgroup_performance_eicu_p1"]
    f_lbls = [f"{r['subgroup']} (n={r['n']})".replace(">=", "$\\geq$").replace("<=", "$\\leq$") for r in subp][::-1]
    f_aucs = [r["auroc"] for r in subp][::-1]
    f_cis = [r["auroc_hosp_ci_95"] for r in subp][::-1]
    y_b = np.arange(len(f_lbls))
    ax.axvline(subp[0]["auroc"], color=PAL["vermilion"], ls="--", lw=1.1, zorder=1)
    for yb, v, ci, l in zip(y_b, f_aucs, f_cis, f_lbls):
        clr = PAL["navy"] if "Overall" in l else PAL["teal"]
        ax.errorbar(v, yb, xerr=[[v - ci[0]], [ci[1] - v]], fmt="o", color=clr, ecolor=clr, elinewidth=2.0, capsize=4, ms=6.2, zorder=3)
        ax.text(ci[1] + 0.008, yb, f"{v:.3f} [{ci[0]:.3f}–{ci[1]:.3f}]", va="center", fontsize=7.6, color=PAL["navy"],
                bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.96), zorder=6)
    ax.set_yticks(y_b)
    ax.set_yticklabels(f_lbls, fontsize=8.2)
    ax.set_xlim(0.50, 0.96)
    ax.set_xlabel("eICU Full-Base AUROC (5,000 Hospital-Cluster 95% CI)")
    ax.set_title("B. eICU Subgroup Predictive Performance")

    fig.tight_layout(w_pad=2.2)
    save_fig(fig, "Figure_S5_Exploratory_HTE_and_Subgroup_Fairness")


def main() -> None:
    print("Rebuilding Audit-Clean Pro G3 Figure Suite (6 Main + 5 Supplementary Figures)...", flush=True)
    df_m = pd.read_parquet(V31_DATA / "mimiciv_v31_primary.parquet")
    df_e = pd.read_parquet(V31_DATA / "eicu_v31_primary.parquet")
    df_n = pd.read_parquet(V31_DATA / "nwicu_v31_primary.parquet")

    bench_df = pd.read_csv(V42_ROOT / "clustering" / "v4_2_20candidate_full_pipeline_benchmark.csv")
    gmm_grid = pd.read_csv(V42_ROOT / "nested_cv" / "v4_2_GMM_K2_full_dev_inner_grid.csv")
    k4_grid = pd.read_csv(V41_ROOT / "nested_cv" / "v4_1_K4_full_dev_inner_grid.csv")
    gmm_sum = json.loads((V42_ROOT / "prognostics" / "v4_2_GMM_K2_complete_summary.json").read_text(encoding="utf-8"))
    v41_nest = json.loads((V41_ROOT / "nested_cv" / "v4_1_nested_summary.json").read_text(encoding="utf-8"))
    v41_prog = json.loads((V41_ROOT / "prognostics" / "v4_1_prognostic_ablations.json").read_text(encoding="utf-8"))
    ext = json.loads((V42_ROOT / "v4_2_clinical_extensions.json").read_text(encoding="utf-8"))

    pred_m_g = pd.read_parquet(V42_ROOT / "predictions" / "v4_2_GMM_K2_predictions_mimiciv.parquet")
    pred_e_g = pd.read_parquet(V42_ROOT / "predictions" / "v4_2_GMM_K2_predictions_eicu.parquet")
    pred_n_g = pd.read_parquet(V42_ROOT / "predictions" / "v4_2_GMM_K2_predictions_nwicu.parquet")
    pred_m_k4 = pd.read_parquet(V41_ROOT / "predictions" / "v4_1_K4_predictions_mimiciv.parquet")
    pred_m_k2 = pd.read_parquet(V41_ROOT / "predictions" / "v4_1_K2_predictions_mimiciv.parquet")

    make_figure1(df_m, df_e, df_n)
    make_figure2(bench_df)
    make_figure3(df_m, df_e, pred_m_g, pred_e_g, pred_m_k4, gmm_sum, ext)
    make_figure4(gmm_grid, k4_grid, gmm_sum, v41_nest, ext)
    make_figure5(pred_e_g, gmm_sum, ext)
    make_figure6(gmm_sum, v41_prog)
    make_figure_s1(gmm_sum, v41_nest)
    make_figure_s2(pred_m_g, pred_m_k2, pred_e_g)
    make_figure_s3(pred_e_g, pred_n_g)
    make_figure_s4(ext)
    make_figure_s5(ext)
    print("All 11 audit-clean V4.2 G3 figures (6 Main + 5 Supp) generated cleanly!", flush=True)


if __name__ == "__main__":
    main()
