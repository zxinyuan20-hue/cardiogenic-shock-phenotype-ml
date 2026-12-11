"""
v4_2_14_presubmission_ABCD_analyses.py
Executes the approved pre-submission optimization analyses (A, B, C, D) strictly
on frozen V4.2 / V4.1 predictions and V3.1 adjudicated datasets (ZERO mutation of
frozen V4.2 models, K selection, or locked feature panels):

  - Analysis A: eICU cs_dx_by_24h timing stratification (n=986 diagnosed by T24 vs
    n=409 no CS diagnosis recorded before T24 landmark), with shared 10,000-draw
    hospital-cluster bootstrap within-stratum and between-stratum difference 95% CIs.
  - Analysis B: Paired 4-metric probability scoring (ΔAUROC, ΔAP, ΔBrier, ΔLog-Loss)
    using the exact same 10,000 hospital-cluster draws (seed=20261210) across all
    3 phenotyping systems (GMM K=2, Consensus K=4, Consensus K=2) and shared Ablation C.
  - Analysis C: Continuous severity gradient PCA (fit on MIMIC-IV 22-var preprocessed
    matrix, projected to eICU) + two pre-registered single-factor deletions
    (drop bilirubin_max; drop aniongap_std).
  - Analysis D: 7-assay GMM G2 misclassification decomposition (prevalence shift,
    Recall vs PPV with 10,000 hospital-cluster 95% CIs, decile reliability table).

Output:
  outputs/v4_2_closure/v4_2_presubmission_ABCD.json
"""
from __future__ import annotations

import json
import os
import sys
import warnings
from datetime import datetime
from pathlib import Path

os.environ["LOKY_MAX_CPU_COUNT"] = "4"
warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import joblib
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    roc_auc_score,
)
from sklearn.mixture import GaussianMixture

from v4_2_core import V42Prep22, fast_weighted_auroc

V41Prep22 = V42Prep22

PROJECT_ROOT = SCRIPTS_DIR.parent
V31_DATA = PROJECT_ROOT / "outputs" / "v3_1_final" / "data"
V41_PRED = PROJECT_ROOT / "outputs" / "v4_1_strict" / "predictions"
V42_ROOT = PROJECT_ROOT / "outputs" / "v4_2_closure"
V42_PRED = V42_ROOT / "predictions"
V42_MOD = V42_ROOT / "models"
OUT_JSON = V42_ROOT / "v4_2_presubmission_ABCD.json"


def det_aj_day28_cif(df: pd.DataFrame) -> float:
    """Exact deterministic tied-time Aalen-Johansen Day-28 in-hospital mortality CIF."""
    t_arr = np.clip(df["hosp_survival_days_28d"].astype(float).values, 1.0, 28.0)
    ev_death = df["hosp_mortality_28d"].astype(int).values
    e_arr = np.where(ev_death == 1, 1, np.where(t_arr < 28.0, 2, 0))
    uniq_t = np.sort(np.unique(t_arr[e_arr > 0]))
    s_prev = 1.0
    cif_cur = 0.0
    for tj in uniq_t:
        n_risk = float(np.sum(t_arr >= tj))
        d1 = float(np.sum((t_arr == tj) & (e_arr == 1)))
        d_all = float(np.sum((t_arr == tj) & (e_arr > 0)))
        if n_risk <= 0:
            continue
        cif_cur += s_prev * (d1 / n_risk)
        s_prev *= (1.0 - d_all / n_risk)
    return float(cif_cur)


def fast_weighted_ap(y: np.ndarray, p: np.ndarray, w: np.ndarray) -> float:
    """Exact weighted Average Precision matching sklearn.metrics.average_precision_score."""
    order = np.argsort(-p, kind="mergesort")
    ps = p[order]
    ys = y[order]
    ws = w[order]
    pos_w = ws * ys
    tot_pos = float(pos_w.sum())
    if tot_pos <= 0.0:
        return float("nan")
    # Group exact ties in p (descending)
    uniq_idx = np.flatnonzero(np.concatenate(([True], ps[1:] != ps[:-1], [True])))
    grp_pos = np.add.reduceat(pos_w, uniq_idx[:-1])
    grp_all = np.add.reduceat(ws, uniq_idx[:-1])
    cum_pos = np.cumsum(grp_pos)
    cum_all = np.cumsum(grp_all)
    # Only thresholds with cum_all > 0 contribute; recall increment is grp_pos / tot_pos
    valid = cum_all > 0.0
    prec = np.where(valid, cum_pos / np.where(valid, cum_all, 1.0), 0.0)
    return float(np.sum((grp_pos / tot_pos) * prec))


def weighted_brier(y: np.ndarray, p: np.ndarray, w: np.ndarray) -> float:
    sw = float(w.sum())
    if sw <= 0.0:
        return float("nan")
    return float(np.sum(w * (y - p) ** 2) / sw)


def weighted_logloss(y: np.ndarray, p: np.ndarray, w: np.ndarray, eps: float = 1e-5) -> float:
    sw = float(w.sum())
    if sw <= 0.0:
        return float("nan")
    pc = np.clip(p, eps, 1.0 - eps)
    return float(-np.sum(w * (y * np.log(pc) + (1.0 - y) * np.log(1.0 - pc))) / sw)


def ci95_summary(arr: np.ndarray) -> tuple[list[float], int, int]:
    fin = arr[np.isfinite(arr)]
    n_valid = int(len(fin))
    n_invalid = int(len(arr) - n_valid)
    if n_valid == 0:
        return [float("nan"), float("nan")], 0, n_invalid
    return [round(float(np.percentile(fin, 2.5)), 4), round(float(np.percentile(fin, 97.5)), 4)], n_valid, n_invalid


def make_shared_hospital_weights(sites: np.ndarray, n_boot: int = 10000, seed: int = 20261210) -> tuple[np.ndarray, np.ndarray]:
    """Generate identical 10,000 hospital-cluster draw weight matrix (n_boot x n_h) matching v4_2_core."""
    uniq = np.sort(np.unique(sites))
    n_h = len(uniq)
    site_idx = np.searchsorted(uniq, sites)
    rng = np.random.default_rng(seed)
    hc_mat = np.empty((n_boot, n_h), dtype=np.float64)
    for b in range(n_boot):
        draws = rng.integers(0, n_h, size=n_h)
        hc_mat[b] = np.bincount(draws, minlength=n_h)
    return site_idx, hc_mat


def order_2_unsupervised_safe(means: np.ndarray, features: list[str]) -> np.ndarray:
    """Unsupervised physiological severity ordering compatible with single-factor deletions."""
    ix = {f: i for i, f in enumerate(features)}
    sev = np.zeros(means.shape[0], dtype=float)
    if "bicarbonate_min" in ix:
        sev -= means[:, ix["bicarbonate_min"]]
    if "aniongap_std" in ix:
        sev += means[:, ix["aniongap_std"]]
    if "creatinine_max" in ix:
        sev += means[:, ix["creatinine_max"]]
    if "sbp_min" in ix:
        sev -= means[:, ix["sbp_min"]]
    if "spo2_min" in ix:
        sev -= means[:, ix["spo2_min"]]
    return np.argsort(sev)


def main() -> None:
    print("=== V4.2 Pre-Submission Analyses A, B, C, D ===")
    df_m = pd.read_parquet(V31_DATA / "mimiciv_v31_primary.parquet").reset_index(drop=True)
    df_e = pd.read_parquet(V31_DATA / "eicu_v31_primary.parquet").reset_index(drop=True)
    pm = pd.read_parquet(V42_PRED / "v4_2_GMM_K2_predictions_mimiciv.parquet").reset_index(drop=True)
    pe = pd.read_parquet(V42_PRED / "v4_2_GMM_K2_predictions_eicu.parquet").reset_index(drop=True)
    pk4 = pd.read_parquet(V41_PRED / "v4_1_K4_predictions_eicu.parquet").reset_index(drop=True)
    pk2 = pd.read_parquet(V41_PRED / "v4_1_K2_predictions_eicu.parquet").reset_index(drop=True)
    bundle = joblib.load(V42_MOD / "v4_2_GMM_K2_complete_bundle.joblib")

    # Strict 1:1 alignment assertions
    assert (df_m["patient_id"].values == pm["patient_id"].values).all(), "MIMIC patient_id mismatch!"
    assert (df_e["patient_id"].values == pe["patient_id"].values).all(), "eICU GMM patient_id mismatch!"
    assert (df_e["patient_id"].values == pk4["patient_id"].values).all(), "eICU K4 patient_id mismatch!"
    assert (df_e["patient_id"].values == pk2["patient_id"].values).all(), "eICU K2 patient_id mismatch!"
    assert (df_e["cs_dx_by_24h"].values == pe["cs_dx_by_24h"].values).all(), "cs_dx_by_24h mismatch!"

    # Verify fast_weighted_ap matches sklearn exactly
    y_test = pe["hosp_mortality"].values.astype(int)
    p_test = pe["hosp_mortality_full_base"].values.astype(float)
    w_ones = np.ones(len(y_test), dtype=float)
    assert abs(fast_weighted_ap(y_test, p_test, w_ones) - average_precision_score(y_test, p_test)) < 1e-12, "AP mismatch!"

    sites = pe["site_id"].values
    n_boot = 10000
    seed = 20261210
    site_idx, hc_mat = make_shared_hospital_weights(sites, n_boot=n_boot, seed=seed)
    n_h = hc_mat.shape[1]
    print(f"Shared hospital-cluster bootstrap prepared: {n_h} eICU hospitals, {n_boot} draws, seed={seed}")

    # =========================================================================
    # ANALYSIS B: Paired 4-Metric Probability Scoring (ΔAUROC, ΔAP, ΔBrier, ΔLogLoss)
    # =========================================================================
    print("\n--- Running Analysis B: 4-Metric Paired Probability Scoring ---")
    comparisons = [
        ("GMM_K2_Ablation_A_Full", pe, "full_base", "full_enh"),
        ("GMM_K2_Ablation_B_Tier2", pe, "tier2_base", "tier2_enh"),
        ("Consensus_K4_Ablation_A_Full", pk4, "full_base", "full_enh"),
        ("Consensus_K4_Ablation_B_Tier2", pk4, "tier2_base", "tier2_enh"),
        ("Consensus_K2_Ablation_A_Full", pk2, "full_base", "full_enh"),
        ("Consensus_K2_Ablation_B_Tier2", pk2, "tier2_base", "tier2_enh"),
        ("Shared_Ablation_C_Tier2_vs_Full", pe, "full_base", "tier2_base"),
    ]
    analysis_b: dict[str, dict] = {}
    for comp_name, df_p, col_base, col_enh in comparisons:
        analysis_b[comp_name] = {}
        for out_col in ["hosp_mortality", "hosp_mortality_28d"]:
            y = df_p[out_col].values.astype(int)
            pb = df_p[f"{out_col}_{col_base}"].values.astype(float)
            pe_arr = df_p[f"{out_col}_{col_enh}"].values.astype(float)

            # Point estimates
            auc_b, auc_e = float(roc_auc_score(y, pb)), float(roc_auc_score(y, pe_arr))
            ap_b, ap_e = float(average_precision_score(y, pb)), float(average_precision_score(y, pe_arr))
            br_b, br_e = float(brier_score_loss(y, pb)), float(brier_score_loss(y, pe_arr))
            ll_b = float(log_loss(y, np.clip(pb, 1e-5, 1.0 - 1e-5)))
            ll_e = float(log_loss(y, np.clip(pe_arr, 1e-5, 1.0 - 1e-5)))

            # Vectorized per-hospital sufficient stats for Brier and Log-Loss (exact!)
            sq_b = (y - pb) ** 2
            sq_e = (y - pe_arr) ** 2
            pbc = np.clip(pb, 1e-5, 1.0 - 1e-5)
            pec = np.clip(pe_arr, 1e-5, 1.0 - 1e-5)
            lli_b = -(y * np.log(pbc) + (1.0 - y) * np.log(1.0 - pbc))
            lli_e = -(y * np.log(pec) + (1.0 - y) * np.log(1.0 - pec))

            h_n = np.bincount(site_idx, minlength=n_h).astype(float)
            h_d_sq = np.bincount(site_idx, weights=(sq_e - sq_b), minlength=n_h)
            h_d_ll = np.bincount(site_idx, weights=(lli_e - lli_b), minlength=n_h)

            tot_n_b = hc_mat @ h_n
            d_br_boot = (hc_mat @ h_d_sq) / tot_n_b
            d_ll_boot = (hc_mat @ h_d_ll) / tot_n_b

            # Loop for AUROC & AP across exact same 10,000 hospital-cluster draws
            d_auc_boot = np.empty(n_boot, dtype=float)
            d_ap_boot = np.empty(n_boot, dtype=float)
            for b in range(n_boot):
                w = hc_mat[b, site_idx]
                d_auc_boot[b] = fast_weighted_auroc(y, pe_arr, w) - fast_weighted_auroc(y, pb, w)
                d_ap_boot[b] = fast_weighted_ap(y, pe_arr, w) - fast_weighted_ap(y, pb, w)

            ci_auc, nv_auc, _ = ci95_summary(d_auc_boot)
            ci_ap, nv_ap, _ = ci95_summary(d_ap_boot)
            ci_br, nv_br, _ = ci95_summary(d_br_boot)
            ci_ll, nv_ll, _ = ci95_summary(d_ll_boot)

            analysis_b[comp_name][out_col] = {
                "auroc": {"base": round(auc_b, 4), "enh": round(auc_e, 4), "delta": round(auc_e - auc_b, 4), "ci_95": ci_auc, "valid_draws": nv_auc},
                "ap": {"base": round(ap_b, 4), "enh": round(ap_e, 4), "delta": round(ap_e - ap_b, 4), "ci_95": ci_ap, "valid_draws": nv_ap},
                "brier": {"base": round(br_b, 4), "enh": round(br_e, 4), "delta": round(br_e - br_b, 4), "ci_95": ci_br, "valid_draws": nv_br},
                "log_loss": {"base": round(ll_b, 4), "enh": round(ll_e, 4), "delta": round(ll_e - ll_b, 4), "ci_95": ci_ll, "valid_draws": nv_ll},
            }

    # Verify exact reproduction of published GMM K=2 Ablation A ΔAUROC
    gmm_a_inhosp = analysis_b["GMM_K2_Ablation_A_Full"]["hosp_mortality"]["auroc"]
    gmm_a_28d = analysis_b["GMM_K2_Ablation_A_Full"]["hosp_mortality_28d"]["auroc"]
    print(f"Verified GMM K=2 Ablation A In-Hosp ΔAUROC: {gmm_a_inhosp['delta']:+.4f} {gmm_a_inhosp['ci_95']} (expected +0.0023 [-0.0050, +0.0104])")
    print(f"Verified GMM K=2 Ablation A 28-Day  ΔAUROC: {gmm_a_28d['delta']:+.4f} {gmm_a_28d['ci_95']} (expected +0.0061 [-0.0015, +0.0139])")
    assert gmm_a_inhosp["delta"] == 0.0023 and gmm_a_inhosp["ci_95"] == [-0.005, 0.0104], "In-hosp reproduction mismatch!"
    assert gmm_a_28d["delta"] == 0.0061 and gmm_a_28d["ci_95"] == [-0.0015, 0.0139], "28d reproduction mismatch!"

    # =========================================================================
    # ANALYSIS A: cs_dx_by_24h Timing Stratification in eICU (n=986 vs n=409)
    # =========================================================================
    print("\n--- Running Analysis A: cs_dx_by_24h Timing Stratification ---")
    dx_flag = pe["cs_dx_by_24h"].values.astype(int)
    y_ref = pe["gmm_projected_label"].values.astype(int)
    y_pars = pe["phenotype_pars"].values.astype(int)
    p_pars_g2 = pe["pars_prob_g2"].values.astype(float)
    y_ih = pe["hosp_mortality"].values.astype(int)
    y_28 = pe["hosp_mortality_28d"].values.astype(int)

    strata_defs = [
        ("diagnosed_by_T24", dx_flag == 1, "CS diagnosis recorded before T24 landmark"),
        ("no_dx_recorded_before_T24", dx_flag == 0, "No CS diagnosis recorded before T24 landmark"),
    ]
    analysis_a: dict[str, dict] = {"strata": {}, "between_stratum_diff_noDx_minus_dxByT24": {}}

    # Point estimates per stratum
    for key, mask, label in strata_defs:
        sub_df = df_e.loc[mask]
        sub_pe = pe.loc[mask]
        n_pat = int(mask.sum())
        n_hosp = int(sub_pe["site_id"].nunique())
        g1_m = sub_pe["gmm_projected_label"].values == 0
        g2_m = sub_pe["gmm_projected_label"].values == 1
        n_g1, n_g2 = int(g1_m.sum()), int(g2_m.sum())
        d_g1, d_g2 = int(sub_pe.loc[g1_m, "hosp_mortality"].sum()), int(sub_pe.loc[g2_m, "hosp_mortality"].sum())
        m_g1, m_g2 = 100.0 * d_g1 / n_g1, 100.0 * d_g2 / n_g2

        cif_g1 = 100.0 * det_aj_day28_cif(sub_df.loc[g1_m])
        cif_g2 = 100.0 * det_aj_day28_cif(sub_df.loc[g2_m])

        cm = confusion_matrix(sub_pe["gmm_projected_label"], sub_pe["phenotype_pars"], labels=[0, 1])
        tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])
        g2_rec = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
        g2_ppv = tp / (tp + fp) if (tp + fp) > 0 else float("nan")
        g1_rec = tn / (tn + fp) if (tn + fp) > 0 else float("nan")
        g1_ppv = tn / (tn + fn) if (tn + fn) > 0 else float("nan")
        mf1 = float(f1_score(sub_pe["gmm_projected_label"], sub_pe["phenotype_pars"], average="macro"))
        mauc = float(roc_auc_score(sub_pe["gmm_projected_label"], sub_pe["pars_prob_g2"]))

        prog = {}
        for out_col in ["hosp_mortality", "hosp_mortality_28d"]:
            ys = sub_pe[out_col].values.astype(int)
            prog[out_col] = {
                "ablation_A_delta_auroc": round(float(roc_auc_score(ys, sub_pe[f"{out_col}_full_enh"]) - roc_auc_score(ys, sub_pe[f"{out_col}_full_base"])), 4),
                "ablation_B_delta_auroc": round(float(roc_auc_score(ys, sub_pe[f"{out_col}_tier2_enh"]) - roc_auc_score(ys, sub_pe[f"{out_col}_tier2_base"])), 4),
                "full_base_auroc": round(float(roc_auc_score(ys, sub_pe[f"{out_col}_full_base"])), 4),
                "full_enh_auroc": round(float(roc_auc_score(ys, sub_pe[f"{out_col}_full_enh"])), 4),
            }

        analysis_a["strata"][key] = {
            "label": label,
            "n_patients": n_pat,
            "n_hospitals": n_hosp,
            "g1_n": n_g1,
            "g2_n": n_g2,
            "g2_pct": round(100.0 * n_g2 / n_pat, 1),
            "in_hosp_deaths_g1": d_g1,
            "in_hosp_deaths_g2": d_g2,
            "in_hosp_mort_g1_pct": round(m_g1, 1),
            "in_hosp_mort_g2_pct": round(m_g2, 1),
            "in_hosp_diff_pp": round(m_g2 - m_g1, 1),
            "day28_aj_cif_g1_pct": round(cif_g1, 1),
            "day28_aj_cif_g2_pct": round(cif_g2, 1),
            "day28_aj_cif_diff_pp": round(cif_g2 - cif_g1, 1),
            "pars_7assay_cm": {"TN": tn, "FP": fp, "FN": fn, "TP": tp},
            "pars_7assay_pred_g2_pct": round(100.0 * (tp + fp) / n_pat, 1),
            "pars_7assay_macro_f1": round(mf1, 4),
            "pars_7assay_g2_recall": round(g2_rec, 4),
            "pars_7assay_g2_ppv": round(g2_ppv, 4),
            "pars_7assay_g1_recall": round(g1_rec, 4),
            "pars_7assay_g1_ppv": round(g1_ppv, 4),
            "pars_7assay_auroc": round(mauc, 4),
            "prognostic": prog,
        }

    # Shared 10,000 hospital-cluster bootstrap for within-stratum & between-stratum differences
    boot_a: dict[str, dict[str, np.ndarray]] = {
        k: {m: np.full(n_boot, np.nan) for m in ["in_hosp_diff_pp", "macro_f1", "g2_recall", "g2_ppv", "ablA_ih", "ablA_28d", "ablB_ih", "ablB_28d"]}
        for k in ["diagnosed_by_T24", "no_dx_recorded_before_T24"]
    }
    m1 = dx_flag == 1
    m0 = dx_flag == 0
    pb_ih_f = pe["hosp_mortality_full_base"].values.astype(float)
    pe_ih_f = pe["hosp_mortality_full_enh"].values.astype(float)
    pb_ih_t = pe["hosp_mortality_tier2_base"].values.astype(float)
    pe_ih_t = pe["hosp_mortality_tier2_enh"].values.astype(float)
    pb_28_f = pe["hosp_mortality_28d_full_base"].values.astype(float)
    pe_28_f = pe["hosp_mortality_28d_full_enh"].values.astype(float)
    pb_28_t = pe["hosp_mortality_28d_tier2_base"].values.astype(float)
    pe_28_t = pe["hosp_mortality_28d_tier2_enh"].values.astype(float)

    for b in range(n_boot):
        w_all = hc_mat[b, site_idx]
        for key, msk in [("diagnosed_by_T24", m1), ("no_dx_recorded_before_T24", m0)]:
            ws = w_all[msk]
            if ws.sum() <= 0:
                continue
            yr = y_ref[msk]
            yp = y_pars[msk]
            yi = y_ih[msk]
            y2 = y_28[msk]
            # Mortality diff pp
            w_g1 = float(ws[yr == 0].sum())
            w_g2 = float(ws[yr == 1].sum())
            if w_g1 > 0 and w_g2 > 0:
                mg1 = 100.0 * float((ws * (yr == 0) * yi).sum()) / w_g1
                mg2 = 100.0 * float((ws * (yr == 1) * yi).sum()) / w_g2
                boot_a[key]["in_hosp_diff_pp"][b] = mg2 - mg1
            # Confusion metrics
            tp_w = float(ws[(yr == 1) & (yp == 1)].sum())
            fn_w = float(ws[(yr == 1) & (yp == 0)].sum())
            fp_w = float(ws[(yr == 0) & (yp == 1)].sum())
            tn_w = float(ws[(yr == 0) & (yp == 0)].sum())
            if tp_w + fn_w > 0:
                boot_a[key]["g2_recall"][b] = tp_w / (tp_w + fn_w)
            if tp_w + fp_w > 0:
                boot_a[key]["g2_ppv"][b] = tp_w / (tp_w + fp_w)
            d0 = 2 * tn_w + fp_w + fn_w
            d1 = 2 * tp_w + fp_w + fn_w
            if d0 > 0 and d1 > 0:
                boot_a[key]["macro_f1"][b] = 0.5 * (2 * tn_w / d0 + 2 * tp_w / d1)
            # Prognostic deltas
            boot_a[key]["ablA_ih"][b] = fast_weighted_auroc(yi, pe_ih_f[msk], ws) - fast_weighted_auroc(yi, pb_ih_f[msk], ws)
            boot_a[key]["ablA_28d"][b] = fast_weighted_auroc(y2, pe_28_f[msk], ws) - fast_weighted_auroc(y2, pb_28_f[msk], ws)
            boot_a[key]["ablB_ih"][b] = fast_weighted_auroc(yi, pe_ih_t[msk], ws) - fast_weighted_auroc(yi, pb_ih_t[msk], ws)
            boot_a[key]["ablB_28d"][b] = fast_weighted_auroc(y2, pe_28_t[msk], ws) - fast_weighted_auroc(y2, pb_28_t[msk], ws)

    for key in ["diagnosed_by_T24", "no_dx_recorded_before_T24"]:
        analysis_a["strata"][key]["bootstrap_95ci"] = {}
        for m in ["in_hosp_diff_pp", "macro_f1", "g2_recall", "g2_ppv", "ablA_ih", "ablA_28d", "ablB_ih", "ablB_28d"]:
            ci, nv, ninv = ci95_summary(boot_a[key][m])
            analysis_a["strata"][key]["bootstrap_95ci"][m] = {"ci_95": ci, "valid_draws": nv, "invalid_draws": ninv}

    for m in ["in_hosp_diff_pp", "macro_f1", "g2_recall", "g2_ppv", "ablA_ih", "ablA_28d", "ablB_ih", "ablB_28d"]:
        diff_arr = boot_a["no_dx_recorded_before_T24"][m] - boot_a["diagnosed_by_T24"][m]
        ci, nv, ninv = ci95_summary(diff_arr)
        # Point diff
        s0 = analysis_a["strata"]["no_dx_recorded_before_T24"]
        s1 = analysis_a["strata"]["diagnosed_by_T24"]
        pt_map = {
            "in_hosp_diff_pp": s0["in_hosp_diff_pp"] - s1["in_hosp_diff_pp"],
            "macro_f1": s0["pars_7assay_macro_f1"] - s1["pars_7assay_macro_f1"],
            "g2_recall": s0["pars_7assay_g2_recall"] - s1["pars_7assay_g2_recall"],
            "g2_ppv": s0["pars_7assay_g2_ppv"] - s1["pars_7assay_g2_ppv"],
            "ablA_ih": s0["prognostic"]["hosp_mortality"]["ablation_A_delta_auroc"] - s1["prognostic"]["hosp_mortality"]["ablation_A_delta_auroc"],
            "ablA_28d": s0["prognostic"]["hosp_mortality_28d"]["ablation_A_delta_auroc"] - s1["prognostic"]["hosp_mortality_28d"]["ablation_A_delta_auroc"],
            "ablB_ih": s0["prognostic"]["hosp_mortality"]["ablation_B_delta_auroc"] - s1["prognostic"]["hosp_mortality"]["ablation_B_delta_auroc"],
            "ablB_28d": s0["prognostic"]["hosp_mortality_28d"]["ablation_B_delta_auroc"] - s1["prognostic"]["hosp_mortality_28d"]["ablation_B_delta_auroc"],
        }
        analysis_a["between_stratum_diff_noDx_minus_dxByT24"][m] = {
            "point_diff": round(float(pt_map[m]), 4),
            "ci_95": ci,
            "valid_draws": nv,
            "invalid_draws": ninv,
        }
    print("Analysis A complete.")

    # =========================================================================
    # ANALYSIS C: Continuous Gradient PCA + Single-Factor Deletions
    # =========================================================================
    print("\n--- Running Analysis C: Continuous Gradient PCA & Single-Factor Deletions ---")
    prep22 = bundle["prep22"]
    feats22 = list(prep22.features)
    X_m22 = prep22.transform(df_m)
    X_e22 = prep22.transform(df_e)

    pca = PCA(n_components=5, random_state=42)
    Z_m = pca.fit_transform(X_m22)
    Z_e = pca.transform(X_e22)

    # Fix PC1 sign so positive PC1 aligns with higher GMM G2 posterior in MIMIC-IV
    r_sign, _ = pearsonr(Z_m[:, 0], pm["gmm_post_g2"].values)
    sign_flip = -1.0 if r_sign < 0 else 1.0
    pc1_m = Z_m[:, 0] * sign_flip
    pc1_e = Z_e[:, 0] * sign_flip
    loadings_pc1 = pca.components_[0] * sign_flip

    top_load_idx = np.argsort(-np.abs(loadings_pc1))[:8]
    top_loadings = [{"feature": feats22[i], "loading": round(float(loadings_pc1[i]), 4)} for i in top_load_idx]

    def iqr_stats(arr: np.ndarray) -> dict:
        q25, q50, q75 = np.percentile(arr, [25, 50, 75])
        return {"median": round(float(q50), 3), "q25": round(float(q25), 3), "q75": round(float(q75), 3)}

    r_m, _ = pearsonr(pc1_m, pm["gmm_post_g2"].values)
    rho_m, _ = spearmanr(pc1_m, pm["gmm_post_g2"].values)
    r_e, _ = pearsonr(pc1_e, pe["gmm_projected_post_g2"].values)
    rho_e, _ = spearmanr(pc1_e, pe["gmm_projected_post_g2"].values)

    pca_res = {
        "explained_variance_ratio_pct": [round(100.0 * float(v), 2) for v in pca.explained_variance_ratio_],
        "sign_convention": "PC1 oriented positively with MIMIC-IV GMM G2 posterior probability",
        "top8_pc1_loadings": top_loadings,
        "mimiciv": {
            "pearson_r_with_g2_post": round(float(r_m), 4),
            "spearman_rho_with_g2_post": round(float(rho_m), 4),
            "g1_pc1_iqr": iqr_stats(pc1_m[pm["gmm_label"].values == 0]),
            "g2_pc1_iqr": iqr_stats(pc1_m[pm["gmm_label"].values == 1]),
        },
        "eicu": {
            "pearson_r_with_g2_post": round(float(r_e), 4),
            "spearman_rho_with_g2_post": round(float(rho_e), 4),
            "g1_pc1_iqr": iqr_stats(pc1_e[pe["gmm_projected_label"].values == 0]),
            "g2_pc1_iqr": iqr_stats(pc1_e[pe["gmm_projected_label"].values == 1]),
        },
    }

    # Two pre-registered single-factor deletions
    deletions_res: dict[str, dict] = {}
    orig_m_lab = pm["gmm_label"].values.astype(int)
    orig_e_lab = pe["gmm_projected_label"].values.astype(int)
    for drop_feat in ["bilirubin_max", "aniongap_std"]:
        f21 = [f for f in feats22 if f != drop_feat]
        prep21 = V42Prep22(f21, seed=42)
        Xm21 = prep21.fit_transform(df_m)
        Xe21 = prep21.transform(df_e)
        gmm21 = GaussianMixture(n_components=2, covariance_type="full", reg_covar=1e-4, n_init=3, max_iter=150, random_state=42)
        gmm21.fit(Xm21)
        order21 = order_2_unsupervised_safe(gmm21.means_, f21)
        inv_map = {int(old): int(new) for new, old in enumerate(order21)}

        raw_m = gmm21.predict(Xm21)
        lab_m21 = np.array([inv_map[int(c)] for c in raw_m], dtype=int)
        post_m21 = gmm21.predict_proba(Xm21)[:, order21]

        raw_e = gmm21.predict(Xe21)
        lab_e21 = np.array([inv_map[int(c)] for c in raw_e], dtype=int)
        post_e21 = gmm21.predict_proba(Xe21)[:, order21]

        def summarize_del(df_c: pd.DataFrame, orig_l: np.ndarray, new_l: np.ndarray, new_post: np.ndarray) -> dict:
            ari = float(adjusted_rand_score(orig_l, new_l))
            swapped = int(np.sum(orig_l != new_l))
            n_tot = len(orig_l)
            uncert = int(np.sum(new_post.max(axis=1) < 0.80))
            m_g1 = 100.0 * float(df_c.loc[new_l == 0, "hosp_mortality"].mean())
            m_g2 = 100.0 * float(df_c.loc[new_l == 1, "hosp_mortality"].mean())
            return {
                "ari_vs_22var": round(ari, 4),
                "n_swapped": swapped,
                "pct_swapped": round(100.0 * swapped / n_tot, 1),
                "g1_n": int(np.sum(new_l == 0)),
                "g2_n": int(np.sum(new_l == 1)),
                "g2_pct": round(100.0 * float(np.mean(new_l == 1)), 1),
                "uncertain_post_lt80_n": uncert,
                "uncertain_post_lt80_pct": round(100.0 * uncert / n_tot, 1),
                "in_hosp_mort_g1_pct": round(m_g1, 1),
                "in_hosp_mort_g2_pct": round(m_g2, 1),
                "in_hosp_diff_pp": round(m_g2 - m_g1, 1),
            }

        deletions_res[f"drop_{drop_feat}"] = {
            "dropped_feature": drop_feat,
            "n_features": len(f21),
            "mimiciv": summarize_del(df_m, orig_m_lab, lab_m21, post_m21),
            "eicu": summarize_del(df_e, orig_e_lab, lab_e21, post_e21),
        }
    print("Analysis C complete.")

    # =========================================================================
    # ANALYSIS D: 7-Assay GMM G2 Misclassification Decomposition in eICU
    # =========================================================================
    print("\n--- Running Analysis D: 7-Assay G2 Misclassification Decomposition ---")
    cm_all = confusion_matrix(y_ref, y_pars, labels=[0, 1])
    tn, fp, fn, tp = int(cm_all[0, 0]), int(cm_all[0, 1]), int(cm_all[1, 0]), int(cm_all[1, 1])
    n_e = len(y_ref)
    assert (tp, fn, fp, tn) == (417, 289, 55, 634), f"Unexpected 7-assay confusion matrix: {(tp, fn, fp, tn)}"

    # Hospital-cluster 95% CIs for Recall, PPV, Macro-F1, Pred G2 prevalence
    b_rec = np.full(n_boot, np.nan)
    b_ppv = np.full(n_boot, np.nan)
    b_f1 = np.full(n_boot, np.nan)
    b_prev = np.full(n_boot, np.nan)
    for b in range(n_boot):
        w = hc_mat[b, site_idx]
        tp_w = float(w[(y_ref == 1) & (y_pars == 1)].sum())
        fn_w = float(w[(y_ref == 1) & (y_pars == 0)].sum())
        fp_w = float(w[(y_ref == 0) & (y_pars == 1)].sum())
        tn_w = float(w[(y_ref == 0) & (y_pars == 0)].sum())
        tot_w = tp_w + fn_w + fp_w + tn_w
        if tp_w + fn_w > 0:
            b_rec[b] = tp_w / (tp_w + fn_w)
        if tp_w + fp_w > 0:
            b_ppv[b] = tp_w / (tp_w + fp_w)
        d0 = 2 * tn_w + fp_w + fn_w
        d1 = 2 * tp_w + fp_w + fn_w
        if d0 > 0 and d1 > 0:
            b_f1[b] = 0.5 * (2 * tn_w / d0 + 2 * tp_w / d1)
        if tot_w > 0:
            b_prev[b] = 100.0 * (tp_w + fp_w) / tot_w

    # Decile reliability table of 7-assay G2 probability vs full-model G2 label
    deciles = pd.qcut(p_pars_g2, q=10, labels=False, duplicates="drop")
    rel_bins = []
    ece = 0.0
    for d in sorted(np.unique(deciles)):
        msk = deciles == d
        nb = int(msk.sum())
        mp = float(p_pars_g2[msk].mean())
        obs = float(y_ref[msk].mean())
        ece += (nb / n_e) * abs(mp - obs)
        rel_bins.append({
            "decile": int(d + 1),
            "n": nb,
            "mean_pred_prob_g2": round(mp, 4),
            "obs_ref_g2_rate": round(obs, 4),
            "gap_pred_minus_obs": round(mp - obs, 4),
        })

    analysis_d = {
        "confusion_matrix": {"TP": tp, "FN": fn, "FP": fp, "TN": tn},
        "ref_g2_prevalence_pct": round(100.0 * (tp + fn) / n_e, 1),
        "pred_g2_prevalence_pct": round(100.0 * (tp + fp) / n_e, 1),
        "pred_g2_prevalence_ci95": ci95_summary(b_prev)[0],
        "prevalence_shift_pp": round(100.0 * ((tp + fp) - (tp + fn)) / n_e, 1),
        "g2_recall": round(tp / (tp + fn), 4),
        "g2_recall_ci95": ci95_summary(b_rec)[0],
        "g2_ppv": round(tp / (tp + fp), 4),
        "g2_ppv_ci95": ci95_summary(b_ppv)[0],
        "g1_recall": round(tn / (tn + fp), 4),
        "g1_ppv": round(tn / (tn + fn), 4),
        "macro_f1": round(float(f1_score(y_ref, y_pars, average="macro")), 4),
        "macro_f1_ci95": ci95_summary(b_f1)[0],
        "mean_pred_prob_g2": round(float(p_pars_g2.mean()), 4),
        "obs_ref_g2_prob": round(float(y_ref.mean()), 4),
        "brier_vs_ref_g2": round(float(brier_score_loss(y_ref, p_pars_g2)), 4),
        "ece_10bin": round(float(ece), 4),
        "decile_reliability": rel_bins,
    }
    print("Analysis D complete.")

    out = {
        "generated_at": datetime.now().isoformat(),
        "bootstrap_spec": {"n_boot": n_boot, "seed": seed, "n_eicu_hospitals": int(n_h), "logloss_clip_eps": 1e-5},
        "analysis_A_cs_dx_timing_stratification": analysis_a,
        "analysis_B_paired_4metric_probability_scoring": analysis_b,
        "analysis_C_continuous_pca_and_single_factor_deletions": {"pca": pca_res, "single_factor_deletions": deletions_res},
        "analysis_D_7assay_g2_misclassification_decomposition": analysis_d,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved: {OUT_JSON}")

    # Compact console digest for verification
    print("\n=== DIGEST ===")
    for k, v in analysis_a["strata"].items():
        print(f"A [{k}] n={v['n_patients']} ({v['n_hospitals']} hosp): G2={v['g2_pct']}%, Mort G1={v['in_hosp_mort_g1_pct']}% vs G2={v['in_hosp_mort_g2_pct']}% (diff {v['in_hosp_diff_pp']:+.1f} pp, AJ28d {v['day28_aj_cif_g1_pct']}% vs {v['day28_aj_cif_g2_pct']}%), 7-assay F1={v['pars_7assay_macro_f1']}, Rec={v['pars_7assay_g2_recall']}, PPV={v['pars_7assay_g2_ppv']}, AblA IH={v['prognostic']['hosp_mortality']['ablation_A_delta_auroc']:+.4f}")
    print("A between-stratum (noDx - dxByT24):")
    for m, d in analysis_a["between_stratum_diff_noDx_minus_dxByT24"].items():
        print(f"  {m}: {d['point_diff']:+.4f} CI={d['ci_95']} (valid={d['valid_draws']})")
    print("B (GMM K=2 Ablation A, In-Hosp & 28d):")
    for o in ["hosp_mortality", "hosp_mortality_28d"]:
        d = analysis_b["GMM_K2_Ablation_A_Full"][o]
        print(f"  {o}: dAUC={d['auroc']['delta']:+.4f} {d['auroc']['ci_95']}, dAP={d['ap']['delta']:+.4f} {d['ap']['ci_95']}, dBrier={d['brier']['delta']:+.4f} {d['brier']['ci_95']}, dLL={d['log_loss']['delta']:+.4f} {d['log_loss']['ci_95']}")
    print("B (Shared Ablation C, In-Hosp & 28d):")
    for o in ["hosp_mortality", "hosp_mortality_28d"]:
        d = analysis_b["Shared_Ablation_C_Tier2_vs_Full"][o]
        print(f"  {o}: dAUC={d['auroc']['delta']:+.4f} {d['auroc']['ci_95']}, dAP={d['ap']['delta']:+.4f} {d['ap']['ci_95']}, dBrier={d['brier']['delta']:+.4f} {d['brier']['ci_95']}, dLL={d['log_loss']['delta']:+.4f} {d['log_loss']['ci_95']}")
    print(f"C PCA: PC1 var={pca_res['explained_variance_ratio_pct'][0]}%, MIMIC r={pca_res['mimiciv']['pearson_r_with_g2_post']} (rho={pca_res['mimiciv']['spearman_rho_with_g2_post']}), eICU r={pca_res['eicu']['pearson_r_with_g2_post']} (rho={pca_res['eicu']['spearman_rho_with_g2_post']})")
    for dk, dv in deletions_res.items():
        print(f"C {dk}: MIMIC ARI={dv['mimiciv']['ari_vs_22var']} (swap {dv['mimiciv']['pct_swapped']}%, mort {dv['mimiciv']['in_hosp_mort_g1_pct']}% vs {dv['mimiciv']['in_hosp_mort_g2_pct']}%), eICU ARI={dv['eicu']['ari_vs_22var']} (swap {dv['eicu']['pct_swapped']}%, mort {dv['eicu']['in_hosp_mort_g1_pct']}% vs {dv['eicu']['in_hosp_mort_g2_pct']}%)")
    print(f"D 7-assay eICU: Ref G2={analysis_d['ref_g2_prevalence_pct']}% vs Pred G2={analysis_d['pred_g2_prevalence_pct']}% {analysis_d['pred_g2_prevalence_ci95']}, Recall={analysis_d['g2_recall']} {analysis_d['g2_recall_ci95']}, PPV={analysis_d['g2_ppv']} {analysis_d['g2_ppv_ci95']}, MeanProb={analysis_d['mean_pred_prob_g2']}, ECE={analysis_d['ece_10bin']}")


if __name__ == "__main__":
    main()
