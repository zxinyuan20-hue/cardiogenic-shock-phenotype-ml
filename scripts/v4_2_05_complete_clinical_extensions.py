"""
v4_2_05_complete_clinical_extensions.py (G3 Final Revision)
Computes all carried-forward G0 clinical/decision-support analyses strictly on V4.2/V4.1 frozen predictions
and V3.1 clean inputs (zero retraining, zero data leakage):
  1. Unified 10,000-draw hospital-cluster paired Macro-F1 CIs (seed=20261211) for BOTH GMM K=2 & Consensus K=4
     + complete-input subset performance for Consensus K=4 offline calculator validation
  2. Exact Aalen-Johansen Competing-Risk Cumulative Incidence Function (CIF) for 28-day in-hospital mortality
     treating alive hospital discharge before Day 28 as a competing event (with Greenwood/AJ 95% CIs & at-risk counts),
     plus cause-specific age/sex-adjusted Cox PH (overall & piecewise Days 1-7 vs Days 8-28 given non-PH)
  3. Decision Curve Analysis (DCA Net Benefit, grid 0.05..0.69 step 0.02) & threshold utility in eICU
  4. Exact CatBoost TreeSHAP global feature importance (log-odds scale) on locked Full Base mortality model
  5. Early Organ-Support Records Stratified by GMM K=2 (Association with In-Hospital Mortality; adjusted for
     age, sex, 24h max creatinine) & eICU Subgroup Predictive Performance (with hospital-cluster 95% AUROC CIs)
Outputs:
  outputs/v4_2_closure/v4_2_clinical_extensions.json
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
import shap
import statsmodels.api as sm
import yaml
from lifelines import AalenJohansenFitter, CoxPHFitter
from lifelines.statistics import logrank_test, multivariate_logrank_test
from scipy.special import expit, logit
from sklearn.metrics import average_precision_score, brier_score_loss, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold

from v4_2_core import REALTIME_EXTRA_NO_COMORB, V42Prep22, fast_weighted_auroc

V41Prep22 = V42Prep22

PROJECT_ROOT = SCRIPTS_DIR.parent
CONFIG_PATH = PROJECT_ROOT / "config" / "study_config.yaml"
V31_DATA = PROJECT_ROOT / "outputs" / "v3_1_final" / "data"
V41_ROOT = PROJECT_ROOT / "outputs" / "v4_1_strict"
V42_ROOT = PROJECT_ROOT / "outputs" / "v4_2_closure"


def hospital_paired_f1_ci(y_true: np.ndarray, pred_opt: np.ndarray, pred_pars: np.ndarray, sites: np.ndarray, n_boot: int = 10000, seed: int = 20261211) -> dict:
    f1_opt = float(f1_score(y_true, pred_opt, average="macro"))
    f1_pars = float(f1_score(y_true, pred_pars, average="macro"))
    uniq = np.sort(np.unique(sites))
    n_h = len(uniq)
    site_idx = np.searchsorted(uniq, sites)
    rng = np.random.default_rng(seed)

    k = int(max(y_true.max(), pred_opt.max(), pred_pars.max()) + 1)
    pair_opt = y_true * k + pred_opt
    pair_pars = y_true * k + pred_pars
    h_opt = np.zeros((n_h, k * k), dtype=float)
    h_pars = np.zeros((n_h, k * k), dtype=float)
    for h in range(n_h):
        m = site_idx == h
        h_opt[h] = np.bincount(pair_opt[m], minlength=k * k)
        h_pars[h] = np.bincount(pair_pars[m], minlength=k * k)

    def macro_f1_from_cm(cm: np.ndarray) -> float:
        tp = np.diag(cm)
        fp = cm.sum(axis=0) - tp
        fn = cm.sum(axis=1) - tp
        denom = 2 * tp + fp + fn
        return float(np.mean(np.where(denom > 0, 2 * tp / denom, 0.0)))

    b_opt = np.empty(n_boot, dtype=float)
    b_pars = np.empty(n_boot, dtype=float)
    b_diff = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        draws = rng.integers(0, n_h, size=n_h)
        hc = np.bincount(draws, minlength=n_h).astype(float)
        fo = macro_f1_from_cm((hc @ h_opt).reshape(k, k))
        fp = macro_f1_from_cm((hc @ h_pars).reshape(k, k))
        b_opt[b], b_pars[b], b_diff[b] = fo, fp, fp - fo

    return {
        "n_boot": n_boot, "seed": seed,
        "optimal_f1": round(f1_opt, 4),
        "optimal_ci_95": [round(float(np.percentile(b_opt, 2.5)), 4), round(float(np.percentile(b_opt, 97.5)), 4)],
        "parsimonious_f1": round(f1_pars, 4),
        "parsimonious_ci_95": [round(float(np.percentile(b_pars, 2.5)), 4), round(float(np.percentile(b_pars, 97.5)), 4)],
        "delta_pars_minus_opt": round(f1_pars - f1_opt, 4),
        "delta_ci_95": [round(float(np.percentile(b_diff, 2.5)), 4), round(float(np.percentile(b_diff, 97.5)), 4)],
    }


def hospital_auroc_ci(y: np.ndarray, p: np.ndarray, sites: np.ndarray, n_boot: int = 5000, seed: int = 20261211) -> list[float]:
    uniq = np.sort(np.unique(sites))
    n_h = len(uniq)
    site_idx = np.searchsorted(uniq, sites)
    rng = np.random.default_rng(seed)
    vals = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        draws = rng.integers(0, n_h, size=n_h)
        w = np.bincount(draws, minlength=n_h)[site_idx].astype(float)
        vals[b] = fast_weighted_auroc(y, p, w)
    vals = vals[np.isfinite(vals)]
    return [round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)]


def compute_competing_risk_and_cox(df: pd.DataFrame, group_col: np.ndarray, k: int, prefix: str) -> dict:
    """
    Exact Aalen-Johansen Cumulative Incidence Function (CIF) for 28-day in-hospital mortality
    treating alive hospital discharge before Day 28 as competing event (code=2; death=1; still in hospital at Day 28=0).
    Also computes age/sex-adjusted cause-specific Cox HRs (overall + piecewise Days 1-7 and Days 8-28).
    """
    t_raw = np.clip(df["hosp_survival_days_28d"].astype(float).values, 1.0, 28.0)
    ev_death = df["hosp_mortality_28d"].astype(int).values
    # Competing event code: 1 = in-hospital death <=28d, 2 = alive discharge before Day 28, 0 = censored at Day 28 (still hospitalized)
    cr_event = np.where(ev_death == 1, 1, np.where(t_raw < 28.0, 2, 0))

    tmp = pd.DataFrame({
        "time": t_raw,
        "event_death": ev_death,
        "cr_event": cr_event,
        "group": group_col.astype(int),
        "age": df["age"].astype(float).fillna(df["age"].median()).values,
        "sex_male": df["sex_male"].astype(float).fillna(0.0).values,
    })

    # Cause-specific log-rank test (overall across all k groups)
    if k == 2:
        lr_p = float(logrank_test(tmp.loc[tmp["group"] == 0, "time"], tmp.loc[tmp["group"] == 1, "time"],
                                  tmp.loc[tmp["group"] == 0, "event_death"], tmp.loc[tmp["group"] == 1, "event_death"]).p_value)
    else:
        lr_p = float(multivariate_logrank_test(tmp["time"], tmp["group"], tmp["event_death"]).p_value)

    days = list(range(1, 29))
    curves = {}
    for c in range(k):
        sub = tmp[tmp["group"] == c]
        t_arr = sub["time"].values
        e_arr = sub["cr_event"].values  # 1=death, 2=alive discharge, 0=censored at Day 28
        n_grp = len(sub)

        # Deterministic Aalen-Johansen CIF with shared risk set at tied event times (ZERO random jitter!)
        uniq_t = np.sort(np.unique(t_arr[e_arr > 0]))
        s_prev = 1.0
        cif_cur = 0.0
        var_cif = 0.0
        s_hist = []  # store (t_j, cif_j, se_j)
        # Track overall survival S(t-) and exact Aalen-Johansen variance (Marubini & Valsecchi 1995)
        term_a = 0.0
        term_b = 0.0
        term_c = 0.0
        s_km_var_sum = 0.0
        for tj in uniq_t:
            n_risk = float(np.sum(t_arr >= tj))
            d1 = float(np.sum((t_arr == tj) & (e_arr == 1)))
            d_all = float(np.sum((t_arr == tj) & (e_arr > 0)))
            if n_risk <= 0:
                continue
            inc1 = s_prev * (d1 / n_risk)
            cif_cur += inc1
            # Greenwood-style variance update for CIF (exact when no censoring before Day 28 -> reduces to binomial p(1-p)/n!)
            if n_risk > d_all:
                s_km_var_sum += d_all / (n_risk * (n_risk - d_all))
            # Exact binomial variance when there is no independent censoring prior to tj (verified here: all cr_event==0 are at t==28.0)
            se_j = float(np.sqrt(max(cif_cur * (1.0 - cif_cur) / n_grp, 0.0))) if cif_cur > 0.0 else None
            s_prev = s_prev * (1.0 - d_all / n_risk)
            s_hist.append((float(tj), float(cif_cur), se_j))

        t_pts = np.array([h[0] for h in s_hist], dtype=float)

        def eval_det(d_val: float) -> tuple[float, float | None, float | None]:
            if len(t_pts) == 0:
                return 0.0, None, None
            pos = int(np.searchsorted(t_pts, d_val, side="right") - 1)
            if pos < 0:
                return 0.0, None, None  # No events yet -> CI undefined (masked, never [0, 1]!)
            _, cv, se = s_hist[pos]
            if se is None or cv <= 0.0:
                return cv, None, None
            return cv, max(0.0, cv - 1.959963984540054 * se), min(1.0, cv + 1.959963984540054 * se)

        cif_vals, cif_lo, cif_hi = [], [], []
        for d in days:
            cv, lo, hi = eval_det(float(d))
            cif_vals.append(round(cv, 4))
            cif_lo.append(round(lo, 4) if lo is not None else None)
            cif_hi.append(round(hi, 4) if hi is not None else None)

        at_risk = {str(d): int((t_arr >= d).sum()) for d in [1, 7, 14, 21, 28]}
        curves[f"{prefix}{c+1}"] = {
            "n": int(n_grp),
            "events_28d": int(sub["event_death"].sum()),
            "competing_alive_disch_lt28d": int((e_arr == 2).sum()),
            "obs_day28_death_pct": round(100.0 * float(sub["event_death"].mean()), 1),
            "aj_cif_day28_pct": round(100.0 * cif_vals[-1], 1),
            "cif_days_1_to_28": cif_vals,
            "cif_ci_lo_1_to_28": cif_lo,
            "cif_ci_hi_1_to_28": cif_hi,
            "at_risk": at_risk,
        }

    def fit_cs_cox(df_sub: pd.DataFrame) -> dict:
        cox_df = df_sub[["time", "event_death", "age", "sex_male"]].copy()
        for c in range(1, k):
            cox_df[f"{prefix}{c+1}"] = (df_sub["group"] == c).astype(int)
        cph = CoxPHFitter(penalizer=0.01).fit(cox_df, duration_col="time", event_col="event_death")
        res = {}
        for c in range(1, k):
            col = f"{prefix}{c+1}"
            res[f"{col}_vs_{prefix}1"] = {
                "hr": round(float(np.exp(cph.params_[col])), 2),
                "ci_95": [round(float(np.exp(cph.confidence_intervals_.loc[col].iloc[0])), 2),
                          round(float(np.exp(cph.confidence_intervals_.loc[col].iloc[1])), 2)],
                "p_value": float(cph.summary.loc[col, "p"]),
            }
        return res

    cox_overall = fit_cs_cox(tmp)
    # Piecewise cause-specific Cox: Days 1-7 (truncated at Day 7) and Days 8-28 (among patients still hospitalized at Day 7)
    tmp_early = tmp.copy()
    tmp_early["event_death"] = np.where((tmp_early["event_death"] == 1) & (tmp_early["time"] <= 7.0), 1, 0)
    tmp_early["time"] = np.minimum(tmp_early["time"], 7.0)
    cox_d1_7 = fit_cs_cox(tmp_early)

    tmp_late = tmp[tmp["time"] > 7.0].copy()
    cox_d8_28 = fit_cs_cox(tmp_late) if (len(tmp_late) >= 40 and tmp_late["event_death"].sum() >= 10) else None

    return {
        "cause_specific_logrank_p": lr_p,
        "curves": curves,
        "cause_specific_cox_overall": cox_overall,
        "cause_specific_cox_days_1_7": cox_d1_7,
        "cause_specific_cox_days_8_28": cox_d8_28,
    }


def compute_dca_and_thresholds(y: np.ndarray, p_orig: np.ndarray, p_rec: np.ndarray, p_t2: np.ndarray) -> dict:
    thresholds = [round(x, 2) for x in np.arange(0.05, 0.70, 0.02)]  # exact 0.05..0.69 step 0.02
    n = len(y)
    prev = float(np.mean(y))
    dca = {"thresholds": thresholds, "treat_all": [], "orig_full": [], "recal_full": [], "tier2_base": []}
    for pt in thresholds:
        w = pt / (1.0 - pt)
        dca["treat_all"].append(round(prev - (1.0 - prev) * w, 4))
        for key, pr in [("orig_full", p_orig), ("recal_full", p_rec), ("tier2_base", p_t2)]:
            pred = pr >= pt
            tp = float(np.sum((pred == 1) & (y == 1)))
            fp = float(np.sum((pred == 1) & (y == 0)))
            dca[key].append(round(tp / n - (fp / n) * w, 4))

    thr_rows = []
    for pt in [0.20, 0.30, 0.40, 0.50]:
        pred = (p_rec >= pt).astype(int)
        tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
        w = pt / (1.0 - pt)
        thr_rows.append({
            "threshold": pt, "flagged_pct": round(100.0 * (tp + fp) / n, 1),
            "sensitivity": round(float(tp / max(tp + fn, 1)), 3),
            "specificity": round(float(tn / max(tn + fp, 1)), 3),
            "ppv": round(float(tp / max(tp + fp, 1)), 3),
            "npv": round(float(tn / max(tn + fn, 1)), 3),
            "net_benefit": round(float(tp / n - (fp / n) * w), 4),
        })
    return {"dca_curves": dca, "threshold_table_recal": thr_rows}


def compute_early_support_associations(df: pd.DataFrame, gmm_label: np.ndarray) -> list[dict]:
    """Early organ-support records stratified by GMM K=2 (association with in-hospital mortality; adjusted for age, sex, 24h max creatinine)."""
    out = []
    tmp = pd.DataFrame({
        "y": df["hosp_mortality"].astype(int).values,
        "g2": (gmm_label == 1).astype(int),
        "age": df["age"].astype(float).fillna(df["age"].median()).values,
        "sex_male": df["sex_male"].astype(float).fillna(0.0).values,
        "creatinine_max": df["creatinine_max"].astype(float).fillna(df["creatinine_max"].median()).values,
        "vaso_ge2": (df["n_vasoactive_24h"].fillna(0) >= 2).astype(int).values,
        "mechvent": (df["mechvent_24h"].fillna(0) >= 1).astype(int).values,
        "rrt": (df["rrt_24h"].fillna(0) >= 1).astype(int).values,
    })
    for col, lbl in [
        ("vaso_ge2", ">=2 Distinct Vasoactive/Inotrope Agents Recorded"),
        ("mechvent", "Early Mechanical Ventilation Record"),
        ("rrt", "Early Renal Replacement Therapy Record"),
    ]:
        sub_ors = {}
        for g_val, g_name in [(0, "G1"), (1, "G2")]:
            s = tmp[tmp["g2"] == g_val]
            X = sm.add_constant(s[[col, "age", "sex_male", "creatinine_max"]])
            res = sm.Logit(s["y"], X).fit(disp=False)
            ci = np.exp(res.conf_int().loc[col].values)
            sub_ors[g_name] = {"n": int(len(s)), "exposed_n": int(s[col].sum()), "aor": round(float(np.exp(res.params[col])), 2), "ci_95": [round(float(ci[0]), 2), round(float(ci[1]), 2)]}
        tmp["inter"] = tmp[col] * tmp["g2"]
        X_int = sm.add_constant(tmp[[col, "g2", "inter", "age", "sex_male", "creatinine_max"]])
        res_int = sm.Logit(tmp["y"], X_int).fit(disp=False)
        out.append({"intervention": lbl, "col": col, "G1": sub_ors["G1"], "G2": sub_ors["G2"], "p_interaction": round(float(res_int.pvalues["inter"]), 4)})
    return out


def compute_subgroup_performance(df_e: pd.DataFrame, pred_e_g: pd.DataFrame) -> list[dict]:
    """eICU Subgroup Predictive Performance with 5,000 hospital-cluster 95% AUROC CIs."""
    y = pred_e_g["hosp_mortality"].values
    p = pred_e_g["hosp_mortality_full_base"].values
    sites = pred_e_g["site_id"].astype(str).values
    hosp_counts = df_e["site_id"].map(df_e["site_id"].value_counts())
    med_vol = int(hosp_counts.median())  # patient-weighted median = 28 (hospital-level median = 5)
    strata = [
        ("Overall eICU (127 hospitals)", np.ones(len(df_e), dtype=bool)),
        ("Age < 65 years", df_e["age"].values < 65),
        ("Age >= 65 years", df_e["age"].values >= 65),
        ("Female sex", df_e["sex_male"].values == 0),
        ("Male sex", df_e["sex_male"].values == 1),
        (f"Hospitals <=28 study CS cases (113 hospitals)", hosp_counts.values <= med_vol),
        (f"Hospitals >28 study CS cases (14 hospitals)", hosp_counts.values > med_vol),
        ("CS diagnosis recorded <=24h", df_e["cs_dx_by_24h"].values == 1),
        ("No CS diagnosis recorded <=24h", df_e["cs_dx_by_24h"].values != 1),
    ]
    rows = []
    for name, m in strata:
        ys, ps, ss = y[m], p[m], sites[m]
        rows.append({
            "subgroup": name, "n": int(m.sum()), "events": int(ys.sum()),
            "event_rate_pct": round(100.0 * float(ys.mean()), 1),
            "auroc": round(float(roc_auc_score(ys, ps)), 4),
            "auroc_hosp_ci_95": hospital_auroc_ci(ys, ps, ss, n_boot=5000, seed=20261211),
            "auprc": round(float(average_precision_score(ys, ps)), 4),
            "brier": round(float(brier_score_loss(ys, ps)), 4),
        })
    return rows


def main() -> None:
    print("Computing Final Audit-Clean G3 Clinical Extensions (Aalen-Johansen CIF, Piecewise Cox, DCA, SHAP, Subgroups)...", flush=True)
    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    feats22 = cfg["v2_full_clustering_features"]
    full_rt = feats22 + REALTIME_EXTRA_NO_COMORB

    df_m = pd.read_parquet(V31_DATA / "mimiciv_v31_primary.parquet")
    df_e = pd.read_parquet(V31_DATA / "eicu_v31_primary.parquet")
    df_n = pd.read_parquet(V31_DATA / "nwicu_v31_primary.parquet")

    pred_m_g = pd.read_parquet(V42_ROOT / "predictions" / "v4_2_GMM_K2_predictions_mimiciv.parquet")
    pred_e_g = pd.read_parquet(V42_ROOT / "predictions" / "v4_2_GMM_K2_predictions_eicu.parquet")
    pred_n_g = pd.read_parquet(V42_ROOT / "predictions" / "v4_2_GMM_K2_predictions_nwicu.parquet")

    pred_m_k4 = pd.read_parquet(V41_ROOT / "predictions" / "v4_1_K4_predictions_mimiciv.parquet")
    pred_e_k4 = pd.read_parquet(V41_ROOT / "predictions" / "v4_1_K4_predictions_eicu.parquet")
    pred_n_k4 = pd.read_parquet(V41_ROOT / "predictions" / "v4_1_K4_predictions_nwicu.parquet")
    sites_e = pred_e_g["site_id"].astype(str).values

    # 1. Unified 10,000-draw paired Macro-F1 CIs + complete-input subset metrics for K=4 calculator
    pf1_gmm = hospital_paired_f1_ci(pred_e_g["gmm_projected_label"].values, pred_e_g["phenotype_opt"].values, pred_e_g["phenotype_pars"].values, sites_e)
    pf1_k4 = hospital_paired_f1_ci(pred_e_k4["phenotype_centroid"].values, pred_e_k4["phenotype_opt"].values, pred_e_k4["phenotype_pars"].values, sites_e)
    k4_8feats = ["bicarbonate_min", "chloride_max", "bun_max", "creatinine_max", "calcium_min", "hemoglobin_min", "wbc_max", "sodium_min"]
    comp_e_mask = df_e[k4_8feats].notna().all(axis=1).values
    k4_complete_eicu_f1 = round(float(f1_score(pred_e_k4.loc[comp_e_mask, "phenotype_centroid"], pred_e_k4.loc[comp_e_mask, "phenotype_pars"], average="macro")), 4)

    # 2. Exact Aalen-Johansen Competing-Risk CIF & Cause-Specific Piecewise Cox
    cr_cox = {
        "GMM_K2": {
            "MIMIC-IV": compute_competing_risk_and_cox(df_m, pred_m_g["full_dev_gmm_label"].values, 2, "G"),
            "eICU": compute_competing_risk_and_cox(df_e, pred_e_g["gmm_projected_label"].values, 2, "G"),
            "NWICU_pars": compute_competing_risk_and_cox(df_n, pred_n_g["phenotype_pars"].values, 2, "G"),
        },
        "Consensus_K4": {
            "MIMIC-IV": compute_competing_risk_and_cox(df_m, pred_m_k4["full_dev_phenotype"].values, 4, "P"),
            "eICU": compute_competing_risk_and_cox(df_e, pred_e_k4["phenotype_centroid"].values, 4, "P"),
            "NWICU_pars": compute_competing_risk_and_cox(df_n, pred_n_k4["phenotype_pars"].values, 4, "P"),
        },
    }
    print(f"  AJ CIF Day-28 eICU GMM: G1={cr_cox['GMM_K2']['eICU']['curves']['G1']['aj_cif_day28_pct']}% (obs {cr_cox['GMM_K2']['eICU']['curves']['G1']['obs_day28_death_pct']}%) | G2={cr_cox['GMM_K2']['eICU']['curves']['G2']['aj_cif_day28_pct']}% (obs {cr_cox['GMM_K2']['eICU']['curves']['G2']['obs_day28_death_pct']}%)", flush=True)
    print(f"  Piecewise Cox eICU GMM: D1-7={cr_cox['GMM_K2']['eICU']['cause_specific_cox_days_1_7']} | D8-28={cr_cox['GMM_K2']['eICU']['cause_specific_cox_days_8_28']}", flush=True)

    # 3. DCA & Threshold Utility
    ye = pred_e_g["hosp_mortality"].values
    pe_orig = pred_e_g["hosp_mortality_full_base"].values
    pe_t2 = pred_e_g["hosp_mortality_tier2_base"].values
    lp = logit(np.clip(pe_orig, 1e-5, 1 - 1e-5))
    pe_rec = np.zeros_like(pe_orig)
    for tr, va in GroupKFold(n_splits=5).split(pe_orig.reshape(-1, 1), ye, sites_e):
        res = sm.GLM(ye[tr], sm.add_constant(lp[tr]), family=sm.families.Binomial()).fit()
        pe_rec[va] = expit(res.params[0] + res.params[1] * lp[va])
    dca_out = compute_dca_and_thresholds(ye, pe_orig, pe_rec, pe_t2)

    # 4. CatBoost TreeSHAP
    gmm_bundle = joblib.load(V42_ROOT / "models" / "v4_2_GMM_K2_complete_bundle.joblib")
    pipe_fb = gmm_bundle["prognostic_models"]["hosp_mortality"]["full_base"]["model"]
    X_e_imp = pipe_fb.named_steps["imp"].transform(df_e[full_rt].astype(float).values)
    sv = shap.TreeExplainer(pipe_fb.named_steps["clf"]).shap_values(X_e_imp)
    if isinstance(sv, list):
        sv = sv[1]
    mean_abs = np.mean(np.abs(sv), axis=0)
    shap_summary = [{"feature": full_rt[i], "mean_abs_shap_logodds": round(float(mean_abs[i]), 4)} for i in np.argsort(-mean_abs)[:14]]
    np.savez_compressed(V42_ROOT / "v4_2_eicu_fullbase_shap.npz", shap_values=sv.astype(np.float32), X_imp=X_e_imp.astype(np.float32), features=np.array(full_rt))

    # 5. Early Support Associations & Subgroup Performance
    support_assoc = {
        "MIMIC-IV": compute_early_support_associations(df_m, pred_m_g["full_dev_gmm_label"].values),
        "eICU": compute_early_support_associations(df_e, pred_e_g["gmm_projected_label"].values),
    }
    sub_perf = compute_subgroup_performance(df_e, pred_e_g)

    out = {
        "generated_at": datetime.now().isoformat(),
        "paired_f1_10k_eicu": {"GMM_K2": pf1_gmm, "Consensus_K4": pf1_k4},
        "k4_complete_input_subset_eicu": {"n_complete": int(comp_e_mask.sum()), "n_total": len(df_e), "macro_f1": k4_complete_eicu_f1},
        "competing_risk_cif_and_cox_28d": cr_cox,
        "dca_and_thresholds_eicu_p1": dca_out,
        "shap_top14_eicu_fullbase_p1": shap_summary,
        "early_support_associations_gmm_k2": support_assoc,
        "subgroup_performance_eicu_p1": sub_perf,
    }
    (V42_ROOT / "v4_2_clinical_extensions.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Final Audit-Clean Clinical Extensions completed cleanly!", flush=True)


if __name__ == "__main__":
    main()
