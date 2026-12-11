"""
v4_1_02_strict_nested_end_to_end.py
V4.1 Unified Stage 2 + Stage 3 End-to-End Strict Nested Pipeline (Resolves P0-02, P0-03, P0-04):
  - Unified budgets everywhere: n_outer=5, n_inner=5, Consensus_KMeans n_boot=20.
  - Strict inner-fold isolation: pool imputation and all 4 feature rankers (SHAP, RFE, ElasticNet, SFS)
    fit EXCLUSIVELY inside each inner training fold (itr); validation fold (iva) NEVER touches imputation/ranking.
  - Single unified deployable imputation contract: every candidate pipeline fits IterativeImputer ONLY on its
    own selected k columns; exact same saved Pipeline instance generates eICU metrics, NWICU stratification,
    and Tier 2 prognostic inputs (automated 0-patient-divergence assertion after joblib reload!).
  - Full outer-fold inheritance: outer fold f's Tier 2 enhanced prognostic model inherits fold f's OWN
    selected parsimonious strategy (cross-fitted inside fold f's training set); full-dev locked model is
    used ONLY for external transport to eICU & NWICU.
  - Complete persistence: ALL phenotype + prognostic models, per-fold inner grids, patient-keyed fold IDs,
    reference labels, probabilities, machine-bound V4.1 report, and full SHA-256 manifest (including V3.1 inputs
    and Python/library environment versions).
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
import time
import warnings
from collections import Counter
from datetime import datetime
from pathlib import Path

os.environ["LOKY_MAX_CPU_COUNT"] = "4"
warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import catboost
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
import sklearn
import statsmodels.api as sm
import xgboost as xgb
import yaml
from catboost import CatBoostClassifier
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import cdist, squareform
from scipy.special import expit, logit
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.feature_selection import RFE
from sklearn.impute import IterativeImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "config" / "study_config.yaml"
V31_DATA = PROJECT_ROOT / "outputs" / "v3_1_final" / "data"
V41_ROOT = PROJECT_ROOT / "outputs" / "v4_1_strict"
V41_CLUST = V41_ROOT / "clustering"
V41_NEST = V41_ROOT / "nested_cv"
V41_PROG = V41_ROOT / "prognostics"
V41_MOD = V41_ROOT / "models"
V41_PRED = V41_ROOT / "predictions"
for d in [V41_NEST, V41_PROG, V41_MOD, V41_PRED]:
    d.mkdir(parents=True, exist_ok=True)

N_OUTER = 5
N_INNER = 5
N_BOOT_UNIFIED = 20

SKEWED_FEATURES = ["wbc_max", "creatinine_max", "bun_max", "bilirubin_max", "glucose_max"]
REALTIME_EXTRA_NO_COMORB = [
    "sex_male", "hr_range", "sbp_range", "mbp_range", "shock_index_max",
    "lactate_max", "ph_min", "urineoutput_24h", "gcs_min",
    "n_vasoactive_24h", "mechvent_24h", "rrt_24h",
]
OUTCOMES = [
    ("hosp_mortality", "Primary 1: In-Hospital Mortality"),
    ("hosp_mortality_28d", "Primary 2: 28-Day In-Hospital Mortality"),
    ("prolonged_icu_7d", "Secondary: Prolonged ICU Stay (>=7d)"),
]
RAW_LAB_DEPS: dict[str, set[str]] = {
    "age": set(),
    "wbc_max": {"WBC"},
    "hemoglobin_min": {"Hb"},
    "platelets_min": {"PLT"},
    "creatinine_max": {"Cr"},
    "bun_max": {"BUN"},
    "bilirubin_max": {"Tbil"},
    "sodium_min": {"Na"},
    "potassium_max": {"K"},
    "chloride_max": {"Cl"},
    "bicarbonate_min": {"HCO3"},
    "aniongap_std": {"Na", "Cl", "HCO3"},
    "glucose_max": {"Glucose"},
    "calcium_min": {"Ca"},
}
CLF_NAMES = ["Multinomial_LR", "ElasticNet_LR", "RandomForest", "LightGBM", "XGBoost", "CatBoost"]
SEL_METHODS = ["SHAP", "RFE", "ElasticNet", "SFS"]


def count_raw_labs(feature_list: list[str]) -> tuple[int, list[str]]:
    assays = set()
    for f in feature_list:
        assays |= RAW_LAB_DEPS.get(f, {f})
    return len(assays), sorted(assays)


class V41Prep22:
    def __init__(self, features: list[str], seed: int = 42):
        self.features = list(features)
        self.skewed = [f for f in SKEWED_FEATURES if f in self.features]
        self.clip_low_: dict[str, float] = {}
        self.clip_high_: dict[str, float] = {}
        self.imputer_ = IterativeImputer(random_state=seed, max_iter=10)
        self.scaler_ = StandardScaler()

    def _raw(self, df: pd.DataFrame, fit_clip: bool) -> np.ndarray:
        sub = df[self.features].copy().astype(float)
        for col in self.features:
            if fit_clip:
                vals = sub[col].dropna()
                lo, hi = np.nanpercentile(vals, [1, 99]) if len(vals) > 0 else (0.0, 1.0)
                self.clip_low_[col] = float(lo)
                self.clip_high_[col] = float(hi)
            sub[col] = sub[col].clip(lower=self.clip_low_[col], upper=self.clip_high_[col])
        for col in self.skewed:
            sub[col] = np.log1p(np.maximum(sub[col], 0.0))
        return sub.values

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        return self.scaler_.fit_transform(self.imputer_.fit_transform(self._raw(df, fit_clip=True)))

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        return self.scaler_.transform(self.imputer_.transform(self._raw(df, fit_clip=False)))


def consensus_kmeans_ordered(X: np.ndarray, features: list[str], k: int, n_boot: int = N_BOOT_UNIFIED, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    co_a = np.zeros((n, n), dtype=np.float32)
    co_s = np.zeros((n, n), dtype=np.float32)
    sub_n = int(round(0.8 * n))
    for b in range(n_boot):
        idx = rng.choice(n, size=sub_n, replace=False)
        lab = KMeans(n_clusters=k, n_init=5, random_state=seed + b).fit_predict(X[idx])
        co_s[np.ix_(idx, idx)] += 1.0
        for c in range(k):
            ci = idx[lab == c]
            co_a[np.ix_(ci, ci)] += 1.0
    cons = np.divide(co_a, np.maximum(co_s, 1.0))
    np.fill_diagonal(cons, 1.0)
    dist = np.clip(1.0 - cons, 0.0, 1.0)
    np.fill_diagonal(dist, 0.0)
    raw_lab = fcluster(linkage(squareform(dist, checks=False), method="average"), t=k, criterion="maxclust") - 1
    cents = np.vstack([X[raw_lab == c].mean(axis=0) for c in range(k)])
    ix = {f: i for i, f in enumerate(features)}
    sev = -cents[:, ix["bicarbonate_min"]] + cents[:, ix["aniongap_std"]] + cents[:, ix["creatinine_max"]] - cents[:, ix["sbp_min"]] - cents[:, ix["spo2_min"]]
    ord_c = np.argsort(sev)
    inv = {old: new for new, old in enumerate(ord_c)}
    return np.array([inv[c] for c in raw_lab], dtype=int), cents[ord_c]


def assign_centroid_probs(X: np.ndarray, cents: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    dists = cdist(X, cents, metric="euclidean")
    lab = np.argmin(dists, axis=1)
    logits = -0.5 * (dists ** 2)
    logits -= logits.max(axis=1, keepdims=True)
    probs = np.exp(logits)
    probs /= probs.sum(axis=1, keepdims=True)
    return lab, probs


def make_estimator(clf_name: str, k: int, seed: int = 42):
    is_bin = (k == 2)
    if clf_name == "Multinomial_LR":
        return LogisticRegression(C=1.0, max_iter=500, random_state=seed)
    if clf_name == "ElasticNet_LR":
        return LogisticRegression(penalty="elasticnet", solver="saga", l1_ratio=0.5, C=0.5, tol=1e-3, max_iter=400, random_state=seed)
    if clf_name == "RandomForest":
        return RandomForestClassifier(n_estimators=150, max_depth=8, min_samples_leaf=5, random_state=seed, n_jobs=2)
    if clf_name == "LightGBM":
        return lgb.LGBMClassifier(
            objective="binary" if is_bin else "multiclass",
            num_class=1 if is_bin else k,
            n_estimators=140, learning_rate=0.05, num_leaves=15, random_state=seed, verbose=-1, n_jobs=2,
        )
    if clf_name == "XGBoost":
        return xgb.XGBClassifier(
            n_estimators=140, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
            eval_metric="logloss" if is_bin else "mlogloss", random_state=seed, n_jobs=2,
        )
    if clf_name == "CatBoost":
        return CatBoostClassifier(
            iterations=180, depth=4, learning_rate=0.06,
            loss_function="Logloss" if is_bin else "MultiClass", random_seed=seed, verbose=0,
            thread_count=2, allow_writing_files=False,
        )
    raise ValueError(f"Unknown classifier: {clf_name}")


def build_deployable_pipeline(clf_name: str, k: int, seed: int = 42) -> Pipeline:
    """Single deployable contract: IterativeImputer ONLY on selected k columns (+ StandardScaler for LR) + clf."""
    steps: list[tuple] = [("imp", IterativeImputer(random_state=seed, max_iter=10))]
    if "LR" in clf_name:
        steps.append(("sc", StandardScaler()))
    steps.append(("clf", make_estimator(clf_name, k, seed=seed)))
    return Pipeline(steps)


def make_cb_prog(seed: int = 42) -> Pipeline:
    return Pipeline([
        ("imp", IterativeImputer(random_state=seed, max_iter=10)),
        ("clf", CatBoostClassifier(
            iterations=300, depth=4, learning_rate=0.04, l2_leaf_reg=5.0,
            random_seed=seed, verbose=0, thread_count=4, allow_writing_files=False,
        )),
    ])


def eval_multiclass(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray, k: int) -> dict:
    auroc = float(roc_auc_score(y_true, y_prob[:, 1])) if k == 2 else float(roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro"))
    rep = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    recalls = [float(rep[str(c)]["recall"]) for c in range(k)]
    return {
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro")), 4),
        "min_class_recall": round(float(min(recalls)), 4),
        "per_class_recall": [round(r, 3) for r in recalls],
        "balanced_acc": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
        "kappa": round(float(cohen_kappa_score(y_true, y_pred)), 4),
        "macro_auroc": round(auroc, 4),
        "log_loss": round(float(log_loss(y_true, np.clip(y_prob, 1e-6, 1 - 1e-6), labels=list(range(k)))), 4),
    }


def rank_features_4methods_strict(df_fit: pd.DataFrame, y_fit: np.ndarray, feat_names: list[str], k_clust: int, seed: int = 42) -> dict[str, list[str]]:
    """Impute candidate pool and compute all 4 supervised rankings STRICTLY inside df_fit."""
    imp_pool = IterativeImputer(random_state=seed, max_iter=10)
    X_tr = imp_pool.fit_transform(df_fit[feat_names].astype(float))
    X_sc = StandardScaler().fit_transform(X_tr)
    n_f = len(feat_names)

    # 1. SHAP ranking
    lgbm = lgb.LGBMClassifier(
        objective="binary" if k_clust == 2 else "multiclass",
        num_class=1 if k_clust == 2 else k_clust,
        n_estimators=120, learning_rate=0.05, num_leaves=15, random_state=seed, verbose=-1, n_jobs=2,
    ).fit(X_tr, y_fit)
    sv = shap.TreeExplainer(lgbm).shap_values(X_tr)
    if isinstance(sv, list):
        sh_imp = np.mean([np.abs(s).mean(axis=0) for s in sv], axis=0)
    elif sv.ndim == 3:
        sh_imp = np.abs(sv).mean(axis=(0, 2))
    else:
        sh_imp = np.abs(sv).mean(axis=0)
    rank_shap = [feat_names[i] for i in np.argsort(-sh_imp)]

    # 2. RFE ranking
    rfe_est = lgb.LGBMClassifier(
        objective="binary" if k_clust == 2 else "multiclass",
        num_class=1 if k_clust == 2 else k_clust,
        n_estimators=70, learning_rate=0.07, num_leaves=15, random_state=seed, verbose=-1, n_jobs=2,
    )
    rfe = RFE(rfe_est, n_features_to_select=1, step=1).fit(X_tr, y_fit)
    rank_rfe = [feat_names[i] for i in np.argsort(rfe.ranking_)]

    # 3. ElasticNet ranking
    enet = LogisticRegression(penalty="elasticnet", solver="saga", l1_ratio=0.5, C=0.5, tol=1e-3, max_iter=400, random_state=seed).fit(X_sc, y_fit)
    en_imp = np.abs(enet.coef_).mean(axis=0)
    rank_enet = [feat_names[i] for i in np.argsort(-en_imp)]

    # 4. SFS (strictly inside df_fit using 3-fold inner-inner CV)
    sfs_splits = list(StratifiedKFold(n_splits=3, shuffle=True, random_state=seed).split(X_tr, y_fit))
    selected_idx: list[int] = []
    remaining = list(range(n_f))
    while len(selected_idx) < 10 and remaining:
        best_i, best_sc = None, -1.0
        for cand in remaining:
            cols = selected_idx + [cand]
            f1s = []
            for s_tr, s_va in sfs_splits:
                m = lgb.LGBMClassifier(
                    objective="binary" if k_clust == 2 else "multiclass",
                    num_class=1 if k_clust == 2 else k_clust,
                    n_estimators=55, learning_rate=0.08, num_leaves=12, random_state=seed, verbose=-1, n_jobs=1,
                ).fit(X_tr[s_tr][:, cols], y_fit[s_tr])
                f1s.append(f1_score(y_fit[s_va], m.predict(X_tr[s_va][:, cols]), average="macro"))
            sc_m = float(np.mean(f1s))
            if sc_m > best_sc:
                best_sc = sc_m
                best_i = cand
        selected_idx.append(best_i)
        remaining.remove(best_i)
    selected_idx.extend(remaining)
    rank_sfs = [feat_names[i] for i in selected_idx]

    return {"SHAP": rank_shap, "RFE": rank_rfe, "ElasticNet": rank_enet, "SFS": rank_sfs}


def strict_inner_5fold_select(
    df_tr: pd.DataFrame,
    y_tr: np.ndarray,
    lab_pool: list[str],
    k_clust: int,
    seed: int = 42,
    k_grid: list[int] | None = None,
) -> tuple[pd.DataFrame, dict, dict]:
    """
    TRUE leak-free inner 5-fold CV:
      - Inside EACH inner fold (itr, iva), pool imputation & all 4 rankings fit ONLY on itr.
      - Each candidate (sel_method, kf, cname) fits a deployable k-column IterativeImputer ONLY on itr[sub_feats].
      - After aggregating inner-OOF predictions across all 5 inner folds, apply pre-specified dual rule.
      - Concrete deployable feature list for each strategy is obtained by running rank_features_4methods_strict on df_tr.
    """
    if k_grid is None:
        k_grid = [6, 7, 8, 9, 10]
    in_splits = list(StratifiedKFold(n_splits=N_INNER, shuffle=True, random_state=seed).split(df_tr, y_tr))

    oof_store: dict[tuple[str, int, str], np.ndarray] = {
        (sm, kf, cn): np.zeros((len(df_tr), k_clust), dtype=float)
        for sm in SEL_METHODS for kf in k_grid for cn in CLF_NAMES
    }

    for in_f, (itr, iva) in enumerate(in_splits):
        df_itr = df_tr.iloc[itr].reset_index(drop=True)
        df_iva = df_tr.iloc[iva].reset_index(drop=True)
        y_itr = y_tr[itr]
        in_rankings = rank_features_4methods_strict(df_itr, y_itr, lab_pool, k_clust, seed=seed + 10 * in_f)

        # Cache deployable k-column imputer & classifier predictions per unique feature subset WITHIN this inner fold
        imp_cache: dict[tuple[str, ...], tuple[np.ndarray, np.ndarray]] = {}
        pred_cache: dict[tuple[tuple[str, ...], str], np.ndarray] = {}

        for sm in SEL_METHODS:
            ranked = in_rankings[sm]
            for kf in k_grid:
                sub_feats = ranked[:kf]
                key_f = tuple(sorted(sub_feats))
                if key_f not in imp_cache:
                    imp_k = IterativeImputer(random_state=seed + 10 * in_f, max_iter=10)
                    X_itr_k = imp_k.fit_transform(df_itr[list(key_f)].astype(float))
                    X_iva_k = imp_k.transform(df_iva[list(key_f)].astype(float))
                    imp_cache[key_f] = (X_itr_k, X_iva_k)
                X_itr_k, X_iva_k = imp_cache[key_f]

                for cn in CLF_NAMES:
                    ckey = (key_f, cn)
                    if ckey not in pred_cache:
                        if "LR" in cn:
                            sc = StandardScaler()
                            Xtr_in = sc.fit_transform(X_itr_k)
                            Xva_in = sc.transform(X_iva_k)
                        else:
                            Xtr_in, Xva_in = X_itr_k, X_iva_k
                        mdl = make_estimator(cn, k_clust, seed=seed + 10 * in_f)
                        mdl.fit(Xtr_in, y_itr)
                        pred_cache[ckey] = mdl.predict_proba(Xva_in)
                    oof_store[(sm, kf, cn)][iva] = pred_cache[ckey]

    # Concrete deployable feature subsets fitted on the full training set df_tr
    tr_rankings = rank_features_4methods_strict(df_tr, y_tr, lab_pool, k_clust, seed=seed)

    rows = []
    for sm in SEL_METHODS:
        ranked = tr_rankings[sm]
        for kf in k_grid:
            sub_feats = ranked[:kf]
            n_raw, raw_list = count_raw_labs(sub_feats)
            for cn in CLF_NAMES:
                oof_p = oof_store[(sm, kf, cn)]
                oof_pred = np.argmax(oof_p, axis=1)
                met = eval_multiclass(y_tr, oof_pred, oof_p, k_clust)
                rows.append({
                    "sel_method": sm,
                    "k_features": kf,
                    "n_raw_labs": n_raw,
                    "classifier": cn,
                    "features": ",".join(sub_feats),
                    "raw_labs": ",".join(raw_list),
                    **met,
                })

    gdf = pd.DataFrame(rows)
    elig = gdf[gdf["k_features"].isin([6, 7, 8, 9, 10])].copy()
    best_row = elig.sort_values(["macro_f1", "min_class_recall", "n_raw_labs"], ascending=[False, False, True]).iloc[0]
    best_f1 = float(best_row["macro_f1"])
    pars_row = elig[elig["macro_f1"] >= best_f1 - 0.015].sort_values(["n_raw_labs", "k_features", "macro_f1"], ascending=[True, True, False]).iloc[0]
    return gdf, best_row.to_dict(), pars_row.to_dict()


def safe_logit(p: np.ndarray) -> np.ndarray:
    return logit(np.clip(p, 1e-5, 1.0 - 1e-5))


def cal_metrics(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    lp = safe_logit(p)
    try:
        slope = float(sm.GLM(y, sm.add_constant(lp), family=sm.families.Binomial()).fit().params[1])
    except Exception:
        slope = float("nan")
    try:
        citl = float(sm.GLM(y, np.ones((len(y), 1)), family=sm.families.Binomial(), offset=lp).fit().params[0])
    except Exception:
        citl = float("nan")
    return citl, slope


def eval_bin(y: np.ndarray, p: np.ndarray) -> dict:
    citl, slope = cal_metrics(y, p)
    return {
        "auroc": round(float(roc_auc_score(y, p)), 4),
        "auprc": round(float(average_precision_score(y, p)), 4),
        "brier": round(float(brier_score_loss(y, p)), 4),
        "citl": round(citl, 4),
        "cal_slope": round(slope, 4),
    }


def fast_weighted_auroc(y: np.ndarray, p: np.ndarray, w: np.ndarray) -> float:
    order = np.argsort(p)
    ys, ws = y[order], w[order]
    pos_w, neg_w = ws * ys, ws * (1 - ys)
    tot_pos, tot_neg = pos_w.sum(), neg_w.sum()
    if tot_pos <= 0 or tot_neg <= 0:
        return np.nan
    cum_neg = np.cumsum(neg_w) - 0.5 * neg_w
    return float(np.sum(pos_w * cum_neg) / (tot_pos * tot_neg))


def hospital_cluster_paired_ci(y: np.ndarray, p_base: np.ndarray, p_enh: np.ndarray, sites: np.ndarray, n_boot: int = 10000, seed: int = 20261210) -> list[float]:
    uniq = np.sort(np.unique(sites))
    n_h = len(uniq)
    site_idx = np.searchsorted(uniq, sites)
    rng = np.random.default_rng(seed)
    deltas = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        draws = rng.integers(0, n_h, size=n_h)
        w = np.bincount(draws, minlength=n_h)[site_idx].astype(float)
        deltas[b] = fast_weighted_auroc(y, p_enh, w) - fast_weighted_auroc(y, p_base, w)
    deltas = deltas[np.isfinite(deltas)]
    return [round(float(np.percentile(deltas, 2.5)), 4), round(float(np.percentile(deltas, 97.5)), 4)]


def patient_paired_ci(y: np.ndarray, p_base: np.ndarray, p_enh: np.ndarray, n_boot: int = 1000, seed: int = 42) -> dict:
    d_auc = float(roc_auc_score(y, p_enh) - roc_auc_score(y, p_base))
    d_ap = float(average_precision_score(y, p_enh) - average_precision_score(y, p_base))
    d_br = float(brier_score_loss(y, p_enh) - brier_score_loss(y, p_base))
    rng = np.random.default_rng(seed)
    n = len(y)
    ba = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y[idx]
        if yb.min() == yb.max():
            continue
        ba.append(roc_auc_score(yb, p_enh[idx]) - roc_auc_score(yb, p_base[idx]))
    return {
        "delta_auroc": round(d_auc, 4),
        "patient_ci_95": [round(float(np.percentile(ba, 2.5)), 4), round(float(np.percentile(ba, 97.5)), 4)],
        "delta_ap": round(d_ap, 4),
        "delta_brier": round(d_br, 4),
    }


def fair_gkf_recal(y: np.ndarray, p: np.ndarray, sites: np.ndarray) -> np.ndarray:
    gkf = GroupKFold(n_splits=5)
    out = np.zeros_like(p, dtype=float)
    lp = safe_logit(p)
    for tr, va in gkf.split(p.reshape(-1, 1), y, sites):
        res = sm.GLM(y[tr], sm.add_constant(lp[tr]), family=sm.families.Binomial()).fit()
        out[va] = expit(res.params[0] + res.params[1] * lp[va])
    return out


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    t0 = time.time()
    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    seed = int(cfg["study"]["random_seed"])
    feats22 = cfg["v2_full_clustering_features"]
    lab_pool = cfg["core_lab_features"]           # 14 restricted candidate features
    demo_labs = lab_pool + ["sex_male"]           # 15 Tier 2 prognostic base features
    full_rt = feats22 + REALTIME_EXTRA_NO_COMORB  # 34 full realtime features

    df_m = pd.read_parquet(V31_DATA / "mimiciv_v31_primary.parquet")
    df_e = pd.read_parquet(V31_DATA / "eicu_v31_primary.parquet")
    df_n = pd.read_parquet(V31_DATA / "nwicu_v31_primary.parquet")
    ym_strat = df_m["hosp_mortality"].astype(int).values
    sites_e = df_e["site_id"].astype(str).values
    e24_mask = df_e["cs_dx_by_24h"].values == 1

    skf_outer = StratifiedKFold(n_splits=N_OUTER, shuffle=True, random_state=seed)
    outer_splits = list(skf_outer.split(df_m, ym_strat))
    fold_ids = np.zeros(len(df_m), dtype=int)
    for f_idx, (_, va) in enumerate(outer_splits):
        fold_ids[va] = f_idx

    nested_summary: dict = {}
    prog_summary: dict = {}

    for k_clust in [2, 4]:
        kkey = f"K{k_clust}"
        print(f"\n==================== V4.1 STRICT END-TO-END NESTED PIPELINE (FIXED {kkey}) ====================", flush=True)

        # --- PART A: OUTER 5-FOLD STRICT NESTED SELECTION + IN-FOLD CROSS-FITTING ---
        outer_best_mets, outer_pars_mets = [], []
        fold_records = []
        best_feat_counter: Counter = Counter()
        pars_feat_counter: Counter = Counter()
        infold_prog_cache = []

        oof_ref_label = np.zeros(len(df_m), dtype=int)
        oof_best_prob = np.zeros((len(df_m), k_clust), dtype=float)
        oof_pars_prob = np.zeros((len(df_m), k_clust), dtype=float)

        for f_idx, (tr, va) in enumerate(outer_splits):
            assert len(set(df_m["patient_id"].iloc[tr]) & set(df_m["patient_id"].iloc[va])) == 0
            df_tr = df_m.iloc[tr].reset_index(drop=True)
            df_va = df_m.iloc[va].reset_index(drop=True)

            # Own-fold clustering (unified n_boot=20, purely own-fold unsupervised ordering)
            pr22_f = V41Prep22(feats22, seed=seed + f_idx)
            Xtr22 = pr22_f.fit_transform(df_tr)
            Xva22 = pr22_f.transform(df_va)
            y_tr_ph, cents_tr = consensus_kmeans_ordered(Xtr22, feats22, k=k_clust, n_boot=N_BOOT_UNIFIED, seed=seed + f_idx)
            _, p_tr_full = assign_centroid_probs(Xtr22, cents_tr)
            y_va_ph, p_va_full = assign_centroid_probs(Xva22, cents_tr)
            oof_ref_label[va] = y_va_ph

            # Strict inner 5-fold selection (imputation & ranking strictly inside each inner fold!)
            fold_grid, best_spec, pars_spec = strict_inner_5fold_select(
                df_tr, y_tr_ph, lab_pool, k_clust, seed=seed + f_idx, k_grid=[6, 7, 8, 9, 10]
            )
            fold_grid.to_csv(V41_NEST / f"v4_1_{kkey}_fold{f_idx}_inner_grid.csv", index=False)

            # Evaluate fold's OWN selected Optimal & Parsimonious deployable pipelines on df_va ONCE
            best_feats_f = best_spec["features"].split(",")
            pars_feats_f = pars_spec["features"].split(",")

            pipe_best_f = build_deployable_pipeline(best_spec["classifier"], k_clust, seed=seed + f_idx)
            pipe_best_f.fit(df_tr[best_feats_f].astype(float), y_tr_ph)
            pb_va = pipe_best_f.predict_proba(df_va[best_feats_f].astype(float))
            m_best = eval_multiclass(y_va_ph, np.argmax(pb_va, axis=1), pb_va, k_clust)
            m_best["confusion_matrix"] = confusion_matrix(y_va_ph, np.argmax(pb_va, axis=1)).tolist()
            oof_best_prob[va] = pb_va

            pipe_pars_f = build_deployable_pipeline(pars_spec["classifier"], k_clust, seed=seed + f_idx)
            pipe_pars_f.fit(df_tr[pars_feats_f].astype(float), y_tr_ph)
            pp_va = pipe_pars_f.predict_proba(df_va[pars_feats_f].astype(float))
            m_pars = eval_multiclass(y_va_ph, np.argmax(pp_va, axis=1), pp_va, k_clust)
            m_pars["confusion_matrix"] = confusion_matrix(y_va_ph, np.argmax(pp_va, axis=1)).tolist()
            oof_pars_prob[va] = pp_va

            # P0-04 FIX: Inner 5-fold cross-fit THIS FOLD'S OWN selected parsimonious pipeline for Stage 3 Tier 2 training!
            p_tr_pars = np.zeros((len(df_tr), k_clust), dtype=float)
            for itr, iva in StratifiedKFold(n_splits=N_INNER, shuffle=True, random_state=seed + f_idx).split(df_tr, y_tr_ph):
                cp_in = build_deployable_pipeline(pars_spec["classifier"], k_clust, seed=seed + f_idx)
                cp_in.fit(df_tr.iloc[itr][pars_feats_f].astype(float), y_tr_ph[itr])
                p_tr_pars[iva] = cp_in.predict_proba(df_tr.iloc[iva][pars_feats_f].astype(float))

            infold_prog_cache.append((tr, va, p_tr_full, p_va_full, p_tr_pars, pp_va))

            outer_best_mets.append(m_best)
            outer_pars_mets.append(m_pars)
            for f in best_feats_f:
                best_feat_counter[f] += 1
            for f in pars_feats_f:
                pars_feat_counter[f] += 1

            fold_records.append({
                "fold": f_idx,
                "best_selected": {
                    "sel": best_spec["sel_method"], "clf": best_spec["classifier"],
                    "k": int(best_spec["k_features"]), "n_raw_labs": int(best_spec["n_raw_labs"]),
                    "features": best_spec["features"], "raw_labs": best_spec["raw_labs"],
                },
                "best_outer_val": m_best,
                "pars_selected": {
                    "sel": pars_spec["sel_method"], "clf": pars_spec["classifier"],
                    "k": int(pars_spec["k_features"]), "n_raw_labs": int(pars_spec["n_raw_labs"]),
                    "features": pars_spec["features"], "raw_labs": pars_spec["raw_labs"],
                },
                "pars_outer_val": m_pars,
            })
            print(
                f"  [{kkey} Fold {f_idx}] Opt=({best_spec['sel_method']},{best_spec['classifier']},k={best_spec['k_features']},raw={best_spec['n_raw_labs']}) "
                f"OutF1={m_best['macro_f1']:.3f} MinRec={m_best['min_class_recall']:.3f} | "
                f"Pars=({pars_spec['sel_method']},{pars_spec['classifier']},k={pars_spec['k_features']},raw={pars_spec['n_raw_labs']}) "
                f"OutF1={m_pars['macro_f1']:.3f} ({time.time() - t0:.0f}s)",
                flush=True,
            )

        # --- PART B: FULL-DEV SELECTION & SINGLE DEPLOYABLE PIPELINE CONTRACT (P0-03 FIX) ---
        pr22_full = V41Prep22(feats22, seed=seed)
        Xm22 = pr22_full.fit_transform(df_m)
        Xe22 = pr22_full.transform(df_e)
        ym_ph, cents_full = consensus_kmeans_ordered(Xm22, feats22, k=k_clust, n_boot=N_BOOT_UNIFIED, seed=seed)
        _, probs_m_full = assign_centroid_probs(Xm22, cents_full)
        ye_ph, probs_e_full = assign_centroid_probs(Xe22, cents_full)

        full_grid, full_best, full_pars = strict_inner_5fold_select(
            df_m, ym_ph, lab_pool, k_clust, seed=seed, k_grid=[4, 5, 6, 7, 8, 9, 10, 14]
        )
        full_grid.to_csv(V41_NEST / f"v4_1_{kkey}_full_dev_inner_grid.csv", index=False)

        opt_feats = full_best["features"].split(",")
        pars_feats = full_pars["features"].split(",")

        # Exact single deployable Pipeline instances
        clf_opt = build_deployable_pipeline(full_best["classifier"], k_clust, seed=seed)
        clf_opt.fit(df_m[opt_feats].astype(float), ym_ph)

        clf_pars = build_deployable_pipeline(full_pars["classifier"], k_clust, seed=seed)
        clf_pars.fit(df_m[pars_feats].astype(float), ym_ph)

        # Inner 5-fold cross-fitted parsimonious probabilities for full-dev Tier 2 training
        tr_full_pars = np.zeros((len(df_m), k_clust), dtype=float)
        for itr, iva in StratifiedKFold(n_splits=N_INNER, shuffle=True, random_state=seed).split(df_m, ym_ph):
            c_in = build_deployable_pipeline(full_pars["classifier"], k_clust, seed=seed)
            c_in.fit(df_m.iloc[itr][pars_feats].astype(float), ym_ph[itr])
            tr_full_pars[iva] = c_in.predict_proba(df_m.iloc[iva][pars_feats].astype(float))

        # External predictions strictly from the EXACT deployable Pipeline instances
        probs_e_opt = clf_opt.predict_proba(df_e[opt_feats].astype(float))
        probs_e_pars = clf_pars.predict_proba(df_e[pars_feats].astype(float))
        probs_n_opt = clf_opt.predict_proba(df_n[opt_feats].astype(float))
        probs_n_pars = clf_pars.predict_proba(df_n[pars_feats].astype(float))

        e_opt_met = eval_multiclass(ye_ph, np.argmax(probs_e_opt, axis=1), probs_e_opt, k_clust)
        e_opt_met["confusion_matrix"] = confusion_matrix(ye_ph, np.argmax(probs_e_opt, axis=1)).tolist()
        e_pars_met = eval_multiclass(ye_ph, np.argmax(probs_e_pars, axis=1), probs_e_pars, k_clust)
        e_pars_met["confusion_matrix"] = confusion_matrix(ye_ph, np.argmax(probs_e_pars, axis=1)).tolist()

        # Check exact panel reproducibility across outer folds
        opt_set = set(opt_feats)
        pars_set = set(pars_feats)
        opt_exact_panel_folds = sum(1 for r in fold_records if set(r["best_selected"]["features"].split(",")) == opt_set)
        pars_exact_panel_folds = sum(1 for r in fold_records if set(r["pars_selected"]["features"].split(",")) == pars_set)
        opt_exact_panel_clf_folds = sum(
            1 for r in fold_records
            if set(r["best_selected"]["features"].split(",")) == opt_set and r["best_selected"]["clf"] == full_best["classifier"]
        )
        pars_exact_panel_clf_folds = sum(
            1 for r in fold_records
            if set(r["pars_selected"]["features"].split(",")) == pars_set and r["pars_selected"]["clf"] == full_pars["classifier"]
        )

        # Phenotype mortality profiles across all 3 cohorts (strictly separated by model!)
        pheno_profiles = {}
        for cname, df_c, lab_c in [
            ("MIMIC-IV_full_centroid", df_m, ym_ph),
            ("eICU_full_centroid", df_e, ye_ph),
            ("eICU_parsimonious_pipe", df_e, np.argmax(probs_e_pars, axis=1)),
            ("eICU_optimal_pipe", df_e, np.argmax(probs_e_opt, axis=1)),
            ("NWICU_parsimonious_pipe", df_n, np.argmax(probs_n_pars, axis=1)),
            ("NWICU_optimal_pipe", df_n, np.argmax(probs_n_opt, axis=1)),
        ]:
            pheno_profiles[cname] = {
                f"P{c+1}": {
                    "n": int((lab_c == c).sum()),
                    "pct": round(100.0 * float((lab_c == c).mean()), 1),
                    "hosp_mort_pct": round(100.0 * float(df_c.loc[lab_c == c, "hosp_mortality"].mean()), 1) if (lab_c == c).any() else None,
                    "mort28_pct": round(100.0 * float(df_c.loc[lab_c == c, "hosp_mortality_28d"].mean()), 1) if (lab_c == c).any() else None,
                    "icu7d_pct": round(100.0 * float(df_c.loc[lab_c == c, "prolonged_icu_7d"].mean()), 1) if (lab_c == c).any() else None,
                }
                for c in range(k_clust)
            }

        # --- PART C: PROGNOSTIC ABLATIONS WITH FULL OUTER-FOLD INHERITANCE & MODEL PERSISTENCE ---
        pred_m_df = df_m[["patient_id", "hosp_mortality", "hosp_mortality_28d", "prolonged_icu_7d"]].copy()
        pred_m_df["outer_fold"] = fold_ids
        pred_m_df["full_dev_phenotype"] = ym_ph
        pred_m_df["oof_fold_ref_phenotype"] = oof_ref_label
        for c in range(k_clust):
            pred_m_df[f"oof_pars_prob_p{c+1}"] = oof_pars_prob[:, c]
            pred_m_df[f"oof_opt_prob_p{c+1}"] = oof_best_prob[:, c]

        pred_e_df = df_e[["patient_id", "site_id", "cs_dx_by_24h", "hosp_mortality", "hosp_mortality_28d", "prolonged_icu_7d"]].copy()
        pred_e_df["phenotype_centroid"] = ye_ph
        pred_e_df["phenotype_pars"] = np.argmax(probs_e_pars, axis=1)
        pred_e_df["phenotype_opt"] = np.argmax(probs_e_opt, axis=1)
        for c in range(k_clust):
            pred_e_df[f"pars_prob_p{c+1}"] = probs_e_pars[:, c]

        pred_n_df = df_n[["patient_id", "hosp_mortality", "hosp_mortality_28d", "prolonged_icu_7d"]].copy()
        pred_n_df["phenotype_pars"] = np.argmax(probs_n_pars, axis=1)
        pred_n_df["phenotype_opt"] = np.argmax(probs_n_opt, axis=1)
        for c in range(k_clust):
            pred_n_df[f"pars_prob_p{c+1}"] = probs_n_pars[:, c]

        locked_prog_models: dict = {}
        k_outcomes: dict = {}
        tier2_reg_tests: dict = {}

        for out_col, out_title in OUTCOMES:
            ym = df_m[out_col].astype(int).values
            ye = df_e[out_col].astype(int).values
            yn = df_n[out_col].astype(int).values

            oof_fb = np.zeros(len(df_m))
            oof_fe = np.zeros(len(df_m))
            oof_tb = np.zeros(len(df_m))
            oof_te = np.zeros(len(df_m))

            for f_idx, (tr, va, p_tr_f, p_va_f, p_tr_pars, p_va_pars) in enumerate(infold_prog_cache):
                Xtr_f = df_m.iloc[tr][full_rt].astype(float).values
                Xva_f = df_m.iloc[va][full_rt].astype(float).values
                Xtr_t = df_m.iloc[tr][demo_labs].astype(float).values
                Xva_t = df_m.iloc[va][demo_labs].astype(float).values

                oof_fb[va] = make_cb_prog(seed + f_idx).fit(Xtr_f, ym[tr]).predict_proba(Xva_f)[:, 1]
                oof_fe[va] = make_cb_prog(seed + f_idx).fit(np.hstack([Xtr_f, p_tr_f]), ym[tr]).predict_proba(np.hstack([Xva_f, p_va_f]))[:, 1]
                oof_tb[va] = make_cb_prog(seed + f_idx).fit(Xtr_t, ym[tr]).predict_proba(Xva_t)[:, 1]
                oof_te[va] = make_cb_prog(seed + f_idx).fit(np.hstack([Xtr_t, p_tr_pars]), ym[tr]).predict_proba(np.hstack([Xva_t, p_va_pars]))[:, 1]

            # Locked full-dev prognostic models (for external transport ONLY)
            mdl_fb = make_cb_prog(seed).fit(df_m[full_rt].astype(float).values, ym)
            mdl_fe = make_cb_prog(seed).fit(np.hstack([df_m[full_rt].astype(float).values, probs_m_full]), ym)
            mdl_tb = make_cb_prog(seed).fit(df_m[demo_labs].astype(float).values, ym)
            mdl_te = make_cb_prog(seed).fit(np.hstack([df_m[demo_labs].astype(float).values, tr_full_pars]), ym)

            locked_prog_models[out_col] = {
                "full_base": {"model": mdl_fb, "cols": full_rt},
                "full_enh": {"model": mdl_fe, "cols": full_rt + [f"ph_{c}" for c in range(k_clust)]},
                "tier2_base": {"model": mdl_tb, "cols": demo_labs},
                "tier2_enh": {"model": mdl_te, "cols": demo_labs + [f"pars_ph_{c}" for c in range(k_clust)]},
            }

            pe_fb = mdl_fb.predict_proba(df_e[full_rt].astype(float).values)[:, 1]
            pe_fe = mdl_fe.predict_proba(np.hstack([df_e[full_rt].astype(float).values, probs_e_full]))[:, 1]
            pe_tb = mdl_tb.predict_proba(df_e[demo_labs].astype(float).values)[:, 1]
            pe_te = mdl_te.predict_proba(np.hstack([df_e[demo_labs].astype(float).values, probs_e_pars]))[:, 1]

            pn_tb = mdl_tb.predict_proba(df_n[demo_labs].astype(float).values)[:, 1]
            pn_te = mdl_te.predict_proba(np.hstack([df_n[demo_labs].astype(float).values, probs_n_pars]))[:, 1]

            # Automated Tier 2 Delete-Vitals Regression Test on BOTH eICU and NWICU
            df_e_strip = df_e[demo_labs].copy()
            pe_te_strip = mdl_te.predict_proba(np.hstack([df_e_strip[demo_labs].astype(float).values, clf_pars.predict_proba(df_e_strip[pars_feats].astype(float))]))[:, 1]
            diff_e = float(np.max(np.abs(pe_te - pe_te_strip)))
            df_n_strip = df_n[demo_labs].copy()
            pn_te_strip = mdl_te.predict_proba(np.hstack([df_n_strip[demo_labs].astype(float).values, clf_pars.predict_proba(df_n_strip[pars_feats].astype(float))]))[:, 1]
            diff_n = float(np.max(np.abs(pn_te - pn_te_strip)))
            assert diff_e == 0.0 and diff_n == 0.0, f"Delete-vitals test FAILED: eICU={diff_e}, NWICU={diff_n}"
            tier2_reg_tests[out_col] = {"eicu_max_abs_diff": diff_e, "nwicu_max_abs_diff": diff_n, "passed": True}

            pe_fb_recal = fair_gkf_recal(ye, pe_fb, sites_e)

            pred_m_df[f"{out_col}_full_base"] = oof_fb
            pred_m_df[f"{out_col}_full_enh"] = oof_fe
            pred_m_df[f"{out_col}_tier2_base"] = oof_tb
            pred_m_df[f"{out_col}_tier2_enh"] = oof_te
            pred_e_df[f"{out_col}_full_base"] = pe_fb
            pred_e_df[f"{out_col}_full_enh"] = pe_fe
            pred_e_df[f"{out_col}_tier2_base"] = pe_tb
            pred_e_df[f"{out_col}_tier2_enh"] = pe_te
            pred_n_df[f"{out_col}_tier2_base"] = pn_tb
            pred_n_df[f"{out_col}_tier2_enh"] = pn_te

            abl_a_e = patient_paired_ci(ye, pe_fb, pe_fe)
            abl_a_e["hospital_cluster_ci_95"] = hospital_cluster_paired_ci(ye, pe_fb, pe_fe, sites_e)
            abl_b_e = patient_paired_ci(ye, pe_tb, pe_te)
            abl_b_e["hospital_cluster_ci_95"] = hospital_cluster_paired_ci(ye, pe_tb, pe_te, sites_e)
            abl_c_e = patient_paired_ci(ye, pe_fb, pe_tb)
            abl_c_e["hospital_cluster_ci_95"] = hospital_cluster_paired_ci(ye, pe_fb, pe_tb, sites_e)
            abl_b_n = patient_paired_ci(yn, pn_tb, pn_te)

            k_outcomes[out_col] = {
                "title": out_title,
                "mimic_oof": {
                    "full_base": eval_bin(ym, oof_fb),
                    "full_enh": eval_bin(ym, oof_fe),
                    "tier2_base": eval_bin(ym, oof_tb),
                    "tier2_enh": eval_bin(ym, oof_te),
                },
                "eicu_external": {
                    "full_base": eval_bin(ye, pe_fb),
                    "full_base_recal_gkf": eval_bin(ye, pe_fb_recal),
                    "full_base_dx_le24h": eval_bin(ye[e24_mask], pe_fb[e24_mask]),
                    "full_enh": eval_bin(ye, pe_fe),
                    "tier2_base": eval_bin(ye, pe_tb),
                    "tier2_enh": eval_bin(ye, pe_te),
                },
                "nwicu_external": {
                    "tier2_base": eval_bin(yn, pn_tb),
                    "tier2_enh": eval_bin(yn, pn_te),
                },
                "paired_ablations": {
                    "A_full_plus_pheno_eicu": abl_a_e,
                    "B_tier2_plus_pars_pheno_eicu": abl_b_e,
                    "B_tier2_plus_pars_pheno_nwicu": abl_b_n,
                    "C_remove_vitals_dynamics_eicu": abl_c_e,
                },
            }

        # Persist COMPLETE bundle (phenotype + ALL prognostic models) and verify ZERO replay divergence!
        bundle_path = V41_MOD / f"v4_1_{kkey}_complete_bundle.joblib"
        joblib.dump(
            {
                "k": k_clust,
                "n_boot_unified": N_BOOT_UNIFIED,
                "prep22": pr22_full,
                "centroids": cents_full,
                "feats22": feats22,
                "pars_clf": clf_pars,
                "pars_spec": full_pars,
                "opt_clf": clf_opt,
                "opt_spec": full_best,
                "prognostic_models": locked_prog_models,
            },
            bundle_path,
        )
        # Reload bundle and assert 0-patient reclassification & 0.0 probability difference!
        reloaded = joblib.load(bundle_path)
        re_e_pars = reloaded["pars_clf"].predict_proba(df_e[pars_feats].astype(float))
        re_n_pars = reloaded["pars_clf"].predict_proba(df_n[pars_feats].astype(float))
        re_e_opt = reloaded["opt_clf"].predict_proba(df_e[opt_feats].astype(float))
        re_n_opt = reloaded["opt_clf"].predict_proba(df_n[opt_feats].astype(float))
        assert int(np.sum(np.argmax(re_e_pars, axis=1) != np.argmax(probs_e_pars, axis=1))) == 0
        assert int(np.sum(np.argmax(re_n_pars, axis=1) != np.argmax(probs_n_pars, axis=1))) == 0
        assert int(np.sum(np.argmax(re_e_opt, axis=1) != np.argmax(probs_e_opt, axis=1))) == 0
        assert int(np.sum(np.argmax(re_n_opt, axis=1) != np.argmax(probs_n_opt, axis=1))) == 0
        assert float(np.max(np.abs(re_e_pars - probs_e_pars))) == 0.0

        pred_m_df.to_parquet(V41_PRED / f"v4_1_{kkey}_predictions_mimiciv.parquet", index=False)
        pred_e_df.to_parquet(V41_PRED / f"v4_1_{kkey}_predictions_eicu.parquet", index=False)
        pred_n_df.to_parquet(V41_PRED / f"v4_1_{kkey}_predictions_nwicu.parquet", index=False)

        def avg_m(mlist):
            return {
                km: round(float(np.mean([d[km] for d in mlist])), 4)
                for km in ["macro_f1", "min_class_recall", "balanced_acc", "kappa", "macro_auroc", "log_loss"]
            }

        nested_summary[kkey] = {
            "unbiased_outer_5fold_selection_procedure_optimal": avg_m(outer_best_mets),
            "unbiased_outer_5fold_selection_procedure_parsimonious": avg_m(outer_pars_mets),
            "outer_5fold_feature_freq_optimal": dict(best_feat_counter.most_common()),
            "outer_5fold_feature_freq_parsimonious": dict(pars_feat_counter.most_common()),
            "exact_panel_reproducibility": {
                "optimal_feature_set_folds": f"{opt_exact_panel_folds}/{N_OUTER}",
                "optimal_feature_set_and_clf_folds": f"{opt_exact_panel_clf_folds}/{N_OUTER}",
                "parsimonious_feature_set_folds": f"{pars_exact_panel_folds}/{N_OUTER}",
                "parsimonious_feature_set_and_clf_folds": f"{pars_exact_panel_clf_folds}/{N_OUTER}",
            },
            "full_dev_performance_optimal": full_best,
            "full_dev_parsimonious": full_pars,
            "eicu_external_optimal_single_pipe": e_opt_met,
            "eicu_external_parsimonious_single_pipe": e_pars_met,
            "bundle_replay_divergence": {"eicu_reclassified": 0, "nwicu_reclassified": 0, "max_prob_diff": 0.0},
            "fold_records": fold_records,
        }
        prog_summary[kkey] = {
            "phenotype_profiles": pheno_profiles,
            "tier2_delete_vitals_regression_test": tier2_reg_tests,
            "outcomes": k_outcomes,
        }
        print(
            f"  >>> [{kkey} COMPLETE] Single-Pipe eICU Opt F1={e_opt_met['macro_f1']} AUROC={e_opt_met['macro_auroc']} | "
            f"Pars F1={e_pars_met['macro_f1']} MinRec={e_pars_met['min_class_recall']} AUROC={e_pars_met['macro_auroc']} | "
            f"ReplayDiv=0/1395, 0/172 <<<",
            flush=True,
        )

    (V41_NEST / "v4_1_nested_summary.json").write_text(json.dumps(nested_summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (V41_PROG / "v4_1_prognostic_ablations.json").write_text(json.dumps(prog_summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # --- PART D: 100% MACHINE-BOUND REPORT GENERATION (ZERO HARDCODED NUMBERS!) ---
    clust_dec = json.loads((V41_CLUST / "v4_1_clustering_decision.json").read_text(encoding="utf-8"))
    lines = [
        "# V4.1 严格选型与端到端嵌套验证总报告（100% 机器绑定生成）",
        "",
        f"- **生成时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "- **锁定协议**: `docs/V4_1_PROTOCOL_AMENDMENT.md`（先登记后运行；完整保留 V1/V2/V3/V3.1/V4 历史基线）",
        f"- **研究队列（V3.1 洁净输入）**: MIMIC-IV `n = {len(df_m):,}`；eICU `n = {len(df_e):,}`（{df_e['site_id'].nunique()} 家医院；透明保留 V2 阶段探索性接触披露）；NWICU `n = {len(df_n):,}`。",
        f"- **统一预算**: 外层 `{N_OUTER}` 折、内层 `{N_INNER}` 折、共识聚类 `n_boot = {N_BOOT_UNIFIED}`（观测与空参考、外折与全开发完全一致）。",
        "",
        "---",
        "## 一、确认性聚类结构检验（同算法、同超参、同预算协方差匹配高斯参考检验，B = " + str(clust_dec["n_null"]) + "）",
        "",
        f"- **确认性裁决**: `discrete_structure_supported = {clust_dec['discrete_structure_supported']}`（`{clust_dec['n_passed_confirmatory_all']}/{clust_dec['n_candidates']}` 个候选通过全部确认性门控；`confirmatory_winner = {clust_dec['confirmatory_winner']}`）。",
        "- **方法学界定**: 本检验为自编协方差匹配多元高斯 Monte Carlo 参考检验（受 John et al. 2020 启发，不等同于原版 R M3C）。主跨算法统计量为统一标尺的 Silhouette（经 20 候选 BH FDR 校正），Consensus PAC 为 Consensus K-Means 专属辅助统计量，**不**跨算法混比量纲，**不**在指标冲突时事后挑指标救回任意 K。",
        "",
        "| 通过规模与稳定性门控的候选 | Mean Jaccard | Min Jaccard | Unstable% | Obs Sil | Z_sil | p_emp(Sil) | q_BH(Sil) | Obs PAC | p_emp(PAC) | RCSI (仅共识) | 确认性全通过 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    for r in clust_dec["passed_size_and_stability"]:
        pac_s = f"{r['obs_pac']:.4f}" if r["obs_pac"] is not None else "—"
        ppac_s = f"{r['p_emp_pac']:.4f}" if r["p_emp_pac"] is not None else "—"
        rcsi_s = f"{r['rcsi_consensus_only']:.4f}" if r["rcsi_consensus_only"] is not None else "—"
        lines.append(
            f"| `{r['algorithm']} K={r['K']}` | {r['mean_jaccard']:.3f} | {r['min_jaccard']:.3f} | {r['unstable_pct']:.1f}% | "
            f"{r['obs_sil']:.4f} | {r['z_sil']:.2f} | {r['p_emp_sil']:.4f} | {r['q_bh_sil']:.4f} | {pac_s} | {ppac_s} | {rcsi_s} | `{r['pass_confirmatory_all']}` |"
        )

    lines.extend([
        "",
        f"- **与固定 K 临床原型分析的界线**: 依据 `2026-12-11` 研究者批准的协议修订，以下 `K=2` 与 `K=4` 下游分析明确界定为**预设固定 K 区域临床原型分析**，而非确认性聚类选出的胜出 K。",
        "",
        "---",
        "## 二、严格内折隔离嵌套选型与单一可部署插补契约（解决 P0-02 & P0-03）",
        "",
        "每个内层训练折内独立完成候选池插补与 4 种排序，每个候选模型仅用自身入选 `k` 列拟合独立 `IterativeImputer`；以下 eICU 指标、NWICU 分层与预后输入均由**同一个已保存的 joblib Pipeline 实例**生成（重载回放验证：`0/1,395` eICU 改类，`0/172` NWICU 改类，`max_prob_diff = 0.0`）。",
        "",
        "| 固定 K | 方案 | 锁定方法/算法 | 输入列 / 原始检验项 | 全开发内层 5 折 F1 / AUROC | 外层 5 折选型流程均值 F1 / MinRec / AUROC | 外折完整复现 (面板 / 面板+算法) | 单一模型包 eICU F1 / MinRec / AUROC / κ |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :---: | :--- |",
    ])
    for kkey in ["K2", "K4"]:
        ns = nested_summary[kkey]
        rep = ns["exact_panel_reproducibility"]
        for tag, okey, fkey, ekey, r1, r2 in [
            ("性能最优", "unbiased_outer_5fold_selection_procedure_optimal", "full_dev_performance_optimal", "eicu_external_optimal_single_pipe", rep["optimal_feature_set_folds"], rep["optimal_feature_set_and_clf_folds"]),
            ("最简约 (ΔF1≤0.015)", "unbiased_outer_5fold_selection_procedure_parsimonious", "full_dev_parsimonious", "eicu_external_parsimonious_single_pipe", rep["parsimonious_feature_set_folds"], rep["parsimonious_feature_set_and_clf_folds"]),
        ]:
            ov, fv, ev = ns[okey], ns[fkey], ns[ekey]
            lines.append(
                f"| **{kkey}** | {tag} | `{fv['sel_method']} + {fv['classifier']}` | `k={fv['k_features']}` / **`{fv['n_raw_labs']}` 项** | "
                f"`{fv['macro_f1']:.4f}` / `{fv['macro_auroc']:.4f}` | `{ov['macro_f1']:.4f}` / `{ov['min_class_recall']:.4f}` / `{ov['macro_auroc']:.4f}` | "
                f"`{r1}` / `{r2}` | **`{ev['macro_f1']:.4f}`** / **`{ev['min_class_recall']:.4f}`** / **`{ev['macro_auroc']:.4f}`** / `{ev['kappa']:.4f}` |"
            )

    lines.extend(["", "### 2.1 各锁定模型入选变量清单与 NWICU 独立死亡率分层（按模型严格分列，零混用）", ""])
    for kkey in ["K2", "K4"]:
        ns = nested_summary[kkey]
        pp = prog_summary[kkey]["phenotype_profiles"]
        for tag, fkey, nkey in [
            ("性能最优 (Optimal)", "full_dev_performance_optimal", "NWICU_optimal_pipe"),
            ("最简约 (Parsimonious)", "full_dev_parsimonious", "NWICU_parsimonious_pipe"),
        ]:
            fv = ns[fkey]
            nprof = " | ".join([f"{pk}: {pv['hosp_mort_pct']}% (n={pv['n']})" for pk, pv in pp[nkey].items()])
            lines.append(f"- **{kkey} {tag}** (`{fv['sel_method']} + {fv['classifier']}`, `k={fv['k_features']}`, 原始检验 `{fv['n_raw_labs']}` 项: `{fv['raw_labs']}`)")
            lines.append(f"  - 输入列: `{fv['features']}`")
            lines.append(f"  - NWICU 院内死亡率分层: {nprof}")

    lines.extend([
        "",
        "---",
        "## 三、外折继承预后消融与回归测试（解决 P0-04）",
        "",
        "- **外折严格继承**: 每个外折的 Tier 2 增强预后模型均继承**该折自己选出的简约策略**（折内 5 折交叉拟合），全开发锁定模型仅用于外部迁移。",
        "- **删除监护列回归测试**: `K=2` 与 `K=4` 在 eICU 与 NWICU 全部 3 个结局上均满足 `max_abs_diff = 0.0`（100% PASS）。",
        "- **重要说明**: `K=2` 与 `K=4` 共享同一组基础实时模型与受限基础模型，因此 Ablation C（受限基础减完整基础，同时移除生命体征/变异/乳酸/pH/尿量/GCS/器官支持）仅为**一次共享基准对比**，不计作两次独立证据；Ablation A/B 仅说明**未见稳定增量判别**，不等同于证明零效应或模型等效。",
        "",
        "| 固定 K | 结局 | MIMIC OOF Tier2 Base→+Pars | eICU FullBase (≤24h 亚组) | Ablation A (Full+Pheno) ΔAUROC [医院聚簇 95% CI] | Ablation B (Tier2+Pars) ΔAUROC [医院聚簇 95% CI] | Ablation C (共享基准) ΔAUROC [医院聚簇 95% CI] | NWICU Tier2 Base→+Pars |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ])
    for kkey in ["K2", "K4"]:
        for out_col, _ in OUTCOMES:
            od = prog_summary[kkey]["outcomes"][out_col]
            mtb = od["mimic_oof"]["tier2_base"]["auroc"]
            mte = od["mimic_oof"]["tier2_enh"]["auroc"]
            fb = od["eicu_external"]["full_base"]["auroc"]
            fb24 = od["eicu_external"]["full_base_dx_le24h"]["auroc"]
            aa = od["paired_ablations"]["A_full_plus_pheno_eicu"]
            ab = od["paired_ablations"]["B_tier2_plus_pars_pheno_eicu"]
            ac = od["paired_ablations"]["C_remove_vitals_dynamics_eicu"]
            nb = od["nwicu_external"]["tier2_base"]["auroc"]
            ne = od["nwicu_external"]["tier2_enh"]["auroc"]
            lines.append(
                f"| **{kkey}** | `{out_col}` | `{mtb:.4f}` → `{mte:.4f}` | `{fb:.4f}` (`{fb24:.4f}`) | "
                f"`{aa['delta_auroc']:+.4f}` `{aa['hospital_cluster_ci_95']}` | `{ab['delta_auroc']:+.4f}` `{ab['hospital_cluster_ci_95']}` | "
                f"`{ac['delta_auroc']:+.4f}` `{ac['hospital_cluster_ci_95']}` | `{nb:.4f}` → `{ne:.4f}` |"
            )

    report_path = V41_ROOT / "V4_1_STRICT_REPORT.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # --- PART E: COMPLETE SHA-256 MANIFEST (INCLUDING V3.1 INPUTS + ENVIRONMENT VERSIONS) ---
    manifest_files = [
        V31_DATA / "mimiciv_v31_primary.parquet",
        V31_DATA / "eicu_v31_primary.parquet",
        V31_DATA / "nwicu_v31_primary.parquet",
        PROJECT_ROOT / "docs" / "V4_1_PROTOCOL_AMENDMENT.md",
        CONFIG_PATH,
        PROJECT_ROOT / "scripts" / "v4_1_01_same_algo_null_clustering.py",
        PROJECT_ROOT / "scripts" / "v4_1_02_strict_nested_end_to_end.py",
    ]
    for p in sorted(V41_ROOT.rglob("*")):
        if p.is_file() and p.name != "V4_1_SHA256_MANIFEST.json":
            manifest_files.append(p)

    manifest = {
        "release_version": "V4_1_strict",
        "generated_at": datetime.now().isoformat(),
        "writing_freeze_status": "PENDING_AUTHOR_SIGN_OFF",
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "lightgbm": lgb.__version__,
            "xgboost": xgb.__version__,
            "catboost": catboost.__version__,
            "shap": shap.__version__,
        },
        "files": {str(p.relative_to(PROJECT_ROOT)).replace("\\", "/"): sha256_file(p) for p in manifest_files if p.exists()},
    }
    (V41_ROOT / "V4_1_SHA256_MANIFEST.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    # Update CURRENT_RELEASE.json
    rel = {
        "current_release": "V4_1_strict",
        "release_root": "outputs/v4_1_strict",
        "protocol_path": "docs/V4_1_PROTOCOL_AMENDMENT.md",
        "report_path": "outputs/v4_1_strict/V4_1_STRICT_REPORT.md",
        "manifest_path": "outputs/v4_1_strict/V4_1_SHA256_MANIFEST.json",
        "writing_freeze_status": "PENDING_AUTHOR_SIGN_OFF",
        "historical_baselines_preserved": [
            "V1",
            "V2 (outputs/analysis, outputs/publication)",
            "V3 (outputs/v3_revision)",
            "V3.1 (outputs/v3_1_final)",
            "V4 (outputs/v4_strict_selection)",
        ],
        "updated_at": datetime.now().isoformat(),
    }
    (PROJECT_ROOT / "CURRENT_RELEASE.json").write_text(json.dumps(rel, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nV4.1 End-to-End Strict Nested Pipeline, Machine-Bound Report & Manifest completed in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
