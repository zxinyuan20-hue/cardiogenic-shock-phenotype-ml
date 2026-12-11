"""
v4_2_core.py
Importable core module for V4.2 Final G2 Closure:
  - Serializable V42Prep22 preprocessing class (no __main__ unpickling dependency)
  - Tie-aware weighted AUROC (midpoint ranks for ties, verified against sklearn roc_auc_score)
  - Exact Wilson binomial 95% CI, hospital-cluster & patient paired bootstrap CIs
  - Strict inner-5-fold nested selection with canonical sorted column ordering & full-precision selection
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
import statsmodels.api as sm
import xgboost as xgb
from catboost import CatBoostClassifier
from scipy.special import expit, logit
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
    f1_score,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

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


class V42Prep22:
    """Leak-free, cleanly importable 22-feature preprocessor."""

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


def order_clusters_unsupervised(means: np.ndarray, features: list[str]) -> np.ndarray:
    """Strictly unsupervised own-fold physiological severity ordering (ZERO outcome usage)."""
    ix = {f: i for i, f in enumerate(features)}
    sev = (
        -means[:, ix["bicarbonate_min"]]
        + means[:, ix["aniongap_std"]]
        + means[:, ix["creatinine_max"]]
        - means[:, ix["sbp_min"]]
        - means[:, ix["spo2_min"]]
    )
    return np.argsort(sev)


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


def eval_multiclass_full_prec(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray, k: int) -> dict:
    """Return full-precision metrics (no premature rounding before selection/thresholding)."""
    auroc = float(roc_auc_score(y_true, y_prob[:, 1])) if k == 2 else float(roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro"))
    rep = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    recalls = [float(rep[str(c)]["recall"]) for c in range(k)]
    return {
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "min_class_recall": float(min(recalls)),
        "per_class_recall": [round(r, 4) for r in recalls],
        "balanced_acc": float(balanced_accuracy_score(y_true, y_pred)),
        "kappa": float(cohen_kappa_score(y_true, y_pred)),
        "macro_auroc": float(auroc),
        "log_loss": float(log_loss(y_true, np.clip(y_prob, 1e-6, 1 - 1e-6), labels=list(range(k)))),
    }


def rank_features_4methods_strict(df_fit: pd.DataFrame, y_fit: np.ndarray, feat_names: list[str], k_clust: int, seed: int = 42) -> dict[str, list[str]]:
    imp_pool = IterativeImputer(random_state=seed, max_iter=10)
    X_tr = imp_pool.fit_transform(df_fit[feat_names].astype(float))
    X_sc = StandardScaler().fit_transform(X_tr)
    n_f = len(feat_names)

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

    rfe_est = lgb.LGBMClassifier(
        objective="binary" if k_clust == 2 else "multiclass",
        num_class=1 if k_clust == 2 else k_clust,
        n_estimators=70, learning_rate=0.07, num_leaves=15, random_state=seed, verbose=-1, n_jobs=2,
    )
    rfe = RFE(rfe_est, n_features_to_select=1, step=1).fit(X_tr, y_fit)
    rank_rfe = [feat_names[i] for i in np.argsort(rfe.ranking_)]

    enet = LogisticRegression(penalty="elasticnet", solver="saga", l1_ratio=0.5, C=0.5, tol=1e-3, max_iter=400, random_state=seed).fit(X_sc, y_fit)
    en_imp = np.abs(enet.coef_).mean(axis=0)
    rank_enet = [feat_names[i] for i in np.argsort(-en_imp)]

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
    n_inner: int = 5,
) -> tuple[pd.DataFrame, dict, dict]:
    """
    Leak-free inner 5-fold CV with canonical sorted column ordering & full-precision thresholding.
    """
    if k_grid is None:
        k_grid = [6, 7, 8, 9, 10]
    in_splits = list(StratifiedKFold(n_splits=n_inner, shuffle=True, random_state=seed).split(df_tr, y_tr))

    oof_store: dict[tuple[str, int, str], np.ndarray] = {
        (sm, kf, cn): np.zeros((len(df_tr), k_clust), dtype=float)
        for sm in SEL_METHODS for kf in k_grid for cn in CLF_NAMES
    }

    for in_f, (itr, iva) in enumerate(in_splits):
        df_itr = df_tr.iloc[itr].reset_index(drop=True)
        df_iva = df_tr.iloc[iva].reset_index(drop=True)
        y_itr = y_tr[itr]
        in_rankings = rank_features_4methods_strict(df_itr, y_itr, lab_pool, k_clust, seed=seed + 10 * in_f)

        imp_cache: dict[tuple[str, ...], tuple[np.ndarray, np.ndarray]] = {}
        pred_cache: dict[tuple[tuple[str, ...], str], np.ndarray] = {}

        for sm in SEL_METHODS:
            ranked = in_rankings[sm]
            for kf in k_grid:
                key_f = tuple(sorted(ranked[:kf]))  # Canonical sorted column order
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

    tr_rankings = rank_features_4methods_strict(df_tr, y_tr, lab_pool, k_clust, seed=seed)

    rows = []
    for sm in SEL_METHODS:
        ranked = tr_rankings[sm]
        for kf in k_grid:
            sub_feats_canonical = sorted(ranked[:kf])  # Canonical sorted column order matches inner CV!
            n_raw, raw_list = count_raw_labs(sub_feats_canonical)
            for cn in CLF_NAMES:
                oof_p = oof_store[(sm, kf, cn)]
                oof_pred = np.argmax(oof_p, axis=1)
                met = eval_multiclass_full_prec(y_tr, oof_pred, oof_p, k_clust)
                rows.append({
                    "sel_method": sm,
                    "k_features": kf,
                    "n_raw_labs": n_raw,
                    "classifier": cn,
                    "features": ",".join(sub_feats_canonical),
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
    """Tie-aware weighted AUROC assigning exact 0.5 credit to tied positive/negative pairs."""
    order = np.argsort(p, kind="mergesort")
    ps = p[order]
    ys = y[order]
    ws = w[order]
    pos_w = ws * ys
    neg_w = ws * (1 - ys)
    tot_pos = float(pos_w.sum())
    tot_neg = float(neg_w.sum())
    if tot_pos <= 0.0 or tot_neg <= 0.0:
        return float("nan")
    # Group exact ties in ps
    uniq_idx = np.flatnonzero(np.concatenate(([True], ps[1:] != ps[:-1], [True])))
    grp_pos = np.add.reduceat(pos_w, uniq_idx[:-1])
    grp_neg = np.add.reduceat(neg_w, uniq_idx[:-1])
    cum_neg_before = np.cumsum(grp_neg) - grp_neg
    return float(np.sum(grp_pos * (cum_neg_before + 0.5 * grp_neg)) / (tot_pos * tot_neg))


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


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> list[float]:
    if n <= 0:
        return [0.0, 0.0]
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return [round(100.0 * max(0.0, center - half), 1), round(100.0 * min(1.0, center + half), 1)]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()
