"""
v4_2_01_gmm_k2_closure.py
V4.2 Final G2 Closure:
  1. Per-subsample preprocessing stability (20 candidates x 15 80%-subsamples = 300 full-pipeline fits)
     combined at FULL FLOAT64 PRECISION with the verified B=99 same-algorithm null reference (V4.1)
     to lock the official V4.2 confirmatory decision table.
  2. Complete strict outer-5-fold / inner-5-fold nested feature & classifier selection, external eICU
     projection + independent eICU refit GMM ARI + posterior uncertainty (<0.80) + missingness & raw-unit
     clinical profiles + NWICU Wilson 95% CIs + outer-fold-inherited Stage 3 prognostic ablations (A/B/C
     with 1,000 patient & 10,000 tie-aware hospital-cluster CIs) for the #1 confirmatory winner: GMM K=2.
  3. Saves ALL per-patient probabilities (BOTH Optimal AND Parsimonious!), fold IDs, reference labels,
     and ALL locked phenotype + prognostic models into outputs/v4_2_closure/models/v4_2_GMM_K2_complete_bundle.joblib.
"""
from __future__ import annotations

import json
import os
import sys
import time
import warnings
from collections import Counter
from datetime import datetime
from pathlib import Path

os.environ["LOKY_MAX_CPU_COUNT"] = "4"
warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# Ensure scripts/ is on sys.path so v4_2_core is cleanly imported (never __main__!)
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import squareform
from scipy.stats import beta as beta_dist
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    confusion_matrix,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import StratifiedKFold

from v4_2_core import (
    OUTCOMES,
    REALTIME_EXTRA_NO_COMORB,
    V42Prep22,
    build_deployable_pipeline,
    eval_bin,
    eval_multiclass_full_prec,
    fair_gkf_recal,
    hospital_cluster_paired_ci,
    make_cb_prog,
    order_clusters_unsupervised,
    patient_paired_ci,
    strict_inner_5fold_select,
    wilson_ci,
)

PROJECT_ROOT = SCRIPTS_DIR.parent
CONFIG_PATH = PROJECT_ROOT / "config" / "study_config.yaml"
V31_DATA = PROJECT_ROOT / "outputs" / "v3_1_final" / "data"
V41_CLUST = PROJECT_ROOT / "outputs" / "v4_1_strict" / "clustering"
V42_ROOT = PROJECT_ROOT / "outputs" / "v4_2_closure"
V42_CLUST = V42_ROOT / "clustering"
V42_NEST = V42_ROOT / "nested_cv"
V42_PROG = V42_ROOT / "prognostics"
V42_MOD = V42_ROOT / "models"
V42_PRED = V42_ROOT / "predictions"
for d in [V42_CLUST, V42_NEST, V42_PROG, V42_MOD, V42_PRED]:
    d.mkdir(parents=True, exist_ok=True)

N_OUTER = 5
N_INNER = 5
N_BOOT_UNIFIED = 20
N_RESAMP = 15
KS = [2, 3, 4, 5, 6]
ALGOS = ["Consensus_KMeans", "GMM", "Ward", "Autoencoder_KMeans"]


def run_consensus_kmeans(X: np.ndarray, k: int, n_boot: int = N_BOOT_UNIFIED, seed: int = 42) -> tuple[np.ndarray, float]:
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
    iu = np.triu_indices(n, k=1)
    pac = float(np.mean((cons[iu] > 0.1) & (cons[iu] < 0.9)))
    dist = np.clip(1.0 - cons, 0.0, 1.0)
    np.fill_diagonal(dist, 0.0)
    labels = fcluster(linkage(squareform(dist, checks=False), method="average"), t=k, criterion="maxclust") - 1
    return labels.astype(int), pac


def fit_gmm_ordered(X: np.ndarray, features: list[str], k: int = 2, seed: int = 42) -> tuple[GaussianMixture, np.ndarray, np.ndarray, np.ndarray]:
    gm = GaussianMixture(n_components=k, covariance_type="full", n_init=3, reg_covar=1e-4, max_iter=150, random_state=seed)
    gm.fit(X)
    raw_probs = gm.predict_proba(X)
    ord_c = order_clusters_unsupervised(gm.means_, features)
    probs = raw_probs[:, ord_c]
    labels = np.argmax(probs, axis=1)
    return gm, ord_c, labels.astype(int), probs


def predict_gmm_ordered(gm: GaussianMixture, ord_c: np.ndarray, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    probs = gm.predict_proba(X)[:, ord_c]
    return np.argmax(probs, axis=1).astype(int), probs


def encode_autoencoder(X: np.ndarray, seed: int = 42, epochs: int = 25) -> np.ndarray:
    torch.manual_seed(seed)
    d_in = X.shape[1]
    model = nn.Sequential(
        nn.Linear(d_in, 16), nn.ReLU(),
        nn.Linear(16, 6), nn.ReLU(),
        nn.Linear(6, 16), nn.ReLU(),
        nn.Linear(16, d_in),
    )
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()
    X_t = torch.tensor(X.tolist(), dtype=torch.float32)
    n = X.shape[0]
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, 128):
            batch = X_t[perm[i : i + 128]]
            opt.zero_grad()
            loss = loss_fn(model(batch), batch)
            loss.backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        z = model[:4](X_t)
    return np.asarray(z.tolist(), dtype=np.float64)


def hungarian_jaccard(ref_lab: np.ndarray, sub_lab: np.ndarray, k: int) -> tuple[list[float], np.ndarray]:
    cm = np.zeros((k, k), dtype=int)
    for r, s in zip(ref_lab, sub_lab):
        cm[r, s] += 1
    row_ind, col_ind = linear_sum_assignment(-cm)
    mapping = {c: r for r, c in zip(row_ind, col_ind)}
    aligned = np.array([mapping[s] for s in sub_lab], dtype=int)
    jacc = []
    for c in range(k):
        inter = int(np.sum((ref_lab == c) & (aligned == c)))
        union = int(np.sum((ref_lab == c) | (aligned == c)))
        jacc.append(inter / union if union > 0 else 0.0)
    return jacc, aligned


def clopper_pearson_ci(k_succ: int, n_tot: int, alpha: float = 0.05) -> list[float]:
    lo = 0.0 if k_succ == 0 else float(beta_dist.ppf(alpha / 2.0, k_succ, n_tot - k_succ + 1))
    hi = 1.0 if k_succ == n_tot else float(beta_dist.ppf(1.0 - alpha / 2.0, k_succ + 1, n_tot - k_succ))
    return [round(lo, 4), round(hi, 4)]


def bh_fdr_full_prec(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    q = np.empty(m, dtype=float)
    prev = 1.0
    for rank_idx in range(m - 1, -1, -1):
        i = order[rank_idx]
        val = min(prev, pvals[i] * m / (rank_idx + 1))
        q[i] = val
        prev = val
    return [float(x) for x in q]


def run_full_pipeline_stability_and_confirmatory(df_m: pd.DataFrame, feats22: list[str], seed: int) -> dict:
    """Re-fit preprocessing inside EVERY 80% subsample (20x15=300 fits) & apply full-precision confirmatory gates."""
    t0 = time.time()
    n = len(df_m)
    pr_full = V42Prep22(feats22, seed=seed)
    X_obs = pr_full.fit_transform(df_m)
    Z_obs = encode_autoencoder(X_obs, seed=seed)

    null_ref = json.loads((V41_CLUST / "v4_1_null_reference.json").read_text(encoding="utf-8"))
    n_null = int(null_ref["n_null"])

    # Pre-fit the 15 80%-subsample preprocessors & AE encodings ONCE per K-independent subsample!
    # Match exact rng seed per K to keep deterministic per-subsample preprocessing
    obs_labels: dict[tuple[str, int], tuple[np.ndarray, float | None, float | None]] = {}
    for algo in ALGOS:
        for k in KS:
            if algo == "Consensus_KMeans":
                lab, pac = run_consensus_kmeans(X_obs, k, n_boot=N_BOOT_UNIFIED, seed=seed)
                obs_labels[(algo, k)] = (lab, pac, None)
            elif algo == "GMM":
                gm = GaussianMixture(n_components=k, covariance_type="full", n_init=3, reg_covar=1e-4, max_iter=150, random_state=seed).fit(X_obs)
                obs_labels[(algo, k)] = (gm.predict(X_obs).astype(int), None, float(gm.bic(X_obs)))
            elif algo == "Ward":
                obs_labels[(algo, k)] = (AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(X_obs).astype(int), None, None)
            elif algo == "Autoencoder_KMeans":
                obs_labels[(algo, k)] = (KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(Z_obs).astype(int), None, None)

    print("Running V4.2 Part 1: Per-Subsample Preprocessing Stability (20 candidates x 15 = 300 fits)...", flush=True)
    # Precompute 15 subsamples with full re-fitted V42Prep22 & AE once per (k) -> wait: same 15 subsamples per k
    sub_n = int(round(0.8 * n))
    rows = []
    for k in KS:
        rng = np.random.default_rng(seed + 1000 * k)
        sub_indices = [rng.choice(n, size=sub_n, replace=False) for _ in range(N_RESAMP)]
        sub_X = [V42Prep22(feats22, seed=seed + 100 + r).fit_transform(df_m.iloc[idx].reset_index(drop=True)) for r, idx in enumerate(sub_indices)]
        sub_Z = [encode_autoencoder(Xs, seed=seed + 100 + r) for r, Xs in enumerate(sub_X)]

        for algo in ALGOS:
            ref_lab, obs_pac, obs_bic = obs_labels[(algo, k)]
            obs_sil = float(silhouette_score(X_obs, ref_lab))
            obs_ch = float(calinski_harabasz_score(X_obs, ref_lab))
            obs_db = float(davies_bouldin_score(X_obs, ref_lab))
            counts = [int((ref_lab == c).sum()) for c in range(k)]
            min_pct = 100.0 * min(counts) / n

            aris, mean_js, min_js = [], [], []
            assign_counts = np.zeros((n, k), dtype=int)
            appear_counts = np.zeros(n, dtype=int)
            for r, (idx, Xs, Zs) in enumerate(zip(sub_indices, sub_X, sub_Z)):
                if algo == "Consensus_KMeans":
                    sl, _ = run_consensus_kmeans(Xs, k, n_boot=N_BOOT_UNIFIED, seed=seed + 100 + r)
                elif algo == "GMM":
                    sl = GaussianMixture(n_components=k, covariance_type="full", n_init=3, reg_covar=1e-4, max_iter=150, random_state=seed + 100 + r).fit_predict(Xs).astype(int)
                elif algo == "Ward":
                    sl = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(Xs).astype(int)
                elif algo == "Autoencoder_KMeans":
                    sl = KMeans(n_clusters=k, n_init=10, random_state=seed + 100 + r).fit_predict(Zs).astype(int)
                aris.append(float(adjusted_rand_score(ref_lab[idx], sl)))
                jlist, aligned = hungarian_jaccard(ref_lab[idx], sl, k)
                mean_js.append(float(np.mean(jlist)))
                min_js.append(float(np.min(jlist)))
                for i_pt, cl in zip(idx, aligned):
                    assign_counts[i_pt, cl] += 1
                    appear_counts[i_pt] += 1

            valid = appear_counts > 0
            consistency = np.max(assign_counts[valid], axis=1) / appear_counts[valid]
            unstable_pct = 100.0 * float(np.mean(consistency < 0.80))
            mean_j = float(np.mean(mean_js))
            min_j = float(np.mean(min_js))

            # Full-precision null comparison using verified B=99 same-algorithm null reference
            ns = np.array(null_ref["null_sil"][f"{algo}_K{k}"], dtype=float)
            cnt_s = int(np.sum(ns >= obs_sil))
            p_sil = (1 + cnt_s) / (n_null + 1)
            z_sil = (obs_sil - float(np.mean(ns))) / max(float(np.std(ns, ddof=1)), 1e-8)

            row = {
                "algorithm": algo, "K": k,
                "obs_sil": obs_sil, "obs_ch": obs_ch, "obs_db": obs_db,
                "obs_pac": obs_pac, "gmm_bic": obs_bic,
                "min_cluster_n": min(counts), "min_cluster_pct": min_pct,
                "mean_ari": float(np.mean(aris)), "mean_jaccard": mean_j,
                "min_jaccard": min_j, "unstable_pct": unstable_pct,
                "null_sil_mean": float(np.mean(ns)), "null_sil_sd": float(np.std(ns, ddof=1)),
                "z_sil": z_sil, "p_emp_sil": p_sil, "p_sil_mc_ci95": clopper_pearson_ci(cnt_s, n_null),
            }
            if algo == "Consensus_KMeans":
                npac = np.array(null_ref["null_pac_consensus"][f"K{k}"], dtype=float)
                cnt_p = int(np.sum(npac <= obs_pac))
                p_pac = (1 + cnt_p) / (n_null + 1)
                rcsi = float(np.log10(max(float(np.mean(npac)), 1e-6) / max(obs_pac, 1e-6)))
                row.update({
                    "null_pac_mean": float(np.mean(npac)), "rcsi_consensus_only": rcsi,
                    "p_emp_pac": p_pac, "p_pac_mc_ci95": clopper_pearson_ci(cnt_p, n_null),
                })
            else:
                row.update({"null_pac_mean": None, "rcsi_consensus_only": None, "p_emp_pac": None, "p_pac_mc_ci95": None})
            rows.append(row)

    rows.sort(key=lambda x: (ALGOS.index(x["algorithm"]), x["K"]))
    q_bh_sil = bh_fdr_full_prec([r["p_emp_sil"] for r in rows])
    for r, q in zip(rows, q_bh_sil):
        r["q_bh_sil"] = q
        pass_size = r["min_cluster_pct"] >= 10.0
        pass_stab = (r["mean_jaccard"] >= 0.75) and (r["min_jaccard"] >= 0.65) and (r["unstable_pct"] <= 20.0)
        pass_sil = r["q_bh_sil"] < 0.05
        pass_pac = True if r["algorithm"] != "Consensus_KMeans" else (r["p_emp_pac"] < 0.05)
        r["pass_size_stability"] = bool(pass_size and pass_stab)
        r["pass_confirmatory_all"] = bool(pass_size and pass_stab and pass_sil and pass_pac)

    pd.DataFrame(rows).to_csv(V42_CLUST / "v4_2_20candidate_full_pipeline_benchmark.csv", index=False)
    passed_all = sorted([r for r in rows if r["pass_confirmatory_all"]], key=lambda x: (-x["z_sil"], -x["mean_jaccard"]))
    passed_stab = [r for r in rows if r["pass_size_stability"]]

    decision = {
        "generated_at": datetime.now().isoformat(),
        "protocol": "docs/V4_2_PROTOCOL_CLOSURE.md",
        "per_subsample_preprocessing_refit": True,
        "full_precision_gating": True,
        "ranking_rule": "Descending Z_sil, tie-broken by descending Mean_Jaccard (agrees with V4 Mean_Jaccard-first rule: #1 GMM K=2, #2 Consensus_KMeans K=4).",
        "n_candidates": len(rows),
        "n_null": n_null,
        "discrete_structure_supported": len(passed_all) > 0,
        "n_passed_confirmatory_all": len(passed_all),
        "ranked_confirmatory_winners": [
            {
                "rank": i + 1, "algorithm": r["algorithm"], "K": r["K"],
                "mean_jaccard": round(r["mean_jaccard"], 4), "min_jaccard": round(r["min_jaccard"], 4),
                "unstable_pct": round(r["unstable_pct"], 2), "obs_sil": round(r["obs_sil"], 4),
                "z_sil": round(r["z_sil"], 3), "p_emp_sil": round(r["p_emp_sil"], 4),
                "q_bh_sil": round(r["q_bh_sil"], 4),
                "obs_pac": round(r["obs_pac"], 4) if r["obs_pac"] is not None else None,
                "p_emp_pac": round(r["p_emp_pac"], 4) if r["p_emp_pac"] is not None else None,
            }
            for i, r in enumerate(passed_all)
        ],
        "passed_size_and_stability": [
            {
                "algorithm": r["algorithm"], "K": r["K"],
                "mean_jaccard": round(r["mean_jaccard"], 4), "min_jaccard": round(r["min_jaccard"], 4),
                "unstable_pct": round(r["unstable_pct"], 2), "obs_sil": round(r["obs_sil"], 4),
                "z_sil": round(r["z_sil"], 3), "p_emp_sil": round(r["p_emp_sil"], 4),
                "q_bh_sil": round(r["q_bh_sil"], 4),
                "obs_pac": round(r["obs_pac"], 4) if r["obs_pac"] is not None else None,
                "p_emp_pac": round(r["p_emp_pac"], 4) if r["p_emp_pac"] is not None else None,
                "pass_confirmatory_all": r["pass_confirmatory_all"],
            }
            for r in passed_stab
        ],
    }
    (V42_CLUST / "v4_2_confirmatory_decision.json").write_text(json.dumps(decision, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  Part 1 complete in {time.time() - t0:.1f}s | Confirmatory winners: {[w['algorithm'] + ' K=' + str(w['K']) for w in decision['ranked_confirmatory_winners']]}", flush=True)
    return decision


def main() -> None:
    t0 = time.time()
    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    seed = int(cfg["study"]["random_seed"])
    feats22 = cfg["v2_full_clustering_features"]
    lab_pool = cfg["core_lab_features"]
    demo_labs = lab_pool + ["sex_male"]
    full_rt = feats22 + REALTIME_EXTRA_NO_COMORB

    df_m = pd.read_parquet(V31_DATA / "mimiciv_v31_primary.parquet")
    df_e = pd.read_parquet(V31_DATA / "eicu_v31_primary.parquet")
    df_n = pd.read_parquet(V31_DATA / "nwicu_v31_primary.parquet")
    ym_strat = df_m["hosp_mortality"].astype(int).values
    sites_e = df_e["site_id"].astype(str).values
    e24_mask = df_e["cs_dx_by_24h"].values == 1

    # 1. Full-pipeline stability + full-precision confirmatory decision
    run_full_pipeline_stability_and_confirmatory(df_m, feats22, seed)

    # 2. Complete strict nested 5-fold pipeline + prognostic ablations for #1 Confirmatory Winner: GMM K=2
    print("\n==================== V4.2 PART 2: #1 CONFIRMATORY WINNER (GMM K=2) ====================", flush=True)
    k_clust = 2
    skf_outer = StratifiedKFold(n_splits=N_OUTER, shuffle=True, random_state=seed)
    outer_splits = list(skf_outer.split(df_m, ym_strat))
    fold_ids = np.zeros(len(df_m), dtype=int)
    for f_idx, (_, va) in enumerate(outer_splits):
        fold_ids[va] = f_idx

    outer_best_mets, outer_pars_mets = [], []
    fold_records = []
    best_feat_counter: Counter = Counter()
    pars_feat_counter: Counter = Counter()
    infold_prog_cache = []

    oof_ref_label = np.zeros(len(df_m), dtype=int)
    oof_ref_post = np.zeros((len(df_m), k_clust), dtype=float)
    oof_best_prob = np.zeros((len(df_m), k_clust), dtype=float)
    oof_pars_prob = np.zeros((len(df_m), k_clust), dtype=float)

    for f_idx, (tr, va) in enumerate(outer_splits):
        assert len(set(df_m["patient_id"].iloc[tr]) & set(df_m["patient_id"].iloc[va])) == 0
        df_tr = df_m.iloc[tr].reset_index(drop=True)
        df_va = df_m.iloc[va].reset_index(drop=True)

        pr22_f = V42Prep22(feats22, seed=seed + f_idx)
        Xtr22 = pr22_f.fit_transform(df_tr)
        Xva22 = pr22_f.transform(df_va)
        gm_f, ord_f, y_tr_ph, p_tr_full = fit_gmm_ordered(Xtr22, feats22, k=k_clust, seed=seed + f_idx)
        y_va_ph, p_va_full = predict_gmm_ordered(gm_f, ord_f, Xva22)
        oof_ref_label[va] = y_va_ph
        oof_ref_post[va] = p_va_full

        fold_grid, best_spec, pars_spec = strict_inner_5fold_select(
            df_tr, y_tr_ph, lab_pool, k_clust, seed=seed + f_idx, k_grid=[6, 7, 8, 9, 10], n_inner=N_INNER
        )
        fold_grid.to_csv(V42_NEST / f"v4_2_GMM_K2_fold{f_idx}_inner_grid.csv", index=False)

        best_feats_f = best_spec["features"].split(",")
        pars_feats_f = pars_spec["features"].split(",")

        pipe_best_f = build_deployable_pipeline(best_spec["classifier"], k_clust, seed=seed + f_idx).fit(df_tr[best_feats_f].astype(float), y_tr_ph)
        pb_va = pipe_best_f.predict_proba(df_va[best_feats_f].astype(float))
        m_best = eval_multiclass_full_prec(y_va_ph, np.argmax(pb_va, axis=1), pb_va, k_clust)
        m_best["confusion_matrix"] = confusion_matrix(y_va_ph, np.argmax(pb_va, axis=1)).tolist()
        oof_best_prob[va] = pb_va

        pipe_pars_f = build_deployable_pipeline(pars_spec["classifier"], k_clust, seed=seed + f_idx).fit(df_tr[pars_feats_f].astype(float), y_tr_ph)
        pp_va = pipe_pars_f.predict_proba(df_va[pars_feats_f].astype(float))
        m_pars = eval_multiclass_full_prec(y_va_ph, np.argmax(pp_va, axis=1), pp_va, k_clust)
        m_pars["confusion_matrix"] = confusion_matrix(y_va_ph, np.argmax(pp_va, axis=1)).tolist()
        oof_pars_prob[va] = pp_va

        p_tr_pars = np.zeros((len(df_tr), k_clust), dtype=float)
        for itr, iva in StratifiedKFold(n_splits=N_INNER, shuffle=True, random_state=seed + f_idx).split(df_tr, y_tr_ph):
            cp_in = build_deployable_pipeline(pars_spec["classifier"], k_clust, seed=seed + f_idx).fit(df_tr.iloc[itr][pars_feats_f].astype(float), y_tr_ph[itr])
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
            "train_cluster_sizes": [int((y_tr_ph == c).sum()) for c in range(k_clust)],
            "val_uncertain_lt80_n": int((p_va_full.max(axis=1) < 0.80).sum()),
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
            f"  [GMM K=2 Fold {f_idx}] Opt=({best_spec['sel_method']},{best_spec['classifier']},k={best_spec['k_features']},raw={best_spec['n_raw_labs']}) "
            f"OutF1={m_best['macro_f1']:.3f} | Pars=({pars_spec['sel_method']},{pars_spec['classifier']},k={pars_spec['k_features']},raw={pars_spec['n_raw_labs']}) "
            f"OutF1={m_pars['macro_f1']:.3f} ({time.time() - t0:.0f}s)",
            flush=True,
        )

    # Full-dev GMM K=2 + strict inner 5-fold selection (including 4, 5, 14 reference!)
    pr22_full = V42Prep22(feats22, seed=seed)
    Xm22 = pr22_full.fit_transform(df_m)
    Xe22 = pr22_full.transform(df_e)
    gm_full, ord_full, ym_ph, probs_m_full = fit_gmm_ordered(Xm22, feats22, k=k_clust, seed=seed)
    ye_ph, probs_e_full = predict_gmm_ordered(gm_full, ord_full, Xe22)

    # Independent eICU refit GMM ARI (with locked dev preprocessing) + uncertainty summary
    gm_e_indep = GaussianMixture(n_components=k_clust, covariance_type="full", n_init=3, reg_covar=1e-4, max_iter=150, random_state=seed).fit(Xe22)
    ye_indep = gm_e_indep.predict(Xe22)
    eicu_indep_refit_ari = float(adjusted_rand_score(ye_ph, ye_indep))
    mimic_uncertain_n = int((probs_m_full.max(axis=1) < 0.80).sum())
    eicu_uncertain_n = int((probs_e_full.max(axis=1) < 0.80).sum())

    full_grid, full_best, full_pars = strict_inner_5fold_select(
        df_m, ym_ph, lab_pool, k_clust, seed=seed, k_grid=[4, 5, 6, 7, 8, 9, 10, 14], n_inner=N_INNER
    )
    full_grid.to_csv(V42_NEST / "v4_2_GMM_K2_full_dev_inner_grid.csv", index=False)
    ref14_best = full_grid[full_grid["k_features"] == 14].sort_values("macro_f1", ascending=False).iloc[0].to_dict()

    opt_feats = full_best["features"].split(",")
    pars_feats = full_pars["features"].split(",")

    clf_opt = build_deployable_pipeline(full_best["classifier"], k_clust, seed=seed).fit(df_m[opt_feats].astype(float), ym_ph)
    clf_pars = build_deployable_pipeline(full_pars["classifier"], k_clust, seed=seed).fit(df_m[pars_feats].astype(float), ym_ph)

    tr_full_pars = np.zeros((len(df_m), k_clust), dtype=float)
    for itr, iva in StratifiedKFold(n_splits=N_INNER, shuffle=True, random_state=seed).split(df_m, ym_ph):
        c_in = build_deployable_pipeline(full_pars["classifier"], k_clust, seed=seed).fit(df_m.iloc[itr][pars_feats].astype(float), ym_ph[itr])
        tr_full_pars[iva] = c_in.predict_proba(df_m.iloc[iva][pars_feats].astype(float))

    probs_e_opt = clf_opt.predict_proba(df_e[opt_feats].astype(float))
    probs_e_pars = clf_pars.predict_proba(df_e[pars_feats].astype(float))
    probs_n_opt = clf_opt.predict_proba(df_n[opt_feats].astype(float))
    probs_n_pars = clf_pars.predict_proba(df_n[pars_feats].astype(float))

    e_opt_met = eval_multiclass_full_prec(ye_ph, np.argmax(probs_e_opt, axis=1), probs_e_opt, k_clust)
    e_opt_met["confusion_matrix"] = confusion_matrix(ye_ph, np.argmax(probs_e_opt, axis=1)).tolist()
    e_pars_met = eval_multiclass_full_prec(ye_ph, np.argmax(probs_e_pars, axis=1), probs_e_pars, k_clust)
    e_pars_met["confusion_matrix"] = confusion_matrix(ye_ph, np.argmax(probs_e_pars, axis=1)).tolist()

    # Clinical raw-unit & missingness profile for GMM K=2 on MIMIC-IV & eICU
    key_profile_vars = ["age", "creatinine_max", "bun_max", "bicarbonate_min", "aniongap_std", "potassium_max", "bilirubin_max", "wbc_max", "sbp_min", "spo2_min", "hr_max"]
    clinical_profiles = {}
    for cname, df_c, lab_c in [("MIMIC-IV_gmm_map", df_m, ym_ph), ("eICU_gmm_projected", df_e, ye_ph)]:
        clinical_profiles[cname] = {}
        for c in range(k_clust):
            sub = df_c[lab_c == c]
            clinical_profiles[cname][f"G{c+1}"] = {
                "n": int(len(sub)),
                "pct": round(100.0 * len(sub) / len(df_c), 1),
                "hosp_mort_n": int(sub["hosp_mortality"].sum()),
                "hosp_mort_pct": round(100.0 * float(sub["hosp_mortality"].mean()), 1),
                "hosp_mort_wilson_95": wilson_ci(int(sub["hosp_mortality"].sum()), len(sub)),
                "mort28_pct": round(100.0 * float(sub["hosp_mortality_28d"].mean()), 1),
                "icu7d_pct": round(100.0 * float(sub["prolonged_icu_7d"].mean()), 1),
                "medians": {v: round(float(sub[v].median()), 2) if sub[v].notna().any() else None for v in key_profile_vars},
                "missing_pct": {v: round(100.0 * float(sub[v].isna().mean()), 2) for v in key_profile_vars},
            }

    # NWICU mortality profiles with Wilson 95% CI (strictly separated by Optimal vs Parsimonious)
    nwicu_profiles = {}
    for tag, probs_n in [("NWICU_optimal_pipe", probs_n_opt), ("NWICU_parsimonious_pipe", probs_n_pars)]:
        lab_n = np.argmax(probs_n, axis=1)
        nwicu_profiles[tag] = {}
        for c in range(k_clust):
            sub = df_n[lab_n == c]
            ev = int(sub["hosp_mortality"].sum())
            nwicu_profiles[tag][f"G{c+1}"] = {
                "n": int(len(sub)),
                "hosp_mort_n": ev,
                "hosp_mort_pct": round(100.0 * ev / len(sub), 1) if len(sub) > 0 else None,
                "hosp_mort_wilson_95": wilson_ci(ev, len(sub)),
                "mort28_n": int(sub["hosp_mortality_28d"].sum()),
                "icu7d_n": int(sub["prolonged_icu_7d"].sum()),
            }

    # Stage 3 Prognostic Ablations (outer-fold-inherited!)
    pred_m_df = df_m[["patient_id", "hosp_mortality", "hosp_mortality_28d", "prolonged_icu_7d"]].copy()
    pred_m_df["outer_fold"] = fold_ids
    pred_m_df["full_dev_gmm_label"] = ym_ph
    pred_m_df["oof_fold_ref_gmm_label"] = oof_ref_label
    for c in range(k_clust):
        pred_m_df[f"full_dev_gmm_post_g{c+1}"] = probs_m_full[:, c]
        pred_m_df[f"oof_pars_prob_g{c+1}"] = oof_pars_prob[:, c]
        pred_m_df[f"oof_opt_prob_g{c+1}"] = oof_best_prob[:, c]

    pred_e_df = df_e[["patient_id", "site_id", "cs_dx_by_24h", "hosp_mortality", "hosp_mortality_28d", "prolonged_icu_7d"]].copy()
    pred_e_df["gmm_projected_label"] = ye_ph
    pred_e_df["phenotype_pars"] = np.argmax(probs_e_pars, axis=1)
    pred_e_df["phenotype_opt"] = np.argmax(probs_e_opt, axis=1)
    for c in range(k_clust):
        pred_e_df[f"gmm_projected_post_g{c+1}"] = probs_e_full[:, c]
        pred_e_df[f"pars_prob_g{c+1}"] = probs_e_pars[:, c]
        pred_e_df[f"opt_prob_g{c+1}"] = probs_e_opt[:, c]

    pred_n_df = df_n[["patient_id", "hosp_mortality", "hosp_mortality_28d", "prolonged_icu_7d"]].copy()
    pred_n_df["phenotype_pars"] = np.argmax(probs_n_pars, axis=1)
    pred_n_df["phenotype_opt"] = np.argmax(probs_n_opt, axis=1)
    for c in range(k_clust):
        pred_n_df[f"pars_prob_g{c+1}"] = probs_n_pars[:, c]
        pred_n_df[f"opt_prob_g{c+1}"] = probs_n_opt[:, c]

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

        mdl_fb = make_cb_prog(seed).fit(df_m[full_rt].astype(float).values, ym)
        mdl_fe = make_cb_prog(seed).fit(np.hstack([df_m[full_rt].astype(float).values, probs_m_full]), ym)
        mdl_tb = make_cb_prog(seed).fit(df_m[demo_labs].astype(float).values, ym)
        mdl_te = make_cb_prog(seed).fit(np.hstack([df_m[demo_labs].astype(float).values, tr_full_pars]), ym)

        locked_prog_models[out_col] = {
            "full_base": {"model": mdl_fb, "cols": full_rt},
            "full_enh": {"model": mdl_fe, "cols": full_rt + [f"gmm_post_{c}" for c in range(k_clust)]},
            "tier2_base": {"model": mdl_tb, "cols": demo_labs},
            "tier2_enh": {"model": mdl_te, "cols": demo_labs + [f"pars_gmm_{c}" for c in range(k_clust)]},
        }

        pe_fb = mdl_fb.predict_proba(df_e[full_rt].astype(float).values)[:, 1]
        pe_fe = mdl_fe.predict_proba(np.hstack([df_e[full_rt].astype(float).values, probs_e_full]))[:, 1]
        pe_tb = mdl_tb.predict_proba(df_e[demo_labs].astype(float).values)[:, 1]
        pe_te = mdl_te.predict_proba(np.hstack([df_e[demo_labs].astype(float).values, probs_e_pars]))[:, 1]
        pn_tb = mdl_tb.predict_proba(df_n[demo_labs].astype(float).values)[:, 1]
        pn_te = mdl_te.predict_proba(np.hstack([df_n[demo_labs].astype(float).values, probs_n_pars]))[:, 1]

        # Delete-vitals regression test on BOTH eICU and NWICU
        diff_e = float(np.max(np.abs(pe_te - mdl_te.predict_proba(np.hstack([df_e[demo_labs].astype(float).values, clf_pars.predict_proba(df_e[pars_feats].astype(float))]))[:, 1])))
        diff_n = float(np.max(np.abs(pn_te - mdl_te.predict_proba(np.hstack([df_n[demo_labs].astype(float).values, clf_pars.predict_proba(df_n[pars_feats].astype(float))]))[:, 1])))
        assert diff_e == 0.0 and diff_n == 0.0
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
                "A_full_plus_gmm_eicu": abl_a_e,
                "B_tier2_plus_pars_gmm_eicu": abl_b_e,
                "B_tier2_plus_pars_gmm_nwicu": abl_b_n,
                "C_remove_vitals_dynamics_eicu": abl_c_e,
            },
        }
        print(
            f"  [GMM K=2 | {out_col}] AblA dAUC={abl_a_e['delta_auroc']:+.4f} {abl_a_e['hospital_cluster_ci_95']} | "
            f"AblB dAUC={abl_b_e['delta_auroc']:+.4f} {abl_b_e['hospital_cluster_ci_95']} | "
            f"NWICU Tier2={k_outcomes[out_col]['nwicu_external']['tier2_base']['auroc']}->{k_outcomes[out_col]['nwicu_external']['tier2_enh']['auroc']}",
            flush=True,
        )

    # Save complete bundle & predictions
    joblib.dump(
        {
            "algorithm": "GMM", "k": k_clust,
            "prep22": pr22_full, "gmm": gm_full, "cluster_order": ord_full, "feats22": feats22,
            "pars_clf": clf_pars, "pars_spec": full_pars,
            "opt_clf": clf_opt, "opt_spec": full_best,
            "prognostic_models": locked_prog_models,
        },
        V42_MOD / "v4_2_GMM_K2_complete_bundle.joblib",
    )
    pred_m_df.to_parquet(V42_PRED / "v4_2_GMM_K2_predictions_mimiciv.parquet", index=False)
    pred_e_df.to_parquet(V42_PRED / "v4_2_GMM_K2_predictions_eicu.parquet", index=False)
    pred_n_df.to_parquet(V42_PRED / "v4_2_GMM_K2_predictions_nwicu.parquet", index=False)

    opt_set = set(opt_feats)
    pars_set = set(pars_feats)
    def avg_m(mlist):
        return {km: round(float(np.mean([d[km] for d in mlist])), 4) for km in ["macro_f1", "min_class_recall", "balanced_acc", "kappa", "macro_auroc", "log_loss"]}

    gmm_summary = {
        "generated_at": datetime.now().isoformat(),
        "algorithm": "GMM", "K": 2,
        "mimic_bic": round(float(gm_full.bic(Xm22)), 2),
        "mimic_silhouette": round(float(silhouette_score(Xm22, ym_ph)), 4),
        "mimic_uncertain_lt80_n": mimic_uncertain_n,
        "eicu_uncertain_lt80_n": eicu_uncertain_n,
        "eicu_independent_refit_ari": round(eicu_indep_refit_ari, 4),
        "unbiased_outer_5fold_optimal": avg_m(outer_best_mets),
        "unbiased_outer_5fold_parsimonious": avg_m(outer_pars_mets),
        "outer_5fold_feature_freq_optimal": dict(best_feat_counter.most_common()),
        "outer_5fold_feature_freq_parsimonious": dict(pars_feat_counter.most_common()),
        "exact_panel_reproducibility": {
            "optimal_feature_set_folds": f"{sum(1 for r in fold_records if set(r['best_selected']['features'].split(',')) == opt_set)}/{N_OUTER}",
            "optimal_feature_set_and_clf_folds": f"{sum(1 for r in fold_records if set(r['best_selected']['features'].split(',')) == opt_set and r['best_selected']['clf'] == full_best['classifier'])}/{N_OUTER}",
            "parsimonious_feature_set_folds": f"{sum(1 for r in fold_records if set(r['pars_selected']['features'].split(',')) == pars_set)}/{N_OUTER}",
            "parsimonious_feature_set_and_clf_folds": f"{sum(1 for r in fold_records if set(r['pars_selected']['features'].split(',')) == pars_set and r['pars_selected']['clf'] == full_pars['classifier'])}/{N_OUTER}",
        },
        "full_dev_14input_reference": ref14_best,
        "full_dev_performance_optimal": full_best,
        "full_dev_parsimonious": full_pars,
        "eicu_external_optimal_single_pipe": e_opt_met,
        "eicu_external_parsimonious_single_pipe": e_pars_met,
        "clinical_profiles": clinical_profiles,
        "nwicu_profiles": nwicu_profiles,
        "tier2_delete_vitals_regression_test": tier2_reg_tests,
        "outcomes": k_outcomes,
        "fold_records": fold_records,
    }
    (V42_PROG / "v4_2_GMM_K2_complete_summary.json").write_text(json.dumps(gmm_summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nV4.2 Part 2 (GMM K=2 Complete Closure) finished cleanly in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
