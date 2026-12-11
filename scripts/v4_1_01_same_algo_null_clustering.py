"""
v4_1_01_same_algo_null_clustering.py
V4.1 Stage 1 (Resolves P0-01):
  - Same-algorithm, same-hyperparameter, same-budget (n_boot=20, n_null=99)
    covariance-matched Gaussian Monte Carlo reference test across ALL 20 candidates
    (Consensus_KMeans, GMM, Ward, Autoencoder_KMeans x K=2..6) on MIMIC-IV (100% outcome-blind & eICU-blind).
  - Unified primary structure statistic across all 4 families: Silhouette (Z_sil, empirical P, 95% Clopper-Pearson CI).
  - Secondary Consensus-only statistic: PAC (empirical P, RCSI, 95% Clopper-Pearson CI) — NEVER compared on same scale as Z_sil.
  - Multiplicity adjustment across all 20 candidates: Benjamini-Hochberg FDR q_BH (and Bonferroni reference).
  - Explicit negative exit path: discrete_structure_supported=False if 0/20 pass all confirmatory gates.
Outputs:
  outputs/v4_1_strict/clustering/v4_1_20candidate_benchmark.csv
  outputs/v4_1_strict/clustering/v4_1_null_reference.json
  outputs/v4_1_strict/clustering/v4_1_clustering_decision.json
"""
from __future__ import annotations

import json
import os
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

os.environ["LOKY_MAX_CPU_COUNT"] = "4"
warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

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
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "config" / "study_config.yaml"
V31_DATA = PROJECT_ROOT / "outputs" / "v3_1_final" / "data"
V41_CLUST = PROJECT_ROOT / "outputs" / "v4_1_strict" / "clustering"
V41_CLUST.mkdir(parents=True, exist_ok=True)

SKEWED_FEATURES = ["wbc_max", "creatinine_max", "bun_max", "bilirubin_max", "glucose_max"]
N_BOOT_UNIFIED = 20
N_NULL = 99
N_RESAMP = 15
KS = [2, 3, 4, 5, 6]
ALGOS = ["Consensus_KMeans", "GMM", "Ward", "Autoencoder_KMeans"]


def preprocess_mimic(df: pd.DataFrame, features: list[str], seed: int = 42) -> np.ndarray:
    sub = df[features].copy().astype(float)
    for col in features:
        vals = sub[col].dropna()
        lo, hi = np.nanpercentile(vals, [1, 99])
        sub[col] = sub[col].clip(lower=lo, upper=hi)
    for col in SKEWED_FEATURES:
        if col in features:
            sub[col] = np.log1p(np.maximum(sub[col], 0.0))
    X_imp = IterativeImputer(random_state=seed, max_iter=10).fit_transform(sub.values)
    return StandardScaler().fit_transform(X_imp)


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


def run_gmm(X: np.ndarray, k: int, seed: int = 42) -> tuple[np.ndarray, float]:
    gm = GaussianMixture(n_components=k, covariance_type="full", n_init=3, reg_covar=1e-4, max_iter=150, random_state=seed)
    labels = gm.fit_predict(X)
    return labels.astype(int), float(gm.bic(X))


def run_ward(X: np.ndarray, k: int) -> np.ndarray:
    return AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(X).astype(int)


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
    X_t = torch.tensor(X.tolist(), dtype=torch.float32)  # Safe for NumPy 2.3.5 + PyTorch
    n = X.shape[0]
    bs = 128
    model.train()
    for ep in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, bs):
            batch = X_t[perm[i : i + bs]]
            opt.zero_grad()
            loss = loss_fn(model(batch), batch)
            loss.backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        z = model[:4](X_t)
    return np.asarray(z.tolist(), dtype=np.float64)


def run_ae_kmeans(Z: np.ndarray, k: int, seed: int = 42) -> np.ndarray:
    return KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(Z).astype(int)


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


def resampling_stability(X: np.ndarray, ref_lab: np.ndarray, algo: str, k: int, n_resamp: int = N_RESAMP, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed + 1000 * k)
    n = X.shape[0]
    sub_n = int(round(0.8 * n))
    aris, mean_js, min_js = [], [], []
    assign_counts = np.zeros((n, k), dtype=int)
    appear_counts = np.zeros(n, dtype=int)

    for r in range(n_resamp):
        idx = rng.choice(n, size=sub_n, replace=False)
        Xs = X[idx]
        if algo == "Consensus_KMeans":
            sl, _ = run_consensus_kmeans(Xs, k, n_boot=N_BOOT_UNIFIED, seed=seed + 100 + r)
        elif algo == "GMM":
            sl, _ = run_gmm(Xs, k, seed=seed + 100 + r)
        elif algo == "Ward":
            sl = run_ward(Xs, k)
        elif algo == "Autoencoder_KMeans":
            Zs = encode_autoencoder(Xs, seed=seed + 100 + r)
            sl = run_ae_kmeans(Zs, k, seed=seed + 100 + r)
        else:
            raise ValueError(algo)
        aris.append(float(adjusted_rand_score(ref_lab[idx], sl)))
        jlist, aligned = hungarian_jaccard(ref_lab[idx], sl, k)
        mean_js.append(float(np.mean(jlist)))
        min_js.append(float(np.min(jlist)))
        for i_pt, cl in zip(idx, aligned):
            assign_counts[i_pt, cl] += 1
            appear_counts[i_pt] += 1

    valid = appear_counts > 0
    consistency = np.max(assign_counts[valid], axis=1) / appear_counts[valid]
    unstable_pct = float(100.0 * np.mean(consistency < 0.80))
    return {
        "mean_ari": round(float(np.mean(aris)), 4),
        "mean_jaccard": round(float(np.mean(mean_js)), 4),
        "min_jaccard": round(float(np.mean(min_js)), 4),
        "unstable_pct": round(unstable_pct, 2),
    }


def clopper_pearson_ci(k_succ: int, n_tot: int, alpha: float = 0.05) -> list[float]:
    lo = 0.0 if k_succ == 0 else float(beta_dist.ppf(alpha / 2.0, k_succ, n_tot - k_succ + 1))
    hi = 1.0 if k_succ == n_tot else float(beta_dist.ppf(1.0 - alpha / 2.0, k_succ + 1, n_tot - k_succ))
    return [round(lo, 4), round(hi, 4)]


def bh_fdr(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    q = np.empty(m, dtype=float)
    prev = 1.0
    for rank_idx in range(m - 1, -1, -1):
        i = order[rank_idx]
        val = min(prev, pvals[i] * m / (rank_idx + 1))
        q[i] = val
        prev = val
    return [round(float(x), 4) for x in q]


def main() -> None:
    t0 = time.time()
    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    seed = int(cfg["study"]["random_seed"])
    feats22 = cfg["v2_full_clustering_features"]
    df_m = pd.read_parquet(V31_DATA / "mimiciv_v31_primary.parquet")
    X_obs = preprocess_mimic(df_m, feats22, seed=seed)
    n, d = X_obs.shape
    mu_obs = X_obs.mean(axis=0)
    cov_obs = np.cov(X_obs, rowvar=False)

    print(f"V4.1 Stage 1: MIMIC-IV n={n}, d={d} | Same-Algorithm Same-Budget Null Test (B={N_NULL}, n_boot={N_BOOT_UNIFIED})", flush=True)

    # 1. Observed clustering across all 20 candidates
    Z_obs = encode_autoencoder(X_obs, seed=seed)
    obs_res: dict[tuple[str, int], dict] = {}
    for algo in ALGOS:
        for k in KS:
            if algo == "Consensus_KMeans":
                lab, pac = run_consensus_kmeans(X_obs, k, n_boot=N_BOOT_UNIFIED, seed=seed)
                bic = None
            elif algo == "GMM":
                lab, bic = run_gmm(X_obs, k, seed=seed)
                pac = None
            elif algo == "Ward":
                lab = run_ward(X_obs, k)
                pac, bic = None, None
            elif algo == "Autoencoder_KMeans":
                lab = run_ae_kmeans(Z_obs, k, seed=seed)
                pac, bic = None, None
            sil = float(silhouette_score(X_obs, lab))
            ch = float(calinski_harabasz_score(X_obs, lab))
            db = float(davies_bouldin_score(X_obs, lab))
            counts = [int((lab == c).sum()) for c in range(k)]
            min_pct = round(100.0 * min(counts) / n, 2)
            stab = resampling_stability(X_obs, lab, algo, k, n_resamp=N_RESAMP, seed=seed)
            obs_res[(algo, k)] = {
                "algorithm": algo, "K": k, "obs_sil": round(sil, 4),
                "obs_ch": round(ch, 2), "obs_db": round(db, 4),
                "obs_pac": round(pac, 4) if pac is not None else None,
                "gmm_bic": round(bic, 1) if bic is not None else None,
                "min_cluster_n": min(counts), "min_cluster_pct": min_pct,
                **stab,
            }
            print(f"  [OBS] {algo:18s} K={k} | Sil={sil:.4f} PAC={str(round(pac,4)) if pac is not None else 'NA':>6s} "
                  f"MeanJ={stab['mean_jaccard']:.3f} MinJ={stab['min_jaccard']:.3f} Unst={stab['unstable_pct']:5.1f}% MinCl={min_pct:5.1f}%", flush=True)

    # 2. Same-algorithm, same-budget covariance-matched Gaussian null reference (B = 99)
    null_sil: dict[tuple[str, int], list[float]] = {(a, k): [] for a in ALGOS for k in KS}
    null_pac: dict[int, list[float]] = {k: [] for k in KS}
    rng_null = np.random.default_rng(seed + 20261211)

    for b in range(N_NULL):
        X_null = rng_null.multivariate_normal(mu_obs, cov_obs, size=n)
        X_null = StandardScaler().fit_transform(X_null)
        Z_null = encode_autoencoder(X_null, seed=seed + 5000 + b)
        for k in KS:
            # Consensus_KMeans (identical n_boot=20!)
            lab_ck, pac_ck = run_consensus_kmeans(X_null, k, n_boot=N_BOOT_UNIFIED, seed=seed + 5000 + b)
            null_sil[("Consensus_KMeans", k)].append(float(silhouette_score(X_null, lab_ck)))
            null_pac[k].append(float(pac_ck))
            # GMM (identical full cov, n_init=3!)
            lab_gm, _ = run_gmm(X_null, k, seed=seed + 5000 + b)
            null_sil[("GMM", k)].append(float(silhouette_score(X_null, lab_gm)))
            # Ward
            lab_wd = run_ward(X_null, k)
            null_sil[("Ward", k)].append(float(silhouette_score(X_null, lab_wd)))
            # Autoencoder_KMeans (identical 25-epoch AE + KMeans!)
            lab_ae = run_ae_kmeans(Z_null, k, seed=seed + 5000 + b)
            null_sil[("Autoencoder_KMeans", k)].append(float(silhouette_score(X_null, lab_ae)))
        if (b + 1) % 20 == 0 or b == N_NULL - 1:
            print(f"  [NULL] Completed {b + 1}/{N_NULL} same-algorithm null draws ({time.time() - t0:.1f}s elapsed)", flush=True)

    # 3. Compile unified 20-candidate table with BH FDR & Clopper-Pearson Monte Carlo CIs
    rows = []
    for algo in ALGOS:
        for k in KS:
            r = dict(obs_res[(algo, k)])
            ns = np.array(null_sil[(algo, k)], dtype=float)
            obs_s = float(r["obs_sil"])
            cnt_s = int(np.sum(ns >= obs_s))
            p_sil = (1 + cnt_s) / (N_NULL + 1)
            ci_sil = clopper_pearson_ci(cnt_s, N_NULL)
            z_sil = (obs_s - float(np.mean(ns))) / max(float(np.std(ns, ddof=1)), 1e-8)
            r["null_sil_mean"] = round(float(np.mean(ns)), 4)
            r["null_sil_sd"] = round(float(np.std(ns, ddof=1)), 4)
            r["null_sil_p95"] = round(float(np.percentile(ns, 95)), 4)
            r["z_sil"] = round(float(z_sil), 3)
            r["p_emp_sil"] = round(float(p_sil), 4)
            r["p_sil_mc_ci95"] = ci_sil

            if algo == "Consensus_KMeans":
                npac = np.array(null_pac[k], dtype=float)
                obs_p = float(r["obs_pac"])
                cnt_p = int(np.sum(npac <= obs_p))
                p_pac = (1 + cnt_p) / (N_NULL + 1)
                ci_pac = clopper_pearson_ci(cnt_p, N_NULL)
                rcsi = float(np.log10(max(float(np.mean(npac)), 1e-6) / max(obs_p, 1e-6)))
                r["null_pac_mean"] = round(float(np.mean(npac)), 4)
                r["null_pac_p05"] = round(float(np.percentile(npac, 5)), 4)
                r["rcsi_consensus_only"] = round(rcsi, 4)
                r["p_emp_pac"] = round(float(p_pac), 4)
                r["p_pac_mc_ci95"] = ci_pac
            else:
                r["null_pac_mean"] = None
                r["null_pac_p05"] = None
                r["rcsi_consensus_only"] = None
                r["p_emp_pac"] = None
                r["p_pac_mc_ci95"] = None
            rows.append(r)

    q_bh_sil = bh_fdr([r["p_emp_sil"] for r in rows])
    for r, q in zip(rows, q_bh_sil):
        r["q_bh_sil"] = q
        pass_size = r["min_cluster_pct"] >= 10.0
        pass_stab = (r["mean_jaccard"] >= 0.75) and (r["min_jaccard"] >= 0.65) and (r["unstable_pct"] <= 20.0)
        pass_sil = r["q_bh_sil"] < 0.05
        pass_pac = True if r["algorithm"] != "Consensus_KMeans" else (r["p_emp_pac"] < 0.05)
        r["pass_size_stability"] = bool(pass_size and pass_stab)
        r["pass_confirmatory_all"] = bool(pass_size and pass_stab and pass_sil and pass_pac)

    bdf = pd.DataFrame(rows)
    bdf.to_csv(V41_CLUST / "v4_1_20candidate_benchmark.csv", index=False)

    null_dump = {
        "n_null": N_NULL,
        "n_boot_unified": N_BOOT_UNIFIED,
        "note": "Custom covariance-matched Gaussian Monte Carlo reference test (same algorithm, same hyperparameters, same budget on observed & null; NOT original R M3C).",
        "null_sil": {f"{a}_K{k}": [round(x, 5) for x in v] for (a, k), v in null_sil.items()},
        "null_pac_consensus": {f"K{k}": [round(x, 5) for x in v] for k, v in null_pac.items()},
    }
    (V41_CLUST / "v4_1_null_reference.json").write_text(json.dumps(null_dump, indent=2), encoding="utf-8")

    passed_all = [r for r in rows if r["pass_confirmatory_all"]]
    passed_stab = [r for r in rows if r["pass_size_stability"]]
    decision = {
        "generated_at": datetime.now().isoformat(),
        "protocol": "docs/V4_1_PROTOCOL_AMENDMENT.md",
        "n_candidates": len(rows),
        "n_null": N_NULL,
        "n_boot_unified": N_BOOT_UNIFIED,
        "discrete_structure_supported": len(passed_all) > 0,
        "confirmatory_winner": (
            sorted(passed_all, key=lambda x: (-x["z_sil"], -x["mean_jaccard"]))[0]
            if passed_all else None
        ),
        "n_passed_confirmatory_all": len(passed_all),
        "passed_size_and_stability": [
            {
                "algorithm": r["algorithm"], "K": r["K"],
                "mean_jaccard": r["mean_jaccard"], "min_jaccard": r["min_jaccard"],
                "unstable_pct": r["unstable_pct"], "obs_sil": r["obs_sil"],
                "z_sil": r["z_sil"], "p_emp_sil": r["p_emp_sil"], "q_bh_sil": r["q_bh_sil"],
                "obs_pac": r["obs_pac"], "p_emp_pac": r["p_emp_pac"], "rcsi_consensus_only": r["rcsi_consensus_only"],
                "pass_confirmatory_all": r["pass_confirmatory_all"],
            }
            for r in passed_stab
        ],
        "fixed_k_archetype_pre_registration": {
            "approved_date": "2026-12-11",
            "fixed_partitions": ["Consensus_KMeans K=2", "Consensus_KMeans K=4"],
            "framing": "Pre-specified fixed-K regional clinical archetype analysis (distinct from confirmatory discrete cluster discovery).",
        },
    }
    (V41_CLUST / "v4_1_clustering_decision.json").write_text(json.dumps(decision, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== V4.1 STAGE 1 CONFIRMATORY SUMMARY ===", flush=True)
    print(f"discrete_structure_supported = {decision['discrete_structure_supported']} ({len(passed_all)}/20 passed all confirmatory gates)", flush=True)
    for r in decision["passed_size_and_stability"]:
        print(f"  Stable candidate: {r['algorithm']} K={r['K']} | MeanJ={r['mean_jaccard']} Z_sil={r['z_sil']} p_sil={r['p_emp_sil']} q_BH={r['q_bh_sil']} p_pac={r['p_emp_pac']} RCSI={r['rcsi_consensus_only']} | PassAll={r['pass_confirmatory_all']}", flush=True)
    print(f"Completed in {time.time() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
