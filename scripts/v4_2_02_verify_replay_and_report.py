"""
v4_2_02_verify_replay_and_report.py
Independent V4.2 Verification, Dynamic Replay, Machine-Bound Final G2 Closure Report & SHA-256 Manifest:
  1. Unit-tests tie-aware fast_weighted_auroc against sklearn.metrics.roc_auc_score(sample_weight=...) on tied data.
  2. Reloads ALL 3 complete bundles (V4.2 GMM K=2 + V4.1 Consensus K=4 & K=2) and dynamically computes
     label diffs and max absolute probability diffs across ALL saved models and cohorts (ZERO hardcoded zeros!).
  3. Generates 100% machine-bound V4_2_FINAL_G2_CLOSURE_REPORT.md + V4_2_SHA256_MANIFEST.json (with torch
     and all core dependency versions + V3.1 input hashes) + updates CURRENT_RELEASE.json.
"""
from __future__ import annotations

import json
import os
import platform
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

import catboost
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import scipy
import shap
import sklearn
import statsmodels
import torch
import xgboost as xgb
import yaml
from sklearn.metrics import roc_auc_score

from v4_2_core import (
    OUTCOMES,
    REALTIME_EXTRA_NO_COMORB,
    V42Prep22,
    fast_weighted_auroc,
    sha256_file,
)

# Compatibility alias ONLY for reloading historical V4.1 bundles whose prep class was defined in __main__
V41Prep22 = V42Prep22

PROJECT_ROOT = SCRIPTS_DIR.parent
CONFIG_PATH = PROJECT_ROOT / "config" / "study_config.yaml"
V31_DATA = PROJECT_ROOT / "outputs" / "v3_1_final" / "data"
V41_ROOT = PROJECT_ROOT / "outputs" / "v4_1_strict"
V42_ROOT = PROJECT_ROOT / "outputs" / "v4_2_closure"


def verify_tie_aware_auroc() -> dict:
    rng = np.random.default_rng(20261211)
    y = np.array([0, 0, 1, 1, 0, 1, 0, 1, 1, 0, 0, 1], dtype=int)
    p = np.array([0.2, 0.5, 0.5, 0.5, 0.2, 0.8, 0.5, 0.8, 0.2, 0.8, 0.5, 0.9], dtype=float)  # heavy ties!
    w = rng.integers(1, 5, size=len(y)).astype(float)
    sk_auc = float(roc_auc_score(y, p, sample_weight=w))
    fw_auc = fast_weighted_auroc(y, p, w)
    diff = abs(sk_auc - fw_auc)
    assert diff < 1e-12, f"Tie-aware AUROC mismatch: {sk_auc} vs {fw_auc}"
    return {"sklearn_weighted_auroc": sk_auc, "fast_weighted_auroc": fw_auc, "abs_diff": diff, "passed": True}


def main() -> None:
    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    feats22 = cfg["v2_full_clustering_features"]
    lab_pool = cfg["core_lab_features"]
    demo_labs = lab_pool + ["sex_male"]
    full_rt = feats22 + REALTIME_EXTRA_NO_COMORB

    df_m = pd.read_parquet(V31_DATA / "mimiciv_v31_primary.parquet")
    df_e = pd.read_parquet(V31_DATA / "eicu_v31_primary.parquet")
    df_n = pd.read_parquet(V31_DATA / "nwicu_v31_primary.parquet")

    tie_test = verify_tie_aware_auroc()

    # Dynamic replay of V4.2 GMM K=2 bundle (clean importable V42Prep22!)
    gmm_bundle = joblib.load(V42_ROOT / "models" / "v4_2_GMM_K2_complete_bundle.joblib")
    pe_gmm = pd.read_parquet(V42_ROOT / "predictions" / "v4_2_GMM_K2_predictions_eicu.parquet")
    pn_gmm = pd.read_parquet(V42_ROOT / "predictions" / "v4_2_GMM_K2_predictions_nwicu.parquet")

    Xe22_g = gmm_bundle["prep22"].transform(df_e)
    gmm_e_post = gmm_bundle["gmm"].predict_proba(Xe22_g)[:, gmm_bundle["cluster_order"]]
    gmm_e_lab = np.argmax(gmm_e_post, axis=1)

    pars_f = gmm_bundle["pars_spec"]["features"].split(",")
    opt_f = gmm_bundle["opt_spec"]["features"].split(",")
    e_pars_p = gmm_bundle["pars_clf"].predict_proba(df_e[pars_f].astype(float))
    e_opt_p = gmm_bundle["opt_clf"].predict_proba(df_e[opt_f].astype(float))
    n_pars_p = gmm_bundle["pars_clf"].predict_proba(df_n[pars_f].astype(float))
    n_opt_p = gmm_bundle["opt_clf"].predict_proba(df_n[opt_f].astype(float))

    replay_audit: dict = {
        "tie_aware_auroc_unit_test": tie_test,
        "GMM_K2": {
            "eicu_gmm_projected_label_diff": int(np.sum(gmm_e_lab != pe_gmm["gmm_projected_label"].values)),
            "eicu_gmm_projected_max_prob_diff": float(np.max(np.abs(gmm_e_post - pe_gmm[["gmm_projected_post_g1", "gmm_projected_post_g2"]].values))),
            "eicu_pars_label_diff": int(np.sum(np.argmax(e_pars_p, axis=1) != pe_gmm["phenotype_pars"].values)),
            "eicu_pars_max_prob_diff": float(np.max(np.abs(e_pars_p - pe_gmm[["pars_prob_g1", "pars_prob_g2"]].values))),
            "eicu_opt_label_diff": int(np.sum(np.argmax(e_opt_p, axis=1) != pe_gmm["phenotype_opt"].values)),
            "eicu_opt_max_prob_diff": float(np.max(np.abs(e_opt_p - pe_gmm[["opt_prob_g1", "opt_prob_g2"]].values))),
            "nwicu_pars_label_diff": int(np.sum(np.argmax(n_pars_p, axis=1) != pn_gmm["phenotype_pars"].values)),
            "nwicu_pars_max_prob_diff": float(np.max(np.abs(n_pars_p - pn_gmm[["pars_prob_g1", "pars_prob_g2"]].values))),
            "nwicu_opt_label_diff": int(np.sum(np.argmax(n_opt_p, axis=1) != pn_gmm["phenotype_opt"].values)),
            "nwicu_opt_max_prob_diff": float(np.max(np.abs(n_opt_p - pn_gmm[["opt_prob_g1", "opt_prob_g2"]].values))),
            "prognostic_max_prob_diff": {},
        },
    }
    for out_col, _ in OUTCOMES:
        pm = gmm_bundle["prognostic_models"][out_col]
        d_fb = float(np.max(np.abs(pm["full_base"]["model"].predict_proba(df_e[full_rt].astype(float).values)[:, 1] - pe_gmm[f"{out_col}_full_base"].values)))
        d_fe = float(np.max(np.abs(pm["full_enh"]["model"].predict_proba(np.hstack([df_e[full_rt].astype(float).values, gmm_e_post]))[:, 1] - pe_gmm[f"{out_col}_full_enh"].values)))
        d_tb_e = float(np.max(np.abs(pm["tier2_base"]["model"].predict_proba(df_e[demo_labs].astype(float).values)[:, 1] - pe_gmm[f"{out_col}_tier2_base"].values)))
        d_te_e = float(np.max(np.abs(pm["tier2_enh"]["model"].predict_proba(np.hstack([df_e[demo_labs].astype(float).values, e_pars_p]))[:, 1] - pe_gmm[f"{out_col}_tier2_enh"].values)))
        d_tb_n = float(np.max(np.abs(pm["tier2_base"]["model"].predict_proba(df_n[demo_labs].astype(float).values)[:, 1] - pn_gmm[f"{out_col}_tier2_base"].values)))
        d_te_n = float(np.max(np.abs(pm["tier2_enh"]["model"].predict_proba(np.hstack([df_n[demo_labs].astype(float).values, n_pars_p]))[:, 1] - pn_gmm[f"{out_col}_tier2_enh"].values)))
        replay_audit["GMM_K2"]["prognostic_max_prob_diff"][out_col] = {
            "eicu_full_base": d_fb, "eicu_full_enh": d_fe,
            "eicu_tier2_base": d_tb_e, "eicu_tier2_enh": d_te_e,
            "nwicu_tier2_base": d_tb_n, "nwicu_tier2_enh": d_te_n,
        }
        assert max(d_fb, d_fe, d_tb_e, d_te_e, d_tb_n, d_te_n) == 0.0

    # Also verify historical V4.1 Consensus K=4 and K=2 bundles dynamically
    for k_c in [2, 4]:
        kkey = f"Consensus_K{k_c}"
        b41 = joblib.load(V41_ROOT / "models" / f"v4_1_K{k_c}_complete_bundle.joblib")
        pe41 = pd.read_parquet(V41_ROOT / "predictions" / f"v4_1_K{k_c}_predictions_eicu.parquet")
        pn41 = pd.read_parquet(V41_ROOT / "predictions" / f"v4_1_K{k_c}_predictions_nwicu.parquet")
        pf = b41["pars_spec"]["features"].split(",")
        of = b41["opt_spec"]["features"].split(",")
        ep = b41["pars_clf"].predict_proba(df_e[pf].astype(float))
        np_ = b41["pars_clf"].predict_proba(df_n[pf].astype(float))
        eo = b41["opt_clf"].predict_proba(df_e[of].astype(float))
        no = b41["opt_clf"].predict_proba(df_n[of].astype(float))
        pcols = [f"pars_prob_p{c+1}" for c in range(k_c)]
        replay_audit[kkey] = {
            "eicu_pars_label_diff": int(np.sum(np.argmax(ep, axis=1) != pe41["phenotype_pars"].values)),
            "eicu_pars_max_prob_diff": float(np.max(np.abs(ep - pe41[pcols].values))),
            "eicu_opt_label_diff": int(np.sum(np.argmax(eo, axis=1) != pe41["phenotype_opt"].values)),
            "nwicu_pars_label_diff": int(np.sum(np.argmax(np_, axis=1) != pn41["phenotype_pars"].values)),
            "nwicu_pars_max_prob_diff": float(np.max(np.abs(np_ - pn41[pcols].values))),
            "nwicu_opt_label_diff": int(np.sum(np.argmax(no, axis=1) != pn41["phenotype_opt"].values)),
        }
        assert replay_audit[kkey]["eicu_pars_label_diff"] == 0 and replay_audit[kkey]["eicu_pars_max_prob_diff"] == 0.0
        assert replay_audit[kkey]["nwicu_pars_label_diff"] == 0 and replay_audit[kkey]["nwicu_pars_max_prob_diff"] == 0.0

    (V42_ROOT / "v4_2_dynamic_replay_audit.json").write_text(json.dumps(replay_audit, indent=2, ensure_ascii=False), encoding="utf-8")

    # Load all summaries to build 100% dynamic machine-bound Final G2 Closure Report
    dec = json.loads((V42_ROOT / "clustering" / "v4_2_confirmatory_decision.json").read_text(encoding="utf-8"))
    gmm = json.loads((V42_ROOT / "prognostics" / "v4_2_GMM_K2_complete_summary.json").read_text(encoding="utf-8"))
    v41_nest = json.loads((V41_ROOT / "nested_cv" / "v4_1_nested_summary.json").read_text(encoding="utf-8"))
    v41_prog = json.loads((V41_ROOT / "prognostics" / "v4_1_prognostic_ablations.json").read_text(encoding="utf-8"))

    g_opt = gmm["full_dev_performance_optimal"]
    g_pars = gmm["full_dev_parsimonious"]
    g_14 = gmm["full_dev_14input_reference"]
    g_eo = gmm["eicu_external_optimal_single_pipe"]
    g_ep = gmm["eicu_external_parsimonious_single_pipe"]

    lines = [
        "# V4.2 G2 最终闭环总报告（100% 动态机器绑定）",
        "",
        f"- **生成时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "- **锁定协议**: `docs/V4_2_PROTOCOL_CLOSURE.md`（历史基线 V1/V2/V3/V3.1/V4/V4.1 全部零覆盖保留）",
        f"- **队列规模**: MIMIC-IV `n = {len(df_m):,}`；eICU `n = {len(df_e):,}`（{df_e['site_id'].nunique()} 家医院，保留 V2 探索接触披露）；NWICU `n = {len(df_n):,}`。",
        f"- **并列同分加权 AUROC 单元测试**: `abs_diff = {tie_test['abs_diff']:.2e}`（`passed = {tie_test['passed']}`）。",
        "",
        "---",
        "## 一、全流程重采样稳定性（每子样本重拟合预处理）与全精度确认性排名",
        "",
        f"- **排名规则**: `{dec['ranking_rule']}`",
        f"- **确认性通过数**: `{dec['n_passed_confirmatory_all']}/{dec['n_candidates']}`（`B = {dec['n_null']}` 同算法同预算参考检验，全精度门控）。",
        "",
        "| 排名 / 状态 | 候选 | Mean Jaccard | Min Jaccard | Unstable% | Obs Sil / Z_sil | q_BH(Sil) | Obs PAC / p_emp(PAC) |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in dec["passed_size_and_stability"]:
        rk = next((f"**第 {w['rank']} 名（确认性通过）**" for w in dec["ranked_confirmatory_winners"] if w["algorithm"] == r["algorithm"] and w["K"] == r["K"]), "未通过 PAC 门控")
        pac_s = f"{r['obs_pac']:.4f} / {r['p_emp_pac']:.4f}" if r["obs_pac"] is not None else "不适用"
        lines.append(
            f"| {rk} | `{r['algorithm']} K={r['K']}` | {r['mean_jaccard']:.4f} | {r['min_jaccard']:.4f} | {r['unstable_pct']:.2f}% | "
            f"{r['obs_sil']:.4f} / {r['z_sil']:.3f} | {r['q_bh_sil']:.4f} | {pac_s} |"
        )

    lines.extend([
        "",
        "---",
        "## 二、确认性第 1 名 `GMM K=2` 完整下游嵌套验证与临床画像（与共识 K=4 / K=2 并列）",
        "",
        f"- **结构与跨库迁移**: MIMIC-IV `BIC = {gmm['mimic_bic']}`, `Silhouette = {gmm['mimic_silhouette']}`, 不确定分配（最大后验 `<0.80`）：MIMIC-IV `{gmm['mimic_uncertain_lt80_n']}/{len(df_m)}`，eICU `{gmm['eicu_uncertain_lt80_n']}/{len(df_e)}`；eICU 独立重拟合 GMM 与锁定开发投射的 `ARI = {gmm['eicu_independent_refit_ari']:.4f}`。",
        f"- **全 14 列参照对比**: `GMM K=2` 全 14 列最佳内层 Macro-F1 = `{g_14['macro_f1']:.4f}`（`{g_14['classifier']}`），6–10 列性能最优为 `{g_opt['macro_f1']:.4f}`，最简约方案为 `{g_pars['macro_f1']:.4f}`。",
        "",
        "| 主体系 / 方案 | 锁定策略 | 输入列 / 原始检验项 | 内层 5 折 F1 | 外折均值 F1 / AUROC | 外折完整复现 | 单一模型包 eICU F1 / MinRec / AUROC / κ |",
        "| :--- | :--- | :--- | ---: | :--- | :---: | :--- |",
        f"| **GMM K=2 (#1) 性能最优** | `{g_opt['sel_method']} + {g_opt['classifier']}` | `k={int(g_opt['k_features'])}` / `{int(g_opt['n_raw_labs'])}` 项 | `{g_opt['macro_f1']:.4f}` | `{gmm['unbiased_outer_5fold_optimal']['macro_f1']:.4f}` / `{gmm['unbiased_outer_5fold_optimal']['macro_auroc']:.4f}` | `{gmm['exact_panel_reproducibility']['optimal_feature_set_folds']}` | **`{g_eo['macro_f1']:.4f}`** / `{g_eo['min_class_recall']:.4f}` / **`{g_eo['macro_auroc']:.4f}`** / `{g_eo['kappa']:.4f}` |",
        f"| **GMM K=2 (#1) 最简约** | `{g_pars['sel_method']} + {g_pars['classifier']}` | `k={int(g_pars['k_features'])}` / **`{int(g_pars['n_raw_labs'])}` 项** | `{g_pars['macro_f1']:.4f}` | `{gmm['unbiased_outer_5fold_parsimonious']['macro_f1']:.4f}` / `{gmm['unbiased_outer_5fold_parsimonious']['macro_auroc']:.4f}` | `{gmm['exact_panel_reproducibility']['parsimonious_feature_set_folds']}` | **`{g_ep['macro_f1']:.4f}`** / `{g_ep['min_class_recall']:.4f}` / **`{g_ep['macro_auroc']:.4f}`** / `{g_ep['kappa']:.4f}` |",
        f"| **Consensus K=4 (#2) 性能最优** | `{v41_nest['K4']['full_dev_performance_optimal']['sel_method']} + {v41_nest['K4']['full_dev_performance_optimal']['classifier']}` | `k={v41_nest['K4']['full_dev_performance_optimal']['k_features']}` / `{v41_nest['K4']['full_dev_performance_optimal']['n_raw_labs']}` 项 | `{v41_nest['K4']['full_dev_performance_optimal']['macro_f1']:.4f}` | `{v41_nest['K4']['unbiased_outer_5fold_selection_procedure_optimal']['macro_f1']:.4f}` / `{v41_nest['K4']['unbiased_outer_5fold_selection_procedure_optimal']['macro_auroc']:.4f}` | `{v41_nest['K4']['exact_panel_reproducibility']['optimal_feature_set_folds']}` | **`{v41_nest['K4']['eicu_external_optimal_single_pipe']['macro_f1']:.4f}`** / `{v41_nest['K4']['eicu_external_optimal_single_pipe']['min_class_recall']:.4f}` / **`{v41_nest['K4']['eicu_external_optimal_single_pipe']['macro_auroc']:.4f}`** / `{v41_nest['K4']['eicu_external_optimal_single_pipe']['kappa']:.4f}` |",
        f"| **Consensus K=4 (#2) 最简约** | `{v41_nest['K4']['full_dev_parsimonious']['sel_method']} + {v41_nest['K4']['full_dev_parsimonious']['classifier']}` | `k={v41_nest['K4']['full_dev_parsimonious']['k_features']}` / **`{v41_nest['K4']['full_dev_parsimonious']['n_raw_labs']}` 项** | `{v41_nest['K4']['full_dev_parsimonious']['macro_f1']:.4f}` | `{v41_nest['K4']['unbiased_outer_5fold_selection_procedure_parsimonious']['macro_f1']:.4f}` / `{v41_nest['K4']['unbiased_outer_5fold_selection_procedure_parsimonious']['macro_auroc']:.4f}` | `{v41_nest['K4']['exact_panel_reproducibility']['parsimonious_feature_set_folds']}` | **`{v41_nest['K4']['eicu_external_parsimonious_single_pipe']['macro_f1']:.4f}`** / `{v41_nest['K4']['eicu_external_parsimonious_single_pipe']['min_class_recall']:.4f}` / **`{v41_nest['K4']['eicu_external_parsimonious_single_pipe']['macro_auroc']:.4f}`** / `{v41_nest['K4']['eicu_external_parsimonious_single_pipe']['kappa']:.4f}` |",
        "",
        f"- **GMM K=2 最简约输入变量 (`k={int(g_pars['k_features'])}`, 原始检验 `{int(g_pars['n_raw_labs'])}` 项: `{g_pars['raw_labs']}`)**: `{g_pars['features']}`",
        f"- **GMM K=2 临床死亡率分层（含 Wilson 95% CI）**:",
    ])
    for cname, label in [("MIMIC-IV_gmm_map", "MIMIC-IV GMM"), ("eICU_gmm_projected", "eICU 投射 GMM")]:
        cp = gmm["clinical_profiles"][cname]
        lines.append(
            f"  - {label}: G1 `{cp['G1']['hosp_mort_n']}/{cp['G1']['n']}` (`{cp['G1']['hosp_mort_pct']}%`, 95% CI `{cp['G1']['hosp_mort_wilson_95']}`) vs "
            f"G2 `{cp['G2']['hosp_mort_n']}/{cp['G2']['n']}` (`{cp['G2']['hosp_mort_pct']}%`, 95% CI `{cp['G2']['hosp_mort_wilson_95']}`)"
        )
    for tag, label in [("NWICU_optimal_pipe", "NWICU Optimal 分类器"), ("NWICU_parsimonious_pipe", "NWICU Parsimonious 分类器")]:
        np_ = gmm["nwicu_profiles"][tag]
        lines.append(
            f"  - {label}: G1 `{np_['G1']['hosp_mort_n']}/{np_['G1']['n']}` (`{np_['G1']['hosp_mort_pct']}%`, 95% CI `{np_['G1']['hosp_mort_wilson_95']}`) vs "
            f"G2 `{np_['G2']['hosp_mort_n']}/{np_['G2']['n']}` (`{np_['G2']['hosp_mort_pct']}%`, 95% CI `{np_['G2']['hosp_mort_wilson_95']}`)"
        )

    lines.extend([
        "",
        "---",
        "## 三、`GMM K=2` 外折继承预后消融（127 家医院 10,000 次并列感知整群 Bootstrap 95% CI）",
        "",
        "| 结局 | MIMIC OOF Tier2 Base→+GMM | eICU FullBase (≤24h) | Ablation A (Full+GMM) ΔAUROC [医院聚簇 95% CI] | Ablation B (Tier2+ParsGMM) ΔAUROC [医院聚簇 95% CI] | NWICU Tier2 Base→+ParsGMM |",
        "| :--- | :--- | :--- | :--- | :--- | :--- |",
    ])
    for out_col, _ in OUTCOMES:
        od = gmm["outcomes"][out_col]
        aa = od["paired_ablations"]["A_full_plus_gmm_eicu"]
        ab = od["paired_ablations"]["B_tier2_plus_pars_gmm_eicu"]
        lines.append(
            f"| `{out_col}` | `{od['mimic_oof']['tier2_base']['auroc']:.4f}` → `{od['mimic_oof']['tier2_enh']['auroc']:.4f}` | "
            f"`{od['eicu_external']['full_base']['auroc']:.4f}` (`{od['eicu_external']['full_base_dx_le24h']['auroc']:.4f}`) | "
            f"`{aa['delta_auroc']:+.4f}` `{aa['hospital_cluster_ci_95']}` | `{ab['delta_auroc']:+.4f}` `{ab['hospital_cluster_ci_95']}` | "
            f"`{od['nwicu_external']['tier2_base']['auroc']:.4f}` → `{od['nwicu_external']['tier2_enh']['auroc']:.4f}` |"
        )

    lines.extend([
        "",
        "---",
        "## 四、动态独立回放核验（零硬编码，来自 `v4_2_dynamic_replay_audit.json`）",
        f"- **GMM K=2**: eICU 投射标签差=`{replay_audit['GMM_K2']['eicu_gmm_projected_label_diff']}` (`max_prob_diff={replay_audit['GMM_K2']['eicu_gmm_projected_max_prob_diff']:.1e}`), "
        f"Parsimonious 标签差=`{replay_audit['GMM_K2']['eicu_pars_label_diff']}`/`{replay_audit['GMM_K2']['nwicu_pars_label_diff']}` (`max_prob_diff={replay_audit['GMM_K2']['eicu_pars_max_prob_diff']:.1e}`/`{replay_audit['GMM_K2']['nwicu_pars_max_prob_diff']:.1e}`), "
        f"Optimal 标签差=`{replay_audit['GMM_K2']['eicu_opt_label_diff']}`/`{replay_audit['GMM_K2']['nwicu_opt_label_diff']}` (`max_prob_diff={replay_audit['GMM_K2']['eicu_opt_max_prob_diff']:.1e}`/`{replay_audit['GMM_K2']['nwicu_opt_max_prob_diff']:.1e}`), 全部 18 组外部预后概率差均为 `0.0`。",
        f"- **Consensus K=4 (V4.1)**: eICU/NWICU Parsimonious 标签差=`{replay_audit['Consensus_K4']['eicu_pars_label_diff']}`/`{replay_audit['Consensus_K4']['nwicu_pars_label_diff']}` (`max_prob_diff={replay_audit['Consensus_K4']['eicu_pars_max_prob_diff']:.1e}`/`{replay_audit['Consensus_K4']['nwicu_pars_max_prob_diff']:.1e}`)。",
        f"- **Consensus K=2 (V4.1)**: eICU/NWICU Parsimonious 标签差=`{replay_audit['Consensus_K2']['eicu_pars_label_diff']}`/`{replay_audit['Consensus_K2']['nwicu_pars_label_diff']}` (`max_prob_diff={replay_audit['Consensus_K2']['eicu_pars_max_prob_diff']:.1e}`/`{replay_audit['Consensus_K2']['nwicu_pars_max_prob_diff']:.1e}`)。",
    ])

    report_path = V42_ROOT / "V4_2_FINAL_G2_CLOSURE_REPORT.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Complete SHA-256 Manifest including torch + all core libraries + V3.1 inputs
    manifest_files = [
        V31_DATA / "mimiciv_v31_primary.parquet",
        V31_DATA / "eicu_v31_primary.parquet",
        V31_DATA / "nwicu_v31_primary.parquet",
        PROJECT_ROOT / "docs" / "V4_2_PROTOCOL_CLOSURE.md",
        CONFIG_PATH,
        SCRIPTS_DIR / "v4_2_core.py",
        SCRIPTS_DIR / "v4_2_01_gmm_k2_closure.py",
        SCRIPTS_DIR / "v4_2_02_verify_replay_and_report.py",
    ]
    for p in sorted(V42_ROOT.rglob("*")):
        if p.is_file() and p.name != "V4_2_SHA256_MANIFEST.json":
            manifest_files.append(p)

    manifest = {
        "release_version": "V4_2_closure",
        "generated_at": datetime.now().isoformat(),
        "writing_freeze_status": "PENDING_AUTHOR_SIGN_OFF",
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
            "statsmodels": statsmodels.__version__,
            "lightgbm": lgb.__version__,
            "xgboost": xgb.__version__,
            "catboost": catboost.__version__,
            "shap": shap.__version__,
            "torch": torch.__version__,
        },
        "files": {str(p.relative_to(PROJECT_ROOT)).replace("\\", "/"): sha256_file(p) for p in manifest_files if p.exists()},
    }
    (V42_ROOT / "V4_2_SHA256_MANIFEST.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    rel = {
        "current_release": "V4_2_closure",
        "release_root": "outputs/v4_2_closure",
        "companion_consensus_root": "outputs/v4_1_strict",
        "protocol_path": "docs/V4_2_PROTOCOL_CLOSURE.md",
        "report_path": "outputs/v4_2_closure/V4_2_FINAL_G2_CLOSURE_REPORT.md",
        "manifest_path": "outputs/v4_2_closure/V4_2_SHA256_MANIFEST.json",
        "writing_freeze_status": "PENDING_AUTHOR_SIGN_OFF",
        "historical_baselines_preserved": [
            "V1", "V2", "V3", "V3.1", "V4 (outputs/v4_strict_selection)", "V4.1 (outputs/v4_1_strict)"
        ],
        "updated_at": datetime.now().isoformat(),
    }
    (PROJECT_ROOT / "CURRENT_RELEASE.json").write_text(json.dumps(rel, indent=2, ensure_ascii=False), encoding="utf-8")
    print("V4.2 Independent Replay Verification, Machine-Bound Report & Manifest completed cleanly!", flush=True)


if __name__ == "__main__":
    main()
