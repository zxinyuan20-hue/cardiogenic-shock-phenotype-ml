# V4.2 Protocol Closure (Final G2 Completion — Locked Prior to Execution)

- **Closure Date**: 2026-12-11
- **Status**: LOCKED BEFORE EXECUTION (Approved by Researcher on 2026-12-11)
- **Audit Trigger**: Independent V4.1 Complete Results Audit (`outputs/audit/心源性休克项目_V4.1_完整结果审计与优化修订报告_20261211.md`).
- **Historical Preservation**: V1, V2, V3, V3.1, V4 (`outputs/v4_strict_selection/`), and V4.1 (`outputs/v4_1_strict/`) remain completely untouched. All V4.2 artifacts are written exclusively to `outputs/v4_2_closure/`.

---

## 1. Formal Confirmatory Ranking Rule & Full-Pipeline Stability Parity
- **Multi-Winner Ranking Rule (Harmonized with V4 & V4.1)**: When `>= 2` candidates pass all confirmatory eligibility gates (`MinCluster_pct >= 10.0%`, `Mean_Jaccard >= 0.75`, `Min_Jaccard >= 0.65`, `Unstable_pct <= 20.0%`, `q_BH(Silhouette) < 0.05`, and for `Consensus_KMeans` `p_emp(PAC) < 0.05`), candidates are ranked by descending standardized Silhouette (`Z_sil`), tie-broken by descending `Mean_Jaccard`. (Note: under V4's `Mean_Jaccard`-first rule and V4.1/V4.2's `Z_sil`-first rule, the exact same ordering is obtained on our dataset: **#1 `GMM K=2`**, **#2 `Consensus_KMeans K=4`**.)
- **Full-Precision Gate & Selection Arithmetic**: All confirmatory threshold checks, empirical P-values, and inner-CV ΔMacro-F1 tolerance comparisons (`<= 0.015`) are evaluated in full IEEE-754 float64 precision prior to rounding for display.
- **Per-Subsample Preprocessing Stability**: Every 80% resampling iteration (15 repeats × 20 candidates = 300 fits) re-fits winsorization clipping (1st–99th percentiles), log1p transform, `IterativeImputer`, and `StandardScaler` strictly inside that subsample before clustering.

## 2. Complete Downstream Nested Validation for #1 Confirmatory Winner (`GMM K=2`)
- **Strict Nested Isolation**: Identical to V4.1 (`n_outer = 5`, `n_inner = 5`), with all 4 rankers (`SHAP`, `RFE`, `ElasticNet`, `SFS`) × 6 classifiers × `k ∈ {6, 7, 8, 9, 10}` (plus `{4, 5, 14}` full-dev reference, explicitly reporting the full 14-feature reference alongside the parsimonious winner).
- **Consistent Column Ordering**: Every candidate feature subset is ordered canonically (sorted alphabetically) inside both inner-CV evaluation and final pipeline fitting so column order cannot induce tree/solver drift.
- **Clinical & External Evaluation of `GMM K=2`**:
  - Own-fold unsupervised cluster ordering (higher severity = higher creatinine/AG/lower bicarbonate/SBP/SpO₂ → Cluster 1 = Severe / Cluster 0 = Mild).
  - External eICU projection (`predict_proba` from locked MIMIC-IV GMM) + independent eICU refit GMM ARI + assignment uncertainty (`max_posterior < 0.80`) + feature missingness & raw-unit clinical profiles + NWICU Wilson 95% mortality CIs.
  - Full outer-fold-inherited Stage 3 prognostic ablations (A/B/C with 1,000 patient-level & 10,000 tie-aware hospital-cluster paired bootstrap 95% CIs) across all 3 outcomes.

## 3. Reproducibility & Replay Enhancements
- **Importable Module (`scripts/v4_2_core.py`)**: All serializable preprocessing classes (`V42Prep22`) live in an importable module so joblib bundles reload cleanly in any environment without `__main__` stubs.
- **Tie-Aware Weighted AUROC**: `fast_weighted_auroc` assigns exact midpoint ranks to tied prediction scores, verified by an automated unit test against `sklearn.metrics.roc_auc_score(sample_weight=...)`.
- **Dynamic Replay Verification**: `scripts/v4_2_02_verify_replay_and_report.py` saves and verifies BOTH Optimal and Parsimonious per-patient probabilities, dynamically computes actual label diffs and max probability diffs across all reloaded bundles (`GMM_K2`, `Consensus_K4`, `Consensus_K2`), distinguishes `MIMIC-IV_original_consensus` from `MIMIC-IV_nearest_centroid`, and records `torch` plus all core library versions and V3.1 input hashes in `V4_2_SHA256_MANIFEST.json`.
