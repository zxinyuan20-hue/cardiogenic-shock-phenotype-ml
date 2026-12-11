# V4.1 Pre-Specified Protocol Amendment (Locked Prior to V4.1 Code Execution)

- **Amendment Date**: 2026-12-11
- **Status**: LOCKED BEFORE EXECUTION (Approved by Researcher on 2026-12-11)
- **Audit Trigger**: Independent V4 Re-Audit (`outputs/audit/心源性休克项目_V4_严格选型独立复审_20261211.md`) identifying 4 P0 methodological gaps (P0-01 through P0-04).
- **Historical Preservation**: V1, V2, V3, V3.1, and V4 (`outputs/v4_strict_selection/`) remain completely untouched and preserved as traceable historical baselines. All V4.1 artifacts are written exclusively to `outputs/v4_1_strict/`.

---

## 1. Separation of Confirmatory Cluster Structure Testing vs. Fixed-K Clinical Archetype Analysis (Resolves P0-01)

### 1.1 Same-Algorithm, Same-Hyperparameter, Same-Budget Reference Test
- **Candidate Grid (20 candidates)**: 4 algorithm families (`Consensus_KMeans`, `GMM`, `Ward`, `Autoencoder_KMeans`) × `K ∈ {2, 3, 4, 5, 6}` on the MIMIC-IV development cohort (`n = 1,682`, 22 standardized 24-hour physiological features, 100% outcome-blind and 100% eICU-blind).
- **Null Reference Generator**: `B = 99` covariance-matched multivariate Gaussian reference datasets generated from the exact sample mean vector and covariance matrix of the standardized MIMIC-IV feature matrix (a custom covariance-matched Gaussian Monte Carlo reference test inspired by John et al. 2020; explicitly NOT claimed to be the original R M3C implementation).
- **Strict Parity Requirement**: Every candidate `(algorithm, K)` is executed with **identical algorithm, identical hyperparameters, and identical bootstrap/training budget** on both observed data and all `B = 99` null datasets:
  - `Consensus_KMeans`: `n_boot = 20`, `subsample = 0.80`, `KMeans(n_init=5)`, average-linkage hierarchical consensus.
  - `GMM`: `covariance_type = "full"`, `n_init = 3`, `reg_covar = 1e-4`.
  - `Ward`: `AgglomerativeClustering(linkage="ward")`.
  - `Autoencoder_KMeans`: `22 -> 16 -> 6 -> 16 -> 22` MLP trained for 25 epochs (batch size 128, Adam lr=1e-3) independently on observed and on each null dataset, followed by `KMeans(n_init=10)` in latent space; Silhouette evaluated in the standardized 22-feature input space for cross-family comparability.

### 1.2 Unified Primary Statistic, Multiplicity Control & Negative Exit Path
- **Primary Cross-Family Structure Statistic**: **Silhouette score** (comparable on a single scale across all 4 algorithm families; standardized effect size `Z_sil = (obs_sil - mean(null_sil)) / sd(null_sil)`).
- **Secondary Consensus-Specific Metric**: Consensus **PAC** (`0.1 < C_ij < 0.9`) is reported strictly as a secondary stability/consensus metric for `Consensus_KMeans` only, and is NEVER compared on the same numerical scale as non-consensus `Z`-scores.
- **Empirical P-value & Uncertainty**: `p_emp = (1 + #{null >= obs}) / (B + 1)` for Silhouette (and `<=` for PAC), reported alongside exact 95% Clopper–Pearson Monte Carlo confidence intervals.
- **Multiplicity Control (20 candidates)**: Benjamini–Hochberg FDR (`q_BH < 0.05`) and Bonferroni (`p_emp < 0.0025`, noting minimum achievable `p_emp = 0.01` at `B = 99`, so BH FDR `q_BH < 0.05` is the operative confirmatory multiplicity gate, and Bonferroni feasibility is transparently noted).
- **Confirmatory Eligibility Gates** (ALL must pass):
  1. `MinCluster_pct >= 10.0%`
  2. `Mean_Jaccard >= 0.75` and `Min_Jaccard >= 0.65` (from 15× 80% end-to-end resampling)
  3. `Unstable_pct <= 20.0%`
  4. `q_BH(Silhouette) < 0.05` AND (for `Consensus_KMeans`) `p_emp(PAC) < 0.05` (no post-hoc cherry-picking of one metric when the two disagree).
- **Negative Exit Path**: If **0/20** candidates pass all confirmatory gates, the confirmatory primary analysis formally reports `discrete_structure_supported = false` and `confirmatory_winner = null`. No metric may be swapped post-hoc to "rescue" a candidate K.
- **Pre-Specified Fixed-K Clinical Archetype Analysis (Approved 2026-12-11)**: Regardless of whether discrete cluster structure is confirmed, downstream bedside parsimonious classification and prognostic ablation analyses will be conducted for two **pre-specified fixed-K regional clinical archetype partitions** (`Consensus_KMeans K=2` as the highest-stability binary partition and `Consensus_KMeans K=4` as the highest-granularity 4-archetype partition) and explicitly labeled as fixed-K clinical archetype analyses rather than confirmatory K-selection winners.

---

## 2. Strict Inner-CV Isolation & Single Unified Deployable Imputation Contract (Resolves P0-02 & P0-03)

- **Unified Budgets**: `n_outer_splits = 5`, `n_inner_splits = 5`, `Consensus_KMeans n_boot = 20` identically across all outer folds and the full-development fit.
- **Strict Inner-Fold Boundary**: Inside every inner split `(itr, iva)` of every outer training set:
  1. Pool imputation (`IterativeImputer` on 14 candidate features) and all 4 supervised feature rankers (`SHAP`, `RFE`, `ElasticNet`, `SFS`) are fitted **exclusively on `itr`**. Validation fold `iva` NEVER participates in imputation or ranking.
  2. For each candidate strategy `(sel_method, k_features, classifier)`, a **deployable `k`-column pipeline** (`IterativeImputer` fitted ONLY on the selected `k` columns of `itr`, plus `StandardScaler` for linear models, plus the classifier) is fitted on `itr` and evaluated on `iva`. No un-selected columns ever enter the imputer.
  3. Strategy performance is aggregated across all 5 inner validation folds by inner-OOF `Macro-F1` (primary), `Min-Class Recall`, `Balanced Accuracy`, `Kappa`, `Macro-AUROC`, and `Log-Loss`.
- **Dual Selection Rule (`k ∈ {6, 7, 8, 9, 10}`, with `{4, 5, 14}` as full-dev reference)**:
  - **Performance-Optimal**: Highest inner-OOF `Macro-F1` (tie-break: highest `Min-Class Recall`, then fewest `n_raw_labs`).
  - **Most-Parsimonious**: Fewest `n_raw_labs` (distinct raw laboratory assays required, accounting for `aniongap_std` requiring `{Na, Cl, HCO3}` and `age` requiring `0` lab assays) among strategies within `ΔMacro-F1 <= 0.015` of Performance-Optimal.
- **Zero-Divergence Single-Instance Contract**: The exact saved `Pipeline` instance fitted on the selected `k` columns generates ALL reported external classification metrics (eICU confusion matrix, Macro-F1, Min-Class Recall, Macro-AUROC, Kappa), NWICU mortality stratification, and Tier 2 prognostic phenotype probability inputs. An automated assertion verifies `0` patient reclassifications between evaluation and saved bundle replay on both eICU and NWICU.

---

## 3. Full Outer-Fold Inheritance into Prognostic Modeling & Complete Artifact Persistence (Resolves P0-04)

- **Shared Outer Folds**: Stage 2 (parsimonious selection) and Stage 3 (prognostic modeling) execute in one unified script sharing the exact same patient-level 5-fold stratified split (`fold_ids` persisted per patient).
- **Zero Outer-Fold Leakage into Tier 2 Enhanced Prognostic Models**: In outer fold `f`, the Tier 2 enhanced prognostic model uses **fold `f`'s OWN selected parsimonious strategy** (cross-fitted strictly inside fold `f`'s training set for training probabilities, and fitted on fold `f`'s training set for validation probabilities). The full-development locked parsimonious classifier is used ONLY for external transport to eICU and NWICU.
- **Complete Persistence & Machine-Bound Reporting**:
  - Save ALL locked phenotype AND prognostic models (all 3 outcomes × Full Base / Full+Pheno / Tier 2 Base / Tier 2+ParsPheno) to `outputs/v4_1_strict/models/`.
  - Save per-fold candidate grids, patient-keyed OOF fold IDs, reference labels, and predicted probabilities.
  - Generate `V4_1_STRICT_REPORT.md` 100% programmatically from machine-readable JSON outputs with automated consistency assertions.
  - Bind SHA-256 hashes of the 3 V3.1 input parquet files, protocol amendment, config, V4.1 scripts, models, predictions, and reports + Python/library versions into `V4_1_SHA256_MANIFEST.json`.
  - Transparently retain disclosure of prior V2 exploratory contact with eICU.
