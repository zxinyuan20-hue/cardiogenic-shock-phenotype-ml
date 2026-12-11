# Cardiogenic Shock 24-Hour Clinical Phenotyping & Multicenter External Validation (V4.2.1)

Reproducible analysis code, pre-specified protocols, SQL cohort definitions, and a **PhysioNet-compliant, parameter-free** standalone calculator interface for our multicenter cardiogenic shock phenotyping and prognostic validation study across **MIMIC-IV** (`n = 1,682`), **eICU-CRD** (`n = 1,395`, 127 hospitals), and **NWICU** (`n = 172`; total `n = 3,249`, strict 24-hour landmark).

## PhysioNet Data-Use & Derived-Parameter Governance
- This public repository and its GitHub Pages site contain **zero patient-level data, zero PHI, and zero fitted model parameters derived from MIMIC-IV, eICU-CRD, or NWICU**.
- Because MIMIC-IV is governed by a credentialed PhysioNet Data Use Agreement (DUA), fitted model weights (`means`, `scales`, `coefs`, `intercepts`, and `.joblib` model bundles) are **not** publicly distributed on GitHub.
- Credentialed PhysioNet researchers with approved database access can reproduce the exact locked models locally using `sql/` and `scripts/` and export `k4_linear_params.json` via `scripts/export_credentialed_params.py` for local in-browser use, or request credentialed derived-parameter sharing under PhysioNet governance matching the underlying database DUAs.

## Parameter-Free Online Calculator Interface (GitHub Pages)
- Static web app file: [`docs/index.html`](docs/index.html)
- **Mode 1 — Synthetic Demo Mode (Default)**: Uses explicitly illustrative synthetic weights (`SYNTHETIC DEMO ONLY — NOT MIMIC-IV PARAMETERS`) to demonstrate the blank-initial interface, strictly-positive (`> 0`) complete-input guard, and softmax calculation flow.
- **Mode 2 — Credentialed Local JSON Loader**: Allows PhysioNet-credentialed users to load their locally exported `k4_linear_params.json` strictly client-side in-browser (zero network upload), preserving exact parity (`max prob diff <= 1.2e-6`) with the locked Python pipeline.
- **Research-Only Notice**: For academic research and external verification only—not a clinical medical device.

## Repository Structure
- `docs/index.html` — Parameter-free GitHub Pages calculator interface (zero external CDN dependencies, zero MIMIC-IV parameters).
- `sql/` — PostgreSQL cohort extraction scripts for MIMIC-IV, eICU-CRD, and NWICU.
- `scripts/` — End-to-end V4.1/V4.2 clustering, nested validation, competing-risk survival, DCA, SHAP, pre-submission sensitivity analyses, and local credentialed parameter export (`export_credentialed_params.py`).
- `config/study_config.yaml` — Feature contracts and random seeds.
- `protocols/` — Pre-specified V4, V4.1, and V4.2 protocol documents.
