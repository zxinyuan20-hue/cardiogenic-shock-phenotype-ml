"""
export_credentialed_params.py
Local utility for PhysioNet-credentialed researchers who have executed the
reproducible V4.1/V4.2 training pipeline on their approved MIMIC-IV database.
Exports the locked 8-assay Consensus K=4 Multinomial Logistic Regression
parameters to a local JSON file (`k4_linear_params.json`) that can be loaded
strictly client-side into `docs/index.html`.

IMPORTANT: Do NOT commit `k4_linear_params.json` to any public repository;
distribute only under PhysioNet credentialed-access governance matching MIMIC-IV.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import joblib
from v4_2_core import V42Prep22

V41Prep22 = V42Prep22


def main() -> None:
    project_root = SCRIPTS_DIR.parent
    bundle_path = project_root / "outputs" / "v4_1_strict" / "models" / "v4_1_K4_complete_bundle.joblib"
    if not bundle_path.exists():
        raise FileNotFoundError(
            f"Local model bundle not found at {bundle_path}. "
            "Run the credentialed MIMIC-IV training pipeline first."
        )
    bundle = joblib.load(bundle_path)
    pipe = bundle["pars_clf"]
    feats = bundle["pars_spec"]["features"].split(",")
    scaler = pipe.named_steps["sc"]
    clf = pipe.named_steps["clf"]

    payload = {
        "schema_version": "1.0",
        "model_id": "V4.2_secondary_Consensus_K4_8assay_Multinomial_LR",
        "source": "Locally trained on credentialed MIMIC-IV (PhysioNet DUA)",
        "features": feats,
        "means": [float(x) for x in scaler.mean_],
        "scales": [float(x) for x in scaler.scale_],
        "intercepts": [float(x) for x in clf.intercept_],
        "coefs": [[float(v) for v in row] for row in clf.coef_],
    }
    out_path = project_root / "outputs" / "v4_1_strict" / "models" / "k4_linear_params.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Exported local credentialed parameters to {out_path} (DO NOT upload to public GitHub).")


if __name__ == "__main__":
    main()
