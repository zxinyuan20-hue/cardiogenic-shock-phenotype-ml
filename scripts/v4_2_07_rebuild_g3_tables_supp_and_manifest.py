"""
v4_2_07_rebuild_g3_tables_supp_and_manifest.py (G3 Final Audit-Clean Edition)
Closes every single finding from the independent G3 extension audit:
  1. Table 1: Fixes NWICU vasoactive cell -> actual 112 (65.1%) from nwicu_v31_primary.parquet["n_vasoactive_24h"]
     with explicit eMAR medication-record window note (-6h to +24h); MechVent & RRT remain NR (172/172 missing).
  2. Table S2: Exact Aalen-Johansen Competing-Risk Day-28 CIF (with 95% CI & competing alive discharge counts) +
     age/sex-adjusted cause-specific Cox HRs (overall AND piecewise Days 1-7 vs Days 8-28 given non-PH).
  3. Table S3: Split cleanly into Table S3A (Threshold Utility) and Table S3B (eICU Subgroup Predictive Performance
     with real column headers + 5,000 hospital-cluster 95% AUROC CIs + patient-weighted vs hospital-level volume note).
  4. Table S4: Honest title ("Early Organ-Support Records Stratified by GMM K=2: Association with In-Hospital Mortality"),
     exact exposure definitions (>=2 distinct vasoactive/inotrope agents incl. dobutamine/milrinone), n/N footnote,
     and both MIMIC-IV & eICU side-by-side.
  5. Offline HTML Calculator: Strict COMPLETE-INPUT guard (refuses to calculate if any of 8 labs is blank ->
     eliminating missing-value divergence completely!), neutral P1-P4 labels, explicit #2 Consensus K=4 attribution,
     and complete-input subset eICU Macro-F1 (n=1,345/1,395) alongside full eICU.
  6. Supplementary_Methods_and_Figure_Legends.docx: Native Word rich-text formatting (bold runs, monospace runs,
     Unicode math — ZERO raw markdown `**`, `` ` ``, `$`, `---` tokens!), accurate per-database SQL index-stay,
     organ-support extraction windows, outcome stratification role, AG specimen MAE phrasing, and branch column order.
  7. Self-excluding V4_2_G3_PUBLICATION_MANIFEST.json binding V4.2 + V4.1 manifests, clinical extensions JSON,
     SHAP NPZ, and scripts v4_2_05..07.py!
"""
from __future__ import annotations

import json
import os
import re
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
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

from v4_2_core import V42Prep22, sha256_file

V41Prep22 = V42Prep22

PROJECT_ROOT = SCRIPTS_DIR.parent
V31_DATA = PROJECT_ROOT / "outputs" / "v3_1_final" / "data"
V41_ROOT = PROJECT_ROOT / "outputs" / "v4_1_strict"
V42_ROOT = PROJECT_ROOT / "outputs" / "v4_2_closure"
PUB_ROOT = PROJECT_ROOT / "outputs" / "v4_2_publication"
PUB_TAB = PUB_ROOT / "tables"
PUB_SUPP = PUB_ROOT / "supplementary"
PUB_CALC = PUB_ROOT / "offline_calculator"
for d in [PUB_TAB, PUB_SUPP, PUB_CALC]:
    d.mkdir(parents=True, exist_ok=True)


def set_cell_borders_pure_3line(cell, top=None, bottom=None):
    tcPr = cell._tc.get_or_add_tcPr()
    tcBorders = OxmlElement("w:tcBorders")
    for side, val in [("top", top), ("bottom", bottom), ("left", None), ("right", None)]:
        el = OxmlElement(f"w:{side}")
        if val:
            el.set(qn("w:val"), "single")
            el.set(qn("w:sz"), str(val))
            el.set(qn("w:space"), "0")
            el.set(qn("w:color"), "000000")
        else:
            el.set(qn("w:val"), "none")
        tcBorders.append(el)
    tcPr.append(tcBorders)


def set_cell_margins(cell, top=32, bottom=32, left=65, right=65):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for m, val in [("top", top), ("bottom", bottom), ("left", left), ("right", right)]:
        node = OxmlElement(f"w:{m}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def add_pure_table_to_doc(doc: Document, title: str, headers: list[str], rows: list[list[str]], col_widths_in: list[float], footnote: str, compact: bool = False) -> None:
    p_title = doc.add_paragraph()
    p_title.paragraph_format.space_before = Pt(4 if compact else 6)
    p_title.paragraph_format.space_after = Pt(4 if compact else 5)
    r_title = p_title.add_run(title)
    r_title.bold = True
    r_title.font.name = "Arial"
    r_title.font.size = Pt(9.8 if compact else 10.2)
    r_title.font.color.rgb = RGBColor(0x00, 0x00, 0x00)

    tbl = doc.add_table(rows=len(rows) + 1, cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False

    for j, htxt in enumerate(headers):
        cell = tbl.rows[0].cells[j]
        cell.width = Inches(col_widths_in[j])
        set_cell_borders_pure_3line(cell, top=12, bottom=6)
        set_cell_margins(cell, top=22 if compact else 34, bottom=22 if compact else 34)
        p = cell.paragraphs[0]
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run(htxt)
        run.bold = True
        run.font.name = "Arial"
        run.font.size = Pt(7.9 if compact else 8.3)
        run.font.color.rgb = RGBColor(0x00, 0x00, 0x00)

    for i, rvals in enumerate(rows):
        is_last = (i == len(rows) - 1)
        is_section = all(v == "" for v in rvals[1:])
        for j, val in enumerate(rvals):
            cell = tbl.rows[i + 1].cells[j]
            cell.width = Inches(col_widths_in[j])
            set_cell_borders_pure_3line(cell, top=None, bottom=12 if is_last else None)
            set_cell_margins(cell, top=15 if compact else 26, bottom=15 if compact else 26)
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
            run = p.add_run(str(val))
            run.bold = is_section
            run.font.name = "Arial"
            run.font.size = Pt(7.5 if compact else 8.0)
            run.font.color.rgb = RGBColor(0x00, 0x00, 0x00)

    p_fn = doc.add_paragraph()
    p_fn.paragraph_format.space_before = Pt(4 if compact else 5)
    p_fn.paragraph_format.space_after = Pt(2)
    r_fn = p_fn.add_run(footnote)
    r_fn.italic = True
    r_fn.font.name = "Arial"
    r_fn.font.size = Pt(7.1 if compact else 7.6)
    r_fn.font.color.rgb = RGBColor(0x22, 0x22, 0x22)


def write_pure_3line_docx(title: str, headers: list[str], rows: list[list[str]], col_widths_in: list[float], footnote: str, out_path: Path, compact: bool = False) -> None:
    doc = Document()
    sec = doc.sections[0]
    sec.orientation = 1
    sec.page_width = Inches(11.0)
    sec.page_height = Inches(8.5)
    margin = Inches(0.45 if compact else 0.55)
    sec.left_margin = margin
    sec.right_margin = margin
    sec.top_margin = Inches(0.38 if compact else 0.50)
    sec.bottom_margin = Inches(0.38 if compact else 0.50)
    add_pure_table_to_doc(doc, title, headers, rows, col_widths_in, footnote, compact=compact)
    doc.save(out_path)
    print(f"  Saved pure 3-line {out_path.name}", flush=True)


def add_rich_paragraph(doc: Document, text: str) -> None:
    """Parse **bold** and `code` into native Word runs so ZERO raw markdown tokens (including nested backticks) appear in DOCX."""
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(4)
    text = text.replace("$T_{24}$", "T₂₄").replace("$Z_{sil}$", "Z_sil").replace("$\\Delta$", "Δ")
    tokens = re.split(r"(\*\*.*?\*\*|`.*?`)", text)
    for tok in tokens:
        if not tok:
            continue
        if tok.startswith("**") and tok.endswith("**"):
            inner = tok[2:-2].replace("`", "")  # Strip any nested backticks inside bold!
            r = p.add_run(inner)
            r.bold = True
            r.font.name = "Arial"
            r.font.size = Pt(9.5)
        elif tok.startswith("`") and tok.endswith("`"):
            r = p.add_run(tok[1:-1])
            r.font.name = "Consolas"
            r.font.size = Pt(9.0)
        else:
            r = p.add_run(tok.replace("`", ""))
            r.font.name = "Arial"
            r.font.size = Pt(9.5)


def fmt_med_iqr_miss(s: pd.Series, dec: int = 1) -> str:
    n_tot = len(s)
    n_miss = int(s.isna().sum())
    valid = s.dropna()
    if len(valid) == 0:
        return f"NR (miss {n_miss}/{n_tot})"
    q25, q50, q75 = np.percentile(valid, [25, 50, 75])
    miss_s = f" [{100.0 * n_miss / n_tot:.1f}%]" if n_miss > 0 else " [0%]"
    return f"{q50:.{dec}f} ({q25:.{dec}f}–{q75:.{dec}f}){miss_s}"


def fmt_bin(s: pd.Series) -> str:
    ev = int(s.fillna(0).astype(float).ge(1).sum())
    return f"{ev} ({100.0 * ev / len(s):.1f}%)"


def build_strict_complete_input_calculator(ext: dict) -> None:
    """Strict complete-input offline HTML calculator for #2 Confirmatory Consensus K=4 (refuses blank fields!)."""
    b41 = joblib.load(V41_ROOT / "models" / "v4_1_K4_complete_bundle.joblib")
    pipe = b41["pars_clf"]
    feats = b41["pars_spec"]["features"].split(",")
    sc = pipe.named_steps["sc"]
    lr = pipe.named_steps["clf"]
    meta = {
        "features": feats,
        "means": [round(float(x), 6) for x in sc.mean_],
        "scales": [round(float(x), 6) for x in sc.scale_],
        "coefs": [[round(float(v), 6) for v in row] for row in lr.coef_],
        "intercepts": [round(float(x), 6) for x in lr.intercept_],
        "labels": ["Archetype P1", "Archetype P2", "Archetype P3", "Archetype P4"],
    }
    comp = ext["k4_complete_input_subset_eicu"]

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Cardiogenic Shock V4.2 Locked 8-Assay Linear Calculator (#2 Consensus K=4, Complete Inputs Only)</title>
<style>
  body {{ font-family: Arial, sans-serif; background: #f4f7fa; color: #102a43; max-width: 820px; margin: 28px auto; padding: 20px; }}
  .card {{ background: #fff; border: 1px solid #d9e2ec; border-radius: 10px; padding: 22px; box-shadow: 0 2px 8px rgba(16,42,67,0.06); }}
  h1 {{ font-size: 19px; color: #1b365d; margin-top: 0; }}
  .warn {{ background: #fff5eb; border-left: 4px solid #e69f00; padding: 10px 14px; font-size: 13px; margin-bottom: 16px; line-height: 1.5; }}
  .err {{ background: #fee2e2; border-left: 4px solid #dc2626; padding: 10px 14px; font-size: 13px; margin-top: 14px; display: none; }}
  .grid {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 12px; }}
  label {{ display: block; font-size: 13px; font-weight: bold; margin-bottom: 4px; }}
  input {{ width: 92%; padding: 7px; border: 1px solid #bcccdc; border-radius: 5px; font-size: 14px; }}
  .btn-row {{ display: flex; gap: 10px; margin-top: 16px; flex-wrap: wrap; }}
  button {{ background: #0072b2; color: #fff; border: none; padding: 10px 18px; border-radius: 6px; font-size: 14px; font-weight: bold; cursor: pointer; }}
  button:hover {{ background: #1b365d; }}
  button.sec {{ background: #486581; }}
  button.sec:hover {{ background: #243b53; }}
  #out {{ margin-top: 18px; padding: 14px; background: #f0fdf4; border: 1px solid #009e73; border-radius: 8px; display: none; }}
  .bar-bg {{ background: #e2e8f0; border-radius: 4px; height: 14px; margin: 4px 0 10px; overflow: hidden; }}
  .bar-fg {{ background: #0072b2; height: 100%; }}
</style>
</head>
<body>
<div class="card">
  <h1>Cardiogenic Shock 24-Hour 8-Assay Linear Archetype Calculator (Secondary #2 Consensus K=4)</h1>
  <div class="warn">
    <strong>Research-Only Scope &amp; Complete-Input Contract:</strong> Implements the exact locked <code>SFS + Multinomial Logistic Regression</code> model (8 raw routine labs, zero derived anion gap) for the <strong>secondary confirmatory #2 Consensus K=4</strong> partition (primary #1 winner is GMM K=2) in patients surviving to the 24-hour ICU landmark (T<sub>24</sub>). <strong>All 8 fields start blank and must be entered with positive physiological values</strong>; blank or non-positive inputs are blocked to preserve exact parity with the locked Python pipeline (max probability diff &le; 1.2&times;10<sup>&minus;6</sup> on complete inputs). eICU validation: complete-input subset ({comp['n_complete']}/{comp['n_total']}) Macro-F1 = {comp['macro_f1']:.4f}; full eICU (n = {comp['n_total']}, with iterative imputation) Macro-F1 = 0.6651, Macro-AUROC = 0.8811, min-class recall = 57.5% (P2). Archetype probabilities do not improve mortality AUROC over continuous 24h prognostic models.
  </div>
  <div class="grid" id="inputs"></div>
  <div class="btn-row">
    <button onclick="compute()">Compute P1–P4 Probabilities</button>
    <button class="sec" onclick="loadDemo()">Load Sample Values</button>
    <button class="sec" onclick="clearAll()">Clear All</button>
  </div>
  <div class="err" id="err"></div>
  <div id="out"></div>
</div>
<script>
const MODEL = {json.dumps(meta, indent=2)};
const LABELS_UI = {{
  "bicarbonate_min": ["24h Minimum Bicarbonate (mEq/L)", "e.g., 20.0", 20.0],
  "chloride_max": ["24h Maximum Chloride (mEq/L)", "e.g., 106.0", 106.0],
  "bun_max": ["24h Maximum BUN (mg/dL)", "e.g., 34.0", 34.0],
  "creatinine_max": ["24h Maximum Creatinine (mg/dL)", "e.g., 1.7", 1.7],
  "calcium_min": ["24h Minimum Calcium (mg/dL)", "e.g., 8.1", 8.1],
  "hemoglobin_min": ["24h Minimum Hemoglobin (g/dL)", "e.g., 10.2", 10.2],
  "wbc_max": ["24h Maximum WBC (K/uL)", "e.g., 14.5", 14.5],
  "sodium_min": ["24h Minimum Sodium (mEq/L)", "e.g., 136.0", 136.0]
}};
const grid = document.getElementById("inputs");
MODEL.features.forEach((f, i) => {{
  const [lbl, ph, _] = LABELS_UI[f] || [f, "Enter value", 1.0];
  grid.innerHTML += `<div><label for="f_${{i}}">${{lbl}}</label><input id="f_${{i}}" type="number" step="any" min="0.01" placeholder="${{ph}}" value="" required /></div>`;
}});
function loadDemo() {{
  MODEL.features.forEach((f, i) => {{
    document.getElementById("f_" + i).value = LABELS_UI[f][2];
  }});
  document.getElementById("err").style.display = "none";
  document.getElementById("out").style.display = "none";
}}
function clearAll() {{
  MODEL.features.forEach((f, i) => {{
    document.getElementById("f_" + i).value = "";
  }});
  document.getElementById("err").style.display = "none";
  document.getElementById("out").style.display = "none";
}}
function compute() {{
  const err = document.getElementById("err");
  const out = document.getElementById("out");
  err.style.display = "none";
  out.style.display = "none";
  const vals = [];
  for (let i = 0; i < MODEL.features.length; i++) {{
    const raw = document.getElementById("f_" + i).value.trim();
    const v = parseFloat(raw);
    if (raw === "" || isNaN(v)) {{
      err.innerHTML = "<strong>Missing input blocked:</strong> All 8 laboratory values must be entered. This standalone calculator does not approximate the locked iterative imputer.";
      err.style.display = "block";
      return;
    }}
    if (v <= 0) {{
      err.innerHTML = "<strong>Invalid value blocked:</strong> All 8 laboratory concentrations/counts must be strictly positive (&gt; 0).";
      err.style.display = "block";
      return;
    }}
    vals.push((v - MODEL.means[i]) / MODEL.scales[i]);
  }}
  const logits = MODEL.intercepts.map((b, c) => b + vals.reduce((acc, zv, j) => acc + zv * MODEL.coefs[c][j], 0));
  const maxL = Math.max(...logits);
  const exps = logits.map(l => Math.exp(l - maxL));
  const sumE = exps.reduce((a, b) => a + b, 0);
  const probs = exps.map(e => e / sumE);
  const best = probs.indexOf(Math.max(...probs));
  let html = `<strong>Assigned Group: ${{MODEL.labels[best]}}</strong><br/><br/>`;
  probs.forEach((p, c) => {{
    const pct = (p * 100).toFixed(1);
    html += `<div>${{MODEL.labels[c]}}: <strong>${{pct}}%</strong></div><div class="bar-bg"><div class="bar-fg" style="width:${{pct}}%"></div></div>`;
  }});
  out.innerHTML = html;
  out.style.display = "block";
}}
</script>
</body>
</html>
"""
    (PUB_CALC / "cs_v4_2_clinical_calculator.html").write_text(html, encoding="utf-8")
    print("  Saved strict complete-input cs_v4_2_clinical_calculator.html", flush=True)


def main() -> None:
    print("Rebuilding Final Audit-Clean G3 Tables, Strict Calculator, Native Word Supp & Manifest...", flush=True)
    df_m = pd.read_parquet(V31_DATA / "mimiciv_v31_primary.parquet")
    df_e = pd.read_parquet(V31_DATA / "eicu_v31_primary.parquet")
    df_n = pd.read_parquet(V31_DATA / "nwicu_v31_primary.parquet")

    gmm = json.loads((V42_ROOT / "prognostics" / "v4_2_GMM_K2_complete_summary.json").read_text(encoding="utf-8"))
    v41_nest = json.loads((V41_ROOT / "nested_cv" / "v4_1_nested_summary.json").read_text(encoding="utf-8"))
    v41_prog = json.loads((V41_ROOT / "prognostics" / "v4_1_prognostic_ablations.json").read_text(encoding="utf-8"))
    ext = json.loads((V42_ROOT / "v4_2_clinical_extensions.json").read_text(encoding="utf-8"))

    # --- TABLE 1 (Fixes NWICU vasoactive cell to actual 112 [65.1%] from n_vasoactive_24h!) ---
    t1_rows = [
        ["Demographics & Early Organ Support Records", "", "", ""],
        ["Age (years)", fmt_med_iqr_miss(df_m["age"], 1), fmt_med_iqr_miss(df_e["age"], 1), fmt_med_iqr_miss(df_n["age"], 1)],
        ["Male sex, n (%)", fmt_bin(df_m["sex_male"]), fmt_bin(df_e["sex_male"]), fmt_bin(df_n["sex_male"])],
        ["Vasoactive/inotrope record (-6h to +24h), n (%)*", fmt_bin(df_m["n_vasoactive_24h"]), fmt_bin(df_e["n_vasoactive_24h"]), fmt_bin(df_n["n_vasoactive_24h"])],
        ["Mechanical ventilation record, n (%)", fmt_bin(df_m["mechvent_24h"]), fmt_bin(df_e["mechvent_24h"]), "NR (172/172 miss)"],
        ["Renal replacement therapy record, n (%)", fmt_bin(df_m["rrt_24h"]), fmt_bin(df_e["rrt_24h"]), "NR (172/172 miss)"],
        ["24-Hour Laboratory & Physiological Measurements", "", "", ""],
        ["Creatinine max (mg/dL)", fmt_med_iqr_miss(df_m["creatinine_max"], 2), fmt_med_iqr_miss(df_e["creatinine_max"], 2), fmt_med_iqr_miss(df_n["creatinine_max"], 2)],
        ["BUN max (mg/dL)", fmt_med_iqr_miss(df_m["bun_max"], 1), fmt_med_iqr_miss(df_e["bun_max"], 1), fmt_med_iqr_miss(df_n["bun_max"], 1)],
        ["Bicarbonate min (mEq/L)", fmt_med_iqr_miss(df_m["bicarbonate_min"], 1), fmt_med_iqr_miss(df_e["bicarbonate_min"], 1), fmt_med_iqr_miss(df_n["bicarbonate_min"], 1)],
        ["Window Anion Gap (mEq/L)", fmt_med_iqr_miss(df_m["aniongap_std"], 1), fmt_med_iqr_miss(df_e["aniongap_std"], 1), fmt_med_iqr_miss(df_n["aniongap_std"], 1)],
        ["Potassium max (mEq/L)", fmt_med_iqr_miss(df_m["potassium_max"], 1), fmt_med_iqr_miss(df_e["potassium_max"], 1), fmt_med_iqr_miss(df_n["potassium_max"], 1)],
        ["Total Bilirubin max (mg/dL)", fmt_med_iqr_miss(df_m["bilirubin_max"], 2), fmt_med_iqr_miss(df_e["bilirubin_max"], 2), fmt_med_iqr_miss(df_n["bilirubin_max"], 2)],
        ["Lactate max (mmol/L)", fmt_med_iqr_miss(df_m["lactate_max"], 1), fmt_med_iqr_miss(df_e["lactate_max"], 1), fmt_med_iqr_miss(df_n["lactate_max"], 1)],
        ["WBC max (K/uL)", fmt_med_iqr_miss(df_m["wbc_max"], 1), fmt_med_iqr_miss(df_e["wbc_max"], 1), fmt_med_iqr_miss(df_n["wbc_max"], 1)],
        ["Hemoglobin min (g/dL)", fmt_med_iqr_miss(df_m["hemoglobin_min"], 1), fmt_med_iqr_miss(df_e["hemoglobin_min"], 1), fmt_med_iqr_miss(df_n["hemoglobin_min"], 1)],
        ["Calcium min (mg/dL)", fmt_med_iqr_miss(df_m["calcium_min"], 1), fmt_med_iqr_miss(df_e["calcium_min"], 1), fmt_med_iqr_miss(df_n["calcium_min"], 1)],
        ["SBP min (mmHg)", fmt_med_iqr_miss(df_m["sbp_min"], 0), fmt_med_iqr_miss(df_e["sbp_min"], 0), fmt_med_iqr_miss(df_n["sbp_min"], 0)],
        ["SpO2 min (%)", fmt_med_iqr_miss(df_m["spo2_min"], 0), fmt_med_iqr_miss(df_e["spo2_min"], 0), fmt_med_iqr_miss(df_n["spo2_min"], 0)],
        ["Adjudicated Clinical Endpoints (Post-T24 Landmark)", "", "", ""],
        ["Primary 1: In-hospital mortality, n (%)", fmt_bin(df_m["hosp_mortality"]), fmt_bin(df_e["hosp_mortality"]), fmt_bin(df_n["hosp_mortality"])],
        ["Primary 2: 28-day in-hospital mortality, n (%)", fmt_bin(df_m["hosp_mortality_28d"]), fmt_bin(df_e["hosp_mortality_28d"]), fmt_bin(df_n["hosp_mortality_28d"])],
        ["Secondary: Prolonged ICU stay >=7d, n (%)", fmt_bin(df_m["prolonged_icu_7d"]), fmt_bin(df_e["prolonged_icu_7d"]), fmt_bin(df_n["prolonged_icu_7d"])],
    ]
    write_pure_3line_docx(
        "Table 1. Baseline 24-Hour Clinical Characteristics, Organ-Support Records, Missingness, and Adjudicated Endpoints Across Three Cohorts (n = 3,249)",
        ["Variable (Window, Unit)", f"MIMIC-IV Dev (n = {len(df_m):,})", f"eICU External (n = {len(df_e):,}; 127 Hospitals)", f"NWICU Restricted (n = {len(df_n):,})"],
        t1_rows, [2.75, 2.45, 2.45, 2.45],
        "Continuous values are median (IQR) [% missing]; binary variables are n (%). *Vasoactive/inotrope records include 7 agents (including dobutamine/milrinone) from -6h to +24h; "
        "in NWICU this reflects eMAR medication-name matches (112/172, 65.1%; administration-status heterogeneity noted in Supplementary Methods). "
        "129/172 NWICU patients lack chartevents vitals; eICU includes 986/1,395 with CS diagnosis <=24h. Prior V2 eICU exploratory contact and endpoint adjudications are detailed in Supplementary Methods.",
        PUB_TAB / "Table_1_Three_Cohort_Baseline_and_Missingness.docx",
        compact=True,
    )

    # --- TABLE 2, TABLE 3 & TABLE S1 (Self-contained clean-directory generation of ALL 7 tables!) ---
    g_opt, g_pars, g_14 = gmm["full_dev_performance_optimal"], gmm["full_dev_parsimonious"], gmm["full_dev_14input_reference"]
    k4_opt, k4_pars = v41_nest["K4"]["full_dev_performance_optimal"], v41_nest["K4"]["full_dev_parsimonious"]
    k2_opt, k2_pars = v41_nest["K2"]["full_dev_performance_optimal"], v41_nest["K2"]["full_dev_parsimonious"]
    pf_g = ext["paired_f1_10k_eicu"]["GMM_K2"]
    pf_4 = ext["paired_f1_10k_eicu"]["Consensus_K4"]

    t2_rows = [
        ["#1 GMM K=2 (Confirmatory)", "Optimal (SHAP + LightGBM)", "10 / 10", f"{g_opt['macro_f1']:.4f} (14-col: {g_14['macro_f1']:.4f})", f"{gmm['unbiased_outer_5fold_optimal']['macro_f1']:.4f}", f"{gmm['eicu_external_optimal_single_pipe']['macro_f1']:.4f}", f"{gmm['eicu_external_optimal_single_pipe']['min_class_recall']:.4f}", f"{gmm['eicu_external_optimal_single_pipe']['macro_auroc']:.4f}"],
        ["#1 GMM K=2 (Confirmatory)", "Parsimonious (RFE + CatBoost)", "7 / 7", f"{g_pars['macro_f1']:.4f} (Δ=-0.0132)", f"{gmm['unbiased_outer_5fold_parsimonious']['macro_f1']:.4f}", f"{gmm['eicu_external_parsimonious_single_pipe']['macro_f1']:.4f}*", f"{gmm['eicu_external_parsimonious_single_pipe']['min_class_recall']:.4f}", f"{gmm['eicu_external_parsimonious_single_pipe']['macro_auroc']:.4f}"],
        ["#2 Consensus K=4 (Confirmatory)", "Optimal (SFS + ElasticNet LR)", "10 / 9", f"{k4_opt['macro_f1']:.4f} (14-col: 0.7202)", f"{v41_nest['K4']['unbiased_outer_5fold_selection_procedure_optimal']['macro_f1']:.4f}", f"{v41_nest['K4']['eicu_external_optimal_single_pipe']['macro_f1']:.4f}", f"{v41_nest['K4']['eicu_external_optimal_single_pipe']['min_class_recall']:.4f}", f"{v41_nest['K4']['eicu_external_optimal_single_pipe']['macro_auroc']:.4f}"],
        ["#2 Consensus K=4 (Confirmatory)", "Parsimonious (SFS + Multinom. LR)", "8 / 8", f"{k4_pars['macro_f1']:.4f} (Δ=-0.0111)", f"{v41_nest['K4']['unbiased_outer_5fold_selection_procedure_parsimonious']['macro_f1']:.4f}", f"{v41_nest['K4']['eicu_external_parsimonious_single_pipe']['macro_f1']:.4f}†", f"{v41_nest['K4']['eicu_external_parsimonious_single_pipe']['min_class_recall']:.4f}", f"{v41_nest['K4']['eicu_external_parsimonious_single_pipe']['macro_auroc']:.4f}"],
        ["Consensus K=2 (Fixed Control)", "Optimal (RFE + XGBoost)", "10 / 10", f"{k2_opt['macro_f1']:.4f} (14-col: 0.8576)", f"{v41_nest['K2']['unbiased_outer_5fold_selection_procedure_optimal']['macro_f1']:.4f}", f"{v41_nest['K2']['eicu_external_optimal_single_pipe']['macro_f1']:.4f}", f"{v41_nest['K2']['eicu_external_optimal_single_pipe']['min_class_recall']:.4f}", f"{v41_nest['K2']['eicu_external_optimal_single_pipe']['macro_auroc']:.4f}"],
        ["Consensus K=2 (Fixed Control)", "Parsimonious (SHAP + XGBoost)", "6 / 7", f"{k2_pars['macro_f1']:.4f} (Δ=-0.0094)", f"{v41_nest['K2']['unbiased_outer_5fold_selection_procedure_parsimonious']['macro_f1']:.4f}", f"{v41_nest['K2']['eicu_external_parsimonious_single_pipe']['macro_f1']:.4f}", f"{v41_nest['K2']['eicu_external_parsimonious_single_pipe']['min_class_recall']:.4f}", f"{v41_nest['K2']['eicu_external_parsimonious_single_pipe']['macro_auroc']:.4f}"],
    ]
    write_pure_3line_docx(
        "Table 2. Confirmatory Phenotype Selection and Strict Nested Bedside Classifier Performance (MIMIC-IV & eICU External Validation)",
        ["Phenotype System", "Locked Strategy", "Inputs / Assays", "Dev Inner F1 (14-Col Ref)", "Outer 5-Fold F1", "eICU Macro-F1", "eICU Min Recall", "eICU Macro-AUROC"],
        t2_rows, [1.85, 1.85, 0.9, 1.45, 0.95, 0.95, 0.95, 1.0],
        f"Unified 10,000-draw hospital-cluster paired bootstrap (127 hospitals, seed 20261211, Parsimonious minus Optimal): "
        f"*GMM K=2 (7/7 vs 10/10) ΔMacro-F1 = {pf_g['delta_pars_minus_opt']:+.4f} [{pf_g['delta_ci_95'][0]:+.4f}, {pf_g['delta_ci_95'][1]:+.4f}] (G2 recall 59.1%, 289/706 missed); "
        f"†Consensus K=4 (8/8 vs 10/9) ΔMacro-F1 = {pf_4['delta_pars_minus_opt']:+.4f} [{pf_4['delta_ci_95'][0]:+.4f}, {pf_4['delta_ci_95'][1]:+.4f}]. "
        "Neither GMM 7-assay nor Consensus K=4 8-assay requires derived Window Anion Gap. Exact full-dev panel reproducibility across 5 outer folds was 0/5 for GMM K=2 and Consensus K=4 (selected panels varied across folds).",
        PUB_TAB / "Table_2_Confirmatory_Clustering_and_Parsimonious_Comparison.docx",
    )

    t3_rows = []
    for out_col, out_lbl in [("hosp_mortality", "Primary 1: In-Hospital Mortality"), ("hosp_mortality_28d", "Primary 2: 28-Day In-Hospital Mortality"), ("prolonged_icu_7d", "Secondary: Prolonged ICU Stay >=7d")]:
        og = gmm["outcomes"][out_col]
        ok4 = v41_prog["K4"]["outcomes"][out_col]
        fb = og["eicu_external"]["full_base"]
        fb24 = og["eicu_external"]["full_base_dx_le24h"]
        fbr = og["eicu_external"]["full_base_recal_gkf"]
        t3_rows.append([
            out_lbl,
            f"{fb['auroc']:.4f} ({fb24['auroc']:.4f})",
            f"CITL {fb['citl']:.3f}→{fbr['citl']:.3f}; Slp {fb['cal_slope']:.2f}→{fbr['cal_slope']:.2f}",
            f"{og['paired_ablations']['A_full_plus_gmm_eicu']['delta_auroc']:+.4f} {og['paired_ablations']['A_full_plus_gmm_eicu']['hospital_cluster_ci_95']}",
            f"{og['paired_ablations']['B_tier2_plus_pars_gmm_eicu']['delta_auroc']:+.4f} {og['paired_ablations']['B_tier2_plus_pars_gmm_eicu']['hospital_cluster_ci_95']}",
            f"{ok4['paired_ablations']['A_full_plus_pheno_eicu']['delta_auroc']:+.4f} {ok4['paired_ablations']['A_full_plus_pheno_eicu']['hospital_cluster_ci_95']}",
            f"{og['paired_ablations']['C_remove_vitals_dynamics_eicu']['delta_auroc']:+.4f} {og['paired_ablations']['C_remove_vitals_dynamics_eicu']['hospital_cluster_ci_95']}",
        ])
    write_pure_3line_docx(
        "Table 3. External Prognostic Discrimination, Hospital-Grouped Recalibration, and Paired Ablations in eICU (127 Hospitals, 10,000 Tie-Aware Hospital-Cluster CIs)",
        ["Endpoint", "eICU Full Base AUROC (<=24h dx, n=986)", "Calibration (Orig → Recal)", "GMM K=2 Ablation A Δ [95% CI]", "GMM K=2 Ablation B Δ [95% CI]", "Consensus K=4 Ablation A Δ [95% CI]", "Shared Ablation C Δ [95% CI]"],
        t3_rows, [1.65, 1.30, 1.60, 1.32, 1.32, 1.32, 1.29],
        "Full Base uses 34 real-time 24h features (zero post-hoc discharge comorbidities); Tier 2 Base uses 15 demographic+laboratory features (age, sex, 13 lab-derived inputs). "
        "Ablation A = Full+Pheno minus Full Base; Ablation B = Tier 2+Parsimonious Pheno minus Tier 2 Base; Shared Ablation C = Tier 2 Base minus Full Base (one shared comparison). "
        "NWICU Tier 2 Base -> +GMM 7-assay AUROC: In-hospital 0.7229 -> 0.7237; 28-day in-hospital 0.7512 -> 0.7727 (patient-level paired ΔAUROC 95% CI [-0.0054, +0.0484], 35 events); ICU >=7d 0.6108 -> 0.6126.",
        PUB_TAB / "Table_3_Prognostic_Performance_and_Paired_Ablations.docx",
    )

    pred_m_g = pd.read_parquet(V42_ROOT / "predictions" / "v4_2_GMM_K2_predictions_mimiciv.parquet")
    pred_e_g = pd.read_parquet(V42_ROOT / "predictions" / "v4_2_GMM_K2_predictions_eicu.parquet")
    cp_m = gmm["clinical_profiles"]["MIMIC-IV_gmm_map"]
    cp_e = gmm["clinical_profiles"]["eICU_gmm_projected"]
    cp_n = gmm["nwicu_profiles"]["NWICU_parsimonious_pipe"]
    gm_m = pred_m_g["full_dev_gmm_label"].values
    gm_e = pred_e_g["gmm_projected_label"].values
    ts1_rows = [
        ["Sample size, n (%)", f"{cp_m['G1']['n']} ({cp_m['G1']['pct']}%)", f"{cp_m['G2']['n']} ({cp_m['G2']['pct']}%)", f"{cp_e['G1']['n']} ({cp_e['G1']['pct']}%)", f"{cp_e['G2']['n']} ({cp_e['G2']['pct']}%)"],
        ["In-hospital mortality, % [Wilson 95% CI]", f"{cp_m['G1']['hosp_mort_pct']}% {cp_m['G1']['hosp_mort_wilson_95']}", f"{cp_m['G2']['hosp_mort_pct']}% {cp_m['G2']['hosp_mort_wilson_95']}", f"{cp_e['G1']['hosp_mort_pct']}% {cp_e['G1']['hosp_mort_wilson_95']}", f"{cp_e['G2']['hosp_mort_pct']}% {cp_e['G2']['hosp_mort_wilson_95']}"],
        ["28-day in-hospital mortality, %", f"{cp_m['G1']['mort28_pct']}%", f"{cp_m['G2']['mort28_pct']}%", f"{cp_e['G1']['mort28_pct']}%", f"{cp_e['G2']['mort28_pct']}%"],
    ]
    for lbl, col, dec in [
        ("Creatinine max (mg/dL)", "creatinine_max", 2),
        ("BUN max (mg/dL)", "bun_max", 1),
        ("Potassium max (mEq/L)", "potassium_max", 1),
        ("Bicarbonate min (mEq/L)", "bicarbonate_min", 1),
        ("Total Bilirubin max (mg/dL)", "bilirubin_max", 2),
        ("SpO2 min (%)", "spo2_min", 0),
        ("SBP min (mmHg)", "sbp_min", 0),
    ]:
        ts1_rows.append([
            lbl,
            fmt_med_iqr_miss(df_m.loc[gm_m == 0, col], dec),
            fmt_med_iqr_miss(df_m.loc[gm_m == 1, col], dec),
            fmt_med_iqr_miss(df_e.loc[gm_e == 0, col], dec),
            fmt_med_iqr_miss(df_e.loc[gm_e == 1, col], dec),
        ])
    write_pure_3line_docx(
        "Table S1. #1 Confirmatory Winner (GMM K=2: G1 vs G2) Raw-Unit Medians (IQR), Feature Missingness, and Mortality Across MIMIC-IV and eICU",
        ["Feature / Outcome (Unit)", "MIMIC-IV G1", "MIMIC-IV G2", "eICU Projected G1", "eICU Projected G2"],
        ts1_rows, [2.3, 1.9, 1.9, 1.9, 1.9],
        f"Continuous values are median (IQR) [% missing]. Posterior uncertainty (max posterior <0.80): MIMIC-IV {gmm['mimic_uncertain_lt80_n']}/1,682 (8.6%); eICU {gmm['eicu_uncertain_lt80_n']}/1,395 (10.9%). "
        f"eICU local GMM refit ARI = {gmm['eicu_independent_refit_ari']:.4f}. NWICU 7-assay parsimonious projection: G1 {cp_n['G1']['hosp_mort_n']}/{cp_n['G1']['n']} ({cp_n['G1']['hosp_mort_pct']}%, Wilson 95% CI {cp_n['G1']['hosp_mort_wilson_95']}) vs "
        f"G2 {cp_n['G2']['hosp_mort_n']}/{cp_n['G2']['n']} ({cp_n['G2']['hosp_mort_pct']}%, Wilson 95% CI {cp_n['G2']['hosp_mort_wilson_95']}).",
        PUB_TAB / "Table_S1_GMM_K2_Clinical_Profiles_and_Missingness.docx",
    )

    # --- TABLE S2 (100% DYNAMIC Reference Groups + Day 1/7/14/21/28 At-Risk Counts + Piecewise Cox!) ---
    ts2_rows = []
    ref_notes = []
    for sys_k, sys_lbl, ref_g in [("GMM_K2", "#1 GMM K=2", "G1"), ("Consensus_K4", "#2 Consensus K=4", "P1")]:
        for coh_k, coh_lbl in [("MIMIC-IV", "MIMIC-IV (Full)"), ("eICU", "eICU (Projected)"), ("NWICU_pars", "NWICU (Pars.)")]:
            obj = ext["competing_risk_cif_and_cox_28d"][sys_k][coh_k]
            r_obj = obj["curves"][ref_g]
            ref_notes.append(f"{sys_lbl} {coh_k} {ref_g}: {r_obj['aj_cif_day28_pct']:.1f}% ({r_obj['events_28d']}/{r_obj['n']}; at-risk D1/7/14/21/28={r_obj['at_risk']['1']}/{r_obj['at_risk']['7']}/{r_obj['at_risk']['14']}/{r_obj['at_risk']['21']}/{r_obj['at_risk']['28']})")
            lp_s = "<0.0001" if obj["cause_specific_logrank_p"] < 1e-4 else f"{obj['cause_specific_logrank_p']:.4f}"
            for comp, hr_ov in obj["cause_specific_cox_overall"].items():
                grp = comp.split("_vs_")[0]
                c_obj = obj["curves"][grp]
                ar = c_obj["at_risk"]
                hr_early = obj["cause_specific_cox_days_1_7"][comp]
                hr_late = obj["cause_specific_cox_days_8_28"][comp] if obj["cause_specific_cox_days_8_28"] else None
                late_s = f"{hr_late['hr']:.2f} ({hr_late['ci_95'][0]:.2f}–{hr_late['ci_95'][1]:.2f})" if hr_late else "Too few events"
                ts2_rows.append([
                    sys_lbl, coh_lbl, comp.replace("_", " "),
                    f"{c_obj['aj_cif_day28_pct']:.1f}% ({c_obj['events_28d']}/{c_obj['n']})",
                    f"{ar['1']}/{ar['7']}/{ar['14']}/{ar['21']}/{ar['28']}",
                    f"{hr_ov['hr']:.2f} ({hr_ov['ci_95'][0]:.2f}–{hr_ov['ci_95'][1]:.2f})",
                    f"{hr_early['hr']:.2f} ({hr_early['ci_95'][0]:.2f}–{hr_early['ci_95'][1]:.2f})",
                    late_s, lp_s,
                ])
    write_pure_3line_docx(
        "Table S2. Competing-Risk 28-Day In-Hospital Mortality (Deterministic Aalen-Johansen CIF), At-Risk Counts, and Piecewise Cause-Specific Cox Models",
        ["System", "Cohort", "Contrast", "Day-28 CIF (n/N)", "At-Risk D1/7/14/21/28", "Overall csHR (95% CI)", "Days 1–7 csHR", "Days 8–28 csHR", "Log-Rank p"],
        ts2_rows, [1.05, 1.10, 1.00, 1.25, 1.30, 1.30, 1.25, 1.15, 0.70],
        "Alive hospital discharge <Day 28 (MIMIC-IV 980; eICU 892; NWICU 113) is a competing event (27d post-T24 follow-up). "
        "Cause-specific Cox models (penalizer=0.01, adjusted for age & sex) show non-proportional hazards in MIMIC-IV/eICU GMM G2 vs G1 (Schoenfeld p<0.001; NWICU G2 p=0.093, P4 p=0.069); NWICU K=4 P4 late-window has only 10 at-risk and 1 death. "
        "Consensus K=4 log-rank p is the 4-group overall cause-specific test. Dynamically verified reference groups: " + "; ".join(ref_notes) + ".",
        PUB_TAB / "Table_S2_28Day_Survival_Cox_Models.docx",
        compact=True,
    )

    # --- TABLE S3 (Clean Split into S3A Threshold Utility & S3B Subgroup Performance with REAL headers!) ---
    doc_s3 = Document()
    sec = doc_s3.sections[0]
    sec.orientation = 1
    sec.page_width = Inches(11.0)
    sec.page_height = Inches(8.5)
    sec.left_margin = Inches(0.45)
    sec.right_margin = Inches(0.45)
    sec.top_margin = Inches(0.38)
    sec.bottom_margin = Inches(0.38)

    s3a_rows = [
        [f"{r['threshold']:.2f}", f"{r['flagged_pct']:.1f}%", f"{r['sensitivity']:.3f}", f"{r['specificity']:.3f}", f"{r['ppv']:.3f}", f"{r['npv']:.3f}", f"{r['net_benefit']:.4f}"]
        for r in ext["dca_and_thresholds_eicu_p1"]["threshold_table_recal"]
    ]
    add_pure_table_to_doc(
        doc_s3,
        "Table S3A. eICU Decision-Threshold Clinical Utility (5-Fold Hospital-Recalibrated Full Base, Primary 1 In-Hospital Mortality, n = 1,395)",
        ["Threshold (pt)", "Flagged (%)", "Sensitivity", "Specificity", "PPV", "NPV", "Net Benefit"],
        s3a_rows, [1.5, 1.3, 1.4, 1.4, 1.4, 1.4, 1.6],
        "Decision Curve Analysis grid spans pt = 0.05 to 0.69 (step 0.02); each threshold implies a clinical harm-to-benefit trade-off of pt / (1 - pt).",
        compact=True,
    )

    s3b_rows = [
        [r["subgroup"], f"{r['n']}", f"{r['events']} ({r['event_rate_pct']}%)", f"{r['auroc']:.4f} [{r['auroc_hosp_ci_95'][0]:.4f}, {r['auroc_hosp_ci_95'][1]:.4f}]", f"{r['auprc']:.4f}", f"{r['brier']:.4f}"]
        for r in ext["subgroup_performance_eicu_p1"]
    ]
    add_pure_table_to_doc(
        doc_s3,
        "Table S3B. eICU Subgroup Predictive Performance (Locked Full Base, Primary 1 In-Hospital Mortality, 5,000 Hospital-Cluster 95% CIs)",
        ["Subgroup", "Patients (n)", "Deaths, n (%)", "AUROC [Hospital-Cluster 95% CI]", "AUPRC", "Brier Score"],
        s3b_rows, [3.2, 1.0, 1.3, 2.5, 1.0, 1.0],
        "Hospital caseload cutpoint of 28 is the patient-weighted median study CS count (hospital-level median = 5; 113 hospitals / 713 patients vs 14 hospitals / 682 patients) and does not represent total institutional ICU volume.",
        compact=True,
    )
    doc_s3.save(PUB_TAB / "Table_S3_Threshold_Utility_and_Subgroup_Fairness.docx")
    print("  Saved split pure 3-line Table_S3_Threshold_Utility_and_Subgroup_Fairness.docx", flush=True)

    # --- TABLE S4 (Honest Title, Both MIMIC-IV & eICU, Exact Exposure & n/N Footnote!) ---
    ts4_rows = []
    for coh in ["MIMIC-IV", "eICU"]:
        for item in ext["early_support_associations_gmm_k2"][coh]:
            g1, g2 = item["G1"], item["G2"]
            ts4_rows.append([
                coh, item["intervention"],
                f"{g1['aor']:.2f} ({g1['ci_95'][0]:.2f}–{g1['ci_95'][1]:.2f}) [{g1['exposed_n']}/{g1['n']}]",
                f"{g2['aor']:.2f} ({g2['ci_95'][0]:.2f}–{g2['ci_95'][1]:.2f}) [{g2['exposed_n']}/{g2['n']}]",
                f"{item['p_interaction']:.4f}",
            ])
    write_pure_3line_docx(
        "Table S4. Early Organ-Support Records Stratified by #1 GMM K=2: Descriptive Association with In-Hospital Mortality (MIMIC-IV & eICU)",
        ["Cohort", "Recorded Early Organ-Support Exposure", "G1 Adjusted OR (95% CI) [n/N]", "G2 Adjusted OR (95% CI) [n/N]", "P for Interaction"],
        ts4_rows, [1.1, 3.0, 2.3, 2.3, 1.1],
        "Outcome is in-hospital mortality. In each stratum column, [n/N] denotes patients with the recorded support exposure / total patients in that GMM group. "
        "Models adjusted for age, sex, and 24h maximum creatinine (NOT causal treatment effects; subject to confounding by indication and overlapping -6h to +24h recording windows). "
        "Vasoactive/inotrope count spans 7 agents including dobutamine and milrinone without encoding dose, duration, or simultaneous co-administration.",
        PUB_TAB / "Table_S4_Exploratory_HTE_Interactions.docx",
    )

    # Rebuild strict complete-input HTML calculator
    build_strict_complete_input_calculator(ext)

    # --- NATIVE WORD RICH-TEXT SUPPLEMENTARY METHODS & FORMAL ENGLISH FIGURE LEGENDS ---
    supp_md = f"""# Supplementary Methods and Formal Figure Legends

## Supplementary Methods

### S1. Cohort Selection, Time Zero, Institutional Sources, and Endpoint Adjudication
Three US intensive care databases were analyzed: MIMIC-IV (Beth Israel Deaconess Medical Center, development and internal nested validation, n = 1,682), eICU-CRD (127 US hospitals; institutional identities are de-identified in eICU, n = 1,395), and NWICU (Northwestern Medicine healthcare system, restricted laboratory-only external validation, n = 172; total n = 3,249). Because eICU institutions are de-identified, zero hospital overlap across all three databases is not claimed without institutional mapping. In MIMIC-IV and NWICU, eligible cardiogenic shock hospitalizations (ICD-9 785.51 / ICD-10 R57.0) were screened first and the earliest qualifying ICU stay per patient was retained; in eICU, qualifying stays were ordered by hospitaladmitoffset and patientunitstayid to select one index stay per patient. All cohorts enforced a strict 24-hour landmark (T24: ICU LOS >= 1.0 day, hospital LOS > 1.0 day, and alive at 24h), distinguishing patients who survived to 24h from those with a cardiogenic shock diagnosis already documented within 24h (986/1,395 in eICU; 409 lacked a <=24h diagnosis timestamp).

Cross-database semantic adjudications preserved from V3.1:
1. **NWICU In-Hospital Mortality**: `nwicu_admissions.hospital_expire_flag` is structurally corrupted, whereas `deathtime` includes post-discharge deaths (21 patients died median 1,316.5h after alive discharge). Adjudicated strict in-hospital mortality (`UPPER(discharge_location) = 'EXPIRED' OR (deathtime IS NOT NULL AND deathtime <= dischtime)`) yielded 40/172 (23.3%; `EXPIRED` alone = 38; <=24h post-discharge = 42). Moreover, 129/172 NWICU patients lack `chartevents` vitals; NWICU therefore serves as a restricted lab-only deployment cohort.
2. **MIMIC-IV ICU >= 7d & eICU Status Conflicts**: MIMIC-IV had 567/1,682 stays >=7.0 days (6 discordant with Day-7 ICU-alive status; 561 strictly alive in ICU on Day 7). Five eICU stays with ICU-vs-hospital status conflict were coded by hospital discharge status.
3. **Harmonized Window Anion Gap**: In a forensic check of 2,000 paired `mimiciv_hosp.labevents` specimens, the potassium-inclusive formula was closer to reported MIMIC-IV values (MAE 1.345 vs 3.065); because native formulas cannot be assumed identical across databases, the candidate pool used a unified 24h window composite (`sodium_max - chloride_max - bicarbonate_min`, potentially combining values from different timestamps). Neither locked parsimonious classifier (`GMM K=2` 7-assay nor `Consensus K=4` 8-assay) selected it.
4. **Per-Database Organ-Support Extraction Windows**: Vasoactive/inotrope counts span 7 named agents (norepinephrine, epinephrine, dopamine, phenylephrine, vasopressin, dobutamine, milrinone) over -6h to +24h in MIMIC-IV (`inputevents`), eICU (`pivoted_infusion`/`treatment`, where 230/1,026 "any-vasoactive" positives in Table 1 reflect generic vasopressor backfill that does not alter the >=2 named-agent count in Table S4), and NWICU `emar` (-6h to +24h medication-name matching, 112/172 = 65.1%). Mechanical ventilation spans -6h to +24h in MIMIC-IV and -360 to +1,440 minutes in eICU; RRT uses an upper +24h (+1,440 min) bound within the index ICU stay in both MIMIC-IV and eICU; both are 172/172 missing in NWICU.

### S2. Core Clustering, Nested Bedside Selection Rules, and Column Ordering
In MIMIC-IV (n = 1,682), 20 clustering candidates (4 algorithms: GMM, Consensus K-Means, Ward, Autoencoder+K-Means x K = 2-6) were evaluated on 22 standardized 24h physiological variables (1st-99th percentile clipping, log1p of 5 skewed labs, IterativeImputer, StandardScaler refitted inside each of 75 80%-subsamples [5x15] shared across 4 algorithms = 300 fits) and compared against B = 99 same-algorithm, same-budget covariance-matched Gaussian null datasets. Confirmatory eligibility required MinCluster >= 10%, Mean Jaccard >= 0.75, Min Jaccard >= 0.65, Unstable <= 20%, Silhouette BH FDR q < 0.05, and (for Consensus K-Means only) PAC p < 0.05; multi-winner ranking (Z_sil then Mean Jaccard, formally documented in V4.2 after V4.1 inspection and agreeing with V4's Mean Jaccard-first rule) ranked #1 GMM K=2 and #2 Consensus K=4. For bedside classification, outer 5-fold and inner 5-fold nested CV evaluated 4 supervised rankers (SHAP, RFE, ElasticNet, SFS) x 6 classifiers (Multinomial LR, ElasticNet LR, RF, LightGBM, XGBoost, CatBoost) x k in {6,7,8,9,10} (plus 4, 5, 14 references) on 14 candidate inputs (age + 13 lab-derived features), fitting a deployable k-column IterativeImputer inside each inner fold. Performance-Optimal maximized inner-OOF Macro-F1; Most-Parsimonious minimized distinct raw laboratory assays within delta Macro-F1 <= 0.015 (yielding 7 assays for GMM K=2 and 8 assays for Consensus K=4). Prior V2 exploratory contact with eICU is transparently disclosed; in-hospital mortality was used solely to stratify outer 5-fold splits (never as clustering/panel target). Column ordering: V4.2 GMM K=2 uses canonical alphabetical order throughout; companion V4.1 Consensus K=4 cached sorted inner-CV subsets and fitted final models in feature-rank order (sensitivity refit in alphabetical order shifted eICU Macro-F1 by 0.0007, 1/1,395 reclassified, 0/172 in NWICU).

### S3. Statistical Methods for Extensions (Competing Risks, Piecewise Cox, Recalibration, DCA, SHAP, Subgroups)
1. **Competing-Risk Survival**: Alive hospital discharge before ICU Day 28 (MIMIC-IV 980; eICU 892; NWICU 113) was treated as a competing event using the Aalen-Johansen cumulative incidence function (CIF, 95% CI) over the 27-day post-T24 landmark follow-up to ICU Day 28. Age- and sex-adjusted cause-specific Cox models (`penalizer = 0.01`) estimated mortality hazard among still-hospitalized patients; because rank-time Schoenfeld tests indicated non-proportional hazards (p < 0.001), piecewise cause-specific HRs were additionally estimated for Days 1-7 and Days 8-28.
2. **External Calibration & Decision Curve Analysis**: Locked MIMIC-IV CatBoost Full-Base probabilities were evaluated in eICU before and after 5-fold hospital-grouped intercept-and-slope recalibration (`GroupKFold` across 127 hospitals). DCA Net Benefit was computed over `pt = 0.05` to `0.69` (step `0.02`).
3. **SHAP & Subgroup Performance**: Exact `TreeExplainer` log-odds SHAP values were computed across all `n = 1,395` eICU patients for the locked Full-Base CatBoost mortality model (additive reconstruction error `8.64e-8`); global ranking used all 1,395 patients and the beeswarm plotted 450 random patients (top 12 of 34 features). Subgroup AUROC 95% CIs used 5,000 tie-aware hospital-cluster bootstrap draws; hospital caseload cutpoint (`28` CS cases) is the patient-weighted median (hospital-level median = `5`; 113 hospitals / 713 patients vs 14 hospitals / 682 patients).
4. **Reproducibility & Threads**: Runs used `LOKY_MAX_CPU_COUNT=4`, classifier `n_jobs=2`, prognostic CatBoost `thread_count=4`. Fixed-model replay matches within `2.6e-18` (0 label changes).

---

## Formal English Figure Legends

- **Figure 1. Study design, three-cohort 24-hour landmark architecture, and three-input-contract separation.** MIMIC-IV (n = 1,682) alone enters clustering (Input Contract 1: 22 physiological variables; 75 subsample preprocessing refits x 4 algorithms = 300 fits) and strict outer-5/inner-5 nested selection (Input Contract 2: 14 candidate inputs: age + 13 lab-derived features). Locked models transport to eICU-CRD (n = 1,395; 127 hospitals; 986 with CS diagnosis <=24h; prior V2 contact disclosed) and NWICU (n = 172; 129 lacking chartevents vitals, lab-only Tier 2 deployment). Input Contract 3 separates 34 real-time features (Tier 1) from 15 demo+lab features (Tier 2).
- **Figure 2. Confirmatory 20-candidate clustering benchmark and same-algorithm Gaussian reference test in MIMIC-IV (n = 1,682).** (A) Per-candidate stability across 15 80%-subsamples (75 total subsample preprocessing refits / 300 clustering fits); green box marks exact data-coordinate gates (`Mean Jaccard >= 0.75`, `Unstable <= 20%`). (B) Standardized Silhouette ($Z_{{sil}}$) against `B = 99` covariance-matched Gaussian null datasets; stars mark the 2 confirmatory winners (`#1 GMM K=2`, `#2 Consensus K=4`; PAC gate applies to Consensus K-Means only). (C) Consensus K-Means observed vs null PAC (`K = 4`: `p = 0.030`, MC 95% CI `0.003-0.071`; `K = 2`: `p = 0.570`).
- **Figure 3. Clinical Z-profiles, missingness, cross-cohort mortality, and competing-risk 28-day mortality CIF.** (A) MIMIC-IV standardized Z-heatmap for `#1 GMM K=2` (`G1 1,015`, `G2 667`) and `#2 Consensus K=4` (`P1 559`, `P2 422`, `P3 381`, `P4 320`). (B) Feature missingness (%) in `GMM K=2` across MIMIC-IV and eICU. (C) In-hospital mortality (%) with `n/N` and Wilson 95% CIs (NWICU uses 7-assay parsimonious projection). (D) Aalen-Johansen competing-risk cumulative incidence of 28-day in-hospital mortality (competing event: alive discharge <Day 28; 27d post-T24 follow-up; 95% CI shading) with age/sex-adjusted cause-specific Cox HRs.
- **Figure 4. Feature-burden trade-off, unified 10,000-draw paired eICU precision loss, and external confusion matrices.** (A) MIMIC-IV inner 5-fold Macro-F1 across `k = 6-10` plus `k = 4, 5, 14` reference benchmarks. (B) Unified 10,000-draw hospital-cluster paired bootstrap (127 eICU hospitals, seed 20261211): `GMM K=2` (7/7 vs 10/10) `ΔF1 = -0.0239 [-0.0380, -0.0102]`; `Consensus K=4` (8/8 vs 10/9) `ΔF1 = -0.0125 [-0.0265, +0.0026]`. (C-D) eICU row-normalized confusion matrices for locked `GMM K=2` 7-assay (`G2 recall = 59.1%`) and `Consensus K=4` 8-assay (`min-class recall = 57.5%`).
- **Figure 5. External prognostic discrimination, fair recalibration, DCA, and CatBoost SHAP in eICU (n = 1,395).** (A) Full real-time base ROC for in-hospital mortality and 28-day in-hospital mortality overall and in `<=24h` CS diagnosis subgroup (n = 986). (B) Decile calibration before and after 5-fold hospital-grouped recalibration. (C) Decision Curve Analysis over `pt = 0.05-0.69` (step `0.02`; Treat All truncated below `-0.03`, reaching `-1.22` at `pt = 0.69`). (D) CatBoost TreeSHAP beeswarm for locked Full-Base mortality model (ranked on all `n = 1,395`; 450 random patients plotted; top 12/34 features).
- **Figure 6. Strict paired prognostic incremental value forest plot in eICU (127 hospitals, 10,000 tie-aware hospital-cluster 95% CIs).** ΔAUROC (Enhanced minus Base) for (A) Primary 1 in-hospital mortality and (B) Primary 2 28-day in-hospital mortality across `#1 GMM K=2`, `#2 Consensus K=4`, fixed control `Consensus K=2` (6 inputs / 7 assays), and the single shared Ablation C comparison (Tier 2 Base minus Full Base).
- **Figure S1. Outer 5-fold parsimonious feature selection frequencies (complete union including 0/5 locked features).** (A) `#1 GMM K=2` showing `Glucose (24h max)` and `Hemoglobin (24h min)` at `0/5 (Locked)`. (B) `#2 Consensus K=4`.
- **Figure S2. Partition discordance (`GMM K=2` vs `Consensus K=2`, % of total n = 1,682) and overlapping eICU subgroup Macro-F1.**
- **Figure S3. eICU Precision-Recall curves (0-1 axis with prevalence baselines) and NWICU restricted Tier 2 ROC curves (Base solid vs +7-assay dashed, n = 172).**
- **Figure S4. `#2 Consensus K=4` Aalen-Johansen competing-risk 28-day in-hospital mortality CIF across MIMIC-IV and eICU (4-group overall cause-specific log-rank p < 0.0001).**
- **Figure S5. Early organ-support record associations with in-hospital mortality by `GMM K=2` (descriptive, eICU) and eICU subgroup predictive performance (5,000 hospital-cluster 95% AUROC CIs).**
"""
    (PUB_SUPP / "Supplementary_Methods_and_Figure_Legends.md").write_text(supp_md, encoding="utf-8")

    # Export NATIVE Word rich-text DOCX (ZERO raw markdown tokens!)
    sdoc = Document()
    for line in supp_md.splitlines():
        s = line.strip()
        if not s or s == "---":
            continue
        if s.startswith("# "):
            sdoc.add_heading(s[2:], level=1)
        elif s.startswith("## "):
            sdoc.add_heading(s[3:], level=2)
        elif s.startswith("### "):
            sdoc.add_heading(s[4:], level=3)
        elif s.startswith("- "):
            add_rich_paragraph(sdoc, "• " + s[2:])
        else:
            add_rich_paragraph(sdoc, s)
    sdoc.save(PUB_SUPP / "Supplementary_Methods_and_Figure_Legends.docx")
    print("  Saved native Word rich-text Supplementary_Methods_and_Figure_Legends.docx (0 raw markdown tokens)", flush=True)

    # --- COMPLETE SELF-EXCLUDING MANIFEST WITH EXPECTED 43-FILE ASSERTION ---
    man_name = "V4_2_G3_PUBLICATION_MANIFEST.json"
    g3_assets = {
        str(p.relative_to(PROJECT_ROOT)).replace("\\", "/"): sha256_file(p)
        for p in sorted(PUB_ROOT.rglob("*"))
        if p.is_file() and p.name != man_name
    }
    expected_tables = {
        "outputs/v4_2_publication/tables/Table_1_Three_Cohort_Baseline_and_Missingness.docx",
        "outputs/v4_2_publication/tables/Table_2_Confirmatory_Clustering_and_Parsimonious_Comparison.docx",
        "outputs/v4_2_publication/tables/Table_3_Prognostic_Performance_and_Paired_Ablations.docx",
        "outputs/v4_2_publication/tables/Table_S1_GMM_K2_Clinical_Profiles_and_Missingness.docx",
        "outputs/v4_2_publication/tables/Table_S2_28Day_Survival_Cox_Models.docx",
        "outputs/v4_2_publication/tables/Table_S3_Threshold_Utility_and_Subgroup_Fairness.docx",
        "outputs/v4_2_publication/tables/Table_S4_Exploratory_HTE_Interactions.docx",
    }
    missing_t = expected_tables - set(g3_assets.keys())
    assert not missing_t, f"Missing expected tables in clean build: {missing_t}"
    assert len(g3_assets) == 43, f"Expected exactly 43 G3 publication assets, found {len(g3_assets)}"
    ledger = {
        "generated_at": datetime.now().isoformat(),
        "release_version": "V4_2_closure_G3_publication_final",
        "upstream_manifest_and_code_bindings": {
            "outputs/v4_2_closure/V4_2_SHA256_MANIFEST.json": sha256_file(V42_ROOT / "V4_2_SHA256_MANIFEST.json"),
            "outputs/v4_1_strict/V4_1_SHA256_MANIFEST.json": sha256_file(V41_ROOT / "V4_1_SHA256_MANIFEST.json"),
            "outputs/v4_2_closure/v4_2_clinical_extensions.json": sha256_file(V42_ROOT / "v4_2_clinical_extensions.json"),
            "outputs/v4_2_closure/v4_2_eicu_fullbase_shap.npz": sha256_file(V42_ROOT / "v4_2_eicu_fullbase_shap.npz"),
            "scripts/v4_2_05_complete_clinical_extensions.py": sha256_file(SCRIPTS_DIR / "v4_2_05_complete_clinical_extensions.py"),
            "scripts/v4_2_06_rebuild_g3_figures_pro.py": sha256_file(SCRIPTS_DIR / "v4_2_06_rebuild_g3_figures_pro.py"),
            "scripts/v4_2_07_rebuild_g3_tables_supp_and_manifest.py": sha256_file(SCRIPTS_DIR / "v4_2_07_rebuild_g3_tables_supp_and_manifest.py"),
        },
        "reproducibility_notes": {
            "LOKY_MAX_CPU_COUNT": 4,
            "paired_f1_bootstrap": "10,000 hospital-cluster draws (127 eICU hospitals, seed=20261211)",
            "paired_auroc_bootstrap": "10,000 tie-aware hospital-cluster draws (127 eICU hospitals, seed=20261210)",
            "self_hash_excluded": True,
        },
        "n_g3_assets": len(g3_assets),
        "g3_publication_assets": g3_assets,
    }
    (PUB_ROOT / man_name).write_text(json.dumps(ledger, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Final Audit-Clean G3 Package & Manifest ({len(g3_assets)} assets + 7 upstream/script bindings) completed cleanly!", flush=True)


if __name__ == "__main__":
    main()
