-- eICU-CRD Cardiogenic Shock Cohort Extraction (Read-Only, G1 v1.0)
-- Time Zero: ICU admission (offset = 0); Feature Window: [-360 min, +1440 min]

WITH cs_dx AS (
    SELECT DISTINCT patientunitstayid
    FROM eicu.diagnosis
    WHERE LOWER(diagnosisstring) LIKE '%cardiogenic shock%'
       OR icd9code LIKE '%785.51%'
       OR icd9code LIKE '%R57.0%'
    UNION
    SELECT DISTINCT patientunitstayid
    FROM eicu.admissiondx
    WHERE LOWER(admitdxpath) LIKE '%cardiogenic shock%'
       OR LOWER(admitdxname) LIKE '%cardiogenic shock%'
),
pts_ranked AS (
    SELECT
        p.patientunitstayid,
        p.uniquepid,
        p.hospitalid,
        CASE WHEN p.age = '> 89' THEN 90.0 WHEN p.age ~ '^[0-9]+$' THEN p.age::numeric ELSE NULL END AS age,
        CASE WHEN LOWER(p.gender) = 'male' THEN 1 ELSE 0 END AS sex_male,
        p.unitdischargeoffset / 1440.0 AS icu_los_days,
        p.hospitaldischargeoffset / 1440.0 AS hosp_los_days,
        CASE WHEN LOWER(p.hospitaldischargestatus) = 'expired' THEN 1 ELSE 0 END AS hosp_mortality,
        CASE WHEN LOWER(p.unitdischargestatus) = 'expired' THEN 1 ELSE 0 END AS icu_mortality,
        ROW_NUMBER() OVER (PARTITION BY p.uniquepid ORDER BY p.hospitaladmitoffset DESC, p.patientunitstayid) AS rn
    FROM eicu.patient p
    JOIN cs_dx c ON p.patientunitstayid = c.patientunitstayid
),
base AS (
    SELECT *
    FROM pts_ranked
    WHERE rn = 1 AND age >= 18
),
vitals24 AS (
    SELECT
        v.patientunitstayid,
        MIN(v.heartrate) AS hr_min,
        AVG(v.heartrate) AS hr_mean,
        MAX(v.heartrate) AS hr_max,
        MIN(COALESCE(v.ibp_systolic, v.nibp_systolic)) AS sbp_min,
        AVG(COALESCE(v.ibp_systolic, v.nibp_systolic)) AS sbp_mean,
        MAX(COALESCE(v.ibp_systolic, v.nibp_systolic)) AS sbp_max,
        MIN(COALESCE(v.ibp_diastolic, v.nibp_diastolic)) AS dbp_min,
        AVG(COALESCE(v.ibp_diastolic, v.nibp_diastolic)) AS dbp_mean,
        MIN(COALESCE(v.ibp_mean, v.nibp_mean)) AS mbp_min,
        AVG(COALESCE(v.ibp_mean, v.nibp_mean)) AS mbp_mean,
        MAX(COALESCE(v.ibp_mean, v.nibp_mean)) AS mbp_max,
        AVG(v.respiratoryrate) AS resp_rate_mean,
        MAX(v.respiratoryrate) AS resp_rate_max,
        MIN(v.spo2) AS spo2_min,
        AVG(v.spo2) AS spo2_mean,
        AVG(CASE WHEN v.temperature > 50 THEN (v.temperature - 32.0) * 5.0 / 9.0 ELSE v.temperature END) AS temp_mean
    FROM eicu.pivoted_vital v
    JOIN base b ON v.patientunitstayid = b.patientunitstayid
    WHERE v.chartoffset BETWEEN -360 AND 1440
    GROUP BY v.patientunitstayid
),
lab24 AS (
    SELECT
        l.patientunitstayid,
        MAX(l.wbc) AS wbc_max,
        MIN(l.hemoglobin) AS hemoglobin_min,
        MIN(l.hematocrit) AS hematocrit_min,
        MIN(l.platelets) AS platelets_min,
        MAX(l.creatinine) AS creatinine_max,
        MAX(l.bun) AS bun_max,
        MAX(l.bilirubin) AS bilirubin_max,
        MIN(l.albumin) AS albumin_min,
        MAX(l.ast) AS ast_max,
        MAX(l.alt) AS alt_max,
        MIN(l.sodium) AS sodium_min,
        MAX(l.sodium) AS sodium_max,
        MAX(l.potassium) AS potassium_max,
        MAX(l.chloride) AS chloride_max,
        MIN(COALESCE(l.bicarbonate, l.totalco2)) AS bicarbonate_min,
        MAX(l.glucose) AS glucose_max,
        MIN(l.calcium) AS calcium_min,
        MAX(l.ptt) AS ptt_max,
        MAX(l.lactate) AS lactate_max
    FROM eicu.pivoted_lab l
    JOIN base b ON l.patientunitstayid = b.patientunitstayid
    WHERE l.chartoffset BETWEEN -360 AND 1440
    GROUP BY l.patientunitstayid
),
bg24 AS (
    SELECT
        g.patientunitstayid,
        MAX(g.aniongap) AS aniongap_max,
        MIN(g.ph) AS ph_min,
        MIN(g.baseexcess) AS baseexcess_min
    FROM eicu.pivoted_bg g
    JOIN base b ON g.patientunitstayid = b.patientunitstayid
    WHERE g.chartoffset BETWEEN -360 AND 1440
    GROUP BY g.patientunitstayid
),
gcs24 AS (
    SELECT
        s.patientunitstayid,
        MIN(s.gcs) AS gcs_min
    FROM eicu.pivoted_score s
    JOIN base b ON s.patientunitstayid = b.patientunitstayid
    WHERE s.chartoffset BETWEEN -360 AND 1440 AND s.gcs IS NOT NULL
    GROUP BY s.patientunitstayid
),
mv24 AS (
    SELECT DISTINCT t.patientunitstayid, 1 AS mechvent_24h
    FROM eicu.treatment t
    JOIN base b ON t.patientunitstayid = b.patientunitstayid
    WHERE t.treatmentoffset BETWEEN -360 AND 1440
      AND (LOWER(t.treatmentstring) LIKE '%mechanical ventilation%' OR LOWER(t.treatmentstring) LIKE '%endotracheal tube%' OR LOWER(t.treatmentstring) LIKE '%intubation%')
),
uo24 AS (
    SELECT
        u.patientunitstayid,
        SUM(u.urineoutput) AS urineoutput_24h
    FROM eicu.pivoted_uo u
    JOIN base b ON u.patientunitstayid = b.patientunitstayid
    WHERE u.chartoffset BETWEEN 0 AND 1440
      AND u.urineoutput > 0
    GROUP BY u.patientunitstayid
),
inf24 AS (
    SELECT
        i.patientunitstayid,
        MAX(CASE WHEN COALESCE(i.norepinephrine, 0) > 0 THEN 1 ELSE 0 END) AS norepi_24h,
        MAX(CASE WHEN COALESCE(i.epinephrine, 0) > 0 THEN 1 ELSE 0 END) AS epi_24h,
        MAX(CASE WHEN COALESCE(i.dopamine, 0) > 0 THEN 1 ELSE 0 END) AS dopamine_24h,
        MAX(CASE WHEN COALESCE(i.phenylephrine, 0) > 0 THEN 1 ELSE 0 END) AS phenylephrine_24h,
        MAX(CASE WHEN COALESCE(i.vasopressin, 0) > 0 THEN 1 ELSE 0 END) AS vasopressin_24h,
        MAX(CASE WHEN COALESCE(i.dobutamine, 0) > 0 THEN 1 ELSE 0 END) AS dobutamine_24h,
        MAX(CASE WHEN COALESCE(i.milrinone, 0) > 0 THEN 1 ELSE 0 END) AS milrinone_24h
    FROM eicu.pivoted_infusion i
    JOIN base b ON i.patientunitstayid = b.patientunitstayid
    WHERE i.chartoffset BETWEEN -360 AND 1440
    GROUP BY i.patientunitstayid
),
tv24 AS (
    SELECT DISTINCT patientunitstayid, 1 AS tv_vaso_24h
    FROM eicu.pivoted_treatment_vasopressor
    WHERE patientunitstayid IN (SELECT patientunitstayid FROM base)
      AND chartoffset BETWEEN -360 AND 1440
      AND COALESCE(vasopressor, 0) > 0
),
rrt_flag AS (
    SELECT
        t.patientunitstayid,
        1 AS rrt_any,
        MAX(CASE WHEN t.treatmentoffset <= 1440 THEN 1 ELSE 0 END) AS rrt_24h
    FROM eicu.treatment t
    JOIN base b ON t.patientunitstayid = b.patientunitstayid
    WHERE LOWER(t.treatmentstring) LIKE '%dialysis%'
       OR LOWER(t.treatmentstring) LIKE '%crrt%'
       OR LOWER(t.treatmentstring) LIKE '%hemodialysis%'
       OR LOWER(t.treatmentstring) LIKE '%ultrafiltration%'
    GROUP BY t.patientunitstayid
),
comorb AS (
    SELECT
        d.patientunitstayid,
        MAX(CASE WHEN LOWER(d.diagnosisstring) LIKE '%myocardial infarction%' OR d.icd9code LIKE '%410%' OR d.icd9code LIKE '%I21%' THEN 1 ELSE 0 END) AS hx_ami,
        MAX(CASE WHEN LOWER(d.diagnosisstring) LIKE '%heart failure%' OR LOWER(d.diagnosisstring) LIKE '%chf%' OR d.icd9code LIKE '%428%' OR d.icd9code LIKE '%I50%' THEN 1 ELSE 0 END) AS hx_hf,
        MAX(CASE WHEN LOWER(d.diagnosisstring) LIKE '%atrial fibrillation%' OR d.icd9code LIKE '%427.31%' OR d.icd9code LIKE '%I48%' THEN 1 ELSE 0 END) AS hx_afib,
        MAX(CASE WHEN LOWER(d.diagnosisstring) LIKE '%diabetes%' OR d.icd9code LIKE '%250%' THEN 1 ELSE 0 END) AS hx_dm,
        MAX(CASE WHEN LOWER(d.diagnosisstring) LIKE '%chronic kidney%' OR LOWER(d.diagnosisstring) LIKE '%chronic renal%' OR d.icd9code LIKE '%585%' THEN 1 ELSE 0 END) AS hx_ckd,
        MAX(CASE WHEN LOWER(d.diagnosisstring) LIKE '%hypertension%' OR d.icd9code LIKE '%401%' THEN 1 ELSE 0 END) AS hx_htn,
        MAX(CASE WHEN LOWER(d.diagnosisstring) LIKE '%copd%' OR d.icd9code LIKE '%496%' THEN 1 ELSE 0 END) AS hx_copd
    FROM eicu.diagnosis d
    WHERE d.patientunitstayid IN (SELECT patientunitstayid FROM base)
    GROUP BY d.patientunitstayid
)
SELECT
    'eicu'::text AS cohort,
    b.hospitalid::text AS site_id,
    b.patientunitstayid::text AS patient_stay_id,
    b.uniquepid::text AS patient_id,
    b.age,
    b.sex_male,
    b.icu_los_days,
    GREATEST(COALESCE(b.hosp_los_days, b.icu_los_days), 0.0) AS hosp_los_days,
    -- Landmark eligibility flag
    CASE
        WHEN b.icu_los_days >= 1.0
         AND NOT (b.hosp_mortality = 1 AND COALESCE(b.hosp_los_days, b.icu_los_days) <= 1.0)
        THEN 1 ELSE 0
    END AS landmark_24h_eligible,
    -- Outcomes
    b.hosp_mortality,
    CASE WHEN b.hosp_mortality = 1 AND COALESCE(b.hosp_los_days, b.icu_los_days) <= 28.0 THEN 1 ELSE 0 END AS hosp_mortality_28d,
    LEAST(GREATEST(COALESCE(b.hosp_los_days, b.icu_los_days), 0.01), 28.0) AS hosp_survival_days_28d,
    CASE WHEN b.icu_los_days >= 7.0 THEN 1 ELSE 0 END AS prolonged_icu_7d,
    b.icu_mortality,
    NULL::int AS mortality_28d_all,
    -- Vitals (0-24h)
    v.hr_min,
    v.hr_mean,
    v.hr_max,
    v.sbp_min,
    v.sbp_mean,
    v.sbp_max,
    v.dbp_min,
    v.dbp_mean,
    v.mbp_min,
    v.mbp_mean,
    v.mbp_max,
    v.resp_rate_mean,
    v.resp_rate_max,
    v.spo2_min,
    v.spo2_mean,
    v.temp_mean,
    CASE WHEN v.sbp_mean > 0 THEN v.hr_mean / v.sbp_mean ELSE NULL END AS shock_index_mean,
    -- Labs (0-24h)
    l.wbc_max,
    l.hemoglobin_min,
    l.hematocrit_min,
    l.platelets_min,
    l.creatinine_max,
    l.bun_max,
    l.bilirubin_max,
    l.albumin_min,
    l.ast_max,
    l.alt_max,
    l.sodium_min,
    l.sodium_max,
    l.potassium_max,
    l.chloride_max,
    l.bicarbonate_min,
    COALESCE(g.aniongap_max, CASE WHEN l.sodium_max IS NOT NULL AND l.chloride_max IS NOT NULL AND l.bicarbonate_min IS NOT NULL THEN (l.sodium_max - l.chloride_max - l.bicarbonate_min) ELSE NULL END) AS aniongap_max,
    l.glucose_max,
    l.calcium_min,
    l.ptt_max,
    l.lactate_max,
    g.ph_min,
    g.baseexcess_min,
    gcs.gcs_min,
    -- Clinical support & severity
    NULL::numeric AS sofa_24h,
    u.urineoutput_24h,
    COALESCE(mv.mechvent_24h, 0) AS mechvent_24h,
    GREATEST(
        COALESCE(inf.norepi_24h,0) + COALESCE(inf.epi_24h,0) + COALESCE(inf.dopamine_24h,0) + COALESCE(inf.dobutamine_24h,0) + COALESCE(inf.milrinone_24h,0) + COALESCE(inf.vasopressin_24h,0) + COALESCE(inf.phenylephrine_24h,0),
        COALESCE(tv.tv_vaso_24h, 0)
    ) AS n_vasoactive_24h,
    CASE WHEN COALESCE(inf.norepi_24h,0)=1 OR COALESCE(inf.epi_24h,0)=1 OR COALESCE(inf.dopamine_24h,0)=1 OR COALESCE(inf.phenylephrine_24h,0)=1 OR COALESCE(inf.vasopressin_24h,0)=1 OR COALESCE(tv.tv_vaso_24h,0)=1 THEN 1 ELSE 0 END AS vasopressor_24h,
    CASE WHEN COALESCE(inf.dobutamine_24h,0)=1 OR COALESCE(inf.milrinone_24h,0)=1 THEN 1 ELSE 0 END AS inotrope_24h,
    COALESCE(inf.norepi_24h, 0) AS norepi_24h,
    COALESCE(inf.epi_24h, 0) AS epi_24h,
    COALESCE(inf.dopamine_24h, 0) AS dopamine_24h,
    COALESCE(inf.dobutamine_24h, 0) AS dobutamine_24h,
    COALESCE(inf.milrinone_24h, 0) AS milrinone_24h,
    COALESCE(inf.vasopressin_24h, 0) AS vasopressin_24h,
    COALESCE(inf.phenylephrine_24h, 0) AS phenylephrine_24h,
    COALESCE(rrt.rrt_any, 0) AS rrt_any,
    COALESCE(rrt.rrt_24h, 0) AS rrt_24h,
    -- Comorbidities
    COALESCE(cm.hx_ami, 0) AS hx_ami,
    COALESCE(cm.hx_hf, 0) AS hx_hf,
    COALESCE(cm.hx_afib, 0) AS hx_afib,
    COALESCE(cm.hx_dm, 0) AS hx_dm,
    COALESCE(cm.hx_ckd, 0) AS hx_ckd,
    COALESCE(cm.hx_htn, 0) AS hx_htn,
    COALESCE(cm.hx_copd, 0) AS hx_copd
FROM base b
LEFT JOIN vitals24 v ON b.patientunitstayid = v.patientunitstayid
LEFT JOIN lab24 l ON b.patientunitstayid = l.patientunitstayid
LEFT JOIN bg24 g ON b.patientunitstayid = g.patientunitstayid
LEFT JOIN gcs24 gcs ON b.patientunitstayid = gcs.patientunitstayid
LEFT JOIN mv24 mv ON b.patientunitstayid = mv.patientunitstayid
LEFT JOIN uo24 u ON b.patientunitstayid = u.patientunitstayid
LEFT JOIN inf24 inf ON b.patientunitstayid = inf.patientunitstayid
LEFT JOIN tv24 tv ON b.patientunitstayid = tv.patientunitstayid
LEFT JOIN rrt_flag rrt ON b.patientunitstayid = rrt.patientunitstayid
LEFT JOIN comorb cm ON b.patientunitstayid = cm.patientunitstayid;
