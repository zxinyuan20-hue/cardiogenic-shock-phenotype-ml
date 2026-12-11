-- MIMIC-IV Cardiogenic Shock Cohort Extraction (Read-Only, G1 v1.0)
-- Time Zero: ICU intime; Feature Window: [-6h, +24h] (mimiciv_derived first_day_*)
-- Primary Cohort Flag: adult >= 18, first ICU stay, ICU LOS >= 24h, alive at 24h landmark

WITH cs_adm AS (
    SELECT DISTINCT subject_id, hadm_id
    FROM mimiciv_hosp.diagnoses_icd
    WHERE (icd_version = 9 AND icd_code = '78551')
       OR (icd_version = 10 AND icd_code LIKE 'R570%')
),
comorb AS (
    SELECT
        hadm_id,
        MAX(CASE WHEN (icd_version=9 AND icd_code LIKE '410%') OR (icd_version=10 AND (icd_code LIKE 'I21%' OR icd_code LIKE 'I22%')) THEN 1 ELSE 0 END) AS hx_ami,
        MAX(CASE WHEN (icd_version=9 AND icd_code LIKE '428%') OR (icd_version=10 AND icd_code LIKE 'I50%') THEN 1 ELSE 0 END) AS hx_hf,
        MAX(CASE WHEN (icd_version=9 AND icd_code = '42731') OR (icd_version=10 AND icd_code LIKE 'I48%') THEN 1 ELSE 0 END) AS hx_afib,
        MAX(CASE WHEN (icd_version=9 AND icd_code LIKE '250%') OR (icd_version=10 AND (icd_code LIKE 'E10%' OR icd_code LIKE 'E11%' OR icd_code LIKE 'E13%')) THEN 1 ELSE 0 END) AS hx_dm,
        MAX(CASE WHEN (icd_version=9 AND icd_code LIKE '585%') OR (icd_version=10 AND icd_code LIKE 'N18%') THEN 1 ELSE 0 END) AS hx_ckd,
        MAX(CASE WHEN (icd_version=9 AND (icd_code LIKE '401%' OR icd_code LIKE '402%' OR icd_code LIKE '403%' OR icd_code LIKE '404%')) OR (icd_version=10 AND (icd_code LIKE 'I10%' OR icd_code LIKE 'I11%' OR icd_code LIKE 'I12%' OR icd_code LIKE 'I13%')) THEN 1 ELSE 0 END) AS hx_htn,
        MAX(CASE WHEN (icd_version=9 AND (icd_code LIKE '491%' OR icd_code LIKE '492%' OR icd_code LIKE '496%')) OR (icd_version=10 AND icd_code LIKE 'J44%') THEN 1 ELSE 0 END) AS hx_copd
    FROM mimiciv_hosp.diagnoses_icd
    WHERE hadm_id IN (SELECT hadm_id FROM cs_adm)
    GROUP BY hadm_id
),
icu_ranked AS (
    SELECT
        i.subject_id,
        i.hadm_id,
        i.stay_id,
        i.first_careunit,
        i.intime,
        i.outtime,
        i.los AS icu_los_days,
        EXTRACT(EPOCH FROM (a.dischtime - i.intime)) / 86400.0 AS hosp_los_from_icu_days,
        a.hospital_expire_flag,
        a.deathtime,
        p.dod,
        p.gender,
        (p.anchor_age + EXTRACT(YEAR FROM a.admittime) - p.anchor_year)::numeric AS age,
        ROW_NUMBER() OVER (PARTITION BY i.subject_id ORDER BY i.intime) AS rn
    FROM mimiciv_icu.icustays i
    JOIN cs_adm c ON i.hadm_id = c.hadm_id
    JOIN mimiciv_hosp.admissions a ON i.hadm_id = a.hadm_id
    JOIN mimiciv_hosp.patients p ON i.subject_id = p.subject_id
),
base AS (
    SELECT *
    FROM icu_ranked
    WHERE rn = 1 AND age >= 18
),
vaso24 AS (
    SELECT
        va.stay_id,
        1 AS vasopressor_or_inotrope_24h,
        MAX(CASE WHEN COALESCE(va.norepinephrine, 0) > 0 THEN 1 ELSE 0 END) AS norepi_24h,
        MAX(CASE WHEN COALESCE(va.epinephrine, 0) > 0 THEN 1 ELSE 0 END) AS epi_24h,
        MAX(CASE WHEN COALESCE(va.dopamine, 0) > 0 THEN 1 ELSE 0 END) AS dopamine_24h,
        MAX(CASE WHEN COALESCE(va.phenylephrine, 0) > 0 THEN 1 ELSE 0 END) AS phenylephrine_24h,
        MAX(CASE WHEN COALESCE(va.vasopressin, 0) > 0 THEN 1 ELSE 0 END) AS vasopressin_24h,
        MAX(CASE WHEN COALESCE(va.dobutamine, 0) > 0 THEN 1 ELSE 0 END) AS dobutamine_24h,
        MAX(CASE WHEN COALESCE(va.milrinone, 0) > 0 THEN 1 ELSE 0 END) AS milrinone_24h,
        MAX(CASE WHEN COALESCE(va.dobutamine, 0) > 0 OR COALESCE(va.milrinone, 0) > 0 THEN 1 ELSE 0 END) AS inotrope_24h,
        MAX(CASE WHEN COALESCE(va.norepinephrine, 0) > 0 OR COALESCE(va.epinephrine, 0) > 0 OR COALESCE(va.dopamine, 0) > 0 OR COALESCE(va.phenylephrine, 0) > 0 OR COALESCE(va.vasopressin, 0) > 0 THEN 1 ELSE 0 END) AS vasopressor_24h
    FROM mimiciv_derived.vasoactive_agent va
    JOIN base b ON va.stay_id = b.stay_id
    WHERE va.starttime <= b.intime + INTERVAL '24 hours'
      AND (va.endtime IS NULL OR va.endtime >= b.intime - INTERVAL '6 hours')
    GROUP BY va.stay_id
),
rrt_flag AS (
    SELECT
        r.stay_id,
        1 AS rrt_any,
        MAX(CASE WHEN r.charttime <= b.intime + INTERVAL '24 hours' THEN 1 ELSE 0 END) AS rrt_24h
    FROM mimiciv_derived.rrt r
    JOIN base b ON r.stay_id = b.stay_id
    WHERE r.dialysis_active = 1
    GROUP BY r.stay_id
),
mv24 AS (
    SELECT DISTINCT vd.stay_id, 1 AS mechvent_24h
    FROM mimiciv_derived.ventilation_durations_iv vd
    JOIN base b ON vd.stay_id = b.stay_id
    WHERE vd.starttime <= b.intime + INTERVAL '24 hours'
      AND (vd.endtime IS NULL OR vd.endtime >= b.intime - INTERVAL '6 hours')
)
SELECT
    'mimiciv'::text AS cohort,
    'BIDMC'::text AS site_id,
    b.stay_id::text AS patient_stay_id,
    b.subject_id::text AS patient_id,
    b.age,
    CASE WHEN b.gender = 'M' THEN 1 ELSE 0 END AS sex_male,
    b.icu_los_days,
    GREATEST(COALESCE(b.hosp_los_from_icu_days, b.icu_los_days), 0.0) AS hosp_los_days,
    -- Landmark eligibility flag
    CASE
        WHEN b.icu_los_days >= 1.0
         AND (b.deathtime IS NULL OR b.deathtime > b.intime + INTERVAL '24 hours')
        THEN 1 ELSE 0
    END AS landmark_24h_eligible,
    -- Outcomes
    b.hospital_expire_flag::int AS hosp_mortality,
    CASE
        WHEN b.hospital_expire_flag = 1
         AND COALESCE(EXTRACT(EPOCH FROM (b.deathtime - b.intime)) / 86400.0, b.hosp_los_from_icu_days) <= 28.0
        THEN 1 ELSE 0
    END AS hosp_mortality_28d,
    LEAST(
        GREATEST(
            CASE
                WHEN b.hospital_expire_flag = 1 AND b.deathtime IS NOT NULL
                THEN EXTRACT(EPOCH FROM (b.deathtime - b.intime)) / 86400.0
                ELSE COALESCE(b.hosp_los_from_icu_days, b.icu_los_days)
            END,
            0.01
        ),
        28.0
    ) AS hosp_survival_days_28d,
    CASE WHEN b.icu_los_days >= 7.0 THEN 1 ELSE 0 END AS prolonged_icu_7d,
    CASE WHEN b.deathtime IS NOT NULL AND b.deathtime <= b.outtime + INTERVAL '6 hours' THEN 1 ELSE 0 END AS icu_mortality,
    CASE
        WHEN (b.deathtime IS NOT NULL AND b.deathtime <= b.intime + INTERVAL '28 days')
          OR (b.dod IS NOT NULL AND b.dod <= b.intime::date + 28)
        THEN 1 ELSE 0
    END AS mortality_28d_all,
    -- Vitals (0-24h)
    v.heart_rate_min AS hr_min,
    v.heart_rate_mean AS hr_mean,
    v.heart_rate_max AS hr_max,
    v.sbp_min AS sbp_min,
    v.sbp_mean AS sbp_mean,
    v.sbp_max AS sbp_max,
    v.dbp_min AS dbp_min,
    v.dbp_mean AS dbp_mean,
    v.mbp_min AS mbp_min,
    v.mbp_mean AS mbp_mean,
    v.mbp_max AS mbp_max,
    v.resp_rate_mean AS resp_rate_mean,
    v.resp_rate_max AS resp_rate_max,
    v.spo2_min AS spo2_min,
    v.spo2_mean AS spo2_mean,
    v.temperature_mean AS temp_mean,
    CASE WHEN v.sbp_mean > 0 THEN v.heart_rate_mean / v.sbp_mean ELSE NULL END AS shock_index_mean,
    -- Labs (0-24h)
    l.wbc_max,
    l.hemoglobin_min,
    l.hematocrit_min,
    l.platelets_min,
    l.creatinine_max,
    l.bun_max,
    l.bilirubin_total_max AS bilirubin_max,
    l.albumin_min,
    l.ast_max,
    l.alt_max,
    l.sodium_min,
    l.sodium_max,
    l.potassium_max,
    l.chloride_max,
    COALESCE(l.bicarbonate_min, bg.bicarbonate_min) AS bicarbonate_min,
    l.aniongap_max,
    COALESCE(l.glucose_max, bg.glucose_max, v.glucose_max) AS glucose_max,
    l.calcium_min,
    l.ptt_max,
    bg.lactate_max,
    bg.ph_min,
    bg.baseexcess_min,
    gcs.gcs_min,
    -- Clinical support & severity (for Table 1, Tier 1 prognostic ML & exploratory HTE)
    s.sofa AS sofa_24h,
    uo.urineoutput AS urineoutput_24h,
    COALESCE(mv.mechvent_24h, 0) AS mechvent_24h,
    (COALESCE(va.norepi_24h,0) + COALESCE(va.epi_24h,0) + COALESCE(va.dopamine_24h,0) + COALESCE(va.dobutamine_24h,0) + COALESCE(va.milrinone_24h,0) + COALESCE(va.vasopressin_24h,0) + COALESCE(va.phenylephrine_24h,0)) AS n_vasoactive_24h,
    COALESCE(va.vasopressor_24h, 0) AS vasopressor_24h,
    COALESCE(va.inotrope_24h, 0) AS inotrope_24h,
    COALESCE(va.norepi_24h, 0) AS norepi_24h,
    COALESCE(va.epi_24h, 0) AS epi_24h,
    COALESCE(va.dopamine_24h, 0) AS dopamine_24h,
    COALESCE(va.dobutamine_24h, 0) AS dobutamine_24h,
    COALESCE(va.milrinone_24h, 0) AS milrinone_24h,
    COALESCE(va.vasopressin_24h, 0) AS vasopressin_24h,
    COALESCE(va.phenylephrine_24h, 0) AS phenylephrine_24h,
    COALESCE(rrt.rrt_any, 0) AS rrt_any,
    COALESCE(rrt.rrt_24h, 0) AS rrt_24h,
    -- Comorbidities (for Table 1)
    COALESCE(cm.hx_ami, 0) AS hx_ami,
    COALESCE(cm.hx_hf, 0) AS hx_hf,
    COALESCE(cm.hx_afib, 0) AS hx_afib,
    COALESCE(cm.hx_dm, 0) AS hx_dm,
    COALESCE(cm.hx_ckd, 0) AS hx_ckd,
    COALESCE(cm.hx_htn, 0) AS hx_htn,
    COALESCE(cm.hx_copd, 0) AS hx_copd
FROM base b
LEFT JOIN mimiciv_derived.first_day_vitalsign v ON b.stay_id = v.stay_id
LEFT JOIN mimiciv_derived.first_day_lab l ON b.stay_id = l.stay_id
LEFT JOIN mimiciv_derived.first_day_bg bg ON b.stay_id = bg.stay_id
LEFT JOIN mimiciv_derived.first_day_gcs gcs ON b.stay_id = gcs.stay_id
LEFT JOIN mimiciv_derived.first_day_sofa s ON b.stay_id = s.stay_id
LEFT JOIN mimiciv_derived.first_day_urine_output uo ON b.stay_id = uo.stay_id
LEFT JOIN vaso24 va ON b.stay_id = va.stay_id
LEFT JOIN mv24 mv ON b.stay_id = mv.stay_id
LEFT JOIN rrt_flag rrt ON b.stay_id = rrt.stay_id
LEFT JOIN comorb cm ON b.hadm_id = cm.hadm_id;
