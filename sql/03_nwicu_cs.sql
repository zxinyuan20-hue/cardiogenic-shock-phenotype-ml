-- NWICU Cardiogenic Shock Cohort Extraction (Read-Only, G1 v1.0)
-- Located in schema `nwicu` inside local `mimiciv` database
-- Note: NWICU hospital_expire_flag is unreliable; in-hospital mortality uses discharge_location='EXPIRED' OR deathtime IS NOT NULL

WITH cs_adm AS (
    SELECT DISTINCT subject_id, hadm_id
    FROM nwicu.nwicu_diagnoses_icd
    WHERE (icd_version::text = '9' AND REPLACE(icd_code, '.', '') = '78551')
       OR (icd_version::text = '10' AND REPLACE(icd_code, '.', '') LIKE 'R570%')
),
comorb AS (
    SELECT
        hadm_id,
        MAX(CASE WHEN (icd_version::text='9' AND REPLACE(icd_code,'.','') LIKE '410%') OR (icd_version::text='10' AND (REPLACE(icd_code,'.','') LIKE 'I21%' OR REPLACE(icd_code,'.','') LIKE 'I22%')) THEN 1 ELSE 0 END) AS hx_ami,
        MAX(CASE WHEN (icd_version::text='9' AND REPLACE(icd_code,'.','') LIKE '428%') OR (icd_version::text='10' AND REPLACE(icd_code,'.','') LIKE 'I50%') THEN 1 ELSE 0 END) AS hx_hf,
        MAX(CASE WHEN (icd_version::text='9' AND REPLACE(icd_code,'.','') = '42731') OR (icd_version::text='10' AND REPLACE(icd_code,'.','') LIKE 'I48%') THEN 1 ELSE 0 END) AS hx_afib,
        MAX(CASE WHEN (icd_version::text='9' AND REPLACE(icd_code,'.','') LIKE '250%') OR (icd_version::text='10' AND (REPLACE(icd_code,'.','') LIKE 'E10%' OR REPLACE(icd_code,'.','') LIKE 'E11%' OR REPLACE(icd_code,'.','') LIKE 'E13%')) THEN 1 ELSE 0 END) AS hx_dm,
        MAX(CASE WHEN (icd_version::text='9' AND REPLACE(icd_code,'.','') LIKE '585%') OR (icd_version::text='10' AND REPLACE(icd_code,'.','') LIKE 'N18%') THEN 1 ELSE 0 END) AS hx_ckd,
        MAX(CASE WHEN (icd_version::text='9' AND (REPLACE(icd_code,'.','') LIKE '401%' OR REPLACE(icd_code,'.','') LIKE '402%' OR REPLACE(icd_code,'.','') LIKE '403%')) OR (icd_version::text='10' AND (REPLACE(icd_code,'.','') LIKE 'I10%' OR REPLACE(icd_code,'.','') LIKE 'I11%' OR REPLACE(icd_code,'.','') LIKE 'I12%')) THEN 1 ELSE 0 END) AS hx_htn,
        MAX(CASE WHEN (icd_version::text='9' AND (REPLACE(icd_code,'.','') LIKE '491%' OR REPLACE(icd_code,'.','') LIKE '492%' OR REPLACE(icd_code,'.','') LIKE '496%')) OR (icd_version::text='10' AND REPLACE(icd_code,'.','') LIKE 'J44%') THEN 1 ELSE 0 END) AS hx_copd
    FROM nwicu.nwicu_diagnoses_icd
    WHERE hadm_id IN (SELECT hadm_id FROM cs_adm)
    GROUP BY hadm_id
),
icu_ranked AS (
    SELECT
        i.subject_id,
        i.hadm_id,
        i.stay_id,
        i.intime::timestamp AS intime,
        i.outtime::timestamp AS outtime,
        i.los::numeric AS icu_los_days,
        a.dischtime::timestamp AS dischtime,
        a.deathtime::timestamp AS deathtime,
        a.discharge_location,
        p.gender,
        p.anchor_age::numeric AS age,
        CASE WHEN UPPER(COALESCE(a.discharge_location, '')) = 'EXPIRED' OR a.deathtime IS NOT NULL THEN 1 ELSE 0 END AS hosp_mortality,
        ROW_NUMBER() OVER (PARTITION BY i.subject_id ORDER BY i.intime::timestamp) AS rn
    FROM nwicu.nwicu_icustays i
    JOIN cs_adm c ON i.hadm_id = c.hadm_id
    JOIN nwicu.nwicu_admissions a ON i.hadm_id = a.hadm_id
    JOIN nwicu.nwicu_patients p ON i.subject_id = p.subject_id
),
base AS (
    SELECT *
    FROM icu_ranked
    WHERE rn = 1 AND age >= 18
),
ce24 AS (
    SELECT
        b.stay_id,
        c.charttime::timestamp AS charttime,
        c.itemid,
        c.valuenum::numeric AS val
    FROM base b
    JOIN nwicu.nwicu_chartevents c ON b.hadm_id = c.hadm_id
    WHERE c.itemid IN ('320045','320277','320210','320179','320180','323761','320050','320051')
      AND c.charttime::timestamp BETWEEN b.intime - INTERVAL '6 hours' AND b.intime + INTERVAL '24 hours'
      AND c.valuenum ~ '^-?[0-9]+(\.[0-9]+)?$'
),
bp_paired AS (
    SELECT
        stay_id,
        charttime,
        MAX(CASE WHEN itemid IN ('320179','320050') THEN val END) AS sbp,
        MAX(CASE WHEN itemid IN ('320180','320051') THEN val END) AS dbp
    FROM ce24
    WHERE itemid IN ('320179','320180','320050','320051')
    GROUP BY stay_id, charttime
),
vitals24 AS (
    SELECT
        b.stay_id,
        MIN(CASE WHEN ce.itemid = '320045' THEN ce.val END) AS hr_min,
        AVG(CASE WHEN ce.itemid = '320045' THEN ce.val END) AS hr_mean,
        MAX(CASE WHEN ce.itemid = '320045' THEN ce.val END) AS hr_max,
        AVG(CASE WHEN ce.itemid = '320210' THEN ce.val END) AS resp_rate_mean,
        MAX(CASE WHEN ce.itemid = '320210' THEN ce.val END) AS resp_rate_max,
        MIN(CASE WHEN ce.itemid = '320277' THEN ce.val END) AS spo2_min,
        AVG(CASE WHEN ce.itemid = '320277' THEN ce.val END) AS spo2_mean,
        AVG(CASE WHEN ce.itemid = '323761' THEN CASE WHEN ce.val > 50 THEN (ce.val - 32.0) * 5.0 / 9.0 ELSE ce.val END END) AS temp_mean
    FROM base b
    LEFT JOIN ce24 ce ON b.stay_id = ce.stay_id
    GROUP BY b.stay_id
),
bp24 AS (
    SELECT
        stay_id,
        MIN(sbp) AS sbp_min,
        AVG(sbp) AS sbp_mean,
        MAX(sbp) AS sbp_max,
        MIN(dbp) AS dbp_min,
        AVG(dbp) AS dbp_mean,
        MIN(CASE WHEN sbp IS NOT NULL AND dbp IS NOT NULL THEN (sbp + 2.0 * dbp) / 3.0 END) AS mbp_min,
        AVG(CASE WHEN sbp IS NOT NULL AND dbp IS NOT NULL THEN (sbp + 2.0 * dbp) / 3.0 END) AS mbp_mean,
        MAX(CASE WHEN sbp IS NOT NULL AND dbp IS NOT NULL THEN (sbp + 2.0 * dbp) / 3.0 END) AS mbp_max
    FROM bp_paired
    GROUP BY stay_id
),
lab24 AS (
    SELECT
        b.stay_id,
        MAX(CASE WHEN l.itemid = '100016' THEN l.valuenum::numeric END) AS wbc_max,
        MIN(CASE WHEN l.itemid = '100007' THEN l.valuenum::numeric END) AS hemoglobin_min,
        MIN(CASE WHEN l.itemid = '100006' THEN l.valuenum::numeric END) AS hematocrit_min,
        MIN(CASE WHEN l.itemid = '100014' THEN l.valuenum::numeric END) AS platelets_min,
        MAX(CASE WHEN l.itemid = '100002' THEN l.valuenum::numeric END) AS creatinine_max,
        MAX(CASE WHEN l.itemid = '100004' THEN l.valuenum::numeric END) AS bun_max,
        MAX(CASE WHEN l.itemid = '100020' THEN l.valuenum::numeric END) AS bilirubin_max,
        MIN(CASE WHEN l.itemid = '100021' THEN l.valuenum::numeric END) AS albumin_min,
        MAX(CASE WHEN l.itemid = '100032' THEN l.valuenum::numeric END) AS ast_max,
        MAX(CASE WHEN l.itemid = '100042' THEN l.valuenum::numeric END) AS alt_max,
        MIN(CASE WHEN l.itemid = '100010' THEN l.valuenum::numeric END) AS sodium_min,
        MAX(CASE WHEN l.itemid = '100010' THEN l.valuenum::numeric END) AS sodium_max,
        MAX(CASE WHEN l.itemid = '100011' THEN l.valuenum::numeric END) AS potassium_max,
        MAX(CASE WHEN l.itemid = '100012' THEN l.valuenum::numeric END) AS chloride_max,
        MIN(CASE WHEN l.itemid = '100013' THEN l.valuenum::numeric END) AS bicarbonate_min,
        MAX(CASE WHEN l.itemid IN ('100040','100041') THEN l.valuenum::numeric END) AS aniongap_max,
        MAX(CASE WHEN l.itemid IN ('100001','100045','100062') THEN l.valuenum::numeric END) AS glucose_max,
        MIN(CASE WHEN l.itemid = '100003' THEN l.valuenum::numeric END) AS calcium_min,
        MAX(CASE WHEN l.itemid = '100046' THEN l.valuenum::numeric END) AS ptt_max,
        MAX(CASE WHEN l.itemid = '100031' THEN l.valuenum::numeric END) AS lactate_max
    FROM base b
    JOIN nwicu.nwicu_labevents l ON b.hadm_id = l.hadm_id
    WHERE l.charttime::timestamp BETWEEN b.intime - INTERVAL '6 hours' AND b.intime + INTERVAL '24 hours'
      AND l.valuenum ~ '^-?[0-9]+(\.[0-9]+)?$'
    GROUP BY b.stay_id
),
vaso24 AS (
    SELECT
        b.stay_id,
        MAX(CASE WHEN LOWER(e.medication) LIKE '%norepinephrine%' THEN 1 ELSE 0 END) AS norepi_24h,
        MAX(CASE WHEN LOWER(e.medication) LIKE '%epinephrine%' AND LOWER(e.medication) NOT LIKE '%norepinephrine%' AND LOWER(e.medication) NOT LIKE '%lidocaine%' AND LOWER(e.medication) NOT LIKE '%bupivacaine%' THEN 1 ELSE 0 END) AS epi_24h,
        MAX(CASE WHEN LOWER(e.medication) LIKE '%dopamine%' THEN 1 ELSE 0 END) AS dopamine_24h,
        MAX(CASE WHEN LOWER(e.medication) LIKE '%dobutamine%' THEN 1 ELSE 0 END) AS dobutamine_24h,
        MAX(CASE WHEN LOWER(e.medication) LIKE '%milrinone%' THEN 1 ELSE 0 END) AS milrinone_24h,
        MAX(CASE WHEN LOWER(e.medication) LIKE '%vasopressin%' THEN 1 ELSE 0 END) AS vasopressin_24h,
        MAX(CASE WHEN LOWER(e.medication) LIKE '%phenylephrine%' THEN 1 ELSE 0 END) AS phenylephrine_24h
    FROM base b
    JOIN nwicu.nwicu_emar e ON b.hadm_id = e.hadm_id
    WHERE e.charttime::timestamp BETWEEN b.intime - INTERVAL '6 hours' AND b.intime + INTERVAL '24 hours'
      AND LOWER(COALESCE(e.medication, '')) ~ '(norepinephrine|epinephrine|dopamine|dobutamine|milrinone|vasopressin|phenylephrine)'
    GROUP BY b.stay_id
)
SELECT
    'nwicu'::text AS cohort,
    'NMH'::text AS site_id,
    b.stay_id::text AS patient_stay_id,
    b.subject_id::text AS patient_id,
    b.age,
    CASE WHEN UPPER(b.gender) = 'M' THEN 1 ELSE 0 END AS sex_male,
    b.icu_los_days,
    GREATEST(COALESCE(EXTRACT(EPOCH FROM (b.dischtime - b.intime)) / 86400.0, b.icu_los_days), 0.0) AS hosp_los_days,
    -- Landmark eligibility flag
    CASE
        WHEN b.icu_los_days >= 1.0
         AND NOT (b.hosp_mortality = 1 AND COALESCE(EXTRACT(EPOCH FROM (COALESCE(b.deathtime, b.dischtime) - b.intime)) / 86400.0, b.icu_los_days) <= 1.0)
        THEN 1 ELSE 0
    END AS landmark_24h_eligible,
    -- Outcomes
    b.hosp_mortality,
    CASE
        WHEN b.hosp_mortality = 1
         AND COALESCE(EXTRACT(EPOCH FROM (COALESCE(b.deathtime, b.dischtime) - b.intime)) / 86400.0, b.icu_los_days) <= 28.0
        THEN 1 ELSE 0
    END AS hosp_mortality_28d,
    LEAST(
        GREATEST(
            COALESCE(EXTRACT(EPOCH FROM (COALESCE(b.deathtime, b.dischtime) - b.intime)) / 86400.0, b.icu_los_days),
            0.01
        ),
        28.0
    ) AS hosp_survival_days_28d,
    CASE WHEN b.icu_los_days >= 7.0 THEN 1 ELSE 0 END AS prolonged_icu_7d,
    CASE
        WHEN b.hosp_mortality = 1
         AND COALESCE(b.deathtime, b.dischtime) <= b.outtime + INTERVAL '6 hours'
        THEN 1 ELSE 0
    END AS icu_mortality,
    NULL::int AS mortality_28d_all,
    -- Vitals (0-24h)
    v.hr_min,
    v.hr_mean,
    v.hr_max,
    bp.sbp_min,
    bp.sbp_mean,
    bp.sbp_max,
    bp.dbp_min,
    bp.dbp_mean,
    bp.mbp_min,
    bp.mbp_mean,
    bp.mbp_max,
    v.resp_rate_mean,
    v.resp_rate_max,
    v.spo2_min,
    v.spo2_mean,
    v.temp_mean,
    CASE WHEN bp.sbp_mean > 0 THEN v.hr_mean / bp.sbp_mean ELSE NULL END AS shock_index_mean,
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
    l.aniongap_max,
    l.glucose_max,
    l.calcium_min,
    l.ptt_max,
    l.lactate_max,
    NULL::numeric AS ph_min,
    NULL::numeric AS baseexcess_min,
    NULL::numeric AS gcs_min,
    -- Clinical support & severity
    NULL::numeric AS sofa_24h,
    NULL::numeric AS urineoutput_24h,
    NULL::int AS mechvent_24h,
    (COALESCE(va.norepi_24h,0) + COALESCE(va.epi_24h,0) + COALESCE(va.dopamine_24h,0) + COALESCE(va.dobutamine_24h,0) + COALESCE(va.milrinone_24h,0) + COALESCE(va.vasopressin_24h,0) + COALESCE(va.phenylephrine_24h,0)) AS n_vasoactive_24h,
    CASE WHEN COALESCE(va.norepi_24h,0)=1 OR COALESCE(va.epi_24h,0)=1 OR COALESCE(va.dopamine_24h,0)=1 OR COALESCE(va.phenylephrine_24h,0)=1 OR COALESCE(va.vasopressin_24h,0)=1 THEN 1 ELSE 0 END AS vasopressor_24h,
    CASE WHEN COALESCE(va.dobutamine_24h,0)=1 OR COALESCE(va.milrinone_24h,0)=1 THEN 1 ELSE 0 END AS inotrope_24h,
    COALESCE(va.norepi_24h, 0) AS norepi_24h,
    COALESCE(va.epi_24h, 0) AS epi_24h,
    COALESCE(va.dopamine_24h, 0) AS dopamine_24h,
    COALESCE(va.dobutamine_24h, 0) AS dobutamine_24h,
    COALESCE(va.milrinone_24h, 0) AS milrinone_24h,
    COALESCE(va.vasopressin_24h, 0) AS vasopressin_24h,
    COALESCE(va.phenylephrine_24h, 0) AS phenylephrine_24h,
    NULL::int AS rrt_any,
    NULL::int AS rrt_24h,
    -- Comorbidities
    COALESCE(cm.hx_ami, 0) AS hx_ami,
    COALESCE(cm.hx_hf, 0) AS hx_hf,
    COALESCE(cm.hx_afib, 0) AS hx_afib,
    COALESCE(cm.hx_dm, 0) AS hx_dm,
    COALESCE(cm.hx_ckd, 0) AS hx_ckd,
    COALESCE(cm.hx_htn, 0) AS hx_htn,
    COALESCE(cm.hx_copd, 0) AS hx_copd
FROM base b
LEFT JOIN vitals24 v ON b.stay_id = v.stay_id
LEFT JOIN bp24 bp ON b.stay_id = bp.stay_id
LEFT JOIN lab24 l ON b.stay_id = l.stay_id
LEFT JOIN vaso24 va ON b.stay_id = va.stay_id
LEFT JOIN comorb cm ON b.hadm_id = cm.hadm_id;
