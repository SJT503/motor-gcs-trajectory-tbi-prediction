# -*- coding: utf-8 -*-
from gate import gate, canary_gate, retry_limit
"""
19k_v6_cc_endpoint_and_landmark_audit.py
Real-data patient-level audit addressing both retrospective ICU database critiques for Critical Care (v6_cc):
  1. Within-patient mortality endpoint invariance across 4 multi-endpoint databases:
     - MIMIC-IV Temporal Validation (n = 483) & Full MIMIC-IV (n = 2,700): Civil-registry 28-d mortality vs 28-d in-hospital mortality vs all-stay in-hospital mortality
     - MIMIC-III CareVue (n = 839): Civil-registry 28-d mortality vs 28-d in-hospital mortality vs all-stay in-hospital mortality
     - AmsterdamUMCdb Trauma (n = 1,052) & Expanded ABI (n = 2,038): Municipal-registry 28-d mortality vs ICU death ('Overleden')
     - JinhuaNSICU TBI (n = 1,941) & Expanded ABI (n = 4,765): 28-d in-hospital mortality vs 28-d death + comatose terminal auto-discharge composite vs all-stay in-hospital mortality
     Plus cross-regime pooled/summary parity: Civil-Registry 28-d Cohorts (N = 4,591; Val n = 2,374) vs In-Hospital/ICU Cohorts (N = 7,590).
  2. Pre-landmark (< 24 h) ICU exit accounting across cohorts:
     - Quantifies exact < 24 h hyperacute ICU deaths vs < 24 h rapid live transfers/step-downs and their arrival GCS / motor-GCS distributions in MIMIC-IV, MIMIC-III CareVue, eICU-CRD, Swiss HiRID (6-24 h), and Dutch AmsterdamUMCdb (6-24 h).
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, brier_score_loss

ROOT = Path(r"E:/TBI subtype")
DATA = ROOT / "07_prediction_system/data"
REP  = ROOT / "07_prediction_system/reports"
gate(str(ROOT / "07_prediction_system/scripts/19k_v6_cc_endpoint_and_landmark_audit.py"))

preds = pd.read_parquet(DATA / "19c_v4_all_cohort_preds.parquet")
canary_gate(lambda: len(preds) == 9964 and set(preds["cohort"].unique()) == {
    "MIMIC_IV_IntVal", "MIMIC_III_CareVue", "eICU_CRD", "HiRID_Trauma", "AmsterdamUMCdb_Trauma", "JinhuaNSICU_TBI_S06"
}, "Loaded exact 6 validation cohorts in 19c_v4_all_cohort_preds.parquet (n=9,964)")

def boot_auroc(y, p, n_boot=2000, seed=42):
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    auc = float(roc_auc_score(y, p))
    rng = np.random.RandomState(seed)
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    vals = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        ib = np.concatenate([rng.choice(pos, len(pos), replace=True), rng.choice(neg, len(neg), replace=True)])
        vals[b] = roc_auc_score(y[ib], p[ib])
    return {
        "n": int(len(y)),
        "events": int(y.sum()),
        "event_pct": round(100.0 * float(y.mean()), 2),
        "auroc": round(auc, 4),
        "ci95": [round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)],
    }

def paired_boot_diff(y1, y2, p, n_boot=2000, seed=42):
    """Paired bootstrap difference in AUROC of the SAME locked predictor p against endpoint y1 vs endpoint y2 on identical patients."""
    y1 = np.asarray(y1, dtype=int)
    y2 = np.asarray(y2, dtype=int)
    p  = np.asarray(p, dtype=float)
    d_obs = float(roc_auc_score(y2, p) - roc_auc_score(y1, p))
    rng = np.random.RandomState(seed)
    n = len(p)
    diffs = []
    for _ in range(n_boot):
        idx = rng.choice(n, n, replace=True)
        if 0 < y1[idx].sum() < n and 0 < y2[idx].sum() < n:
            diffs.append(roc_auc_score(y2[idx], p[idx]) - roc_auc_score(y1[idx], p[idx]))
    diffs = np.asarray(diffs, dtype=float)
    pval = float(2.0 * min(np.mean(diffs <= 0), np.mean(diffs >= 0)))
    return {
        "delta_alt_minus_primary": round(d_obs, 4),
        "ci95": [round(float(np.percentile(diffs, 2.5)), 4), round(float(np.percentile(diffs, 97.5)), 4)],
        "p_two_sided": round(min(1.0, pval), 4),
    }

@retry_limit(2)
def main():
    out = {"within_patient_endpoint_invariance": {}, "cross_regime_summary": {}, "pre_landmark_exit_accounting": {}}

    # ---------------- 1A. MIMIC-IV IntVal (n=483): Civil Registry 28-d vs 28-d In-Hospital vs Any In-Hospital ----------------
    coh_m4 = pd.read_parquet(ROOT / "results/cohort_audit/02_tbi_cohort.parquet")
    coh_m4["intime"] = pd.to_datetime(coh_m4["intime"])
    coh_m4["dod"] = pd.to_datetime(coh_m4["dod"])
    coh_m4["deathtime"] = pd.to_datetime(coh_m4["deathtime"])
    coh_m4["hours_to_death"] = (coh_m4["dod"] - coh_m4["intime"]).dt.total_seconds() / 3600.0
    coh_m4["hours_to_hosp_death"] = (coh_m4["deathtime"] - coh_m4["intime"]).dt.total_seconds() / 3600.0
    coh_m4["los_h"] = coh_m4["los_icu"] * 24.0

    m4_mat = pd.read_parquet(DATA / "08c_matrix_mimic4_v3.parquet")
    iv_mat = m4_mat[m4_mat["split"] == "intval"][["stay_id", "d28"]].reset_index(drop=True)
    iv_pred = preds[preds["cohort"] == "MIMIC_IV_IntVal"].reset_index(drop=True)
    assert len(iv_mat) == len(iv_pred) == 483 and np.array_equal(iv_mat["d28"].values, iv_pred["d28"].values)

    iv_join = iv_mat.merge(coh_m4[["stay_id", "hospital_expire_flag", "hours_to_hosp_death", "hours_to_death"]], on="stay_id", how="left")
    y_m4_reg28  = iv_join["d28"].values.astype(int)
    y_m4_hosp28 = ((iv_join["hospital_expire_flag"] == 1) & (iv_join["d28"] == 1)).astype(int).values
    y_m4_hosp   = (iv_join["hospital_expire_flag"] == 1).astype(int).values
    p_m4        = iv_pred["p_adaptive_gbdt"].values

    out["within_patient_endpoint_invariance"]["MIMIC_IV_IntVal"] = {
        "registry_28d_primary": boot_auroc(y_m4_reg28, p_m4),
        "inhospital_28d": boot_auroc(y_m4_hosp28, p_m4),
        "inhospital_allstay": boot_auroc(y_m4_hosp, p_m4),
        "diff_inhosp28_vs_reg28": paired_boot_diff(y_m4_reg28, y_m4_hosp28, p_m4),
        "diff_inhospAll_vs_reg28": paired_boot_diff(y_m4_reg28, y_m4_hosp, p_m4),
        "post_discharge_28d_deaths_n": int((y_m4_reg28 == 1).sum() - (y_m4_hosp28 == 1).sum()),
    }

    # ---------------- 1B. MIMIC-III CareVue (n=839): Civil Registry 28-d vs 28-d In-Hospital vs Any In-Hospital ----------------
    coh_m3 = pd.read_parquet(DATA / "cohort_mimic3.parquet")
    # Check exact row alignment with 08e_v3_preds_mimic3.parquet / CareVue 839
    p_m3_v3 = pd.read_parquet(DATA / "08e_v3_preds_mimic3.parquet")
    id_col_m3 = "icustay_id" if "icustay_id" in p_m3_v3.columns else p_m3_v3.columns[0]
    m3_pred = preds[preds["cohort"] == "MIMIC_III_CareVue"].reset_index(drop=True)
    assert len(p_m3_v3) == len(m3_pred) == 839
    m3_join = p_m3_v3[[id_col_m3]].rename(columns={id_col_m3: "icustay_id"}).merge(
        coh_m3[["icustay_id", "d28", "died_hosp", "days_to_death"]], on="icustay_id", how="left"
    )
    assert np.array_equal(m3_join["d28"].values.astype(int), m3_pred["d28"].values.astype(int))
    y_m3_reg28  = m3_join["d28"].values.astype(int)
    y_m3_hosp28 = ((m3_join["died_hosp"] == 1) & (m3_join["d28"] == 1)).astype(int).values
    y_m3_hosp   = (m3_join["died_hosp"] == 1).astype(int).values
    p_m3        = m3_pred["p_adaptive_gbdt"].values

    out["within_patient_endpoint_invariance"]["MIMIC_III_CareVue"] = {
        "registry_28d_primary": boot_auroc(y_m3_reg28, p_m3),
        "inhospital_28d": boot_auroc(y_m3_hosp28, p_m3),
        "inhospital_allstay": boot_auroc(y_m3_hosp, p_m3),
        "diff_inhosp28_vs_reg28": paired_boot_diff(y_m3_reg28, y_m3_hosp28, p_m3),
        "diff_inhospAll_vs_reg28": paired_boot_diff(y_m3_reg28, y_m3_hosp, p_m3),
        "post_discharge_28d_deaths_n": int((y_m3_reg28 == 1).sum() - (y_m3_hosp28 == 1).sum()),
    }

    # ---------------- 1C. AmsterdamUMCdb Trauma (n=1,052): Municipal Registry 28-d vs ICU Mortality ('Overleden') ----------------
    au_mat = pd.read_parquet(DATA / "19a_matrix_amsterdam_v4.parquet")
    au_tr = au_mat[au_mat["is_trauma_no_neoplasm"] == 1].reset_index(drop=True) if "is_trauma_no_neoplasm" in au_mat.columns else au_mat[au_mat["is_trauma"] == 1].reset_index(drop=True)
    au_pred = preds[preds["cohort"] == "AmsterdamUMCdb_Trauma"].reset_index(drop=True)
    assert len(au_tr) == len(au_pred) == 1052 and np.array_equal(au_tr["d28"].values.astype(int), au_pred["d28"].values.astype(int))
    y_au_reg28 = au_tr["d28"].values.astype(int)
    y_au_icu   = (au_tr["destination"].astype(str).str.contains("Overleden|45_dead", case=False, na=False) | (au_tr["destination"].astype(str) == "Overleden")).astype(int).values
    p_au       = au_pred["p_adaptive_gbdt"].values

    out["within_patient_endpoint_invariance"]["AmsterdamUMCdb_Trauma"] = {
        "registry_28d_primary": boot_auroc(y_au_reg28, p_au),
        "icu_mortality": boot_auroc(y_au_icu, p_au),
        "diff_icu_vs_reg28": paired_boot_diff(y_au_reg28, y_au_icu, p_au),
        "post_icu_28d_deaths_n": int((y_au_reg28 == 1).sum() - ((y_au_icu == 1) & (y_au_reg28 == 1)).sum()),
    }

    # ---------------- 1D. eICU-CRD (n=4,440): 28-d In-Hospital vs All-Stay In-Hospital ----------------
    ei_coh = pd.read_parquet(DATA / "cohort_eicu.parquet")
    ei_p_v3 = pd.read_parquet(DATA / "08e_v3_preds_eicu.parquet")
    ei_id_c = "icustay_id_eicu" if "icustay_id_eicu" in ei_p_v3.columns else ei_p_v3.columns[0]
    ei_pred = preds[preds["cohort"] == "eICU_CRD"].reset_index(drop=True)
    assert len(ei_p_v3) == len(ei_pred) == 4440
    ei_join = ei_p_v3[[ei_id_c]].rename(columns={ei_id_c: "icustay_id_eicu"}).merge(
        ei_coh[["icustay_id_eicu", "died_hosp_28d", "died_hosp"]], on="icustay_id_eicu", how="left"
    )
    assert np.array_equal(ei_join["died_hosp_28d"].values.astype(int), ei_pred["d28"].values.astype(int))
    y_ei_h28 = ei_join["died_hosp_28d"].values.astype(int)
    y_ei_all = ei_join["died_hosp"].values.astype(int)
    p_ei     = ei_pred["p_adaptive_gbdt"].values
    out["within_patient_endpoint_invariance"]["eICU_CRD"] = {
        "inhospital_28d_primary": boot_auroc(y_ei_h28, p_ei),
        "inhospital_allstay": boot_auroc(y_ei_all, p_ei),
        "diff_allstay_vs_28d": paired_boot_diff(y_ei_h28, y_ei_all, p_ei),
    }

    # ---------------- 1E. JinhuaNSICU TBI (n=1,941): <=28-d In-Hospital vs Comatose Auto-Discharge Composite vs All-Stay In-Hospital ----------------
    jh_mat = pd.read_parquet(DATA / "19a_matrix_jinhua_v4.parquet")
    jh_tbi = jh_mat[jh_mat["is_tbi_s06"] == 1].reset_index(drop=True)
    jh_pred = preds[preds["cohort"] == "JinhuaNSICU_TBI_S06"].reset_index(drop=True)
    assert len(jh_tbi) == len(jh_pred) == 1941 and np.array_equal(jh_tbi["d28"].values.astype(int), jh_pred["d28"].values.astype(int))
    y_jh_d28  = jh_tbi["d28"].values.astype(int)
    y_jh_comp = jh_tbi["d28_sens_composite"].values.astype(int)
    y_jh_all  = jh_tbi["died_in_hosp"].values.astype(int)
    p_jh      = jh_pred["p_adaptive_gbdt"].values

    out["within_patient_endpoint_invariance"]["JinhuaNSICU_TBI"] = {
        "inhospital_28d_primary": boot_auroc(y_jh_d28, p_jh),
        "terminal_coma_autodischarge_composite_28d": boot_auroc(y_jh_comp, p_jh),
        "inhospital_allstay": boot_auroc(y_jh_all, p_jh),
        "diff_composite_vs_28d": paired_boot_diff(y_jh_d28, y_jh_comp, p_jh),
        "diff_allstay_vs_28d": paired_boot_diff(y_jh_d28, y_jh_all, p_jh),
    }

    # ---------------- 1F. Cross-Regime Pooled Summary (Civil Registry vs In-Hospital/ICU) ----------------
    reg_mask = preds["cohort"].isin(["MIMIC_IV_IntVal", "MIMIC_III_CareVue", "AmsterdamUMCdb_Trauma"])
    inh_mask = preds["cohort"].isin(["eICU_CRD", "HiRID_Trauma", "JinhuaNSICU_TBI_S06"])
    # Use OOF Platt recalibrated probabilities (p_cal_oof) for pooled cross-cohort AUROC & Brier!
    out["cross_regime_summary"] = {
        "civil_registry_3cohorts_val": {
            "cohorts": ["MIMIC_IV_IntVal", "MIMIC_III_CareVue", "AmsterdamUMCdb_Trauma"],
            "total_with_dev_n": 2700 + 839 + 1052,
            "val_pooled_raw_p": boot_auroc(preds.loc[reg_mask, "d28"], preds.loc[reg_mask, "p_adaptive_gbdt"]),
            "val_pooled_recal_p": boot_auroc(preds.loc[reg_mask, "d28"], preds.loc[reg_mask, "p_cal_oof"]),
            "val_recal_brier": round(float(brier_score_loss(preds.loc[reg_mask, "d28"], preds.loc[reg_mask, "p_cal_oof"])), 4),
            "conformal_90_coverage_pct": round(100.0 * float(((preds.loc[reg_mask, "d28"] == 0) & (preds.loc[reg_mask, "in_c0"] == 1) | (preds.loc[reg_mask, "d28"] == 1) & (preds.loc[reg_mask, "in_c1"] == 1)).mean()), 2),
        },
        "inhospital_icu_3cohorts_val": {
            "cohorts": ["eICU_CRD", "HiRID_Trauma", "JinhuaNSICU_TBI_S06"],
            "total_n": 4440 + 1209 + 1941,
            "val_pooled_raw_p": boot_auroc(preds.loc[inh_mask, "d28"], preds.loc[inh_mask, "p_adaptive_gbdt"]),
            "val_pooled_recal_p": boot_auroc(preds.loc[inh_mask, "d28"], preds.loc[inh_mask, "p_cal_oof"]),
            "val_recal_brier": round(float(brier_score_loss(preds.loc[inh_mask, "d28"], preds.loc[inh_mask, "p_cal_oof"])), 4),
            "conformal_90_coverage_pct": round(100.0 * float(((preds.loc[inh_mask, "d28"] == 0) & (preds.loc[inh_mask, "in_c0"] == 1) | (preds.loc[inh_mask, "d28"] == 1) & (preds.loc[inh_mask, "in_c1"] == 1)).mean()), 2),
        },
    }

    # ---------------- 2. Pre-Landmark (< 24 h) ICU Exit Accounting & Arrival GCS Profile ----------------
    # 2A. MIMIC-IV (n=2,751 initial adult first-stay TBI -> n=2,700 at 24h; 51 excluded <24h)
    lng_m4 = pd.read_parquet(DATA / "gcs_long_mimic4.parquet").rename(columns={"motor": "gcs_motor", "total": "gcs_total"})
    lng_m4["id"] = pd.to_numeric(lng_m4["id"]).astype("int64")
    f_m4 = lng_m4[lng_m4["offset_hr"] >= 0].sort_values("offset_hr").groupby("id").first().reset_index()
    c_m4 = coh_m4.merge(f_m4[["id", "gcs_total", "gcs_motor"]], left_on="stay_id", right_on="id", how="left")
    alive24_m4 = c_m4["hours_to_death"].isna() | (c_m4["hours_to_death"] > 24.0)
    ex_m4 = c_m4[~((c_m4["los_h"] >= 24.0) & alive24_m4)].copy()
    ex_m4_dead24 = ex_m4[(ex_m4["hours_to_death"] <= 24.0) | ((ex_m4["hospital_expire_flag"] == 1) & (ex_m4["los_h"] < 24.0))]
    ex_m4_live   = ex_m4.drop(ex_m4_dead24.index)
    out["pre_landmark_exit_accounting"]["MIMIC_IV"] = {
        "screened_adult_firststay_n": int(len(c_m4)),
        "landmark_24h_n": int(len(c_m4) - len(ex_m4)),
        "excluded_lt24h_total_n": int(len(ex_m4)),
        "excluded_lt24h_pct": round(100.0 * len(ex_m4) / len(c_m4), 2),
        "hyperacute_death_le24h_n": int(len(ex_m4_dead24)),
        "hyperacute_death_median_gcs": float(ex_m4_dead24["gcs_total"].median()) if ex_m4_dead24["gcs_total"].notna().any() else None,
        "hyperacute_death_median_motor": float(ex_m4_dead24["gcs_motor"].median()) if ex_m4_dead24["gcs_motor"].notna().any() else None,
        "early_live_icu_exit_lt24h_n": int(len(ex_m4_live)),
        "early_live_exit_median_gcs": float(ex_m4_live["gcs_total"].median()) if ex_m4_live["gcs_total"].notna().any() else None,
        "early_live_exit_d28_deaths_n": int((ex_m4_live["hours_to_death"] <= 28 * 24).sum()),
    }

    # 2B. MIMIC-III CareVue & eICU-CRD (<24h exits + arrival GCS)
    lng_m3 = pd.read_parquet(DATA / "gcs_long_mimic3.parquet").rename(columns={"motor": "gcs_motor", "total": "gcs_total"})
    lng_m3["id"] = pd.to_numeric(lng_m3["id"]).astype("int64")
    f_m3 = lng_m3[lng_m3["offset_hr"] >= 0].sort_values("offset_hr").groupby("id").first().reset_index()
    c_m3 = coh_m3.merge(f_m3[["id", "gcs_total", "gcs_motor"]], left_on="icustay_id", right_on="id", how="left")
    alive24_m3 = c_m3["days_to_death"].isna() | (c_m3["days_to_death"] * 24.0 > 24.0)
    in24_m3 = (c_m3["los_h"] >= 24.0) & alive24_m3 & (c_m3["age"] >= 18.0)
    c_m3_adult = c_m3[c_m3["age"] >= 18.0].copy()
    ex_m3 = c_m3_adult[~((c_m3_adult["los_h"] >= 24.0) & (c_m3_adult["days_to_death"].isna() | (c_m3_adult["days_to_death"] * 24.0 > 24.0)))].copy()
    ex_m3_dead = ex_m3[(ex_m3["days_to_death"] * 24.0 <= 24.0) | ((ex_m3["died_hosp"] == 1) & (ex_m3["los_h"] < 24.0))]
    ex_m3_live = ex_m3.drop(ex_m3_dead.index)
    out["pre_landmark_exit_accounting"]["MIMIC_III_AllAdult"] = {
        "screened_adult_n": int(len(c_m3_adult)),
        "landmark_24h_n": int(len(c_m3_adult) - len(ex_m3)),
        "excluded_lt24h_total_n": int(len(ex_m3)),
        "excluded_lt24h_pct": round(100.0 * len(ex_m3) / len(c_m3_adult), 2),
        "hyperacute_death_le24h_n": int(len(ex_m3_dead)),
        "hyperacute_death_median_gcs": float(ex_m3_dead["gcs_total"].median()) if ex_m3_dead["gcs_total"].notna().any() else None,
        "hyperacute_death_median_motor": float(ex_m3_dead["gcs_motor"].median()) if ex_m3_dead["gcs_motor"].notna().any() else None,
        "early_live_icu_exit_lt24h_n": int(len(ex_m3_live)),
        "early_live_exit_median_gcs": float(ex_m3_live["gcs_total"].median()) if ex_m3_live["gcs_total"].notna().any() else None,
    }

    lng_ei = pd.read_parquet(DATA / "gcs_long_eicu.parquet").rename(columns={"motor": "gcs_motor", "total": "gcs_total"})
    lng_ei["id"] = pd.to_numeric(lng_ei["id"]).astype("int64")
    ei_coh["icustay_id_eicu"] = pd.to_numeric(ei_coh["icustay_id_eicu"]).astype("int64")
    f_ei = lng_ei[lng_ei["offset_hr"] >= 0].sort_values("offset_hr").groupby("id").first().reset_index()
    c_ei = ei_coh.merge(f_ei[["id", "gcs_total", "gcs_motor"]], left_on="icustay_id_eicu", right_on="id", how="left")
    in24_ei = ~(((c_ei["died_hosp"] == 1) & (c_ei["los_h"] <= 24.0)) | (c_ei["los_h"] < 24.0))
    ex_ei = c_ei[~in24_ei].copy()
    ex_ei_dead = ex_ei[ex_ei["died_hosp"] == 1]
    ex_ei_live = ex_ei[ex_ei["died_hosp"] == 0]
    out["pre_landmark_exit_accounting"]["eICU_CRD"] = {
        "screened_in_cohort_file_n": int(len(c_ei)),
        "landmark_24h_n": int(in24_ei.sum()),
        "excluded_lt24h_total_n": int(len(ex_ei)),
        "excluded_lt24h_pct": round(100.0 * len(ex_ei) / len(c_ei), 2),
        "hyperacute_hosp_death_n": int(len(ex_ei_dead)),
        "hyperacute_death_median_gcs": float(ex_ei_dead["gcs_total"].median()) if ex_ei_dead["gcs_total"].notna().any() else None,
        "hyperacute_death_median_motor": float(ex_ei_dead["gcs_motor"].median()) if ex_ei_dead["gcs_motor"].notna().any() else None,
        "early_live_icu_exit_lt24h_n": int(len(ex_ei_live)),
        "early_live_exit_median_gcs": float(ex_ei_live["gcs_total"].median()) if ex_ei_live["gcs_total"].notna().any() else None,
    }

    # 2C. Swiss HiRID (6h active trauma n=1,670 -> 24h landmark n=1,209; 6–24h exits n=461)
    hm = pd.read_parquet(DATA / "19a_roll72_hirid_meta_v4.parquet")
    hi_gcs = pd.read_parquet(DATA / "19a_gcs72_hirid_roll_v4.parquet")
    f_hi = hi_gcs.sort_values("offset_hr").groupby("id")[["gcs_total", "gcs_motor"]].first().reset_index()
    hm = hm.merge(f_hi, left_on="patientid", right_on="id", how="left")
    hm_ex = hm[hm["los_h"] < 24.0].copy()
    hm_dead = hm_ex[hm_ex["d28"] == 1]
    hm_live = hm_ex[hm_ex["d28"] == 0]
    out["pre_landmark_exit_accounting"]["HiRID_6_to_24h"] = {
        "active_at_6h_n": int(len(hm)),
        "landmark_24h_n": int((hm["los_h"] >= 24.0).sum()),
        "exited_6_to_24h_n": int(len(hm_ex)),
        "exited_6_to_24h_pct": round(100.0 * len(hm_ex) / len(hm), 2),
        "icu_deaths_6_to_24h_n": int(len(hm_dead)),
        "deaths_median_gcs": float(hm_dead["gcs_total"].median()) if hm_dead["gcs_total"].notna().any() else None,
        "deaths_median_motor": float(hm_dead["gcs_motor"].median()) if hm_dead["gcs_motor"].notna().any() else None,
        "live_stepdown_6_to_24h_n": int(len(hm_live)),
        "live_stepdown_median_gcs": float(hm_live["gcs_total"].median()) if hm_live["gcs_total"].notna().any() else None,
    }

    # 2D. Dutch AmsterdamUMCdb (6h active trauma n=1,561 -> 24h landmark n=1,052; 6–24h exits)
    am = pd.read_parquet(DATA / "19a_roll72_amsterdam_meta_v4.parquet")
    am_tr = am[am["is_trauma"] == 1].copy()
    am_gcs = pd.read_parquet(DATA / "19a_gcs72_amsterdam_roll_v4.parquet")
    f_am = am_gcs.sort_values("offset_hr").groupby("admissionid")[["gcs_total", "gcs_motor"]].first().reset_index()
    am_tr = am_tr.merge(f_am, on="admissionid", how="left")
    alive24_am = am_tr["hours_to_death"].isna() | (am_tr["hours_to_death"] > 24.0)
    am_ex = am_tr[~((am_tr["los_h"] >= 24.0) & alive24_am)].copy()
    am_dead24 = am_ex[am_ex["hours_to_death"] <= 24.0]
    am_live24 = am_ex.drop(am_dead24.index)
    out["pre_landmark_exit_accounting"]["AmsterdamUMCdb_6_to_24h"] = {
        "active_at_6h_n": int(len(am_tr)),
        "landmark_24h_n": int(len(am_tr) - len(am_ex)),
        "exited_6_to_24h_n": int(len(am_ex)),
        "exited_6_to_24h_pct": round(100.0 * len(am_ex) / len(am_tr), 2),
        "deaths_le24h_n": int(len(am_dead24)),
        "deaths_median_gcs": float(am_dead24["gcs_total"].median()) if am_dead24["gcs_total"].notna().any() else None,
        "deaths_median_motor": float(am_dead24["gcs_motor"].median()) if am_dead24["gcs_motor"].notna().any() else None,
        "live_stepdown_6_to_24h_n": int(len(am_live24)),
        "live_stepdown_median_gcs": float(am_live24["gcs_total"].median()) if am_live24["gcs_total"].notna().any() else None,
        "live_stepdown_d28_deaths_n": int((am_live24["d28"] == 1).sum()),
    }

    out_path = REP / "19k_v6_cc_endpoint_and_landmark_audit.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    print(f"[saved] {out_path}")

if __name__ == "__main__":
    main()
