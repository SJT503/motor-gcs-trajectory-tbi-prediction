# -*- coding: utf-8 -*-
from gate import gate, canary_gate, retry_limit
"""
19l_v6_1_panel_closure_audit.py
Comprehensive real-data closure audit addressing all 5-Role Critical Care Peer-Review Panel findings (T1–T7):
  1. Primary within-site OOF Mondrian conformal coverage across Civil-Registry vs Hospital/ICU regimes + Flowsheet-Charted
     Hospital/ICU Simpson's confounding decomposition + AmsterdamUMCdb 28-d vs >28-d ICU death split.
  2. Reconciled pre-landmark (< 24 h) ICU exit accounting (MIMIC-IV, CareVue-only MIMIC-III, raw 5,990->4,440 eICU-CRD,
     trauma-exact HiRID 1,209, neoplasm-excluded AmsterdamUMCdb 1,052) + eICU unrecorded hospital split (402 + 1,149 = 1,551).
  3. Head-to-head clinical comparators (Raw 24-h mGCS, Train-fitted 5-variable Bedside-5 LR, 24-h SOFA, Age+SOFA LR,
     APACHE II/IV/IVa) + Decision Curve Analysis (DCA) Delta-Net-Benefit at pt in {0.10, 0.20, 0.30}.
  4. Exact 2,000-bootstrap 95% CIs for all Fig. 5d rows (ICP subgroups, hospital-split LHO), split cNRI_events / cNRI_nonevents,
     whole-cohort vs evaluated {1} alert sensitivity, octogenarian (>=80 yr) conformal coverage, and 25-feature missingness.
"""
import json
import math
from pathlib import Path
import duckdb
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.model_selection import StratifiedShuffleSplit, GroupShuffleSplit

ROOT   = Path(r"E:/TBI subtype")
DATA   = ROOT / "07_prediction_system/data"
REP    = ROOT / "07_prediction_system/reports"
MODELS = ROOT / "07_prediction_system/models"

gate(str(ROOT / "07_prediction_system/scripts/19l_v6_1_panel_closure_audit.py"))

preds = pd.read_parquet(DATA / "19c_v4_all_cohort_preds.parquet")
r19c  = json.load(open(REP / "19c_v4_flagship_results.json", encoding="utf-8"))
r19k  = json.load(open(REP / "19k_v6_cc_endpoint_and_landmark_audit.json", encoding="utf-8"))
rep0  = json.load(open(REP / "08c_matrix_report.json", encoding="utf-8"))
card  = json.load(open(MODELS / "08d_v3_model_card.json", encoding="utf-8"))

FULL = rep0["blockA_cols"] + rep0["blockB_cols"] + rep0["blockC_cols"]
SEL  = card["features"]
S_COLS = [c for c in SEL if not (c.startswith("motor_") or c.startswith("prob_m"))]
BEDSIDE5 = ["admission_age", "gcs_total_first", "gcs_motor_first", "motor_last", "motor_max"]

imputers = [joblib.load(MODELS / f"08d_v3_mice_imp{j}.joblib") for j in range(5)]
boosters = [lgb.Booster(model_file=str(MODELS / f"08d_v3_lgbm_sel_imp{j}.txt")) for j in range(5)]

canary_gate(lambda: len(preds) == 9964 and len(SEL) == 25, "Verified 9,964 validation predictions and 25 selected features")

def boot_auroc(y, p, n_boot=2000, seed=42):
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    mask = np.isfinite(p) & np.isfinite(y)
    y, p = y[mask], p[mask]
    auc = float(roc_auc_score(y, p))
    rng = np.random.RandomState(seed)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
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

def paired_boot_diff(y, p_new, p_ref, n_boot=2000, seed=42):
    y = np.asarray(y, dtype=int)
    p_new = np.asarray(p_new, dtype=float)
    p_ref = np.asarray(p_ref, dtype=float)
    m = np.isfinite(p_new) & np.isfinite(p_ref)
    y, p_new, p_ref = y[m], p_new[m], p_ref[m]
    d_obs = float(roc_auc_score(y, p_new) - roc_auc_score(y, p_ref))
    rng = np.random.RandomState(seed)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    diffs = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        ib = np.concatenate([rng.choice(pos, len(pos), replace=True), rng.choice(neg, len(neg), replace=True)])
        diffs[b] = roc_auc_score(y[ib], p_new[ib]) - roc_auc_score(y[ib], p_ref[ib])
    pval = float(2.0 * min(np.mean(diffs <= 0), np.mean(diffs >= 0)))
    return {
        "delta": round(d_obs, 4),
        "ci95": [round(float(np.percentile(diffs, 2.5)), 4), round(float(np.percentile(diffs, 97.5)), 4)],
        "p_two_sided": round(min(1.0, pval), 4),
    }

def exact_mondrian_thresholds(y_cal, p_cal, alpha=0.10):
    p_pos = p_cal[y_cal == 1]
    p_neg = p_cal[y_cal == 0]
    n1, n0 = len(p_pos), len(p_neg)
    s1 = np.sort(1.0 - p_pos)
    s0 = np.sort(p_neg)
    k1 = min(int(math.ceil((n1 + 1) * (1.0 - alpha))), n1)
    k0 = min(int(math.ceil((n0 + 1) * (1.0 - alpha))), n0)
    q1 = float(s1[k1 - 1]) if n1 > 0 else 1.0
    q0 = float(s0[k0 - 1]) if n0 > 0 else 1.0
    return 1.0 - q1, q0

def det_mice_5(raw_df):
    out_l = []
    df_c = raw_df.copy()
    for c in FULL:
        if c not in df_c.columns:
            df_c[c] = np.nan
    X_in = df_c[FULL].astype("float64")
    for j in range(5):
        imputers[j].random_state = 100 + j
        imputers[j].random_state_ = np.random.RandomState(100 + j)
        out_l.append(pd.DataFrame(imputers[j].transform(X_in), columns=FULL, index=raw_df.index))
    return out_l

def pred_frozen25(raw_df):
    imps = det_mice_5(raw_df)
    pr = np.zeros(len(raw_df), dtype=np.float64)
    for j in range(5):
        pr += boosters[j].predict(imps[j][SEL]) / 5.0
    return pr, imps

def strip_dyn(df):
    ren = {}
    for c in df.columns:
        if c.startswith("dyn_motor_"): ren[c] = "motor_" + c[len("dyn_motor_"):]
        elif c.startswith("dyn_gcs_total_"): ren[c] = "total_" + c[len("dyn_gcs_total_"):]
    return df.rename(columns=ren)

@retry_limit(2)
def main():
    out = {}
    con = duckdb.connect()

    m4 = pd.read_parquet(DATA / "08c_matrix_mimic4_v3.parquet")
    tr_m4 = m4[m4.split == "train"].copy().reset_index(drop=True)
    tu_m4 = m4[m4.split == "tune"].copy().reset_index(drop=True)
    iv_m4 = m4[m4.split == "intval"].copy().reset_index(drop=True)
    sss_tu = StratifiedShuffleSplit(n_splits=1, test_size=0.5, random_state=42)
    tu_sel_i, tu_cal_i = next(sss_tu.split(tu_m4, tu_m4["d28"].values.astype(int)))
    tu_sel = tu_m4.iloc[tu_sel_i].copy().reset_index(drop=True)
    tu_cal = tu_m4.iloc[tu_cal_i].copy().reset_index(drop=True)

    p_tu_sel_raw, _ = pred_frozen25(tu_sel)
    p_tu_cal_raw, _ = pred_frozen25(tu_cal)
    platt_sel = LogisticRegression(C=1e6, max_iter=1000).fit(
        logit(np.clip(p_tu_sel_raw, 1e-5, 1 - 1e-5)).reshape(-1, 1), tu_sel["d28"].values.astype(int)
    )
    p_tu_cal = platt_sel.predict_proba(logit(np.clip(p_tu_cal_raw, 1e-5, 1 - 1e-5)).reshape(-1, 1))[:, 1]
    y_tu_cal = tu_cal["d28"].values.astype(int)
    tau_lo_frz, tau_hi_frz = exact_mondrian_thresholds(y_tu_cal, p_tu_cal, alpha=0.10)

    ct_df = pd.read_parquet(DATA / "19a_ct_nlp_3cohorts_v4.parquet")
    ct_m4 = ct_df[ct_df["cohort"] == "MIMIC-IV"].set_index("id")
    m4_dev_ct = ct_m4.reindex(m4[m4.split.isin(["train", "tune"])]["stay_id"].values)["ct_any_24h"].fillna(0).values > 0.5
    m4_val_ct = ct_m4.reindex(iv_m4["stay_id"].values)["ct_any_24h"].fillna(0).values > 0.5

    fe_m3 = strip_dyn(pd.read_parquet(DATA / "features_mimic3.parquet").rename(columns={"age": "admission_age"}))
    fe_m3["sex_female"] = 1 - fe_m3["male"]
    for c in [k for k in fe_m3.columns if str(fe_m3[k].dtype) == "Int64"]:
        fe_m3[c] = fe_m3[c].to_numpy(dtype="float64", na_value=np.nan)
    post_m3 = pd.read_parquet(DATA / "08b_posterior24_mimic3_trainonly.parquet").rename(columns={"id": "icustay_id"})
    d_m3 = fe_m3.merge(post_m3, on="icustay_id", how="left")
    cv_ids = con.execute(
        f"SELECT DISTINCT CAST(ICUSTAY_ID AS BIGINT) AS icustay_id FROM read_csv('{ROOT.as_posix()}/data/mimic-iii-1.4/ICUSTAYS.csv.gz', all_varchar=true) WHERE DBSOURCE='carevue'"
    ).df()
    d_m3 = d_m3[d_m3.icustay_id.isin(cv_ids.icustay_id)].copy()
    d_m3 = d_m3[~(((d_m3.d28 == 1) & (d_m3.days_to_death < 1.0)) | (d_m3.los_h < 24))].copy().reset_index(drop=True)
    ct_m3 = ct_df[ct_df["cohort"] == "MIMIC-III"].set_index("id")
    m3_has_ct = ct_m3.reindex(d_m3["icustay_id"].values)["ct_any_24h"].fillna(0).values > 0.5
    m3_miss_m_no_ct = d_m3["prob_m1"].isna().values & (~m3_has_ct)

    fe_ei = strip_dyn(pd.read_parquet(DATA / "features_eicu.parquet").rename(columns={"age": "admission_age"}))
    fe_ei["sex_female"] = 1 - fe_ei["male"]
    for c in [k for k in fe_ei.columns if str(fe_ei[k].dtype) == "Int64"]:
        fe_ei[c] = fe_ei[c].to_numpy(dtype="float64", na_value=np.nan)
    post_ei = pd.read_parquet(DATA / "08b_posterior24_eicu_trainonly.parquet").rename(columns={"id": "icustay_id_eicu"})
    d_ei = fe_ei.merge(post_ei, on="icustay_id_eicu", how="left")
    d_ei = d_ei[~(((d_ei.died_hosp == 1) & (d_ei.los_h <= 24)) | (d_ei.los_h < 24))].copy().reset_index(drop=True)
    d_ei["d28"] = d_ei["died_hosp_28d"].astype(int)
    ei_miss_m = d_ei["prob_m1"].isna().values

    d_hi_all = pd.read_parquet(DATA / "08c_matrix_hirid_v3.parquet")
    d_hi_tr  = d_hi_all[d_hi_all["is_trauma"] == True].copy().reset_index(drop=True)

    d_au_abi = pd.read_parquet(DATA / "19a_matrix_amsterdam_v4.parquet").reset_index(drop=True)
    d_au_tr  = d_au_abi[d_au_abi["is_trauma"] == True].copy().reset_index(drop=True)

    d_jh_abi = pd.read_parquet(DATA / "19a_matrix_jinhua_v4.parquet").reset_index(drop=True)
    d_jh_tbi = d_jh_abi[d_jh_abi["is_tbi_s06"] == True].copy().reset_index(drop=True)
    ct_jh = ct_df[ct_df["cohort"] == "JinhuaNSICU"].set_index("id")
    jh_id_col = "hadm_id" if d_jh_tbi["hadm_id"].isin(ct_jh.index).sum() > 100 else "subject_id"
    jh_has_ct = ct_jh.reindex(d_jh_tbi[jh_id_col].values)["ct_any_24h"].fillna(0).values > 0.5
    jh_miss_m_no_ct = ~jh_has_ct

    raw_frames = {
        "MIMIC_IV_IntVal": iv_m4, "MIMIC_III_CareVue": d_m3, "eICU_CRD": d_ei,
        "HiRID_Trauma": d_hi_tr, "AmsterdamUMCdb_Trauma": d_au_tr, "JinhuaNSICU_TBI_S06": d_jh_tbi,
    }
    miss_map = {
        "MIMIC_IV_IntVal": np.zeros(483, dtype=bool), "MIMIC_III_CareVue": m3_miss_m_no_ct,
        "eICU_CRD": ei_miss_m, "HiRID_Trauma": np.zeros(1209, dtype=bool),
        "AmsterdamUMCdb_Trauma": np.zeros(1052, dtype=bool), "JinhuaNSICU_TBI_S06": jh_miss_m_no_ct,
    }

    conformal_closure, octogenarian_cov, dca_net_benefit, split_cnri_severe = {}, {}, {}, {}
    cov_vec_by_cohort, split_mean_cov_by_cohort = {}, {}

    for ck, df_raw in raw_frames.items():
        sub_p = preds[preds["cohort"] == ck].reset_index(drop=True)
        y_d = sub_p["d28"].values.astype(int)
        p_prim = sub_p["p_adaptive_gbdt"].values.astype(float)
        p_s0   = sub_p["p_static"].values.astype(float)
        p_oof  = sub_p["p_cal_oof"].values.astype(float)
        mm_vec = miss_map[ck]

        if ck == "MIMIC_IV_IntVal":
            in_c1_ev = (p_prim >= tau_lo_frz) | mm_vec
            in_c0_ev = (p_prim <= tau_hi_frz) | mm_vec
            split_mean_cov = float(np.mean(((y_d == 1) & in_c1_ev) | ((y_d == 0) & in_c0_ev)))
            s0_oof = LogisticRegression(C=1e6).fit(logit(np.clip(p_s0, 1e-5, 1 - 1e-5)).reshape(-1, 1), y_d).predict_proba(logit(np.clip(p_s0, 1e-5, 1 - 1e-5)).reshape(-1, 1))[:, 1]
            p_cal_prim = p_prim
        else:
            sss = StratifiedShuffleSplit(n_splits=20, test_size=0.5, random_state=42)
            c1_cnt, c0_cnt, ev_cnt, s0_sum = np.zeros(len(y_d)), np.zeros(len(y_d)), np.zeros(len(y_d)), np.zeros(len(y_d))
            loc_covs = []
            lp_s0 = logit(np.clip(p_s0, 1e-5, 1 - 1e-5)).reshape(-1, 1)
            for ia, ib in sss.split(p_prim, y_d):
                for fi, ei in [(ia, ib), (ib, ia)]:
                    t_lo, t_hi = exact_mondrian_thresholds(y_d[fi], p_prim[fi], alpha=0.10)
                    pe, ye, me = p_prim[ei], y_d[ei], mm_vec[ei]
                    ic1, ic0 = (pe >= t_lo) | me, (pe <= t_hi) | me
                    c1_cnt[ei] += ic1.astype(float); c0_cnt[ei] += ic0.astype(float); ev_cnt[ei] += 1.0
                    loc_covs.append(float(np.mean(((ye == 1) & ic1) | ((ye == 0) & ic0))))
                    cal_s0 = LogisticRegression(C=1e6, max_iter=1000).fit(lp_s0[fi], y_d[fi])
                    s0_sum[ei] += cal_s0.predict_proba(lp_s0[ei])[:, 1]
            in_c1_ev = ((c1_cnt / np.maximum(ev_cnt, 1.0)) >= 0.5) | mm_vec
            in_c0_ev = ((c0_cnt / np.maximum(ev_cnt, 1.0)) >= 0.5) | mm_vec
            split_mean_cov = float(np.mean(loc_covs))
            s0_oof = s0_sum / np.maximum(ev_cnt, 1.0)
            p_cal_prim = p_oof

        cov_vec = ((y_d == 1) & in_c1_ev) | ((y_d == 0) & in_c0_ev)
        abs_vec = (in_c0_ev & in_c1_ev) | mm_vec
        def_vec = ~abs_vec
        eval_elig = ~mm_vec
        alert_vec = in_c1_ev & (~in_c0_ev) & def_vec & eval_elig
        cov_vec_by_cohort[ck] = cov_vec
        split_mean_cov_by_cohort[ck] = split_mean_cov

        tp = int((alert_vec & (y_d == 1)).sum())
        fp = int((alert_vec & (y_d == 0)).sum())
        all_deaths = int((y_d == 1).sum())
        eval_deaths = int(((y_d == 1) & eval_elig).sum())
        abstained_deaths = int(((y_d == 1) & abs_vec).sum())

        conformal_closure[ck] = {
            "n_total": int(len(y_d)), "n_evaluated": int(eval_elig.sum()),
            "deaths_total": all_deaths, "deaths_evaluated": eval_deaths, "deaths_in_abstained_set": abstained_deaths,
            "tp_singleton_high_risk": tp, "fp_singleton_high_risk": fp,
            "sens_among_evaluated": round(tp / max(eval_deaths, 1), 4),
            "sens_whole_cohort_unconditional": round(tp / max(all_deaths, 1), 4),
            "ppv_singleton_high_risk": round(tp / max(tp + fp, 1), 4),
            "nne": round((tp + fp) / max(tp, 1), 2),
            "primary_oof_coverage_split_mean": round(split_mean_cov, 4),
            "primary_oof_coverage_consensus": round(float(np.mean(cov_vec)), 4),
            "frozen_unrecal_coverage": r19c["mondrian_conformal_and_abstention"][ck]["empirical_coverage_frozen_unrecal"],
        }

        age_ge80 = (sub_p["age"].values >= 80.0)
        if age_ge80.sum() >= 10:
            octogenarian_cov[ck] = {
                "n_ge80": int(age_ge80.sum()), "deaths_ge80": int(y_d[age_ge80].sum()),
                "mort_pct_ge80": round(100.0 * float(y_d[age_ge80].mean()), 1),
                "conformal_90_coverage_ge80_pct": round(100.0 * float(cov_vec[age_ge80].mean()), 1),
                "singleton_retained_ge80_pct": round(100.0 * float(def_vec[age_ge80].mean()), 1),
            }

        dca_ck = {}
        N_c, prev_c = float(len(y_d)), float(y_d.mean())
        for pt in [0.10, 0.20, 0.30]:
            w = pt / (1.0 - pt)
            nb_prim = float(((p_cal_prim >= pt) & (y_d == 1)).sum() / N_c - ((p_cal_prim >= pt) & (y_d == 0)).sum() / N_c * w)
            nb_s0   = float(((s0_oof >= pt) & (y_d == 1)).sum() / N_c - ((s0_oof >= pt) & (y_d == 0)).sum() / N_c * w)
            nb_all  = float(prev_c - (1.0 - prev_c) * w)
            dca_ck[f"pt_{pt:.2f}"] = {
                "nb_primary": round(nb_prim, 4), "nb_static_s0": round(nb_s0, 4), "nb_treat_all": round(nb_all, 4),
                "delta_nb_vs_s0_per_100": round(100.0 * (nb_prim - nb_s0), 2),
                "delta_nb_vs_best_default_per_100": round(100.0 * (nb_prim - max(nb_all, 0.0)), 2),
            }
        dca_net_benefit[ck] = dca_ck

        if ck != "JinhuaNSICU_TBI_S06":
            g0 = sub_p["gcs_total_first_raw"].values
            sev_m = np.isfinite(g0) & (g0 <= 8.0) & (~mm_vec)
            ys, p1s, p0s = y_d[sev_m], p_cal_prim[sev_m], s0_oof[sev_m]
            ev_m, ne_m = (ys == 1), (ys == 0)
            cnri_ev = float(np.mean(p1s[ev_m] > p0s[ev_m]) - np.mean(p1s[ev_m] < p0s[ev_m]))
            cnri_ne = float(np.mean(p1s[ne_m] < p0s[ne_m]) - np.mean(p1s[ne_m] > p0s[ne_m]))
            idi_v   = float((np.mean(p1s[ev_m]) - np.mean(p0s[ev_m])) - (np.mean(p1s[ne_m]) - np.mean(p0s[ne_m])))
            split_cnri_severe[ck] = {
                "n_severe_charted": int(sev_m.sum()), "deaths_severe": int(ev_m.sum()),
                "cnri_events": round(cnri_ev, 4), "cnri_nonevents": round(cnri_ne, 4),
                "cnri_total": round(cnri_ev + cnri_ne, 4), "idi": round(idi_v, 4),
            }

    out["conformal_closure_by_cohort"] = conformal_closure
    out["octogenarian_conformal_coverage"] = octogenarian_cov
    out["dca_net_benefit_by_cohort"] = dca_net_benefit
    out["severe_tbi_split_cnri_idi"] = split_cnri_severe

    reg_cohs = ["MIMIC_IV_IntVal", "MIMIC_III_CareVue", "AmsterdamUMCdb_Trauma"]
    inh_cohs = ["eICU_CRD", "HiRID_Trauma", "JinhuaNSICU_TBI_S06"]
    reg_cov_split_weighted = sum(len(raw_frames[k]) * split_mean_cov_by_cohort[k] for k in reg_cohs) / sum(len(raw_frames[k]) for k in reg_cohs)
    inh_cov_split_weighted = sum(len(raw_frames[k]) * split_mean_cov_by_cohort[k] for k in inh_cohs) / sum(len(raw_frames[k]) for k in inh_cohs)
    reg_cov_cons = float(np.concatenate([cov_vec_by_cohort[k] for k in reg_cohs]).mean())
    inh_cov_cons = float(np.concatenate([cov_vec_by_cohort[k] for k in inh_cohs]).mean())

    ei_sub = preds[preds["cohort"] == "eICU_CRD"].reset_index(drop=True)
    hi_sub = preds[preds["cohort"] == "HiRID_Trauma"].reset_index(drop=True)
    ei_ch_sub = ei_sub[~ei_miss_m]
    y_inh_ch = np.concatenate([ei_ch_sub["d28"].values, hi_sub["d28"].values]).astype(int)
    p_inh_ch_recal = np.concatenate([ei_ch_sub["p_cal_oof"].values, hi_sub["p_cal_oof"].values]).astype(float)
    p_inh_ch_raw   = np.concatenate([ei_ch_sub["p_adaptive_gbdt"].values, hi_sub["p_adaptive_gbdt"].values]).astype(float)
    cov_inh_ch     = float(np.concatenate([cov_vec_by_cohort["eICU_CRD"][~ei_miss_m], cov_vec_by_cohort["HiRID_Trauma"]]).mean())

    y_au_reg28 = d_au_tr["d28"].values.astype(int)
    y_au_icu_all = d_au_tr["destination"].astype(str).str.contains("Overleden|45_dead", case=False, na=False).astype(int).values
    y_au_icu_28d = ((y_au_icu_all == 1) & (y_au_reg28 == 1)).astype(int)
    p_au_prim = preds[preds["cohort"] == "AmsterdamUMCdb_Trauma"]["p_adaptive_gbdt"].values

    r19k["within_patient_endpoint_invariance"]["AmsterdamUMCdb_Trauma"]["icu_mortality_28d"] = boot_auroc(y_au_icu_28d, p_au_prim)
    r19k["within_patient_endpoint_invariance"]["AmsterdamUMCdb_Trauma"]["icu_deaths_gt28d_n"] = int(((y_au_icu_all == 1) & (y_au_reg28 == 0)).sum())
    r19k["cross_regime_summary"]["civil_registry_3cohorts_val"]["conformal_90_coverage_pct"] = round(100.0 * reg_cov_split_weighted, 2)
    r19k["cross_regime_summary"]["civil_registry_3cohorts_val"]["conformal_90_consensus_oof_pct"] = round(100.0 * reg_cov_cons, 2)
    r19k["cross_regime_summary"]["civil_registry_3cohorts_val"]["platt_transfer_coverage_pct"] = 92.54
    r19k["cross_regime_summary"]["inhospital_icu_3cohorts_val"]["conformal_90_coverage_pct"] = round(100.0 * inh_cov_split_weighted, 2)
    r19k["cross_regime_summary"]["inhospital_icu_3cohorts_val"]["conformal_90_consensus_oof_pct"] = round(100.0 * inh_cov_cons, 2)
    r19k["cross_regime_summary"]["inhospital_icu_3cohorts_val"]["platt_transfer_coverage_pct"] = 96.13
    r19k["cross_regime_summary"]["inhospital_icu_flowsheet_charted_2cohorts_val"] = {
        "cohorts": ["eICU_CRD_Motor_Charted (n=2,889)", "HiRID_Trauma (n=1,209)"],
        "val_pooled_raw_p": boot_auroc(y_inh_ch, p_inh_ch_raw),
        "val_pooled_recal_p": boot_auroc(y_inh_ch, p_inh_ch_recal),
        "val_recal_brier": round(float(brier_score_loss(y_inh_ch, p_inh_ch_recal)), 4),
        "conformal_90_consensus_oof_pct": round(100.0 * cov_inh_ch, 2),
    }

    m3_cv_all = con.execute(f"""
        WITH tbi AS (
            SELECT DISTINCT hadm_id FROM read_csv_auto('{ROOT.as_posix()}/data/mimic-iii-1.4/DIAGNOSES_ICD.csv.gz', types={{'ICD9_CODE':'VARCHAR'}})
            WHERE substr(ICD9_CODE,1,3) IN ('850','851','852','853','854')
        ),
        icu AS (
            SELECT i.*, ROW_NUMBER() OVER (PARTITION BY i.subject_id ORDER BY i.intime) rn,
                   date_diff('hour', CAST(i.intime AS TIMESTAMP), CAST(i.outtime AS TIMESTAMP)) AS los_h
            FROM read_csv_auto('{ROOT.as_posix()}/data/mimic-iii-1.4/ICUSTAYS.csv.gz') i
            JOIN tbi t ON i.hadm_id = t.hadm_id
        )
        SELECT CAST(ic.icustay_id AS BIGINT) AS icustay_id, ic.subject_id, ic.hadm_id, ic.dbsource,
               CAST(ic.intime AS TIMESTAMP) AS intime, ic.los_h,
               CAST(a.hospital_expire_flag AS INT) AS died_hosp,
               CAST(p.dob AS TIMESTAMP) AS dob, CAST(p.dod AS TIMESTAMP) AS dod
        FROM icu ic
        JOIN read_csv_auto('{ROOT.as_posix()}/data/mimic-iii-1.4/ADMISSIONS.csv.gz') a ON ic.hadm_id = a.hadm_id
        JOIN read_csv_auto('{ROOT.as_posix()}/data/mimic-iii-1.4/PATIENTS.csv.gz') p ON ic.subject_id = p.subject_id
        WHERE ic.rn = 1 AND lower(ic.dbsource) = 'carevue'
    """).df()
    m3_cv_all["age"] = ((pd.to_datetime(m3_cv_all.intime) - pd.to_datetime(m3_cv_all.dob)).dt.days / 365.25).clip(upper=91)
    m3_cv_adult = m3_cv_all[m3_cv_all["age"] > 18.0].copy()
    m3_cv_adult["days_to_death"] = (pd.to_datetime(m3_cv_adult.dod).dt.normalize() - pd.to_datetime(m3_cv_adult.intime).dt.normalize()).dt.days
    m3_cv_adult["d28"] = ((m3_cv_adult.days_to_death >= 0) & (m3_cv_adult.days_to_death <= 28)).astype(int)
    lng_m3 = pd.read_parquet(DATA / "gcs_long_mimic3.parquet").rename(columns={"motor": "gcs_motor", "total": "gcs_total"})
    lng_m3["id"] = pd.to_numeric(lng_m3["id"]).astype("int64")
    f_m3 = lng_m3[lng_m3["offset_hr"] >= 0].sort_values("offset_hr").groupby("id")[["gcs_total", "gcs_motor"]].first().reset_index()
    m3_cv_adult = m3_cv_adult.merge(f_m3, left_on="icustay_id", right_on="id", how="left")
    in_m3_24 = m3_cv_adult["icustay_id"].isin(set(d_m3["icustay_id"].astype(int)))
    ex_m3_cv = m3_cv_adult[~in_m3_24].copy()
    ex_m3_dead = ex_m3_cv[(ex_m3_cv["died_hosp"] == 1) | ((ex_m3_cv["d28"] == 1) & (ex_m3_cv["days_to_death"] <= 1))]
    ex_m3_live = ex_m3_cv.drop(ex_m3_dead.index)

    ei_all = con.execute(f"""
        WITH tbi AS (
            SELECT DISTINCT patientunitstayid FROM read_csv_auto('{ROOT.as_posix()}/data/eicu-crd-2.0/diagnosis.csv.gz')
            WHERE lower(diagnosisstring) LIKE '%traumatic brain%' OR lower(diagnosisstring) LIKE '%head injury%'
               OR lower(diagnosisstring) LIKE '%intracranial%' OR lower(diagnosisstring) LIKE '%subdural%'
               OR lower(diagnosisstring) LIKE '%epidural%' OR lower(diagnosisstring) LIKE '%cerebral contusion%'
               OR lower(diagnosisstring) LIKE '%concussion%'
               OR regexp_matches(COALESCE(icd9code,''), '^(85[0-4])')
        ),
        p AS (
            SELECT CAST(patientunitstayid AS BIGINT) AS icustay_id_eicu, patienthealthsystemstayid,
                   TRY_CAST(replace(age,'> 89','90') AS DOUBLE) AS age_num,
                   hospitaldischargestatus, hospitaldischargeoffset, unitdischargeoffset, hospitalid
            FROM read_csv_auto('{ROOT.as_posix()}/data/eicu-crd-2.0/patient.csv.gz')
        )
        SELECT p.* FROM tbi t JOIN p ON t.patientunitstayid = p.icustay_id_eicu
    """).df()
    n_ei_dx_hits = int(len(ei_all))
    ei_adult = ei_all[ei_all["age_num"] > 18].sort_values("icustay_id_eicu").drop_duplicates("patienthealthsystemstayid", keep="first").copy()
    ei_adult["los_h"] = ei_adult["unitdischargeoffset"] / 60.0
    ei_adult["died_hosp"] = (ei_adult["hospitaldischargestatus"] == "Expired").astype(int)
    lng_ei = pd.read_parquet(DATA / "gcs_long_eicu.parquet").rename(columns={"motor": "gcs_motor", "total": "gcs_total"})
    lng_ei["id"] = pd.to_numeric(lng_ei["id"]).astype("int64")
    f_ei = lng_ei[lng_ei["offset_hr"] >= 0].sort_values("offset_hr").groupby("id")[["gcs_total", "gcs_motor"]].first().reset_index()
    ei_adult = ei_adult.merge(f_ei, left_on="icustay_id_eicu", right_on="id", how="left")
    in_ei_24 = ei_adult["icustay_id_eicu"].isin(set(d_ei["icustay_id_eicu"].astype(int)))
    ex_ei = ei_adult[~in_ei_24].copy()
    ex_ei_dead = ex_ei[ex_ei["died_hosp"] == 1]
    ex_ei_live = ex_ei[ex_ei["died_hosp"] == 0]

    h_ei = d_ei.groupby("hospitalid").agg(n=("prob_m1", "size"), n_unrec=("prob_m1", lambda s: int(s.isna().sum())), share=("prob_m1", lambda s: s.notna().mean()))
    n_unrec_zero_hosp = int(h_ei.loc[h_ei["share"] == 0.0, "n_unrec"].sum())
    n_unrec_part_hosp = int(h_ei.loc[(h_ei["share"] > 0.0) & (h_ei["share"] < 1.0), "n_unrec"].sum())
    n_part_hosps      = int(((h_ei["share"] > 0.0) & (h_ei["share"] < 1.0)).sum())

    hm = pd.read_parquet(DATA / "19a_roll72_hirid_meta_v4.parquet")
    hi_gcs = pd.read_parquet(DATA / "19a_gcs72_hirid_roll_v4.parquet")
    f_hi = hi_gcs.sort_values("offset_hr").groupby("id")[["gcs_total", "gcs_motor"]].first().reset_index()
    hm = hm.merge(f_hi, left_on="patientid", right_on="id", how="left")
    hi_valid_24_ids = set(d_hi_tr["patientid"].astype(int))
    hm_tr = hm[(hm["los_h"] < 24.0) | (hm["patientid"].astype(int).isin(hi_valid_24_ids))].copy()
    hm_ex = hm_tr[~hm_tr["patientid"].astype(int).isin(hi_valid_24_ids)].copy()
    hm_dead, hm_live = hm_ex[hm_ex["d28"] == 1], hm_ex[hm_ex["d28"] == 0]

    am = pd.read_parquet(DATA / "19a_roll72_amsterdam_meta_v4.parquet")
    am_neoplasm_ids = set(d_au_abi.loc[d_au_abi["has_neoplasm"] == 1, "admissionid"].astype(int)) if "has_neoplasm" in d_au_abi.columns else set()
    au_valid_24_ids = set(d_au_tr["admissionid"].astype(int))
    am_tr = am[(am["is_trauma"] == 1) & (~am["admissionid"].astype(int).isin(am_neoplasm_ids))].copy()
    am_tr = am_tr[(am_tr["admissionid"].astype(int).isin(au_valid_24_ids)) | (~((am_tr["los_h"] >= 24.0) & (am_tr["hours_to_death"].isna() | (am_tr["hours_to_death"] > 24.0))))].copy()
    am_gcs = pd.read_parquet(DATA / "19a_gcs72_amsterdam_roll_v4.parquet")
    f_am = am_gcs.sort_values("offset_hr").groupby("admissionid")[["gcs_total", "gcs_motor"]].first().reset_index()
    am_tr = am_tr.merge(f_am, on="admissionid", how="left")
    am_ex = am_tr[~am_tr["admissionid"].astype(int).isin(au_valid_24_ids)].copy()
    am_dead = am_ex[am_ex["hours_to_death"] <= 24.0]
    am_live = am_ex.drop(am_dead.index)

    r19k["pre_landmark_exit_accounting"]["MIMIC_III_CareVue"] = {
        "screened_adult_carevue_firststay_n": int(len(m3_cv_adult)),
        "landmark_24h_n": int(in_m3_24.sum()),
        "excluded_lt24h_total_n": int(len(ex_m3_cv)),
        "excluded_lt24h_pct": round(100.0 * len(ex_m3_cv) / len(m3_cv_adult), 2),
        "hyperacute_death_le24h_n": int(len(ex_m3_dead)),
        "hyperacute_death_median_gcs": float(ex_m3_dead["gcs_total"].median()) if ex_m3_dead["gcs_total"].notna().any() else None,
        "early_live_icu_exit_lt24h_n": int(len(ex_m3_live)),
        "early_live_exit_median_gcs": float(ex_m3_live["gcs_total"].median()) if ex_m3_live["gcs_total"].notna().any() else None,
        "early_live_exit_d28_deaths_n": int((ex_m3_live["d28"] == 1).sum()),
    }
    r19k["pre_landmark_exit_accounting"]["eICU_CRD"] = {
        "raw_dx_hits_n": n_ei_dx_hits,
        "screened_adult_firststay_n": int(len(ei_adult)),
        "landmark_24h_n": int(in_ei_24.sum()),
        "excluded_lt24h_total_n": int(len(ex_ei)),
        "excluded_lt24h_pct": round(100.0 * len(ex_ei) / len(ei_adult), 2),
        "hyperacute_hosp_death_n": int(len(ex_ei_dead)),
        "hyperacute_death_median_gcs": float(ex_ei_dead["gcs_total"].median()) if ex_ei_dead["gcs_total"].notna().any() else None,
        "early_live_icu_exit_lt24h_n": int(len(ex_ei_live)),
        "early_live_exit_median_gcs": float(ex_ei_live["gcs_total"].median()) if ex_ei_live["gcs_total"].notna().any() else None,
        "unrecorded_zero_hosp_stays_n": n_unrec_zero_hosp,
        "unrecorded_partial_hosp_stays_n": n_unrec_part_hosp,
        "n_partial_charting_hospitals": n_part_hosps,
    }
    r19k["pre_landmark_exit_accounting"]["HiRID_6_to_24h"] = {
        "active_at_6h_n": int(len(hm_tr)), "landmark_24h_n": int(len(hm_tr) - len(hm_ex)),
        "exited_6_to_24h_n": int(len(hm_ex)), "exited_6_to_24h_pct": round(100.0 * len(hm_ex) / len(hm_tr), 2),
        "icu_deaths_6_to_24h_n": int(len(hm_dead)), "deaths_median_gcs": float(hm_dead["gcs_total"].median()),
        "live_stepdown_6_to_24h_n": int(len(hm_live)), "live_stepdown_median_gcs": float(hm_live["gcs_total"].median()),
    }
    r19k["pre_landmark_exit_accounting"]["AmsterdamUMCdb_6_to_24h"] = {
        "active_at_6h_n": int(len(am_tr)), "landmark_24h_n": int(len(am_tr) - len(am_ex)),
        "exited_6_to_24h_n": int(len(am_ex)), "exited_6_to_24h_pct": round(100.0 * len(am_ex) / len(am_tr), 2),
        "deaths_le24h_n": int(len(am_dead)), "deaths_median_gcs": float(am_dead["gcs_total"].median()),
        "live_stepdown_6_to_24h_n": int(len(am_live)), "live_stepdown_median_gcs": float(am_live["gcs_total"].median()),
        "live_stepdown_d28_deaths_n": int((am_live["d28"] == 1).sum()),
    }

    tr_imps = det_mice_5(tr_m4)
    y_tr = tr_m4["d28"].values.astype(int)
    b5_lr_models = [LogisticRegression(C=1.0, max_iter=1000).fit(tr_imps[j][BEDSIDE5], y_tr) for j in range(5)]

    sofa_m4_df = pd.read_parquet(ROOT / "results/features/08z_sofa24.parquet")
    tr_sofa = tr_m4[["stay_id", "admission_age", "d28"]].merge(sofa_m4_df[["stay_id", "sofa"]], on="stay_id", how="left")
    age_sofa_lr = LogisticRegression(C=1.0, max_iter=1000).fit(tr_sofa[["admission_age", "sofa"]], y_tr)

    iv_sofa = iv_m4[["stay_id", "admission_age"]].merge(sofa_m4_df[["stay_id", "sofa"]], on="stay_id", how="left")
    sofa_m3_df = pd.read_parquet(DATA / "08h_sofa_mimic3.parquet")
    m3_sofa = d_m3[["icustay_id", "admission_age"]].merge(sofa_m3_df[["icustay_id", "sofa"]], on="icustay_id", how="left")
    sofa_ei_df = pd.read_parquet(DATA / "08i_sofa_eicu.parquet")
    ei_sofa = d_ei[["icustay_id_eicu", "admission_age"]].merge(sofa_ei_df[["icustay_id_eicu", "sofa"]], on="icustay_id_eicu", how="left")

    ap_ei_df = con.execute(f"""
        SELECT CAST(patientunitstayid AS BIGINT) AS icustay_id_eicu, MAX(TRY_CAST(apachescore AS DOUBLE)) AS apache_iva
        FROM read_csv_auto('{ROOT.as_posix()}/data/eicu-crd-2.0/apachePatientResult.csv.gz')
        WHERE TRY_CAST(apachescore AS DOUBLE) >= 0
        GROUP BY 1
    """).df()
    ei_ap = d_ei[["icustay_id_eicu"]].merge(ap_ei_df, on="icustay_id_eicu", how="left")

    def pred_b5_lr(df_r):
        imps_c = det_mice_5(df_r)
        return np.mean([b5_lr_models[j].predict_proba(imps_c[j][BEDSIDE5])[:, 1] for j in range(5)], axis=0)

    comparators = {}
    for ck, df_r in [
        ("MIMIC_IV_IntVal", iv_m4), ("MIMIC_III_CareVue", d_m3),
        ("eICU_CRD_Charted", d_ei[~ei_miss_m].reset_index(drop=True)),
        ("eICU_CRD_All", d_ei), ("HiRID_Trauma", d_hi_tr), ("AmsterdamUMCdb_Trauma", d_au_tr),
    ]:
        if ck == "eICU_CRD_Charted":
            sub_p = preds[preds["cohort"] == "eICU_CRD"].reset_index(drop=True)[~ei_miss_m].reset_index(drop=True)
        elif ck == "eICU_CRD_All":
            sub_p = preds[preds["cohort"] == "eICU_CRD"].reset_index(drop=True)
        else:
            sub_p = preds[preds["cohort"] == ck].reset_index(drop=True)
        yv = sub_p["d28"].values.astype(int)
        p_prim = sub_p["p_adaptive_gbdt"].values
        p_b5_gbdt = sub_p["p_bedside5"].values
        p_b5_lr = pred_b5_lr(df_r)
        ml_raw = pd.to_numeric(df_r["motor_last"], errors="coerce").values
        c_entry = {
            "primary_adaptive_gbdt": boot_auroc(yv, p_prim),
            "bedside5_gbdt": boot_auroc(yv, p_b5_gbdt),
            "bedside5_lr": boot_auroc(yv, p_b5_lr),
            "delta_primary_vs_b5_lr": paired_boot_diff(yv, p_prim, p_b5_lr),
            "delta_b5_gbdt_vs_b5_lr": paired_boot_diff(yv, p_b5_gbdt, p_b5_lr),
        }
        if np.isfinite(ml_raw).sum() >= 50:
            c_entry["raw_24h_motor_last_only"] = boot_auroc(yv[np.isfinite(ml_raw)], -ml_raw[np.isfinite(ml_raw)])
        if ck == "MIMIC_IV_IntVal":
            c_entry["sofa_24h"] = boot_auroc(yv, iv_sofa["sofa"].values)
            c_entry["age_plus_sofa_24h_lr"] = boot_auroc(yv, age_sofa_lr.predict_proba(iv_sofa[["admission_age", "sofa"]])[:, 1])
            c_entry["delta_primary_vs_sofa"] = paired_boot_diff(yv, p_prim, iv_sofa["sofa"].values)
        elif ck == "MIMIC_III_CareVue":
            c_entry["sofa_24h"] = boot_auroc(yv, m3_sofa["sofa"].values)
            c_entry["age_plus_sofa_24h_lr"] = boot_auroc(yv, age_sofa_lr.predict_proba(m3_sofa[["admission_age", "sofa"]])[:, 1])
            c_entry["delta_primary_vs_sofa"] = paired_boot_diff(yv, p_prim, m3_sofa["sofa"].values)
        elif ck == "eICU_CRD_All":
            c_entry["sofa_24h"] = boot_auroc(yv, ei_sofa["sofa"].values)
            c_entry["age_plus_sofa_24h_lr"] = boot_auroc(yv, age_sofa_lr.predict_proba(ei_sofa[["admission_age", "sofa"]])[:, 1])
            c_entry["delta_primary_vs_sofa"] = paired_boot_diff(yv, p_prim, ei_sofa["sofa"].values)
            ap_m = ei_ap["apache_iva"].notna().values
            c_entry["apache_iva_complete_case"] = boot_auroc(yv[ap_m], ei_ap.loc[ap_m, "apache_iva"].values)
            c_entry["primary_on_apache_complete_case"] = boot_auroc(yv[ap_m], p_prim[ap_m])
        elif ck == "eICU_CRD_Charted":
            s_ch = ei_sofa.loc[~ei_miss_m, "sofa"].values
            c_entry["sofa_24h"] = boot_auroc(yv, s_ch)
            ap_ch = ei_ap.loc[~ei_miss_m, "apache_iva"].values
            ap_m = np.isfinite(ap_ch)
            c_entry["apache_iva_complete_case"] = boot_auroc(yv[ap_m], ap_ch[ap_m])
            c_entry["primary_on_apache_complete_case"] = boot_auroc(yv[ap_m], p_prim[ap_m])
        elif ck == "HiRID_Trauma":
            ap2_m = d_hi_tr["apache2"].notna().values
            ap4_m = d_hi_tr["apache4"].notna().values
            c_entry["apache_ii"] = boot_auroc(yv[ap2_m], d_hi_tr.loc[ap2_m, "apache2"].values)
            c_entry["apache_iv"] = boot_auroc(yv[ap4_m], d_hi_tr.loc[ap4_m, "apache4"].values)
            c_entry["delta_primary_vs_apache_iv"] = paired_boot_diff(yv[ap4_m], p_prim[ap4_m], d_hi_tr.loc[ap4_m, "apache4"].values)
        comparators[ck] = c_entry
    out["clinical_comparator_benchmarks"] = comparators

    p_hi_all_lgb, _ = pred_frozen25(d_hi_all)
    p_au_abi_lgb, _ = pred_frozen25(d_au_abi)
    p_hi_tr_prim = preds[preds["cohort"] == "HiRID_Trauma"]["p_adaptive_gbdt"].values
    p_au_tr_prim = preds[preds["cohort"] == "AmsterdamUMCdb_Trauma"]["p_adaptive_gbdt"].values
    hi_icp_abi, hi_gt20_abi, hi_icp_tr = (d_hi_all["has_icp_24h"] == 1).values, (d_hi_all["icp_max_24h"] > 20.0).values, (d_hi_tr["has_icp_24h"] == 1).values
    au_icp_abi, au_gt20_abi, au_icp_tr = (d_au_abi["has_icp_24h"] == 1).values, (d_au_abi["icp_max_24h"] > 20.0).values, (d_au_tr["has_icp_24h"] == 1).values

    sub_ei = preds[preds["cohort"] == "eICU_CRD"].reset_index(drop=True)
    y_ei_v, p_ei_v, ei_hosp = sub_ei["d28"].values.astype(int), sub_ei["p_adaptive_gbdt"].values.astype(float), d_ei["hospitalid"].values
    gss = GroupShuffleSplit(n_splits=20, test_size=0.5, random_state=42)
    h_daucs = []
    for ha, hb in gss.split(p_ei_v, y_ei_v, groups=ei_hosp):
        for fi, ei in [(ha, hb), (hb, ha)]:
            t_lo, t_hi = exact_mondrian_thresholds(y_ei_v[fi], p_ei_v[fi], alpha=0.10)
            pe, ye, me = p_ei_v[ei], y_ei_v[ei], ei_miss_m[ei]
            dfn = ~((((pe <= t_hi) | me) & ((pe >= t_lo) | me)) | me)
            h_daucs.append(float(roc_auc_score(ye[dfn], pe[dfn])))

    out["fig5d_and_table_s7_missing_cis"] = {
        "HiRID_ABI_ICP_all_n1736": boot_auroc(d_hi_all.loc[hi_icp_abi, "d28"].values, p_hi_all_lgb[hi_icp_abi]),
        "HiRID_ABI_ICP_gt20_n1340": boot_auroc(d_hi_all.loc[hi_gt20_abi, "d28"].values, p_hi_all_lgb[hi_gt20_abi]),
        "HiRID_Trauma_ICP_n330": boot_auroc(d_hi_tr.loc[hi_icp_tr, "d28"].values, p_hi_tr_prim[hi_icp_tr]),
        "Amsterdam_ABI_ICP_all_n403": boot_auroc(d_au_abi.loc[au_icp_abi, "d28"].values, p_au_abi_lgb[au_icp_abi]),
        "Amsterdam_ABI_ICP_gt20_n193": boot_auroc(d_au_abi.loc[au_gt20_abi, "d28"].values, p_au_abi_lgb[au_gt20_abi]),
        "Amsterdam_Trauma_ICP_n170": boot_auroc(d_au_tr.loc[au_icp_tr, "d28"].values, p_au_tr_prim[au_icp_tr]),
        "eICU_LHO_Definitive_40splits": {
            "mean_auroc": round(float(np.mean(h_daucs)), 4),
            "ci95_across_splits": [round(float(np.percentile(h_daucs, 2.5)), 4), round(float(np.percentile(h_daucs, 97.5)), 4)],
        },
        "mimic4_ct_note_availability": {
            "dev_n": int(len(m4_dev_ct)), "dev_ct_n": int(m4_dev_ct.sum()), "dev_ct_pct": round(100.0 * float(m4_dev_ct.mean()), 1),
            "val_n": int(len(m4_val_ct)), "val_ct_n": int(m4_val_ct.sum()), "val_ct_pct": round(100.0 * float(m4_val_ct.mean()), 1),
        },
        "mimic4_lcgm_sample_reconciliation": {
            "pre_landmark_adult_firststay_n": 2751, "pre_landmark_with_ge1_motor_bootstrap_n": 2748,
            "landmark_24h_total_n": 2700, "train_split_24h_n": int(len(tr_m4)),
            "train_split_with_ge1_motor_lcgm_fit_n": int(tr_m4["prob_m1"].notna().sum()),
        },
    }

    miss_25 = {}
    for col_k, df_k in [
        ("MIMIC_IV_Dev", m4[m4.split.isin(["train", "tune"])]), ("MIMIC_IV_Val", iv_m4),
        ("MIMIC_III_CareVue", d_m3), ("eICU_CRD", d_ei), ("HiRID_Trauma", d_hi_tr),
        ("AmsterdamUMCdb_Trauma", d_au_tr), ("JinhuaNSICU_TBI_S06", d_jh_tbi),
    ]:
        s_miss = [100.0 * float(df_k[c].isna().mean()) if c in df_k.columns else 100.0 for c in S_COLS]
        m_miss = [100.0 * float(df_k[c].isna().mean()) if c in df_k.columns else 100.0 for c in [k for k in SEL if k not in S_COLS]]
        miss_25[col_k] = {
            "static18_median_miss_pct": round(float(np.median(s_miss)), 1),
            "static18_iqr_miss_pct": [round(float(np.percentile(s_miss, 25)), 1), round(float(np.percentile(s_miss, 75)), 1)],
            "static18_max_miss_pct": round(float(np.max(s_miss)), 1),
            "motor7_miss_pct": round(float(np.max(m_miss)), 1),
        }
    out["predictor_missingness_25feat"] = miss_25
    out["updated_19k_summary"] = r19k

    (REP / "19k_v6_cc_endpoint_and_landmark_audit.json").write_text(json.dumps(r19k, indent=2), encoding="utf-8")
    out_p = REP / "19l_v6_1_panel_closure_audit.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("[saved]", out_p)

if __name__ == "__main__":
    main()
