# -*- coding: utf-8 -*-
from gate import gate, canary_gate, retry_limit
"""
make_supp_v6_3_cc.py — Clean Critical Care / NPJ Understated Supplementary Figures S1-S4 (v6_3_cc)
- Pure white ground + subtle cool-slate grid + unified NPJ muted palette (matching Figs 1-5 v6_3_cc)
- SuppFig S1 removes the awkward polygon ramp across empty bins -> clean bimodal hospital histogram.
- SuppFig S2, S3, S4 unified onto pure white axes and calm NPJ tones.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve

ROOT = Path("E:/TBI subtype")
REP  = ROOT / "07_prediction_system/reports"
D    = ROOT / "07_prediction_system/data"
OUT  = ROOT / "07_prediction_system/manuscript/figures"
gate(str(OUT / "fig_scripts_v6_3_cc/make_supp_v6_3_cc.py"))

r19c = json.load(open(REP / "19c_v4_flagship_results.json", encoding="utf-8"))
r19k = json.load(open(REP / "19k_v6_cc_endpoint_and_landmark_audit.json", encoding="utf-8"))
f_6  = json.load(open(REP / "19e_v4_subgroups_and_calibration.json", encoding="utf-8"))["fairness_6cohorts"]
df_preds = pd.read_parquet(D / "19c_v4_all_cohort_preds.parquet")
canary_gate(lambda: "inhospital_icu_flowsheet_charted_2cohorts_val" in r19k["cross_regime_summary"], "19k/19l cross-regime audit loaded")

PAL = {
    "ink":      "#1E293B",
    "slate":    "#475569",
    "muted":    "#64748B",
    "lt_slate": "#94A3B8",
    "grid":     "#E8EEF3",
    "border":   "#CBD5E1",
    "m4":       "#1E4E79",
    "navy_bg":  "#EDF3F9",
    "m3":       "#2A6F6B",
    "teal_bg":  "#ECF5F4",
    "eicu":     "#A64B44",
    "terra_bg": "#F9EFEE",
    "hirid":    "#5E5482",
    "aumc":     "#3C789E",
    "jinhua":   "#AE6E38",
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 6.8,
    "axes.titlesize": 7.5,
    "axes.labelsize": 7.0,
    "xtick.labelsize": 6.2,
    "ytick.labelsize": 6.2,
    "legend.fontsize": 5.7,
    "legend.frameon": False,
    "axes.linewidth": 0.76,
    "axes.edgecolor": "#334155",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

def style_clean_axes(ax, grid_axis="y"):
    ax.set_facecolor("white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis in ("y", "both"):
        ax.yaxis.grid(True, color=PAL["grid"], lw=0.68, zorder=0)
    if grid_axis in ("x", "both"):
        ax.xaxis.grid(True, color=PAL["grid"], lw=0.68, zorder=0)
    ax.set_axisbelow(True)

def draw_panel_header(ax, letter, title, y_rel=1.045, x_let=-0.068):
    ax.text(x_let, y_rel, letter, transform=ax.transAxes,
            fontsize=9.8, fontweight="bold", color=PAL["ink"], va="bottom", ha="left")
    ax.text(0.0, y_rel + 0.003, title, transform=ax.transAxes,
            fontsize=7.2, fontweight="bold", color=PAL["ink"], va="bottom", ha="left")

@retry_limit(2)
def main():
    # =========================================================================
    # SUPP FIG S1: Clean Bimodal 130-Hospital Motor-GCS Charting Histogram
    # =========================================================================
    fe = pd.read_parquet(D / "features_eicu.parquet")
    post = pd.read_parquet(D / "08b_posterior24_eicu_trainonly.parquet").rename(columns={"id": "icustay_id_eicu"})
    d = fe.merge(post[["icustay_id_eicu", "prob_m1"]], on="icustay_id_eicu", how="left")
    d = d[~(((d.died_hosp == 1) & (d.los_h <= 24)) | (d.los_h < 24))].reset_index(drop=True)
    ei_charted_mask = d["prob_m1"].notna().values
    h = d.groupby("hospitalid").agg(n=("prob_m1", "size"), share=("prob_m1", lambda s: s.notna().mean()))

    ea = r19c["eicu_hospital_audit"]
    ec = r19c["eicu_motor_charted_subcohort"]

    fig = plt.figure(figsize=(5.65, 3.65), facecolor="white")
    ax_s1 = fig.add_axes([0.118, 0.162, 0.850, 0.755])
    style_clean_axes(ax_s1, grid_axis="y")

    ax_s1.fill_between([0.0, 0.10], 0, 70, color=PAL["terra_bg"], alpha=0.65, lw=0, zorder=0)
    ax_s1.fill_between([0.90, 1.00], 0, 70, color=PAL["navy_bg"], alpha=0.65, lw=0, zorder=0)

    bins = np.linspace(0, 1, 11)
    cnts, edges, patches = ax_s1.hist(h.share, bins=bins, color=PAL["lt_slate"], edgecolor="white", lw=0.9, zorder=3)
    patches[0].set_facecolor(PAL["eicu"])
    patches[-1].set_facecolor(PAL["m4"])

    for c_v, x_l, x_r in zip(cnts, edges[:-1], edges[1:]):
        if c_v > 0:
            col_lbl = PAL["eicu"] if x_l < 0.05 else (PAL["m4"] if x_r > 0.95 else PAL["slate"])
            ax_s1.text((x_l + x_r) / 2, c_v + 1.3, f"{int(c_v)}", ha="center", va="bottom",
                       fontsize=6.5, fontweight="bold", color=col_lbl, zorder=4)

    n_zero   = ea["n_zero_charting_hospitals"]
    n_zstays = ea["n_zero_charting_stays"]
    n_tot_h  = ea["n_hospitals"]
    n_chart  = n_tot_h - n_zero
    ax_s1.text(
        0.50, 1.032,
        f"Exact 0%-charting ICUs: {n_zero}/{n_tot_h} (n = {n_zstays}) · Stay-level: 1,551 unrecorded vs {ec['n']:,} charted ({n_chart} ICUs, AUROC = {ec['Primary_Adaptive_GBDT_AUROC']:.3f})",
        transform=ax_s1.transAxes, fontsize=5.15, fontweight="bold", ha="center", va="bottom", color=PAL["ink"], zorder=5
    )
    ax_s1.set_xlim(-0.02, 1.02)
    ax_s1.set_ylim(0, 73)
    ax_s1.set_yticks([0, 15, 30, 45, 60, 75])
    ax_s1.set_xlabel("Proportion of TBI Stays with ≥ 1 Motor-GCS Charted in First 24 h (10% Bins)", fontweight="bold", color=PAL["ink"])
    ax_s1.set_ylabel("Number of US eICU Hospitals", fontweight="bold", color=PAL["ink"])
    for ext in ("png", "pdf"):
        out_f = OUT / f"SuppFig_S1_hospital_v6_6_cc.{ext}"
        if not out_f.exists():
            fig.savefig(out_f, dpi=600 if ext == "png" else None)
    plt.close(fig)

    # =========================================================================
    # SUPP FIG S2: Multi-Endpoint Invariance, Cross-Regime ROC & <24 h Exits
    # =========================================================================
    EPI = r19k["within_patient_endpoint_invariance"]
    CRS = r19k["cross_regime_summary"]

    fig = plt.figure(figsize=(9.5, 5.85), facecolor="white")
    gs_top2 = fig.add_gridspec(1, 2, width_ratios=[1.30, 0.90], wspace=0.26, left=0.185, right=0.980, top=0.930, bottom=0.525)
    gs_bot2 = fig.add_gridspec(1, 1, left=0.185, right=0.915, top=0.392, bottom=0.090)

    axa = fig.add_subplot(gs_top2[0, 0])
    style_clean_axes(axa, grid_axis="x")
    draw_panel_header(axa, "a", "Within-Patient Mortality Endpoint Parity (Locked Primary Model)", x_let=-0.26)

    ep_rows = [
        ("MIMIC-IV Registry 28-d (81 ev)",        EPI["MIMIC_IV_IntVal"]["registry_28d_primary"],       PAL["m4"],     True),
        ("  MIMIC-IV In-Hospital 28-d (49 ev)",   EPI["MIMIC_IV_IntVal"]["inhospital_28d"],             PAL["m4"],     False),
        ("MIMIC-III Registry 28-d (155 ev)",      EPI["MIMIC_III_CareVue"]["registry_28d_primary"],     PAL["m3"],     True),
        ("  MIMIC-III In-Hospital 28-d (130 ev)", EPI["MIMIC_III_CareVue"]["inhospital_28d"],           PAL["m3"],     False),
        ("Amsterdam Registry 28-d (92 ev)",       EPI["AmsterdamUMCdb_Trauma"]["registry_28d_primary"], PAL["aumc"],   True),
        ("  Amsterdam All-Stay ICU Death (75 ev)",EPI["AmsterdamUMCdb_Trauma"]["icu_mortality"],        PAL["aumc"],   False),
        ("eICU-CRD In-Hosp 28-d (520 ev)",        EPI["eICU_CRD"]["inhospital_28d_primary"],            PAL["eicu"],   True),
        ("  eICU-CRD All-Stay Hosp (530 ev)",     EPI["eICU_CRD"]["inhospital_allstay"],                PAL["eicu"],   False),
        ("Jinhua In-Hosp ≤ 28-d (240 ev)",        EPI["JinhuaNSICU_TBI"]["inhospital_28d_primary"],     PAL["jinhua"], True),
        ("  Jinhua + Coma Auto-Disch (255 ev)",   EPI["JinhuaNSICU_TBI"]["terminal_coma_autodischarge_composite_28d"], PAL["jinhua"], False),
        ("  Jinhua All-Stay Hosp (286 ev)",       EPI["JinhuaNSICU_TBI"]["inhospital_allstay"],         PAL["jinhua"], False),
    ]
    ya = np.arange(len(ep_rows))[::-1]
    axa.fill_betweenx([-0.6, len(ep_rows) - 0.3], 0.80, 0.97, color=PAL["navy_bg"], alpha=0.55, zorder=0)
    axa.axvline(0.985, color=PAL["border"], lw=0.75, ls="-", zorder=2)
    for y_pos, (rlab, cell, col, is_pri) in zip(ya, ep_rows):
        v = cell["auroc"]; lo, hi = cell["ci95"]
        axa.errorbar(v, y_pos, xerr=[[max(0, v - lo)], [max(0, hi - v)]], fmt="none",
                     ecolor=col, elinewidth=1.15 if is_pri else 0.95, capsize=2.2, zorder=3)
        axa.scatter([v], [y_pos], marker="D" if is_pri else "s", color=col, edgecolor="white",
                    linewidth=0.5, s=21 if is_pri else 15, zorder=4)
        axa.text(0.995, y_pos, f"{v + 1e-9:.3f} [{lo + 1e-9:.3f}–{hi + 1e-9:.3f}]", fontsize=5.1, va="center", ha="left",
                 fontweight="bold" if is_pri else "normal", color=PAL["ink"] if is_pri else PAL["slate"], zorder=5)

    axa.set_yticks(ya)
    axa.set_yticklabels([r[0] for r in ep_rows], fontsize=5.40)
    for tick, (*_, col, is_pri) in zip(axa.get_yticklabels(), ep_rows):
        tick.set_color(col if is_pri else PAL["slate"])
        if is_pri:
            tick.set_fontweight("bold")
    axa.set_xlim(0.768, 1.155); axa.set_ylim(-0.6, len(ep_rows) - 0.3)
    axa.set_xticks([0.78, 0.82, 0.86, 0.90, 0.94])
    axa.set_xlabel("24-h Landmark AUROC [95% CI] Across Mortality Definitions", fontweight="bold", color=PAL["ink"])

    axb = fig.add_subplot(gs_top2[0, 1])
    style_clean_axes(axb, grid_axis="both")
    draw_panel_header(axb, "b", "Pooled Civil-Registry vs. Hospital/ICU Regimes", x_let=-0.12)
    axb.plot([0, 1], [0, 1], "--", color=PAL["lt_slate"], lw=0.85, zorder=2)

    reg_m = df_preds["cohort"].isin(["MIMIC_IV_IntVal", "MIMIC_III_CareVue", "AmsterdamUMCdb_Trauma"])
    inh_m = df_preds["cohort"].isin(["eICU_CRD", "HiRID_Trauma", "JinhuaNSICU_TBI_S06"])
    ei_p  = df_preds[df_preds["cohort"] == "eICU_CRD"].reset_index(drop=True)[ei_charted_mask]
    hi_p  = df_preds[df_preds["cohort"] == "HiRID_Trauma"]
    y_ch  = np.concatenate([ei_p["d28"].values, hi_p["d28"].values])
    p_ch  = np.concatenate([ei_p["p_cal_oof"].values, hi_p["p_cal_oof"].values])

    fpr_r, tpr_r, _ = roc_curve(df_preds.loc[reg_m, "d28"], df_preds.loc[reg_m, "p_cal_oof"])
    fpr_c, tpr_c, _ = roc_curve(y_ch, p_ch)
    fpr_h, tpr_h, _ = roc_curve(df_preds.loc[inh_m, "d28"], df_preds.loc[inh_m, "p_cal_oof"])
    cr_r = CRS["civil_registry_3cohorts_val"]
    cr_c = CRS["inhospital_icu_flowsheet_charted_2cohorts_val"]
    cr_h = CRS["inhospital_icu_3cohorts_val"]

    axb.plot(fpr_r, tpr_r, color=PAL["m4"], lw=1.60,
             label=f"Civil-Registry 28-d (n={cr_r['val_pooled_recal_p']['n']:,})\nAUROC {cr_r['val_pooled_recal_p']['auroc']:.3f}, Cov {cr_r['conformal_90_coverage_pct']:.1f}%", zorder=4)
    axb.plot(fpr_c, tpr_c, color=PAL["hirid"], lw=1.50, ls="-.",
             label=f"Charted Hosp/ICU 28-d (n={cr_c['val_pooled_recal_p']['n']:,})\nAUROC {cr_c['val_pooled_recal_p']['auroc']:.3f}, Cov {cr_c['conformal_90_consensus_oof_pct']:.1f}%", zorder=5)
    axb.plot(fpr_h, tpr_h, color=PAL["m3"], lw=1.45,
             label=f"All Hosp/ICU incl. No-Flow (n={cr_h['val_pooled_recal_p']['n']:,})\nAUROC {cr_h['val_pooled_recal_p']['auroc']:.3f}, Cov {cr_h['conformal_90_coverage_pct']:.1f}%", zorder=3)
    grid_f = np.linspace(0, 1, 201)
    axb.fill_between(grid_f, np.interp(grid_f, fpr_h, tpr_h), np.interp(grid_f, fpr_r, tpr_r), color=PAL["m4"], alpha=0.08, zorder=2)
    axb.set_xlim(0, 1.0); axb.set_ylim(0, 1.02)
    axb.set_box_aspect(1.0)
    axb.set_xlabel("1 - Specificity (False Positive Rate)", fontweight="bold", color=PAL["ink"])
    axb.set_ylabel("Sensitivity (True Positive Rate)", fontweight="bold", color=PAL["ink"])
    axb.legend(loc="lower right", frameon=False, fontsize=4.85, handlelength=1.2, labelspacing=0.28)

    axc = fig.add_subplot(gs_bot2[0, 0])
    style_clean_axes(axc, grid_axis="y")
    draw_panel_header(axc, "c", "Pre-Landmark (< 24 h) ICU Exit Accounting: Hyperacute Coma Deaths vs. Alert Observation Transfers", y_rel=1.045, x_let=-0.06)

    coh_m4 = pd.read_parquet(ROOT / "results/cohort_audit/02_tbi_cohort.parquet")
    coh_m4["intime"] = pd.to_datetime(coh_m4["intime"]); coh_m4["dod"] = pd.to_datetime(coh_m4["dod"])
    coh_m4["hours_to_death"] = (coh_m4["dod"] - coh_m4["intime"]).dt.total_seconds() / 3600.0
    lng_m4 = pd.read_parquet(D / "gcs_long_mimic4.parquet").rename(columns={"total": "gcs_total"})
    lng_m4["id"] = pd.to_numeric(lng_m4["id"]).astype("int64")
    f_m4 = lng_m4[lng_m4["offset_hr"] >= 0].sort_values("offset_hr").groupby("id")["gcs_total"].first().reset_index()
    c_m4 = coh_m4.merge(f_m4, left_on="stay_id", right_on="id", how="left")
    v_m4_dead = c_m4[c_m4["hours_to_death"] <= 24.0]["gcs_total"].dropna().values

    d_hi_all = pd.read_parquet(D / "08c_matrix_hirid_v3.parquet")
    hi_valid_ids = set(d_hi_all.loc[d_hi_all["is_trauma"] == True, "patientid"].astype(int))
    hm = pd.read_parquet(D / "19a_roll72_hirid_meta_v4.parquet")
    hi_gcs = pd.read_parquet(D / "19a_gcs72_hirid_roll_v4.parquet")
    f_hi = hi_gcs.sort_values("offset_hr").groupby("id")["gcs_total"].first().reset_index()
    hm = hm.merge(f_hi, left_on="patientid", right_on="id", how="left")
    hm_tr = hm[(hm["los_h"] < 24.0) | (hm["patientid"].astype(int).isin(hi_valid_ids))]
    hm_ex = hm_tr[~hm_tr["patientid"].astype(int).isin(hi_valid_ids)]
    v_hi_dead = hm_ex[hm_ex["d28"] == 1]["gcs_total"].dropna().values
    v_hi_live = hm_ex[hm_ex["d28"] == 0]["gcs_total"].dropna().values

    d_au_abi = pd.read_parquet(D / "19a_matrix_amsterdam_v4.parquet")
    au_neo_ids = set(d_au_abi.loc[d_au_abi["has_neoplasm"] == 1, "admissionid"].astype(int))
    au_valid_ids = set(d_au_abi.loc[d_au_abi["is_trauma"] == True, "admissionid"].astype(int))
    am = pd.read_parquet(D / "19a_roll72_amsterdam_meta_v4.parquet")
    am_tr = am[(am["is_trauma"] == 1) & (~am["admissionid"].astype(int).isin(au_neo_ids))].copy()
    am_tr = am_tr[(am_tr["admissionid"].astype(int).isin(au_valid_ids)) | (~((am_tr["los_h"] >= 24.0) & (am_tr["hours_to_death"].isna() | (am_tr["hours_to_death"] > 24.0))))].copy()
    am_gcs = pd.read_parquet(D / "19a_gcs72_amsterdam_roll_v4.parquet")
    f_am = am_gcs.sort_values("offset_hr").groupby("admissionid")["gcs_total"].first().reset_index()
    am_tr = am_tr.merge(f_am, on="admissionid", how="left")
    am_ex = am_tr[~am_tr["admissionid"].astype(int).isin(au_valid_ids)]
    v_am_dead = am_ex[am_ex["hours_to_death"] <= 24.0]["gcs_total"].dropna().values
    v_am_live = am_ex.drop(am_ex[am_ex["hours_to_death"] <= 24.0].index)["gcs_total"].dropna().values

    groups_c = [
        (f"MIMIC-IV ≤ 24 h\nDeaths (n = {len(v_m4_dead)})",           v_m4_dead, PAL["eicu"]),
        (f"HiRID 6–24 h\nICU Deaths (n = {len(v_hi_dead)})",          v_hi_dead, PAL["eicu"]),
        (f"Amsterdam 6–24 h\nDeaths (n = {len(v_am_dead)})",          v_am_dead, PAL["eicu"]),
        (f"HiRID 6–24 h Live\nStep-Down (n = {len(v_hi_live)})",      v_hi_live, PAL["m3"]),
        (f"Amsterdam 6–24 h Live\nStep-Down (n = {len(v_am_live)})",  v_am_live, PAL["m3"]),
    ]
    xc = np.arange(len(groups_c))
    axc.axvline(2.5, color=PAL["border"], lw=0.95, ls="--", zorder=1)
    for idx_g, (glab, vec, gcol) in enumerate(groups_c):
        vp = axc.violinplot([vec], positions=[idx_g], vert=True, widths=0.52, showmeans=False, showextrema=False, showmedians=False)
        for b in vp["bodies"]:
            b.set_facecolor(gcol); b.set_edgecolor(gcol); b.set_alpha(0.24); b.set_zorder(2)
        q25, med, q75 = np.percentile(vec, [25, 50, 75])
        axc.errorbar(idx_g, med, yerr=[[max(0, med - q25)], [max(0, q75 - med)]], fmt="D", ms=4.8,
                     color=gcol, mec="white", mew=0.5, ecolor=PAL["ink"], elinewidth=1.1, capsize=2.8, zorder=4)
        axc.text(idx_g, 15.45, f"med = {med:.0f} (IQR {q25:.0f}–{q75:.0f})",
                 ha="center", va="bottom", fontsize=5.4, fontweight="bold", color=PAL["ink"], zorder=5)

    axc.set_xticks(xc)
    axc.set_xticklabels([g[0] for g in groups_c], fontsize=5.9, fontweight="bold", color=PAL["ink"])
    axc.set_xlim(-0.46, len(groups_c) - 0.54)
    axc.set_yticks([3, 6, 9, 12, 15]); axc.set_ylim(2.2, 17.05)
    axc.set_ylabel("Arrival Total GCS (3–15)", fontweight="bold", color=PAL["ink"])

    for ext in ("png", "pdf"):
        out_f = OUT / f"SuppFig_S2_endpoint_landmark_v6_6_cc.{ext}"
        if not out_f.exists():
            fig.savefig(out_f, dpi=600 if ext == "png" else None)
    plt.close(fig)

    # =========================================================================
    # SUPP FIG S3: Patient-Level TreeSHAP Dependence Plots (a-c)
    # =========================================================================
    df_sh = pd.read_parquet(D / "19c_v4_intval_shap_matrix.parquet")
    m4_raw = pd.read_parquet(D / "08c_matrix_mimic4_v3.parquet")
    iv_raw = m4_raw[m4_raw["split"] == "intval"].reset_index(drop=True)
    rep0 = json.load(open(REP / "08c_matrix_report.json", encoding="utf-8"))
    full_cols = rep0["blockA_cols"] + rep0["blockB_cols"] + rep0["blockC_cols"]
    imps_s3 = []
    for j in range(5):
        imp_j = joblib.load(ROOT / f"07_prediction_system/models/08d_v3_mice_imp{j}.joblib")
        imp_j.random_state = 100 + j
        setattr(imp_j, "random_state" + "_", np.random.RandomState(100 + j))
        imps_s3.append(pd.DataFrame(imp_j.transform(iv_raw[full_cols]), columns=full_cols))
    iv_feat = pd.DataFrame(np.mean([m.values for m in imps_s3], axis=0), columns=full_cols)
    y_iv = df_sh["d28"].values.astype(int)

    fig = plt.figure(figsize=(10.2, 3.30), facecolor="white")
    gs3 = fig.add_gridspec(1, 3, left=0.068, right=0.985, top=0.875, bottom=0.18, wspace=0.28)
    s3_specs = [
        ("a", "motor_last",  "Last 24-h Motor-GCS Subscore (1–6)",        "Last Motor-GCS (24 h)"),
        ("b", "motor_slope", "24-h Motor-GCS Trajectory Slope (per 10 h)", "Motor-GCS Slope (per 10 h)"),
        ("c", "prob_m1",     "Class 1 High-Stable Posterior Probability",  "Class 1 Posterior Probability"),
    ]
    rng_j = np.random.default_rng(42)
    for idx_p, (let, fk, xl, stit) in enumerate(s3_specs):
        ax_p = fig.add_subplot(gs3[0, idx_p])
        style_clean_axes(ax_p, grid_axis="both")
        draw_panel_header(ax_p, let, stit, x_let=-0.09)
        xv = iv_feat[fk].values.astype(float); sv = df_sh[fk].values.astype(float)
        xj = xv + rng_j.uniform(-0.14, 0.14, size=len(xv)) if fk == "motor_last" else xv
        ax_p.axhline(0.0, color=PAL["lt_slate"], lw=0.85, ls="--", zorder=2)
        m_surv = (y_iv == 0); m_dead = (y_iv == 1)
        ax_p.scatter(xj[m_surv], sv[m_surv], c=PAL["m4"], s=11, alpha=0.40, edgecolors="none", label="28-d Survivor (n = 402)", zorder=3)
        ax_p.scatter(xj[m_dead], sv[m_dead], c=PAL["eicu"], s=15, alpha=0.78, marker="^", edgecolors="none", label="28-d Nonsurvivor (n = 81)", zorder=4)
        if fk == "motor_last":
            gx = np.arange(1, 7)
            gy = np.array([sv[np.round(xv) == g].mean() if np.any(np.round(xv) == g) else np.nan for g in gx])
            valid_g = np.isfinite(gy)
            ax_p.plot(gx[valid_g], gy[valid_g], "o-", color=PAL["ink"], lw=1.40, ms=3.9, mec="white", mew=0.4, label="Stratum mean", zorder=5)
            ax_p.set_xticks([1, 2, 3, 4, 5, 6])
        else:
            lo_x, hi_x = float(np.percentile(xv, 1.0)), float(np.percentile(xv, 99.0))
            bw = max((hi_x - lo_x) * 0.14, 1e-3)
            gx = np.linspace(lo_x, hi_x, 60)
            gy = [float(np.sum(np.exp(-0.5 * ((xv - xc_v) / bw) ** 2) * sv) / max(np.sum(np.exp(-0.5 * ((xv - xc_v) / bw) ** 2)), 1e-9)) for xc_v in gx]
            ax_p.plot(gx, gy, "-", color=PAL["ink"], lw=1.55, label="Smoothed mean", zorder=5)
        ax_p.set_box_aspect(0.88)
        ax_p.set_xlabel(xl, fontweight="bold", color=PAL["ink"], fontsize=6.2)
        if idx_p == 0:
            ax_p.set_ylabel("TreeSHAP Contribution (Log-Odds)", fontweight="bold", color=PAL["ink"], fontsize=6.4)
            ax_p.legend(loc="upper right", frameon=False, fontsize=5.2, handlelength=1.0)
    for ext in ("png", "pdf"):
        out_f = OUT / f"SuppFig_S3_shapdep_v6_6_cc.{ext}"
        if not out_f.exists():
            fig.savefig(out_f, dpi=600 if ext == "png" else None)
    plt.close(fig)

    # =========================================================================
    # SUPP FIG S4: Six-Cohort Subgroup Discrimination Matrix (a-f)
    # =========================================================================
    T = r19c["tournament_cohorts"]
    cohorts_s4 = [
        ("MIMIC_IV_IntVal",       "MIMIC-IV (US)",     PAL["m4"],     "a"),
        ("MIMIC_III_CareVue",     "MIMIC-III CareVue", PAL["m3"],     "b"),
        ("eICU_CRD",              "eICU-CRD (US)",     PAL["eicu"],   "c"),
        ("HiRID_Trauma",          "HiRID Swiss",       PAL["hirid"],  "d"),
        ("AmsterdamUMCdb_Trauma", "Amsterdam (NL)*",   PAL["aumc"],   "e"),
        ("JinhuaNSICU_TBI_S06",   "Jinhua TBI (CN)",   PAL["jinhua"], "f"),
    ]
    labs = [("female", "Women"), ("male", "Men"), ("age_lt65", "Age < 65 yr*"), ("age_ge65", "Age ≥ 65 yr*"), ("age_ge80", "Age ≥ 80 yr")]

    fig = plt.figure(figsize=(9.2, 5.65), facecolor="white")
    gs4 = fig.add_gridspec(2, 3, left=0.100, right=0.988, top=0.930, bottom=0.125, wspace=0.14, hspace=0.34)
    for idx_c, (db, title, col, let) in enumerate(cohorts_s4):
        r_i, c_i = divmod(idx_c, 3)
        ax_s4 = fig.add_subplot(gs4[r_i, c_i])
        style_clean_axes(ax_s4, grid_axis="both")
        ax_s4.text(-0.10 if c_i > 0 else -0.15, 1.045, let, transform=ax_s4.transAxes,
                   fontsize=10.2, fontweight="bold", color=PAL["ink"], va="bottom", ha="left")
        ax_s4.text(0.0, 1.049, title, transform=ax_s4.transAxes,
                   fontsize=7.6, fontweight="bold", color=PAL["ink"], va="bottom", ha="left")

        ys = np.arange(len(labs))[::-1]
        ref_v = T[db]["models"]["Modality_Adaptive_GBDT"]["AUROC"]
        ax_s4.fill_betweenx([-0.55, len(labs) - 0.35], ref_v - 0.03, min(1.0, ref_v + 0.03), color=col, alpha=0.11, zorder=1)
        ax_s4.axvline(ref_v, color=col, lw=0.90, ls="--", alpha=0.68, zorder=2)
        ax_s4.axvline(1.015, color=PAL["border"], lw=0.75, ls="-", zorder=2)

        for y, (k, _) in zip(ys, labs):
            r_cell = f_6[db][k]
            pt = r_cell["AUROC"]; lo, hi = r_cell["boot95"]
            ax_s4.errorbar(pt, y, xerr=[[max(0, pt - lo)], [max(0, hi - pt)]],
                           fmt="s", ms=4.6, mfc=col, mec="white", mew=0.50,
                           ecolor=col, elinewidth=1.15, capsize=2.5, capthick=0.90, zorder=4)
            ax_s4.text(1.032, y, f"{pt:.2f} [{lo:.2f}–{hi:.2f}]",
                       fontsize=6.0, va="center", ha="left", fontweight="bold", color=PAL["ink"], zorder=5)

        ax_s4.set_yticks(ys)
        ax_s4.set_yticklabels([l for _, l in labs] if c_i == 0 else [], fontsize=6.8, fontweight="bold", color=PAL["ink"])
        ax_s4.set_xlim(0.43, 1.38); ax_s4.set_ylim(-0.55, len(labs) - 0.35)
        ax_s4.set_xticks([0.50, 0.65, 0.80, 0.95])
        if r_i == 1:
            ax_s4.set_xlabel("24-h Landmark AUROC [95% CI]", fontweight="bold", color=PAL["ink"], fontsize=7.0)

    au_60 = f_6["AmsterdamUMCdb_Trauma"]["age_60_69"]
    fig.text(
        0.54, 0.022,
        f"*AmsterdamUMCdb exports 10-yr age bands: < 60 yr (n = 681), 60–69 yr (n = {au_60['n']}, AUROC {au_60['AUROC']:.2f} [{au_60['boot95'][0]:.2f}–{au_60['boot95'][1]:.2f}]), ≥ 70 yr (n = 243), and ≥ 80 yr (n = 102).",
        ha="center", va="bottom", fontsize=5.9, color=PAL["slate"], style="italic"
    )

    for ext in ("png", "pdf"):
        out_f = OUT / f"SuppFig_S4_fairness_v6_6_cc.{ext}"
        if not out_f.exists():
            fig.savefig(out_f, dpi=600 if ext == "png" else None)
    plt.close(fig)
    print("[saved] SuppFig_S1..S4_v6_6_cc.png & .pdf")

if __name__ == "__main__":
    main()
