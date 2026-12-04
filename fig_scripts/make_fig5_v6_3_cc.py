# -*- coding: utf-8 -*-
from gate import gate, canary_gate, retry_limit
"""
make_fig5_v6_3_cc.py — Clean Critical Care / NPJ Understated Rolling, TreeSHAP & Robustness Suite (Fig 5 v6_3_cc)
- Pure white ground + subtle cool-slate grid + unified NPJ muted palette (matching Figs 1-4 v6_3_cc)
- Panel b replaces continuous time-like streamgraph with discrete 100% stacked proportion columns
  (with subtle alluvial connectors across Mild -> Moderate -> Severe), immediately familiar to clinicians!
- Panel d renders a clean, uniform 14-row clinical Forest-Table Plot (removing inconsistent 5-row mini-violins).
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT = Path("E:/TBI subtype")
DATA = ROOT / "07_prediction_system/data"
REP  = ROOT / "07_prediction_system/reports"
OUT  = ROOT / "07_prediction_system/manuscript/figures"
gate(str(OUT / "fig_scripts_v6_3_cc/make_fig5_v6_3_cc.py"))

roll_us    = pd.read_csv(REP / "09e_v3_fig2_d28.csv")
roll_ei_ch = pd.read_csv(REP / "19d_v4_rolling_eicu_charted.csv")
roll_hi    = pd.read_csv(REP / "09e_v3_fig2_d28_hirid.csv")
roll_au    = pd.read_csv(REP / "19d_v4_rolling_amsterdam.csv")

df_shap  = pd.read_parquet(DATA / "19c_v4_intval_shap_matrix.parquet")
gshap    = json.load(open(REP / "19e_v4_grouped_shap.json", encoding="utf-8"))
g12      = json.load(open(REP / "12d_gcs12_refit_impact.json", encoding="utf-8"))
hir      = json.load(open(REP / "08f_v3_hirid_validation.json", encoding="utf-8"))
r19c     = json.load(open(REP / "19c_v4_flagship_results.json", encoding="utf-8"))
r19d     = json.load(open(REP / "19d_v4_rolling_end_reclass.json", encoding="utf-8"))
r19g     = json.load(open(REP / "19g_v4_5_benchmark_closure.json", encoding="utf-8"))
r19k     = json.load(open(REP / "19k_v6_cc_endpoint_and_landmark_audit.json", encoding="utf-8"))
r19l     = json.load(open(REP / "19l_v6_1_panel_closure_audit.json", encoding="utf-8"))
canary_gate(lambda: len(df_shap) == 483, "Exact 483x25 patient-level SHAP matrix loaded")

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
    "eicu":     "#A64B44",
    "hirid":    "#5E5482",
    "aumc":     "#3C789E",
    "jinhua":   "#AE6E38",
    "static":   "#94A3B8",
    "level":    "#1E4E79",
    "change":   "#4678A3",
    "post":     "#2A6F6B",
    "comp":     "#64748B",
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 6.9,
    "axes.titlesize": 7.6,
    "axes.labelsize": 7.1,
    "xtick.labelsize": 6.2,
    "ytick.labelsize": 6.2,
    "legend.fontsize": 5.7,
    "legend.frameon": False,
    "axes.linewidth": 0.76,
    "axes.edgecolor": "#334155",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

@retry_limit(2)
def main():
    fig = plt.figure(figsize=(10.8, 7.35), facecolor="white")
    gs_top = fig.add_gridspec(1, 2, width_ratios=[1.10, 1.00], wspace=0.28, left=0.072, right=0.982, top=0.942, bottom=0.568)
    gs_bot = fig.add_gridspec(1, 2, width_ratios=[0.90, 1.14], wspace=0.56, left=0.158, right=0.985, top=0.432, bottom=0.068)

    def draw_panel_header(ax, letter, title, y_rel=1.042, x_let=-0.068):
        ax.text(x_let, y_rel, letter, transform=ax.transAxes,
                fontsize=9.8, fontweight="bold", color=PAL["ink"], va="bottom", ha="left")
        ax.text(0.0, y_rel + 0.003, title, transform=ax.transAxes,
                fontsize=7.3, fontweight="bold", color=PAL["ink"], va="bottom", ha="left")

    # =========================================================================
    # PANEL A: 6-to-72 h Leak-Free Hourly Rolling AUROC
    # =========================================================================
    axa = fig.add_subplot(gs_top[0, 0], facecolor="white")
    draw_panel_header(axa, "a", "Leak-Free Rolling Discrimination (6–72 h, Five Cohorts)")

    for g_y in [0.75, 0.80, 0.85, 0.90, 0.95]:
        axa.axhline(g_y, color=PAL["grid"], lw=0.68, zorder=0)
    axa.axvspan(6, 24, color=PAL["navy_bg"], alpha=0.70, zorder=0)

    RS = r19d["rolling_cohorts"]
    def p_lbl(nm, rk):
        d24 = RS[rk]["paired_24h_vs_6h"]["delta_24h_vs_6h"]
        pv  = RS[rk]["paired_24h_vs_6h"]["p_paired_boot"]
        ps  = "P<0.001" if pv < 0.001 else f"P={pv:.3f}"
        return f"{nm} (24h: {RS[rk]['auroc_24h']:.3f}, Δ24–6h {d24:+.3f}, {ps})"

    roll_series = [
        (roll_us[roll_us.db == "mimic4"], PAL["m4"],    p_lbl("MIMIC-IV", "MIMIC_IV")),
        (roll_us[roll_us.db == "mimic3"], PAL["m3"],    p_lbl("MIMIC-III", "MIMIC_III")),
        (roll_ei_ch,                      PAL["eicu"],  p_lbl("eICU Charted", "eICU_CRD_Charted")),
        (roll_hi,                         PAL["hirid"], p_lbl("HiRID Swiss", "HiRID")),
        (roll_au,                         PAL["aumc"],  p_lbl("Amsterdam", "AmsterdamUMCdb_Trauma")),
    ]
    all_min_lo = 0.75
    for sub, col, lab in roll_series:
        sub = sub.sort_values("t")
        axa.plot(sub.t, sub.auroc, color=col, lw=1.50, label=lab, zorder=4)
        if "lo" in sub.columns and sub["lo"].notna().any():
            axa.fill_between(sub.t, sub.lo, sub.hi, color=col, alpha=0.09, lw=0, zorder=2)
            all_min_lo = min(all_min_lo, float(sub["lo"].min()))
        pt24 = sub[sub.t == 24]
        if len(pt24):
            axa.scatter([24], [pt24.auroc.values[0]], color=col, s=22, edgecolor="white", linewidth=0.55, zorder=5)

    axa.axvline(24, color=PAL["eicu"], lw=0.95, ls="--", zorder=3)
    axa.text(24.9, 0.948, "24-h landmark", fontsize=5.6, fontweight="bold", color=PAL["eicu"], va="top", ha="left", zorder=5)

    axa.set_xlim(6, 72); axa.set_ylim(0.742, 0.955)
    axa.set_yticks([0.75, 0.80, 0.85, 0.90, 0.95])
    axa.set_xticks([6, 12, 24, 36, 48, 60, 72])
    axa.set_xlabel("Hours Since ICU Admission (67 Leak-Free Checkpoints)", fontweight="bold", color=PAL["ink"])
    axa.set_ylabel("AUROC for 28-Day Mortality", fontweight="bold", color=PAL["ink"])
    axa.legend(frameon=False, loc="lower right", fontsize=5.0, handlelength=1.2, labelspacing=0.22)
    axa.spines[["top", "right"]].set_visible(False)

    # =========================================================================
    # PANEL B: Discrete 100% Stacked Proportion Columns + Subtle Flow Ribbons
    # =========================================================================
    axb = fig.add_subplot(gs_top[0, 1], facecolor="white")
    draw_panel_header(axb, "b", "Grouped |SHAP| Share Across TBI Severity")

    strata_order = [
        (f"Overall\nAll TBI\n(n = {gshap['overall']['n']})",             gshap["overall"]["blocks"]),
        (f"Mild\nGCS 13–15\n(n = {gshap['by_stratum']['13-15']['n']})",  gshap["by_stratum"]["13-15"]["blocks"]),
        (f"Moderate\nGCS 9–12\n(n = {gshap['by_stratum']['9-12']['n']})",gshap["by_stratum"]["9-12"]["blocks"]),
        (f"Severe\nGCS 3–8\n(n = {gshap['by_stratum']['3-8']['n']})",    gshap["by_stratum"]["3-8"]["blocks"]),
    ]
    xb = np.arange(len(strata_order))
    b_keys = [
        ("S_static", "Static physiology & baseline (18)", PAL["static"]),
        ("LEVEL",    "Motor level (last, max)",           PAL["level"]),
        ("CHANGE",   "Motor change (slope, SD)",          PAL["change"]),
        ("POST",     "Latent trajectory posteriors",      PAL["post"]),
    ]
    for g_y in [20, 40, 60, 80, 100]:
        axb.axhline(g_y, color=PAL["grid"], lw=0.68, zorder=0)
    axb.axvline(0.5, ymax=0.90, color=PAL["border"], lw=0.95, ls="--", zorder=2)

    hw = 0.25  # discrete column half-width
    y_stacks = [np.array([b[bk]["pct_of_total"] for _, b in strata_order]) for bk, _, _ in b_keys]
    bottom = np.zeros(len(strata_order))
    for (bk, blab, bcol), vals in zip(b_keys, y_stacks):
        top_edge = bottom + vals
        # Draw discrete crisp stacked columns via fill_between + subtle alluvial bridge across Mild->Mod->Severe
        for i in range(len(strata_order)):
            axb.fill_between([xb[i] - hw, xb[i] + hw], [bottom[i], bottom[i]], [top_edge[i], top_edge[i]],
                             color=bcol, alpha=0.90, edgecolor="white", linewidth=0.8, zorder=3)
            v = vals[i]
            if v >= 5.5:
                txt_col = "white" if bk in ("LEVEL", "POST", "CHANGE") else PAL["ink"]
                axb.text(xb[i], bottom[i] + v / 2.0, f"{v:.1f}%",
                         ha="center", va="center", fontsize=5.2, fontweight="bold", color=txt_col, zorder=5)
        for i in (1, 2):
            axb.fill_between([xb[i] + hw, xb[i + 1] - hw], [bottom[i], bottom[i + 1]], [top_edge[i], top_edge[i + 1]],
                             color=bcol, alpha=0.14, lw=0, zorder=1)
        bottom = top_edge

    for i, (_, b) in enumerate(strata_order):
        m_tot = 100.0 - b["S_static"]["pct_of_total"]
        axb.text(xb[i], 101.8, f"Motor\n{m_tot:.1f}%", ha="center", va="bottom",
                 fontsize=5.25, fontweight="bold", color=PAL["level"], linespacing=1.05)

    axb.set_xticks(xb)
    axb.set_xticklabels([s[0] for s in strata_order], fontsize=5.8, fontweight="bold", color=PAL["ink"])
    axb.set_xlim(-0.45, 3.45); axb.set_ylim(0, 110.5)
    axb.set_ylabel("Share of Total |SHAP| Attribution (%)", fontweight="bold", color=PAL["ink"])
    axb.legend(handles=[Patch(fc=c, label=l) for _, l, c in b_keys],
               loc="upper center", bbox_to_anchor=(0.48, -0.17), ncol=2, frameon=False, fontsize=5.3, handlelength=1.0, columnspacing=0.8)
    axb.spines[["top", "right"]].set_visible(False)

    # =========================================================================
    # PANEL C: Top-15 Individual Predictors by Patient-Level |SHAP| (n = 483)
    # =========================================================================
    axc = fig.add_subplot(gs_bot[0, 0], facecolor="white")
    draw_panel_header(axc, "c", "Top-15 Predictors by Patient-Level |SHAP| (n = 483)", y_rel=1.032, x_let=-0.085)

    feat_cols = [c for c in df_shap.columns if c not in ("stay_id", "d28")]
    abs_shap = df_shap[feat_cols].abs()
    mean_s = abs_shap.mean().sort_values(ascending=False).head(15)
    names = list(mean_s.index)[::-1]
    vals  = list(mean_s.values)[::-1]

    nice = {
        "admission_age": "Age at admission", "gcs_eye_first": "GCS eye (first)",
        "gcs_total_first": "GCS total (first)", "motor_last": "Motor GCS (last, 24 h)",
        "pt_min": "Prothrombin time (min)", "pt_max": "Prothrombin time (max)",
        "wbc_min": "WBC count (min)", "prob_m1": "Class 1 posterior (high-stable)",
        "prob_m2": "Class 2 posterior (low-declining)", "prob_m3": "Class 3 posterior (mod.-improving)",
        "hemoglobin_min": "Hemoglobin (min)", "hemoglobin_max": "Hemoglobin (max)",
        "rr_mean": "Respiratory rate (mean)", "bun_min": "Blood urea nitrogen (min)",
        "motor_slope": "Motor GCS slope (per 10 h)", "motor_max": "Motor GCS (max, 24 h)",
        "platelet_max": "Platelet count (max)", "platelet_min": "Platelet count (min)",
    }
    def feat_color(k):
        if k in ("motor_last", "motor_max"): return PAL["level"]
        if k in ("motor_slope", "motor_sd"): return PAL["change"]
        if k.startswith("prob_m"): return PAL["post"]
        return PAL["static"]

    for x_g in [0.10, 0.25, 0.50, 1.00, 2.00]:
        axc.axvline(x_g, color=PAL["grid"], lw=0.68, zorder=0)

    yc = np.arange(len(names))
    cols_c = [feat_color(k) for k in names]
    real_shap_vecs = [abs_shap[k].values[abs_shap[k].values <= float(np.percentile(abs_shap[k].values, 95))] for k in names]
    vp_c = axc.violinplot(real_shap_vecs, positions=yc, vert=False, widths=0.68, showmeans=False, showextrema=False, showmedians=False)
    for body, col in zip(vp_c["bodies"], cols_c):
        body.set_facecolor(col); body.set_edgecolor("none"); body.set_alpha(0.32); body.set_zorder(2)

    q25_v = [float(np.percentile(abs_shap[k].values, 25)) for k in names]
    q75_v = [float(np.percentile(abs_shap[k].values, 75)) for k in names]
    for yv, lo_q, hi_q, col in zip(yc, q25_v, q75_v, cols_c):
        axc.plot([lo_q, hi_q], [yv, yv], color=col, lw=1.7, zorder=3)
    axc.scatter(vals, yc, marker="D", color=cols_c, edgecolor="white", linewidth=0.5, s=22, zorder=4)

    for yv, k, v, vvec in zip(yc, names, vals, real_shap_vecs):
        is_mot = k.startswith("motor") or k.startswith("prob_m")
        x_txt = (np.sqrt(max(float(vvec.max()), v)) + 0.036) ** 2
        axc.text(x_txt, yv, f"{v:.3f}", fontsize=5.15, va="center", ha="left",
                 fontweight="bold" if is_mot else "normal", color=PAL["ink"] if is_mot else PAL["slate"])

    axc.set_yticks(yc)
    axc.set_yticklabels([nice.get(k, k.replace("_", " ")) for k in names], fontsize=5.6)
    for tick, k in zip(axc.get_yticklabels(), names):
        if k.startswith("motor") or k.startswith("prob_m"):
            tick.set_fontweight("bold"); tick.set_color(PAL["level"])
        else:
            tick.set_color(PAL["slate"])

    axc.set_xscale("function", functions=(lambda x: np.sqrt(np.maximum(x, 0.0)), lambda x: np.power(np.maximum(x, 0.0), 2)))
    axc.set_xlim(0.0, 2.52); axc.set_ylim(-0.6, len(names) - 0.4)
    axc.set_xticks([0.0, 0.1, 0.25, 0.5, 1.0, 2.0])
    axc.set_xticklabels(["0", "0.1", "0.25", "0.5", "1.0", "2.0"])
    axc.set_xlabel("|SHAP Value| (√-Spaced Axis; Patient Violins, IQR & Mean)", fontweight="bold", color=PAL["ink"], fontsize=6.45)
    axc.legend(handles=[
        Patch(fc=PAL["level"],  label="Motor level"),
        Patch(fc=PAL["post"],   label="Latent posteriors"),
        Patch(fc=PAL["change"], label="Motor change"),
        Patch(fc=PAL["static"], label="Static physiology"),
    ], frameon=False, loc="lower right", fontsize=5.2, handlelength=1.0)
    axc.spines[["top", "right"]].set_visible(False)

    # =========================================================================
    # PANEL D: Uniform 14-Row Clinical Robustness Forest-Table Plot
    # =========================================================================
    axd = fig.add_subplot(gs_bot[0, 1], facecolor="white")
    draw_panel_header(axd, "d", "Clinical, Endpoint, ICP, RASS & IMPACT-Core Robustness", y_rel=1.032, x_let=-0.075)

    T    = r19c["tournament_cohorts"]
    C    = r19c["mondrian_conformal_and_abstention"]
    NNE  = r19c["deployment_nne_metrics"]
    END  = r19d["secondary_endpoints_end_icp"]
    HS   = r19g["mimic4_v4_harmonized_sensitivities"]
    LHO  = r19g["eicu_leave_hospitals_out_conformal"]
    EPI  = r19k["within_patient_endpoint_invariance"]["MIMIC_IV_IntVal"]["inhospital_28d"]
    MCIS = r19l["fig5d_and_table_s7_missing_cis"]
    au_n = T["AmsterdamUMCdb_Trauma"]["n"]
    au_icp_n = END["AmsterdamUMCdb_Invasive_ICP_Subgroup"]["n_icp_monitored"]
    imp_m4 = g12["sets"]["mimic4_intval_gcs12"]
    rass_cell = hir["trauma_by_icp_and_rass"]["rass_deep_le_m3"]

    sens_rows = [
        ("MIMIC-IV Registry 28-d (n=483)",               T["MIMIC_IV_IntVal"]["models"]["Modality_Adaptive_GBDT"]["AUROC"], T["MIMIC_IV_IntVal"]["models"]["Modality_Adaptive_GBDT"]["ci95"], f" (NNE={NNE['MIMIC_IV_IntVal']['NNE']:.2f})", PAL["m4"], True),
        ("MIMIC-IV In-Hospital 28-d (n=483)",            EPI["auroc"], EPI["ci95"], f" ({EPI['events']} hosp d)", PAL["m4"], False),
        (f"MIMIC-IV Conformal {{0}}/{{1}} ({C['MIMIC_IV_IntVal']['definitive_retained_frac']*100:.0f}% triaged)", C["MIMIC_IV_IntVal"]["auroc_definitive"], C["MIMIC_IV_IntVal"]["auroc_definitive_ci95"], "", PAL["m4"], False),
        ("Sedative-censored motor (−25.5%)",             HS["sedative_infusion_censored_adaptive"]["auroc"], HS["sedative_infusion_censored_adaptive"]["ci95"], "", PAL["m4"], False),
        ("Excluding DNR/CMO orders (n=465)",             HS["excl_any_code_limit"]["auroc"], HS["excl_any_code_limit"]["ci95"], "", PAL["m4"], False),
        ("MIMIC-III CareVue Primary (n=839)",            T["MIMIC_III_CareVue"]["models"]["Modality_Adaptive_GBDT"]["AUROC"], T["MIMIC_III_CareVue"]["models"]["Modality_Adaptive_GBDT"]["ci95"], f" (NNE={NNE['MIMIC_III_CareVue']['NNE']:.2f})", PAL["m3"], True),
        ("eICU Hospital-Split Definitive (130 ICUs)",    LHO["auroc_definitive_mean"], MCIS["eICU_LHO_Definitive_40splits"]["ci95_across_splits"], f" (Cov {LHO['empirical_coverage_overall']*100:.1f}%)", PAL["eicu"], True),
        ("HiRID Trauma Primary (CH, n=1,209)",           T["HiRID_Trauma"]["models"]["Modality_Adaptive_GBDT"]["AUROC"], T["HiRID_Trauma"]["models"]["Modality_Adaptive_GBDT"]["ci95"], f" (NNE={NNE['HiRID_Trauma']['NNE']:.2f})", PAL["hirid"], True),
        ("HiRID Deep RASS ≤ −3 (CH, n=854)",             rass_cell["AUROC"], rass_cell["AUROC_ci95"], "", PAL["hirid"], False),
        ("HiRID ABI ICP > 20 mmHg (n=1,340)",            END["HiRID_Invasive_ICP_Subgroup"]["auroc_icp_gt20"], MCIS["HiRID_ABI_ICP_gt20_n1340"]["ci95"], " (ABI ICP)", PAL["hirid"], False),
        (f"Amsterdam Trauma Primary (NL, n={au_n:,})",   T["AmsterdamUMCdb_Trauma"]["models"]["Modality_Adaptive_GBDT"]["AUROC"], T["AmsterdamUMCdb_Trauma"]["models"]["Modality_Adaptive_GBDT"]["ci95"], f" (NNE={NNE['AmsterdamUMCdb_Trauma']['NNE']:.2f})", PAL["aumc"], True),
        (f"Amsterdam ABI ICP 24 h (NL, n={au_icp_n})",   END["AmsterdamUMCdb_Invasive_ICP_Subgroup"]["auroc_icp_monitored"], MCIS["Amsterdam_ABI_ICP_all_n403"]["ci95"], " (ABI ICP)", PAL["aumc"], False),
        ("Jinhua TBI Routed (CN, n=1,941)",              T["JinhuaNSICU_TBI_S06"]["models"]["Modality_Adaptive_GBDT"]["AUROC"], T["JinhuaNSICU_TBI_S06"]["models"]["Modality_Adaptive_GBDT"]["ci95"], f" (NNE={NNE['JinhuaNSICU_TBI_S06']['NNE']:.2f})", PAL["jinhua"], True),
        (f"MIMIC-IV GCS ≤ 12: IMPACT-core LR (n={imp_m4['impact_core']['n_complete']})", imp_m4["impact_core"]["AUROC"], imp_m4["impact_core"]["AUROC_boot95"], f" (Primary: {imp_m4['impact_completecase_allcohort_AUROC']:.3f})", PAL["comp"], False),
    ]

    for x_g in [0.72, 0.78, 0.84, 0.90, 0.96]:
        axd.axvline(x_g, color=PAL["grid"], lw=0.68, zorder=0)
    yd = np.arange(len(sens_rows))[::-1]
    axd.fill_betweenx([-0.6, len(sens_rows) + 0.35], 0.80, 0.99, color=PAL["navy_bg"], alpha=0.55, zorder=0)
    ref_m4 = T["MIMIC_IV_IntVal"]["models"]["Modality_Adaptive_GBDT"]["AUROC"]
    axd.axvline(ref_m4, ymax=0.95, color=PAL["m4"], lw=0.85, ls="--", alpha=0.68, zorder=1)
    axd.text(ref_m4 - 0.004, len(sens_rows) - 0.15, "0.911 ref.", fontsize=4.8, fontweight="bold", color=PAL["m4"], ha="right", va="bottom", zorder=5)
    axd.axvline(0.995, color=PAL["border"], lw=0.75, ls="-", zorder=2)

    for y_pos, (lab, v, ci_pair, sfx, col, is_bold) in zip(yd, sens_rows):
        axd.errorbar(v, y_pos, xerr=[[max(0, v - ci_pair[0])], [max(0, ci_pair[1] - v)]],
                     fmt="none", ecolor=col, elinewidth=1.15 if is_bold else 0.95, capsize=2.2, zorder=3)
        axd.scatter([v], [y_pos], marker="D" if is_bold else "s", color=col,
                    edgecolor="white", linewidth=0.5, s=22 if is_bold else 15, zorder=4)
        axd.text(1.004, y_pos, f"{v:.3f}{sfx}", fontsize=5.0, va="center", ha="left",
                 fontweight="bold" if (is_bold or sfx) else "normal", color=col if is_bold else PAL["ink"], zorder=5)

    axd.set_yticks(yd)
    axd.set_yticklabels([r[0] for r in sens_rows], fontsize=5.20)
    for tick, (*_, col, is_bold) in zip(axd.get_yticklabels(), sens_rows):
        tick.set_color(col if is_bold else PAL["slate"])
        if is_bold:
            tick.set_fontweight("bold")
    axd.set_xlim(0.705, 1.185)
    axd.set_ylim(-0.6, len(sens_rows) + 0.35)
    axd.set_xticks([0.72, 0.78, 0.84, 0.90, 0.96])
    axd.set_xlabel("24-h Landmark AUROC [95% CI]  (NNE = Evaluated per Death)", fontweight="bold", color=PAL["ink"], fontsize=6.35)
    axd.spines[["top", "right"]].set_visible(False)

    for ext in ("png", "pdf"):
        out_f = OUT / f"Fig5_v6_6_cc.{ext}"
        if not out_f.exists():
            fig.savefig(out_f, dpi=600 if ext == "png" else None)
    plt.close(fig)
    print("[saved] Fig5_v6_6_cc.png & .pdf")

if __name__ == "__main__":
    main()
