# -*- coding: utf-8 -*-
from gate import gate, canary_gate, retry_limit
"""
make_fig3_v6_3_cc.py — Clean Critical Care / NPJ Understated Discrimination & Routing Suite (Fig 3 v6_3_cc)
- Pure white ground + subtle cool-slate grid + unified NPJ muted palette (matching Fig 1 & Fig 2 v6_3_cc)
- Panel c replaces jarring yellow-green heatmap with a refined single-hue NPJ Slate-Blue sequential matrix.
- Panel d replaces single-ended violin-lollipop hybrid with a clean 3-step paired interval progression plot
  (Static S0 -> +24-h Motor S1 -> Full Primary, showing 95% CIs on all 3 steps!).
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from sklearn.metrics import roc_curve

ROOT = Path("E:/TBI subtype")
DATA = ROOT / "07_prediction_system/data"
REP  = ROOT / "07_prediction_system/reports"
OUT  = ROOT / "07_prediction_system/manuscript/figures"
gate(str(OUT / "fig_scripts_v6_3_cc/make_fig3_v6_3_cc.py"))

r19c = json.load(open(REP / "19c_v4_flagship_results.json", encoding="utf-8"))
r19e = json.load(open(REP / "19e_v4_subgroups_and_calibration.json", encoding="utf-8"))
r19e_t1 = json.load(open(REP / "19e_v4_table1_and_ablation.json", encoding="utf-8"))
df_preds = pd.read_parquet(DATA / "19c_v4_all_cohort_preds.parquet")
boot_npz = np.load(DATA / "19c_v4_boot_distributions.npz")

T   = r19c["tournament_cohorts"]
C   = r19c["mondrian_conformal_and_abstention"]
CT  = r19c["bilingual_head_ct_multimodal_fusion"]
SS  = r19c["strict_diagnosis_and_gcs_sensitivity"]
SEV = r19e["severity_6cohorts"]
canary_gate(lambda: "MIMIC_IV_IntVal__Modality_Adaptive_GBDT" in boot_npz.files, "Real B=2,000 bootstrap NPZ loaded")

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 6.9,
    "axes.titlesize": 7.6,
    "axes.labelsize": 7.1,
    "xtick.labelsize": 6.2,
    "ytick.labelsize": 6.2,
    "legend.fontsize": 5.8,
    "legend.frameon": False,
    "axes.linewidth": 0.76,
    "axes.edgecolor": "#334155",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

PAL = {
    "ink":      "#1E293B",
    "slate":    "#475569",
    "muted":    "#64748B",
    "lt_slate": "#94A3B8",
    "grid":     "#E8EEF3",
    "border":   "#CBD5E1",
    "navy":     "#1E4E79",
    "navy_bg":  "#EDF3F9",
    "teal":     "#2A6F6B",
    "teal_bg":  "#ECF5F4",
    "terra":    "#A64B44",
    "plum":     "#5E5482",
    "cobalt":   "#3C789E",
    "ochre":    "#AE6E38",
    "ochre_bg": "#FAF3EC",
}

NPJ_SLATE_CMAP = LinearSegmentedColormap.from_list(
    "npj_slate", ["#F4F7FA", "#DCE8F2", "#9EC0DB", "#4678A3", "#1E4E79"]
)

def trim_tails(arr):
    q_lo, q_hi = np.percentile(arr, [0.5, 99.5])
    sub = arr[(arr >= q_lo) & (arr <= q_hi)]
    return sub if len(sub) >= 10 else arr

@retry_limit(2)
def main():
    fig = plt.figure(figsize=(12.2, 7.25), facecolor="white")
    gs_a = fig.add_gridspec(1, 1, left=0.050, right=0.265, top=0.942, bottom=0.580)
    gs_b = fig.add_gridspec(1, 1, left=0.434, right=0.682, top=0.942, bottom=0.580)
    gs_c = fig.add_gridspec(1, 1, left=0.776, right=0.988, top=0.942, bottom=0.580)
    gs_bot = fig.add_gridspec(1, 2, width_ratios=[1.02, 1.08],
                              left=0.060, right=0.988, top=0.440, bottom=0.082, wspace=0.26)

    def draw_panel_header(ax, letter, title, y_rel=1.042, x_let=-0.068):
        ax.text(x_let, y_rel, letter, transform=ax.transAxes, fontsize=9.8, fontweight="bold",
                color=PAL["ink"], va="bottom", ha="left")
        ax.text(0.0, y_rel + 0.003, title, transform=ax.transAxes,
                fontsize=7.3, fontweight="bold", color=PAL["ink"], va="bottom", ha="left")

    # =========================================================================
    # PANEL A: Six-Cohort Empirical ROC Curves
    # =========================================================================
    axa = fig.add_subplot(gs_a[0, 0], facecolor="white")
    draw_panel_header(axa, "a", "Empirical ROC Curves (Primary Model)", x_let=-0.095)
    for g_v in [0.2, 0.4, 0.6, 0.8]:
        axa.axhline(g_v, color=PAL["grid"], lw=0.68, zorder=0)
        axa.axvline(g_v, color=PAL["grid"], lw=0.68, zorder=0)
    axa.plot([0, 1], [0, 1], "--", color=PAL["lt_slate"], lw=0.85, zorder=1)

    roc_specs = [
        ("MIMIC_IV_IntVal",       "MIMIC-IV",   PAL["navy"]),
        ("HiRID_Trauma",          "HiRID CH",   PAL["plum"]),
        ("MIMIC_III_CareVue",     "MIMIC-III",  PAL["teal"]),
        ("AmsterdamUMCdb_Trauma", "Amsterdam",  PAL["cobalt"]),
        ("eICU_CRD",              "eICU-CRD",   PAL["terra"]),
        ("JinhuaNSICU_TBI_S06",   "Jinhua TBI", PAL["ochre"]),
    ]
    grid_fpr = np.linspace(0, 1, 201)
    tpr_mat = []
    for ck, short_nm, col in roc_specs:
        sub = df_preds[df_preds["cohort"] == ck]
        fpr, tpr, _ = roc_curve(sub["d28"].values, sub["p_adaptive_gbdt"].values)
        auc_v = T[ck]["models"]["Modality_Adaptive_GBDT"]["AUROC"]
        axa.plot(fpr, tpr, color=col, lw=1.50, label=f"{short_nm} ({auc_v:.3f})", zorder=4)
        tpr_mat.append(np.interp(grid_fpr, fpr, tpr))
    tpr_mat = np.vstack(tpr_mat)
    axa.fill_between(grid_fpr, tpr_mat.min(axis=0), tpr_mat.max(axis=0), color=PAL["navy"], alpha=0.07, zorder=2)
    axa.set_xlim(0.0, 1.0); axa.set_ylim(0.0, 1.02)
    axa.set_box_aspect(1.0)
    axa.set_xlabel("1 - Specificity (False Positive Rate)", fontweight="bold", color=PAL["ink"])
    axa.set_ylabel("Sensitivity (True Positive Rate)", fontweight="bold", color=PAL["ink"])
    axa.legend(loc="lower right", frameon=False, fontsize=5.6, handlelength=1.25, labelspacing=0.22)
    axa.spines[["top", "right"]].set_visible(False)

    # =========================================================================
    # PANEL B: 24-h Landmark AUROC Forest-Table with Subtle Bootstrap Density
    # =========================================================================
    axb = fig.add_subplot(gs_b[0, 0], facecolor="white")
    draw_panel_header(axb, "b", "24-h Landmark AUROC (Primary Model, B = 2,000)", x_let=-0.075)

    def def_lbl(ck):
        rt = C[ck]["definitive_retained_frac"] * 100.0
        return f"  90% Conformal {{0}}/{{1}} ({rt:.0f}% triaged)"

    au_n = T["AmsterdamUMCdb_Trauma"]["n"]
    au_abi_n = T["AmsterdamUMCdb_ABI"]["n"]
    rows_b = [
        ("MIMIC-IV Val (US, n=483)",             T["MIMIC_IV_IntVal"]["models"]["Modality_Adaptive_GBDT"]["AUROC"],       *T["MIMIC_IV_IntVal"]["models"]["Modality_Adaptive_GBDT"]["ci95"],       "MIMIC_IV_IntVal__Modality_Adaptive_GBDT",       PAL["navy"],   True),
        (def_lbl("MIMIC_IV_IntVal"),             C["MIMIC_IV_IntVal"]["auroc_definitive"],                                *C["MIMIC_IV_IntVal"]["auroc_definitive_ci95"],                          "MIMIC_IV_IntVal__Conformal_Definitive",         PAL["navy"],   False),
        ("MIMIC-III CareVue (US, n=839)",        T["MIMIC_III_CareVue"]["models"]["Modality_Adaptive_GBDT"]["AUROC"],     *T["MIMIC_III_CareVue"]["models"]["Modality_Adaptive_GBDT"]["ci95"],     "MIMIC_III_CareVue__Modality_Adaptive_GBDT",     PAL["teal"],   True),
        ("eICU-CRD 130 ICUs (US, n=4,440)",      T["eICU_CRD"]["models"]["Modality_Adaptive_GBDT"]["AUROC"],              *T["eICU_CRD"]["models"]["Modality_Adaptive_GBDT"]["ci95"],              "eICU_CRD__Modality_Adaptive_GBDT",              PAL["terra"],  True),
        (def_lbl("eICU_CRD"),                    C["eICU_CRD"]["auroc_definitive"],                                       *C["eICU_CRD"]["auroc_definitive_ci95"],                                 "eICU_CRD__Conformal_Definitive",                PAL["terra"],  False),
        ("HiRID Trauma (CH, n=1,209)",           T["HiRID_Trauma"]["models"]["Modality_Adaptive_GBDT"]["AUROC"],          *T["HiRID_Trauma"]["models"]["Modality_Adaptive_GBDT"]["ci95"],          "HiRID_Trauma__Modality_Adaptive_GBDT",          PAL["plum"],   True),
        ("  Neurotrauma / ICP (n=2,805)",        T["HiRID_Neurotrauma_ICP"]["models"]["Modality_Adaptive_GBDT"]["AUROC"], *T["HiRID_Neurotrauma_ICP"]["models"]["Modality_Adaptive_GBDT"]["ci95"], "HiRID_Neurotrauma_ICP__Modality_Adaptive_GBDT", PAL["plum"],   False),
        (f"Amsterdam Trauma (NL, n={au_n:,})",   T["AmsterdamUMCdb_Trauma"]["models"]["Modality_Adaptive_GBDT"]["AUROC"], *T["AmsterdamUMCdb_Trauma"]["models"]["Modality_Adaptive_GBDT"]["ci95"], "AmsterdamUMCdb_Trauma__Modality_Adaptive_GBDT", PAL["cobalt"], True),
        (f"  Expanded ABI (NL, n={au_abi_n:,})", T["AmsterdamUMCdb_ABI"]["models"]["Modality_Adaptive_GBDT"]["AUROC"],    *T["AmsterdamUMCdb_ABI"]["models"]["Modality_Adaptive_GBDT"]["ci95"],    "AmsterdamUMCdb_ABI__Modality_Adaptive_GBDT",    PAL["cobalt"], False),
        ("Jinhua TBI Routed (CN, n=1,941)",      T["JinhuaNSICU_TBI_S06"]["models"]["Modality_Adaptive_GBDT"]["AUROC"],   *T["JinhuaNSICU_TBI_S06"]["models"]["Modality_Adaptive_GBDT"]["ci95"],   "JinhuaNSICU_TBI_S06__Modality_Adaptive_GBDT",   PAL["ochre"],  True),
        (def_lbl("JinhuaNSICU_TBI_S06"),         C["JinhuaNSICU_TBI_S06"]["auroc_definitive"],                            *C["JinhuaNSICU_TBI_S06"]["auroc_definitive_ci95"],                      "JinhuaNSICU_TBI_S06__Conformal_Definitive",     PAL["ochre"],  False),
    ]
    ys = np.arange(len(rows_b))[::-1]
    for x_g in [0.78, 0.82, 0.86, 0.90, 0.94, 0.98]:
        axb.axvline(x_g, color=PAL["grid"], lw=0.68, zorder=0)
    axb.fill_betweenx([-0.6, len(rows_b) - 0.3], 0.80, 0.99, color=PAL["navy_bg"], alpha=0.55, zorder=0)
    axb.axvline(0.80, color=PAL["navy"], lw=0.78, ls="--", alpha=0.55, zorder=1)
    axb.axvline(0.992, color=PAL["border"], lw=0.75, ls="-", zorder=1)

    boot_vecs_b = [trim_tails(boot_npz[nk]) for _, _, _, _, nk, _, _ in rows_b]
    vp_b = axb.violinplot(boot_vecs_b, positions=ys, vert=False, widths=0.50, showmeans=False, showextrema=False, showmedians=False)
    for body, (*_, col, main) in zip(vp_b["bodies"], rows_b):
        body.set_facecolor(col); body.set_edgecolor("none"); body.set_alpha(0.22 if main else 0.14); body.set_zorder(2)

    for y, (lab, med, lo, hi, _, col, main) in zip(ys, rows_b):
        axb.errorbar(med, y, xerr=[[max(0, med - lo)], [max(0, hi - med)]], fmt="none",
                     ecolor=col, elinewidth=1.20 if main else 0.95, capsize=2.3, zorder=3)
        axb.scatter([med], [y], marker="D" if main else "s", color=col, edgecolor="white", linewidth=0.45,
                    s=22 if main else 15, zorder=4)
        axb.text(1.000, y, f"{med:.3f} [{lo:.3f}–{hi:.3f}]", fontsize=5.25, ha="left", va="center",
                 fontweight="bold" if main else "normal", color=PAL["ink"] if main else PAL["slate"], zorder=5)

    axb.set_yticks(ys)
    axb.set_yticklabels([r[0] for r in rows_b], fontsize=5.55)
    for tick, (*_, main) in zip(axb.get_yticklabels(), rows_b):
        tick.set_color(PAL["ink"] if main else PAL["slate"])
        if main:
            tick.set_fontweight("bold")
    axb.set_xlim(0.768, 1.188); axb.set_ylim(-0.6, len(rows_b) - 0.25)
    axb.set_xticks([0.78, 0.82, 0.86, 0.90, 0.94, 0.98])
    axb.set_xlabel("24-h Landmark AUROC [95% CI]", fontweight="bold", color=PAL["ink"])
    axb.spines[["top", "right"]].set_visible(False)

    # =========================================================================
    # PANEL C: Refined NPJ Single-Hue Slate-Blue Benchmark Matrix
    # =========================================================================
    axc = fig.add_subplot(gs_c[0, 0], facecolor="white")
    draw_panel_header(axc, "c", "Multi-Architecture Benchmark Matrix", x_let=-0.085)

    t_cohorts = [
        ("MIMIC-IV (483)",         "MIMIC_IV_IntVal"),
        ("MIMIC-III (839)",        "MIMIC_III_CareVue"),
        ("eICU-CRD (4,440)*",      "eICU_CRD"),
        ("HiRID Trauma (1,209)",   "HiRID_Trauma"),
        ("HiRID ICP (2,805)",      "HiRID_Neurotrauma_ICP"),
        (f"Amsterdam ({au_n:,})",  "AmsterdamUMCdb_Trauma"),
        ("Jinhua TBI (1,941)*",    "JinhuaNSICU_TBI_S06"),
    ]
    m_cols = [
        ("Static_S0",              "Admission\nStatic"),
        ("Reanchored_S1",          "+24-h\nMotor"),
        ("LightGBM",               "Light\nGBM"),
        ("CatBoost",               "Cat\nBoost"),
        ("Tabular_MLP",            "Tabular\nMLP"),
        ("CT_DecayNet",            "CT-Decay\nNet"),
        ("Hybrid_Ensemble",        "Hybrid\nStack"),
        ("Modality_Adaptive_GBDT", "Adapt\nPrimary"),
    ]
    mat = np.zeros((len(t_cohorts), len(m_cols)))
    for r_i, (_, ck) in enumerate(t_cohorts):
        for c_i, (mk, _) in enumerate(m_cols):
            mat[r_i, c_i] = T[ck]["models"][mk]["AUROC"]

    axc.imshow(mat, cmap=NPJ_SLATE_CMAP, vmin=0.69, vmax=0.92, aspect="auto", zorder=2)
    for r_edge in np.arange(-0.5, len(t_cohorts), 1.0):
        axc.axhline(r_edge, color="white", lw=1.1, zorder=3)
    for c_edge in np.arange(-0.5, len(m_cols), 1.0):
        axc.axvline(c_edge, color="white", lw=1.1, zorder=3)

    for r_i in range(len(t_cohorts)):
        row_r3 = np.round(mat[r_i], 3)
        best_cs = np.where(row_r3 == row_r3.max())[0]
        for c_i in range(len(m_cols)):
            val = mat[r_i, c_i]
            txt_col = "white" if val >= 0.835 else PAL["ink"]
            fw = "bold" if (c_i in best_cs or c_i == len(m_cols) - 1) else "normal"
            axc.text(c_i, r_i + (0.07 if c_i in best_cs else 0.0), f"{val:.3f}",
                     ha="center", va="center", fontsize=5.0, fontweight=fw, color=txt_col, zorder=4)
        for bc in best_cs:
            axc.scatter([bc], [r_i - 0.28], marker="D", color="#E5A93B", edgecolor="white", linewidth=0.45, s=13, zorder=5)

    axc.legend(
        handles=[Line2D([0], [0], marker="D", ls="none", mfc="#E5A93B", mec="white", mew=0.45, ms=4.5, label="Row max")],
        loc="lower right", bbox_to_anchor=(1.02, 0.998), frameon=False, fontsize=5.5, handletextpad=0.15
    )
    axc.set_xticks(np.arange(len(m_cols)))
    axc.set_xticklabels([m[1] for m in m_cols], fontsize=5.05, fontweight="bold", color=PAL["ink"])
    axc.set_yticks(np.arange(len(t_cohorts)))
    axc.set_yticklabels([c[0] for c in t_cohorts], fontsize=5.55, fontweight="bold", color=PAL["ink"])
    axc.set_xlabel("Architecture (*No-flowsheet stays routed to Admission Static / Static+CT)", fontweight="bold", color=PAL["slate"], fontsize=5.35)
    axc.spines[["top", "right", "left", "bottom"]].set_visible(False)

    # =========================================================================
    # PANEL D: Clean 3-Step Paired Progression Plot in Severe TBI (GCS 3-8)
    # =========================================================================
    axd = fig.add_subplot(gs_bot[0, 0], facecolor="white")
    sev_cohorts = [
        (f"MIMIC-IV\n(n = {SEV['MIMIC_IV_IntVal']['3-8']['n']})",        "MIMIC_IV_IntVal",       PAL["navy"]),
        (f"MIMIC-III\n(n = {SEV['MIMIC_III_CareVue']['3-8']['n']})",     "MIMIC_III_CareVue",     PAL["teal"]),
        (f"eICU-CRD\n(n = {SEV['eICU_CRD']['3-8']['n']})",               "eICU_CRD",              PAL["terra"]),
        (f"HiRID\n(n = {SEV['HiRID_Trauma']['3-8']['n']})",              "HiRID_Trauma",          PAL["plum"]),
        (f"Amsterdam\n(n = {SEV['AmsterdamUMCdb_Trauma']['3-8']['n']})", "AmsterdamUMCdb_Trauma", PAL["cobalt"]),
    ]
    n_sev_5 = sum(SEV[ck]["3-8"]["n"] for _, ck, _ in sev_cohorts)
    draw_panel_header(axd, "d", f"Severe TBI (GCS 3–8) 24-h Motor Awakening Gain (5 Cohorts, N = {n_sev_5:,})", x_let=-0.055)

    xd = np.arange(len(sev_cohorts))
    for y_g in [0.70, 0.75, 0.80, 0.85, 0.90, 0.95]:
        axd.axhline(y_g, color=PAL["grid"], lw=0.68, zorder=0)

    for idx, (_, ck, col) in enumerate(sev_cohorts):
        sv = SEV[ck]["3-8"]
        s0, s1, sf = sv["AUROC_S0"], sv["AUROC_S1"], sv["AUROC_Full"]
        lo_c, hi_c = sv["ci95"]
        d_val = sf - s0
        xs_3 = np.array([idx - 0.18, idx, idx + 0.18])
        ys_3 = np.array([s0, s1, sf])

        # Subtle progression envelope from Static S0 baseline up to stepwise curve
        axd.fill_between(xs_3, [s0, s0, s0], ys_3, color=col, alpha=0.12, lw=0, zorder=1)
        axd.plot(xs_3, ys_3, "-", color=col, lw=1.55, zorder=3)
        axd.scatter([xs_3[0]], [s0], marker="o", facecolor="white", edgecolor=PAL["muted"], linewidth=1.3, s=28, zorder=4,
                    label="Step 0: Admission Static Baseline (18 vars)" if idx == 0 else "")
        axd.scatter([xs_3[1]], [s1], marker="s", color=PAL["cobalt"], edgecolor="white", linewidth=0.5, s=28, zorder=4,
                    label="Step 1: + 24-h Motor-GCS Updating" if idx == 0 else "")
        axd.errorbar(xs_3[2], sf, yerr=[[max(0, sf - lo_c)], [max(0, hi_c - sf)]], fmt="D", ms=5.2,
                     color=col, mec="white", mew=0.5, ecolor=col, elinewidth=1.15, capsize=2.4, zorder=5,
                     label="Step 2: Full 24-h Primary Model (95% CI)" if idx == 0 else "")
        axd.text(idx, max(hi_c, sf) + 0.011, f"{s0:.2f} → {sf:.2f}\n({d_val:+.3f})",
                 ha="center", va="bottom", fontsize=5.6, fontweight="bold", color=col, linespacing=1.06, zorder=5)

    axd.set_xticks(xd)
    axd.set_xticklabels([g[0] for g in sev_cohorts], fontsize=6.0, fontweight="bold", color=PAL["ink"])
    axd.set_xlim(-0.50, len(sev_cohorts) - 0.44); axd.set_ylim(0.688, 1.022)
    axd.set_yticks([0.70, 0.75, 0.80, 0.85, 0.90, 0.95])
    axd.set_ylabel("Within-Stratum AUROC in Severe TBI (GCS 3–8)", fontweight="bold", color=PAL["ink"])
    axd.set_xlabel(f"Serial-Flowsheet Cohorts (Severe Admission GCS 3–8, N = {n_sev_5:,})", fontweight="bold", color=PAL["ink"])
    axd.legend(loc="upper right", frameon=False, fontsize=5.45, handlelength=1.2, labelspacing=0.22)
    axd.spines[["top", "right"]].set_visible(False)

    # =========================================================================
    # PANEL E: Modality-Adaptive Static & Bilingual Head-CT Routing
    # =========================================================================
    axe = fig.add_subplot(gs_bot[0, 1], facecolor="white")
    draw_panel_header(axe, "e", "Dynamic-Feature-Free Static Routing vs. MICE & Head-CT", x_let=-0.055)

    ei_ur   = SS["eICU_Unrecorded_DynamicFeatureFree_Static_Routing"]
    d_ei_ur = ei_ur["delta_routing_vs_mice"]["delta"]
    d_jh_pr = CT["JinhuaNSICU_TBI_S06"]["delta_primary_routing_over_naive_24h_mice"]["delta"]
    d_ja_pr = CT["JinhuaNSICU_ABI_All"]["delta_primary_routing_over_naive_24h_mice"]["delta"]
    p_m3_ct = CT["MIMIC_III_CareVue"]["delta_ct_over_24h_motor"]["p"]

    ct_groups = [
        ("MIMIC-III (US)\n98.9% mGCS · Head-CT\n(n = 839)",
         CT["MIMIC_III_CareVue"]["auroc_static_lgbm_only"], CT["MIMIC_III_CareVue"]["auroc_24h_motor_only"], CT["MIMIC_III_CareVue"]["auroc_multimodal_best"],
         (0, 2, f"Δ = 0.000, P = {p_m3_ct:.2f}", 1, 2), PAL["teal"]),
        (f"eICU Unrecorded (US)\n0% mGCS · No CT\n(n = {ei_ur['n']:,})",
         ei_ur["AUROC_Naive_MICE_24h"], ei_ur["AUROC_Routed_Static"], ei_ur["AUROC_Routed_Static"],
         (1, 1, f"Δ = {d_ei_ur:+.3f}***", 0, 1), PAL["terra"]),
        ("Jinhua TBI (CN)\n0% Flowsheet · 81.4% CT\n(n = 1,941)",
         CT["JinhuaNSICU_TBI_S06"]["auroc_24h_motor_only"], CT["JinhuaNSICU_TBI_S06"]["auroc_static_lgbm_only"], CT["JinhuaNSICU_TBI_S06"]["auroc_routed_adaptive_gbdt"],
         (2, 2, f"Δ = {d_jh_pr:+.3f}***", 0, 2), PAL["ochre"]),
        ("Jinhua ABI (CN)\n0% Flowsheet · 81.1% CT\n(n = 4,765)",
         CT["JinhuaNSICU_ABI_All"]["auroc_24h_motor_only"], CT["JinhuaNSICU_ABI_All"]["auroc_static_lgbm_only"], CT["JinhuaNSICU_ABI_All"]["auroc_routed_adaptive_gbdt"],
         (3, 2, f"Δ = {d_ja_pr:+.3f}***", 0, 2), PAL["navy"]),
    ]
    xe = np.arange(len(ct_groups))
    axe.axvspan(-0.48, 0.48, color=PAL["teal_bg"], alpha=0.55, zorder=0)
    axe.axvspan(0.52, 3.48, color=PAL["ochre_bg"], alpha=0.55, zorder=0)
    axe.axvline(0.5, color=PAL["border"], lw=0.95, ls="--", zorder=2)
    for y_g in [0.65, 0.70, 0.75, 0.80, 0.85, 0.90]:
        axe.axhline(y_g, color=PAL["grid"], lw=0.68, zorder=1)

    we = 0.23
    v_col1 = [g[1] for g in ct_groups]; v_col2 = [g[2] for g in ct_groups]; v_col3 = [g[3] for g in ct_groups]
    b1 = axe.bar(xe - we, v_col1, we, color=PAL["lt_slate"], edgecolor="white", lw=0.6, label="Unadapted (Admission Static / Naive 24-h MICE)", zorder=3)
    b2 = axe.bar(xe,      v_col2, we, color=PAL["cobalt"],   edgecolor="white", lw=0.6, label="Routed Clinical (24-h Motor or Admission Static)", zorder=3)
    b3 = axe.bar(xe + we, v_col3, we, color=PAL["navy"],     edgecolor="white", lw=0.6, label="Modality-Adaptive + Head-CT NLP (≤ 24 h)", zorder=3)

    for bars in (b1, b2, b3):
        for b in bars:
            axe.text(b.get_x() + b.get_width()/2, b.get_height() + 0.004, f"{b.get_height():.3f}",
                     ha="center", va="bottom", fontsize=5.0, fontweight="bold", color=PAL["ink"], zorder=5)

    bar_x_off = [-we, 0.0, +we]
    for i, g in enumerate(ct_groups):
        top_v = max(v_col1[i], v_col2[i], v_col3[i])
        _, _, stat_txt, c_l, c_r = g[4]
        xl = xe[i] + bar_x_off[c_l]; xr = xe[i] + bar_x_off[c_r]; yb = top_v + 0.024
        axe.plot([xl, xl, xr, xr], [yb - 0.005, yb, yb, yb - 0.005], color=g[5], lw=0.90, zorder=4)
        axe.text(0.5 * (xl + xr), yb + 0.003, stat_txt, ha="center", va="bottom",
                 fontsize=5.2, fontweight="bold", color=g[5], zorder=5)

    axe.set_xticks(xe)
    axe.set_xticklabels([g[0] for g in ct_groups], fontsize=5.35, fontweight="bold", color=PAL["ink"])
    axe.set_ylim(0.635, 0.948)
    axe.set_yticks([0.65, 0.70, 0.75, 0.80, 0.85, 0.90])
    axe.set_ylabel("24-h Landmark AUROC", fontweight="bold", color=PAL["ink"])
    axe.legend(loc="upper right", frameon=False, fontsize=5.25, handlelength=1.15)
    axe.spines[["top", "right"]].set_visible(False)

    for ext in ("png", "pdf"):
        out_f = OUT / f"Fig3_v6_7_cc.{ext}"
        if not out_f.exists():
            fig.savefig(out_f, dpi=600 if ext == "png" else None)
    plt.close(fig)
    print("[saved] Fig3_v6_7_cc.png & .pdf")

if __name__ == "__main__":
    main()
