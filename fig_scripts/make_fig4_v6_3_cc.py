# -*- coding: utf-8 -*-
from gate import gate, canary_gate, retry_limit
"""
make_fig4_v6_3_cc.py — Clean Critical Care / NPJ Understated Calibration & Conformal Suite (Fig 4 v6_3_cc)
- Pure white ground + subtle cool-slate grid + unified NPJ muted palette (matching Figs 1-3 v6_3_cc)
- Panel g replaces bloated diagonal violin blobs with a clean paired slope + slim bootstrap boxplot comparison.
- Panel h replaces binary-proportion violins with a crystal-clear 3-milestone Cleveland progression plot
  (24-h marginal VoI circle -> 0-to-24-h resolved diamond [95% CI] -> 72-h pure singleton square).
"""
import json, math
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path("E:/TBI subtype")
REP  = ROOT / "07_prediction_system/reports"
DATA = ROOT / "07_prediction_system/data"
OUT  = ROOT / "07_prediction_system/manuscript/figures"
gate(str(OUT / "fig_scripts_v6_3_cc/make_fig4_v6_3_cc.py"))

r19c   = json.load(open(REP / "19c_v4_flagship_results.json", encoding="utf-8"))
r19g   = json.load(open(REP / "19g_v4_5_benchmark_closure.json", encoding="utf-8"))
r19h   = json.load(open(REP / "19h_v5_proactive_biomarker_voi.json", encoding="utf-8"))
r19i   = json.load(open(REP / "19i_v5_2_sequential_conformal_corridor.json", encoding="utf-8"))
r19j   = json.load(open(REP / "19j_v5_3_corridor_and_model_audit.json", encoding="utf-8"))
df_all = pd.read_parquet(DATA / "19c_v4_all_cohort_preds.parquet")
boot_npz = np.load(DATA / "19c_v4_boot_distributions.npz")

T_RES  = r19c["tournament_cohorts"]
RECAL  = r19c["split_half_recalibration_20x"]
C_CONF = r19c["mondrian_conformal_and_abstention"]
SWEEP  = r19g["conformal_alpha_sweep"]
NC_CV  = r19g["local_calibration_sample_size_curve"]
VOI    = r19h["proactive_conformal_voi"]
CORR   = r19i["sequential_0_24_48_72h_corridor_by_cohort"]
DECOMP = r19j["by_cohort_decomposition"]

canary_gate(lambda: DECOMP["MIMIC_IV_IntVal"]["pure_conformal_singleton_by_72h_pct"] > 80.0, "Fig4 v6_3_cc inputs loaded")

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7.4,
    "axes.labelsize": 7.5,
    "xtick.labelsize": 6.7,
    "ytick.labelsize": 6.7,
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
}

def wilson95_prop(k, n):
    z = 1.95996; p = k / max(n, 1); den = 1.0 + z * z / max(n, 1)
    ctr = (p + z * z / (2 * max(n, 1))) / den
    hlf = z * math.sqrt((p * (1 - p) + z * z / (4 * max(n, 1))) / max(n, 1)) / den
    return max(0.0, ctr - hlf), min(1.0, ctr + hlf)

def deciles_curve_with_ci(y, p, n_bins=7):
    y = np.asarray(y, int); p = np.asarray(p, float)
    qs = np.unique(np.percentile(p, np.linspace(0, 100, n_bins + 1)))
    idx = np.clip(np.digitize(p, qs[1:-1]), 0, len(qs) - 2)
    xs, os, los, his = [], [], [], []
    for b in range(len(qs) - 1):
        m = (idx == b)
        if m.sum() >= 5:
            k_ev, n_m = int(y[m].sum()), int(m.sum())
            lo, hi = wilson95_prop(k_ev, n_m)
            xs.append(p[m].mean()); os.append(y[m].mean()); los.append(lo); his.append(hi)
    return np.array(xs), np.array(os), np.array(los), np.array(his)

def nb_curve(y, p, ts):
    y = np.asarray(y, int); p = np.asarray(p, float); n = len(y)
    return np.array([(((p >= t) & (y == 1)).sum() - ((p >= t) & (y == 0)).sum() * t / (1 - t)) / n for t in ts])

@retry_limit(2)
def main():
    au_n = T_RES["AmsterdamUMCdb_Trauma"]["n"]
    cohorts_6 = [
        ("MIMIC_IV_IntVal",       "MIMIC-IV (n = 483)",        PAL["navy"],   "a"),
        ("MIMIC_III_CareVue",     "MIMIC-III (n = 839)",       PAL["teal"],   "b"),
        ("eICU_CRD",              "eICU-CRD (n = 4,440)",      PAL["terra"],  "c"),
        ("HiRID_Trauma",          "HiRID Swiss (n = 1,209)",   PAL["plum"],   "d"),
        ("AmsterdamUMCdb_Trauma", f"Amsterdam (n = {au_n:,})", PAL["cobalt"], "e"),
        ("JinhuaNSICU_TBI_S06",   "Jinhua TBI (n = 1,941)",    PAL["ochre"],  "f"),
    ]

    fig = plt.figure(figsize=(9.1, 11.2), facecolor="white")
    gs_r1 = fig.add_gridspec(2, 3, left=0.075, right=0.982, top=0.968, bottom=0.580, wspace=0.24, hspace=0.35)
    gs_r2 = fig.add_gridspec(1, 2, width_ratios=[1.02, 1.12], left=0.075, right=0.982, top=0.505, bottom=0.286, wspace=0.31)
    gs_r3 = fig.add_gridspec(1, 3, width_ratios=[1.00, 1.00, 1.08], left=0.075, right=0.982, top=0.210, bottom=0.048, wspace=0.27)

    def draw_panel_header(ax, letter, title, y_rel=1.045, x_let=-0.10):
        ax.text(x_let, y_rel, letter, transform=ax.transAxes, fontsize=10.2, fontweight="bold",
                color=PAL["ink"], va="bottom", ha="left")
        ax.text(0.0, y_rel + 0.004, title, transform=ax.transAxes,
                fontsize=7.6, fontweight="bold", color=PAL["ink"], va="bottom", ha="left")

    # =========================================================================
    # PANELS A-F: 2x3 Reliability Calibration Curves
    # =========================================================================
    oof_curves = {}
    for i, (ck, ctitle, col, let) in enumerate(cohorts_6):
        r_idx, c_idx = divmod(i, 3)
        sub = df_all[df_all["cohort"] == ck]
        y = sub["d28"].values.astype(int)
        p_raw = np.clip(sub["p_adaptive_gbdt"].values.astype(float), 1e-6, 1 - 1e-6)
        p_cal = np.clip(sub["p_cal_oof"].values.astype(float), 1e-6, 1 - 1e-6)
        rc_s = RECAL[ck]
        oof_curves[ck] = (y, p_cal, col, ctitle.split(" ")[0])

        ax_cal = fig.add_subplot(gs_r1[r_idx, c_idx], facecolor="white")
        draw_panel_header(ax_cal, let, ctitle, x_let=-0.12 if c_idx == 0 else -0.09)

        for g_v in [0.0, 0.2, 0.4, 0.6, 0.8]:
            ax_cal.axhline(g_v, color=PAL["border"] if g_v == 0.0 else PAL["grid"], lw=0.70, zorder=0)
            if g_v > 0.0:
                ax_cal.axvline(g_v, color=PAL["grid"], lw=0.70, zorder=0)
        ax_cal.plot([0, 0.80], [0, 0.80], ls="--", color=PAL["lt_slate"], lw=0.90, zorder=1)

        hist_cnt, hist_bins = np.histogram(p_cal, bins=np.linspace(0, 0.80, 22))
        x_grid = 0.5 * (hist_bins[:-1] + hist_bins[1:])
        hist_h = -0.105 + 0.092 * (hist_cnt / max(hist_cnt.max(), 1))
        ax_cal.fill_between(x_grid, -0.105, hist_h, color=col, alpha=0.28, zorder=2)
        ax_cal.plot(x_grid, hist_h, color=col, lw=0.75, zorder=3)

        x0, o0, _, _ = deciles_curve_with_ci(y, p_raw, n_bins=7)
        x1, o1, lo1, hi1 = deciles_curve_with_ci(y, p_cal, n_bins=7)
        ax_cal.plot(x0, o0, "o--", color=col, lw=1.25, ms=3.5, mfc="white", mew=1.0, alpha=0.88, label="Frozen (uncalibrated)", zorder=4)
        ax_cal.errorbar(x1, o1, yerr=[np.maximum(0, o1 - lo1), np.maximum(0, hi1 - o1)], fmt="s-",
                        color=PAL["ink"], lw=1.35, ms=3.5, elinewidth=0.80, capsize=1.9, label="Local Platt (95% CI)", zorder=5)

        stat_txt = (f"Frozen: slope {rc_s['frozen_slope']:.2f}, CITL {rc_s['frozen_citl']:+.2f}, Brier {rc_s['frozen_brier']:.3f}\n"
                    f"Local Platt: slope {rc_s['recal_slope_mean']:.2f}, CITL {rc_s['recal_citl_mean']:+.2f}, Brier {rc_s['recal_brier_mean']:.3f}")
        ax_cal.text(0.032, 0.968, stat_txt, transform=ax_cal.transAxes, fontsize=5.45, va="top", ha="left",
                    color=PAL["ink"], fontweight="bold", linespacing=1.22, zorder=6)

        ax_cal.set_xlim(0.0, 0.80); ax_cal.set_ylim(-0.112, 0.84)
        ax_cal.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8]); ax_cal.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8])
        if c_idx > 0:
            ax_cal.set_yticklabels([])
        else:
            ax_cal.set_ylabel("Observed 28-d Mortality", fontweight="bold", color=PAL["ink"], fontsize=7.0)
        if i == 0:
            ax_cal.legend(loc="lower right", bbox_to_anchor=(0.99, 0.13), frameon=False, fontsize=5.55, handlelength=1.2)
        if r_idx == 1:
            ax_cal.set_xlabel("Predicted 28-d Mortality Risk", fontweight="bold", color=PAL["ink"], fontsize=6.9)
        ax_cal.spines[["top", "right"]].set_visible(False)

    # =========================================================================
    # PANEL G: Clean Paired Slope + Slim Bootstrap Boxplot (No Bloated Violins)
    # =========================================================================
    axg = fig.add_subplot(gs_r2[0, 0], facecolor="white")
    draw_panel_header(axg, "g", "90% Mondrian Split-Conformal Singleton Sets", x_let=-0.10)

    conf_list = [
        ("MIMIC-IV\n(483)",        "MIMIC_IV_IntVal",       PAL["navy"]),
        ("MIMIC-III\n(839)",       "MIMIC_III_CareVue",     PAL["teal"]),
        ("eICU-CRD\n(4,440)",      "eICU_CRD",              PAL["terra"]),
        ("HiRID Tr.\n(1,209)",     "HiRID_Trauma",          PAL["plum"]),
        ("HiRID ICP\n(2,805)",     "HiRID_Neurotrauma_ICP", PAL["plum"]),
        (f"Amsterdam\n({au_n:,})", "AmsterdamUMCdb_Trauma", PAL["cobalt"]),
        ("Jinhua\n(1,941)",        "JinhuaNSICU_TBI_S06",   PAL["ochre"]),
    ]
    xg = np.arange(len(conf_list))
    auc_all_v = np.array([C_CONF[ck]["auroc_overall"] for _, ck, _ in conf_list])
    auc_def_v = np.array([C_CONF[ck]["auroc_definitive"] for _, ck, _ in conf_list])
    cov_v     = [C_CONF[ck]["empirical_coverage_overall"] * 100.0 for _, ck, _ in conf_list]
    def_frac  = [C_CONF[ck]["definitive_retained_frac"] * 100.0 for _, ck, _ in conf_list]

    for g_y in [0.80, 0.85, 0.90, 0.95, 1.00]:
        axg.axhline(g_y, color=PAL["grid"], lw=0.68, zorder=0)

    boot_g = []
    for _, ck, _ in conf_list:
        arr = boot_npz[f"{ck}__Conformal_Definitive"]
        p025, p975 = np.percentile(arr, [2.5, 97.5])
        boot_g.append(arr[(arr >= p025) & (arr <= p975)])

    bp_g = axg.boxplot(boot_g, positions=xg + 0.14, widths=0.18, patch_artist=True, showfliers=False, zorder=3)
    for box, med_ln, wh1, wh2, cp1, cp2, (_, _, col) in zip(
        bp_g["boxes"], bp_g["medians"], bp_g["whiskers"][0::2], bp_g["whiskers"][1::2], bp_g["caps"][0::2], bp_g["caps"][1::2], conf_list
    ):
        box.set(facecolor=col, alpha=0.22, edgecolor=col, linewidth=0.95)
        med_ln.set(color=col, linewidth=1.2)
        wh1.set(color=col, linewidth=0.95); wh2.set(color=col, linewidth=0.95)
        cp1.set(color=col, linewidth=0.95); cp2.set(color=col, linewidth=0.95)

    for idx, (ba, bd, cv, dfc) in enumerate(zip(auc_all_v, auc_def_v, cov_v, def_frac)):
        col = conf_list[idx][2]
        d_v = bd - ba
        hi_ci = float(boot_g[idx].max())
        axg.fill_between([idx - 0.14, idx + 0.14], [ba, ba], [ba, bd], color=col, alpha=0.09, lw=0, zorder=1)
        axg.plot([idx - 0.14, idx + 0.14], [ba, bd], "-", color=col, lw=1.25, zorder=2)
        axg.scatter([idx - 0.14], [ba], marker="o", facecolor="white", edgecolor=PAL["muted"], linewidth=1.3, s=26, zorder=4,
                    label="All stays (ungated, 100%)" if idx == 0 else "")
        axg.scatter([idx + 0.14], [bd], marker="D", color=col, edgecolor="white", linewidth=0.5, s=28, zorder=5,
                    label="Definitive Low {0} / High {1} Risk (90%)" if idx == 0 else "")
        axg.text(idx, hi_ci + 0.008, f"{d_v:+.3f}", ha="center", va="bottom", fontsize=5.7, fontweight="bold", color=col, zorder=5)
        axg.text(idx, 0.751, f"{cv:.0f}% cov\n{dfc:.0f}% triaged", ha="center", va="bottom", fontsize=5.15, fontweight="bold", color=PAL["slate"], linespacing=1.06, zorder=5)

    axg.set_xticks(xg)
    axg.set_xticklabels([r[0] for r in conf_list], fontsize=5.9, fontweight="bold", color=PAL["ink"])
    axg.set_xlim(-0.55, len(conf_list) - 0.40); axg.set_ylim(0.746, 1.032)
    axg.set_yticks([0.80, 0.85, 0.90, 0.95, 1.00])
    axg.set_ylabel("28-Day Mortality AUROC", fontweight="bold", color=PAL["ink"])
    axg.legend(loc="upper right", bbox_to_anchor=(1.0, 1.01), frameon=False, fontsize=5.55, ncol=1, handlelength=1.1)
    axg.spines[["top", "right"]].set_visible(False)

    # =========================================================================
    # PANEL H: 3-Milestone Cleveland Progression Plot (24-h VoI -> 24-h -> 72-h)
    # =========================================================================
    axh = fig.add_subplot(gs_r2[0, 1], facecolor="white")
    draw_panel_header(axh, "h", "0-to-72-h Conformal Uncertainty Resolution", x_let=-0.11)

    voi_rows = [
        ("MIMIC-IV Val",  "MIMIC_IV_IntVal",        "MIMIC_IV_IntVal",                 PAL["navy"]),
        ("eICU Charted",  "eICU_CRD_Motor_Charted", "eICU_CRD_Motor_Charted",          PAL["terra"]),
        ("HiRID Swiss",   "HiRID_Trauma",           "HiRID_Trauma",                    PAL["plum"]),
        ("MIMIC-III",     "MIMIC_III_CareVue",      "MIMIC_III_CareVue",               PAL["teal"]),
        ("Amsterdam",     "AmsterdamUMCdb_Trauma",  "AmsterdamUMCdb_Trauma",           PAL["cobalt"]),
        ("Jinhua Imaged", "JinhuaNSICU_CT_Imaged",  "JinhuaNSICU_CT_Imaged_0h_to_24h", PAL["ochre"]),
    ]
    yh = np.arange(len(voi_rows))[::-1]
    for xg_v in [25, 50, 75]:
        axh.axvline(xg_v, color=PAL["grid"], lw=0.68, zorder=0)
    axh.fill_betweenx([-0.6, len(voi_rows) - 0.2], 50.0, 92.0, color=PAL["navy_bg"], alpha=0.50, zorder=0)
    axh.axvline(59.6, ymax=0.81, color=PAL["navy"], lw=0.85, ls="--", alpha=0.65, zorder=1)
    axh.axhline(0.5, color=PAL["border"], lw=0.75, ls="-", zorder=1)
    axh.axvline(92.8, color=PAL["border"], lw=0.75, ls="-", zorder=1)

    for idx_v, (y_pos, (v_lab, v_k, c_k, v_col)) in enumerate(zip(yh, voi_rows)):
        vr = VOI[v_k]; m_pct = vr["s0_ambiguous_conversion_pct"]; cr = CORR[c_k]
        if c_k == "JinhuaNSICU_CT_Imaged_0h_to_24h":
            k0 = cr["resolved_at_24h_by_labs_and_ct_n"]; n0 = cr["t0_arrival_uncertain_n"]
            c0_pct = cr["resolved_at_24h_pct"]; nnr0 = cr["selective_nnr"]
            pure72 = None
            r_txt = f"{c0_pct:.1f}% (NNR {nnr0:.2f}, CT +{m_pct:.0f}%)"
        else:
            k0 = cr["t0_to_t24_chronological_voi"]["resolved_by_primary_n"]
            n0 = cr["t0_arrival_static3"]["uncertain_n"]
            c0_pct = cr["t0_to_t24_chronological_voi"]["resolved_by_primary_pct"]
            nnr0 = cr["t0_to_t24_chronological_voi"]["selective_nnr_primary"]
            pure72 = DECOMP[c_k]["pure_conformal_singleton_by_72h_pct"]
            r_txt = f"{c0_pct:.1f}% → {pure72:.1f}% (NNR {nnr0:.2f})"

        lo_p, hi_p = wilson95_prop(k0, n0); lo_w, hi_w = 100.0 * lo_p, 100.0 * hi_p
        x_end = pure72 if pure72 is not None else c0_pct
        axh.plot([m_pct, x_end], [y_pos, y_pos], "-", color=v_col, lw=1.30, alpha=0.82, zorder=2)
        axh.scatter([m_pct], [y_pos], marker="o", s=24, facecolor="white", edgecolor=v_col, lw=1.25, zorder=4)
        axh.errorbar(c0_pct, y_pos, xerr=[[max(0, c0_pct - lo_w)], [max(0, hi_w - c0_pct)]], fmt="D", ms=4.8,
                     color=v_col, mec="white", mew=0.45, ecolor=PAL["ink"], elinewidth=0.95, capsize=2.2, zorder=5)
        if pure72 is not None:
            axh.scatter([pure72], [y_pos], marker="s", s=24, color=PAL["navy"], edgecolor="white", lw=0.45, zorder=5)
        axh.text(93.8, y_pos, r_txt, va="center", ha="left", fontsize=5.40, fontweight="bold", color=PAL["ink"], zorder=5)

    h_leg = [
        Line2D([0], [0], marker="o", ls="none", mfc="white", mec=PAL["slate"], mew=1.2, ms=4.2, label="+24-h Motor/CT vs Static (41.6%)"),
        Line2D([0], [0], marker="D", ls="none", mfc=PAL["teal"], mec="white", mew=0.4, ms=4.5, label="0→24 h Uncertainty Resolved (59.6%)"),
        Line2D([0], [0], marker="s", ls="none", mfc=PAL["navy"], mec="white", mew=0.4, ms=4.3, label="By 72 h Definitive {0}/{1} (79.9%)"),
    ]
    axh.legend(handles=h_leg, loc="upper left", bbox_to_anchor=(-0.02, 1.025), frameon=False, fontsize=5.05, ncol=2, handletextpad=0.22, columnspacing=0.65, labelspacing=0.18)
    axh.set_yticks(yh); axh.set_yticklabels([r[0] for r in voi_rows], fontsize=6.3, fontweight="bold", color=PAL["ink"])
    axh.set_xlim(21, 138); axh.set_ylim(-0.6, len(voi_rows) + 0.65); axh.set_xticks([25, 50, 75, 90])
    axh.set_xlabel("Uncertain Stays Resolved into {0}/{1} (%, NNR = Re-check Count)", fontweight="bold", color=PAL["ink"], fontsize=6.45)
    axh.spines[["top", "right"]].set_visible(False)

    # =========================================================================
    # PANELS I, J, K: Coverage Sweep, Local Calibration Curve, & DCA
    # =========================================================================
    axi = fig.add_subplot(gs_r3[0, 0], facecolor="white")
    draw_panel_header(axi, "i", "Efficiency Sweep (80%–95%)", x_let=-0.12)
    t_levels = [80, 82, 85, 88, 90, 92, 95]
    for g_y in [30, 50, 70, 90]:
        axi.axhline(g_y, color=PAL["grid"], lw=0.68, zorder=0)
    axi.axvline(90, color=PAL["terra"], lw=0.90, ls="--", alpha=0.75, zorder=2)
    ret_mat = []
    for ck, ctitle, col, _ in cohorts_6:
        ys_ret = np.array([SWEEP[ck][str(lv)]["retained_singleton_frac"] * 100.0 for lv in t_levels])
        ret_mat.append(ys_ret)
        axi.plot(t_levels, ys_ret, "o-", color=col, lw=1.35, ms=3.3, mec="white", mew=0.35, label=ctitle.split(" ")[0], zorder=4)
    ret_mat = np.vstack(ret_mat)
    axi.fill_between(t_levels, ret_mat.min(axis=0), ret_mat.max(axis=0), color=PAL["navy"], alpha=0.07, zorder=1)
    axi.set_xlim(79.2, 95.8); axi.set_ylim(26, 101); axi.set_xticks([80, 85, 90, 95])
    axi.set_xlabel("Nominal Coverage Target (%)", fontweight="bold", color=PAL["ink"], fontsize=6.8)
    axi.set_ylabel("Triaged Definitive {0}/{1} Stays (%)", fontweight="bold", color=PAL["ink"], fontsize=6.6)
    axi.legend(loc="lower left", frameon=False, fontsize=5.6, ncol=2, handlelength=1.0, columnspacing=0.5)
    axi.spines[["top", "right"]].set_visible(False)

    axj = fig.add_subplot(gs_r3[0, 1], facecolor="white")
    draw_panel_header(axj, "j", "Local Calibration Curve", x_let=-0.12)
    nc_grid = [50, 100, 150, 200, 300]
    for g_y in [88, 90, 92, 94, 96]:
        axj.axhline(g_y, color=PAL["grid"], lw=0.68, zorder=0)
    axj.axhline(90.0, color=PAL["terra"], lw=0.90, ls="--", zorder=2)
    axj.axvline(150, ymax=0.80, color=PAL["slate"], lw=0.88, ls=":", alpha=0.85, zorder=2)
    axj.text(155, 86.8, "n = 150 stays", fontsize=5.8, fontweight="bold", color=PAL["ink"], va="bottom", ha="left", zorder=5)
    for ck, clab, col in [
        ("MIMIC_III_CareVue",     "MIMIC-III", PAL["teal"]),
        ("eICU_CRD",              "eICU-CRD",  PAL["terra"]),
        ("HiRID_Trauma",          "HiRID",     PAL["plum"]),
        ("AmsterdamUMCdb_Trauma", "Amsterdam", PAL["cobalt"]),
        ("JinhuaNSICU_TBI_S06",   "Jinhua",    PAL["ochre"]),
    ]:
        ym  = np.array([NC_CV[ck][str(nv)]["coverage_mean"] * 100.0 for nv in nc_grid])
        q25 = np.array([NC_CV[ck][str(nv)]["coverage_iqr"][0] * 100.0 for nv in nc_grid])
        q75 = np.array([NC_CV[ck][str(nv)]["coverage_iqr"][1] * 100.0 for nv in nc_grid])
        axj.fill_between(nc_grid, q25, q75, color=col, alpha=0.12, lw=0, zorder=1)
        axj.plot(nc_grid, ym, "s-", color=col, lw=1.30, ms=3.2, mec="white", mew=0.35, label=clab, zorder=4)
    axj.set_xlim(40, 312); axj.set_ylim(86.5, 98.2); axj.set_xticks([50, 100, 150, 200, 300])
    axj.set_yticks([88, 90, 92, 94, 96])
    axj.set_xlabel("Local Calibration Stays ($n_{\\mathrm{cal}}$)", fontweight="bold", color=PAL["ink"], fontsize=6.8)
    axj.set_ylabel("Empirical 90% Coverage (%)", fontweight="bold", color=PAL["ink"], fontsize=6.8)
    axj.legend(loc="upper right", bbox_to_anchor=(0.99, 1.01), frameon=False, fontsize=5.4, ncol=3, handlelength=0.85, columnspacing=0.45)
    axj.spines[["top", "right"]].set_visible(False)

    axk = fig.add_subplot(gs_r3[0, 2], facecolor="white")
    draw_panel_header(axk, "k", "Decision Curve Net Benefit", x_let=-0.12)
    ts = np.linspace(0.05, 0.50, 46)
    for g_y in [0.00, 0.05, 0.10, 0.15]:
        axk.axhline(g_y, color=PAL["border"] if g_y == 0.0 else PAL["grid"], lw=0.72, zorder=0)
    axk.axvspan(0.15, 0.35, color=PAL["navy_bg"], alpha=0.65, zorder=0)
    for ck, ctitle, col, _ in cohorts_6:
        y_c, p_c, _, sh_n = oof_curves[ck]
        prev = float(y_c.mean())
        nb_m = nb_curve(y_c, p_c, ts)
        nb_all = prev - (1.0 - prev) * ts / (1.0 - ts)
        axk.plot(ts, nb_all, ":", color=col, lw=0.75, alpha=0.42, zorder=2)
        axk.plot(ts, nb_m, "-", color=col, lw=1.40, label=f"{sh_n} ({prev*100:.1f}%)", zorder=4)
    axk.plot(ts, np.zeros_like(ts), "-", color=PAL["ink"], lw=0.88, label="Treat-none", zorder=3)
    axk.plot([], [], ":", color=PAL["muted"], lw=1.0, label="Treat-all (dotted)")
    axk.set_xlim(0.05, 0.50); axk.set_ylim(-0.020, 0.168); axk.set_xticks([0.05, 0.15, 0.25, 0.35, 0.50])
    axk.set_yticks([0.00, 0.04, 0.08, 0.12, 0.16])
    axk.set_xlabel("Threshold Probability ($p_t$)", fontweight="bold", color=PAL["ink"], fontsize=6.8)
    axk.set_ylabel("Net Benefit", fontweight="bold", color=PAL["ink"], fontsize=6.8)
    axk.legend(loc="upper right", frameon=False, fontsize=5.15, ncol=2, handlelength=0.9, columnspacing=0.42, labelspacing=0.20)
    axk.spines[["top", "right"]].set_visible(False)

    for ext in ("png", "pdf"):
        out_f = OUT / f"Fig4_v6_6_cc.{ext}"
        if not out_f.exists():
            fig.savefig(out_f, dpi=600 if ext == "png" else None)
    plt.close(fig)
    print("[saved] Fig4_v6_6_cc.png & .pdf")

if __name__ == "__main__":
    main()
