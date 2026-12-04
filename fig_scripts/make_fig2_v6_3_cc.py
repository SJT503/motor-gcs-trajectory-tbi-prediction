# -*- coding: utf-8 -*-
from gate import gate, canary_gate, retry_limit
"""
make_fig2_v6_3_cc.py — Clean Critical Care / NPJ Understated Physiology Suite (Fig 2 v6_3_cc)
- Pure white ground + subtle cool-slate grid + unified NPJ muted palette (matching Fig 1 v6_3_cc)
- Panels c & d replace confusing binary-proportion violins with classic Critical Care paired risk-drop
  interval plots (mGCS <= 4 vs mGCS >= 5 with Wilson 95% CIs and fold-reduction callouts).
- Panel b uses a uniform 8-row forest-interval plot (removing bottom-2-only inconsistent violins).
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
DATA = ROOT / "07_prediction_system/data"
REP  = ROOT / "07_prediction_system/reports"
OUT  = ROOT / "07_prediction_system/manuscript/figures"
gate(str(OUT / "fig_scripts_v6_3_cc/make_fig2_v6_3_cc.py"))

h12 = json.load(open(ROOT / "results/cluster/13_motor/12h_motor_gbtm_bootstrap.json", encoding="utf-8"))
g12 = json.load(open(ROOT / "05_END_traj/results/12_gcs_course/12g_gbtm_bootstrap.json", encoding="utf-8"))
h_hirid = json.load(open(REP / "08f_v3_hirid_validation.json", encoding="utf-8"))["truncation_ari_vs_72h"]
r19d = json.load(open(REP / "19d_v4_rolling_end_reclass.json", encoding="utf-8"))
r19h = json.load(open(REP / "19h_v5_proactive_biomarker_voi.json", encoding="utf-8"))
canary_gate(lambda: r19h["sedation_decoupled_awakening"]["Pooled_3Country_Severe"]["all_severe"]["n"] == 1443, "Fig2 v6_3_cc sedation awakening loaded")

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7.2,
    "axes.titlesize": 8.0,
    "axes.labelsize": 7.4,
    "xtick.labelsize": 6.6,
    "ytick.labelsize": 6.6,
    "legend.fontsize": 6.2,
    "legend.frameon": False,
    "axes.linewidth": 0.78,
    "axes.edgecolor": "#334155",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

PAL = {
    "ink":      "#1E293B",
    "slate":    "#475569",
    "muted":    "#64748B",
    "grid":     "#E8EEF3",
    "border":   "#CBD5E1",
    "navy":     "#1E4E79",
    "navy_bg":  "#EDF3F9",
    "teal":     "#2A6F6B",
    "teal_bg":  "#ECF5F4",
    "terra":    "#A64B44",
    "terra_bg": "#F9EFEE",
    "plum":     "#5E5482",
    "cobalt":   "#3C789E",
    "ochre":    "#AE6E38",
}

def wilson95_pct(k, n):
    if n == 0:
        return 0.0, 0.0
    z = 1.95996; p = k / n; denom = 1.0 + z * z / n
    ctr = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return max(0.0, 100.0 * (ctr - half)), min(100.0, 100.0 * (ctr + half))

@retry_limit(2)
def main():
    fig = plt.figure(figsize=(10.6, 7.65), facecolor="white")
    gs_top = fig.add_gridspec(1, 2, width_ratios=[0.96, 1.14],
                              left=0.072, right=0.985, top=0.946, bottom=0.622, wspace=0.38)
    gs_bot = fig.add_gridspec(1, 2, width_ratios=[1.00, 1.06],
                              left=0.072, right=0.985, top=0.422, bottom=0.142, wspace=0.26)

    def draw_panel_header(ax, letter, title, y_rel=1.045, x_let=-0.085):
        ax.text(x_let, y_rel, letter, transform=ax.transAxes, fontsize=10.2, fontweight="bold",
                color=PAL["ink"], va="bottom", ha="left")
        ax.text(0.0, y_rel + 0.003, title, transform=ax.transAxes,
                fontsize=7.8, fontweight="bold", color=PAL["ink"], va="bottom", ha="left")

    # =========================================================================
    # PANEL A: Train-Only LCGM 0-72 h Motor-GCS Trajectories
    # =========================================================================
    axa = fig.add_subplot(gs_top[0, 0], facecolor="white")
    draw_panel_header(axa, "a", "Latent Motor-GCS Trajectories (Train, n = 1,659)")

    b_df = pd.read_parquet(ROOT / "results/features/13_motor_binned6h.parquet")
    cls = pd.read_csv(DATA / "08a3_trainonly_motor_classes.csv")
    d_traj = b_df.merge(cls, on="stay_id", how="inner")

    axa.axvspan(0, 24, color=PAL["navy_bg"], alpha=0.80, zorder=0)
    axa.axvline(24, color=PAL["navy"], lw=0.95, ls="--", zorder=2)
    axa.text(12.0, 6.40, "0–24 h washout", fontsize=6.4, color=PAL["navy"], fontweight="bold", ha="center", va="top", zorder=4)

    for y_grid in range(1, 7):
        axa.axhline(y_grid, color=PAL["grid"], lw=0.70, zorder=1)

    plot_spec = [
        (1, "Class 1: High-stable (73.5%, n = 1,219, mort 7.4%)",   PAL["navy"],  "o"),
        (3, "Class 3: Mod.-improving (20.9%, n = 346, mort 26.9%)", PAL["ochre"], "s"),
        (2, "Class 2: Low-declining (5.7%, n = 94, mort 69.1%)",    PAL["terra"], "^"),
    ]
    for k, label_txt, col, mk in plot_spec:
        sub = d_traj[d_traj["class"] == k]
        g = sub.groupby("t")["motor"].agg(["mean", "sem"]).sort_index()
        axa.fill_between(g.index, g["mean"] - 1.96 * g["sem"], g["mean"] + 1.96 * g["sem"],
                         color=col, alpha=0.14, lw=0, zorder=2)
        axa.errorbar(g.index, g["mean"], yerr=1.96 * g["sem"],
                     fmt="none", ecolor=col, elinewidth=0.90, capsize=2.0, capthick=0.80, alpha=0.85, zorder=3)
        axa.plot(g.index, g["mean"], marker=mk, color=col, lw=1.60, ms=3.8,
                 mec="white", mew=0.4, label=label_txt, zorder=5)

    axa.set_xlim(-1.5, 74)
    axa.set_ylim(0.85, 6.58)
    axa.set_xticks([0, 12, 24, 36, 48, 60, 72])
    axa.set_yticks([1, 2, 3, 4, 5, 6])
    axa.set_yticklabels(["1 (None)", "2 (Ext.)", "3 (Flex.)", "4 (Withdr.)", "5 (Local.)", "6 (Obeys)"],
                        fontsize=6.5, fontweight="bold", color=PAL["ink"])
    axa.set_xlabel("Hours Since ICU Admission", fontweight="bold", color=PAL["ink"])
    axa.set_ylabel("Motor-GCS Subscore (Mean ± 95% CI)", fontweight="bold", color=PAL["ink"])
    axa.legend(loc="upper center", bbox_to_anchor=(0.50, -0.175), ncol=1, frameon=False, fontsize=6.1, handlelength=1.5, labelspacing=0.22)
    axa.spines[["top", "right"]].set_visible(False)

    # =========================================================================
    # PANEL B: Uniform 8-Row Forest-Table Plot for ARI Stability
    # =========================================================================
    axb = fig.add_subplot(gs_top[0, 1], facecolor="white")
    draw_panel_header(axb, "b", "Bootstrap & Cross-Cohort Truncation Stability (ARI)")

    au_t = r19d["amsterdam_truncation_ari_vs_72h"]
    rows = [
        ("Motor-GCS, k = 3 (selected, B = 100*)",   h12["summary"]["3"]["median_ari"], h12["summary"]["3"]["q25_ari"], h12["summary"]["3"]["q75_ari"], PAL["navy"],   True),
        ("Motor-GCS, k = 4 (alt., B = 50*)",        h12["summary"]["4"]["median_ari"], h12["summary"]["4"]["q25_ari"], h12["summary"]["4"]["q75_ari"], PAL["cobalt"], False),
        ("Motor-GCS, k = 2 (underfit, B = 50*)",    h12["summary"]["2"]["median_ari"], h12["summary"]["2"]["q25_ari"], h12["summary"]["2"]["q75_ari"], PAL["muted"],  False),
        ("Total GCS, k = 5 (comparator, B = 100*)", g12["summary"]["5"]["median_ari"], g12["summary"]["5"]["q25_ari"], g12["summary"]["5"]["q75_ari"], PAL["teal"],   True),
        ("HiRID Swiss 48-h vs 72-h",                h_hirid["48"]["ari"], h_hirid["48"]["ci95"][0], h_hirid["48"]["ci95"][1], PAL["plum"],   False),
        ("HiRID Swiss 24-h vs 72-h",                h_hirid["24"]["ari"], h_hirid["24"]["ci95"][0], h_hirid["24"]["ci95"][1], PAL["plum"],   True),
        ("Amsterdam 48-h vs 72-h (B = 1,000)",      au_t["48"]["ari"],    au_t["48"]["ci95"][0],    au_t["48"]["ci95"][1],    PAL["cobalt"], False),
        ("Amsterdam 24-h vs 72-h (B = 1,000)",      au_t["24"]["ari"],    au_t["24"]["ci95"][0],    au_t["24"]["ci95"][1],    PAL["cobalt"], True),
    ]
    ys = np.arange(len(rows))[::-1]
    for x_g in [0.40, 0.60, 0.80, 1.00]:
        axb.axvline(x_g, color=PAL["grid"], lw=0.70, zorder=0)
    axb.fill_betweenx([-0.6, len(rows) - 0.15], 0.75, 1.015, color=PAL["teal_bg"], alpha=0.65, zorder=0)
    axb.axvline(0.75, color=PAL["teal"], lw=0.85, ls="--", alpha=0.65, zorder=1)
    axb.axhline(3.5, color=PAL["border"], lw=0.80, ls="-", zorder=1)
    axb.axvline(1.022, color=PAL["border"], lw=0.75, ls="-", zorder=1)

    for y, (lab, med, lo, hi, col, is_main) in zip(ys, rows):
        axb.errorbar(med, y, xerr=[[max(0.0, med - lo)], [max(0.0, hi - med)]], fmt="none",
                     ecolor=col, elinewidth=1.25 if is_main else 1.0, capsize=2.5, capthick=0.9, zorder=3)
        axb.scatter([med], [y], marker="D" if is_main else "s", color=col,
                    edgecolor="white", linewidth=0.5, s=26 if is_main else 18, zorder=4)
        axb.text(1.036, y, f"{med:.3f} [{lo:.3f}–{hi:.3f}]",
                 fontsize=6.0, fontweight="bold" if is_main else "normal",
                 color=PAL["ink"] if is_main else PAL["slate"], va="center", ha="left", zorder=5)

    axb.set_yticks(ys)
    axb.set_yticklabels([r[0] for r in rows], fontsize=6.3)
    for tick, (*_, is_main) in zip(axb.get_yticklabels(), rows):
        tick.set_color(PAL["ink"] if is_main else PAL["slate"])
        if is_main:
            tick.set_fontweight("bold")
    axb.set_xlim(0.33, 1.36)
    axb.set_ylim(-0.6, len(rows) - 0.15)
    axb.set_xticks([0.40, 0.60, 0.80, 1.00])
    axb.set_xlabel("Adjusted Rand Index (Median [IQR* / 95% CI])", fontweight="bold", color=PAL["ink"])
    handles_b = [
        Line2D([0], [0], marker="D", color=PAL["navy"], lw=1.2, ms=4.5, label="*Discovery bootstrap stability (n = 2,748; IQR)"),
        Line2D([0], [0], marker="D", color=PAL["plum"], lw=1.2, ms=4.5, label="Swiss HiRID 24-h / 48-h vs 72-h truncation (95% CI)"),
        Line2D([0], [0], marker="D", color=PAL["cobalt"], lw=1.2, ms=4.5, label="Dutch Amsterdam 24-h / 48-h vs 72-h truncation (95% CI)"),
    ]
    axb.legend(handles=handles_b, loc="upper center", bbox_to_anchor=(0.45, -0.175), ncol=1, frameon=False, fontsize=5.9, handlelength=1.4, labelspacing=0.20)
    axb.spines[["top", "right"]].set_visible(False)

    # =========================================================================
    # PANEL C: Clean Paired Risk-Drop Interval Plot (5-Cohort Severe TBI)
    # =========================================================================
    axc = fig.add_subplot(gs_bot[0, 0], facecolor="white")
    draw_panel_header(axc, "c", "Five-Cohort Severe TBI (GCS 3–8) 24-h Motor Awakening")

    U = r19d["severe_tbi_5cohorts_unmasking"]["cohorts"]
    P5 = r19d["severe_tbi_5cohorts_unmasking"]["pooled_5_validation_cohorts"]
    c_specs = [
        ("MIMIC-IV",    "MIMIC_IV_IntVal"),
        ("MIMIC-III",   "MIMIC_III_CareVue"),
        ("eICU-CRD",    "eICU_Documented"),
        ("HiRID Swiss", "HiRID_Trauma"),
        ("Amsterdam",   "AmsterdamUMCdb_Trauma"),
    ]
    xc = np.arange(len(c_specs))
    for g_y in [20, 40, 60, 80]:
        axc.axhline(g_y, color=PAL["grid"], lw=0.70, zorder=0)

    n_sev_l, pct_awake = [], []
    for i, (_, ck) in enumerate(c_specs):
        co = U[ck]; na = co["non_awakened_m1_4"]; ra = co["rapid_awakeners_m5_6"]
        n_sev_l.append(co["n_severe_documented"])
        pct_awake.append(ra["pct_of_severe"])
        mp, ma = na["mort_pct"], ra["mort_pct"]
        lp, hp = na["mort_wilson95"]; la, ha = ra["mort_wilson95"]
        fold_i = mp / max(ma, 0.1)

        # Subtle paired risk-corridor shading (clean visual bridge + rich layer)
        axc.fill_between([xc[i] - 0.18, xc[i] + 0.18], [ma, ma], [mp, mp],
                         color=PAL["navy_bg"], alpha=0.85, lw=0, zorder=1)
        axc.annotate("", xy=(xc[i], ma + 1.4), xytext=(xc[i], mp - 1.4),
                     arrowprops=dict(arrowstyle="-|>", lw=0.95, color=PAL["muted"], mutation_scale=7.0), zorder=2)
        axc.text(xc[i], 0.5 * (mp + ma), f"{fold_i:.1f}×", ha="center", va="center",
                 fontsize=5.5, fontweight="bold", color=PAL["slate"],
                 bbox=dict(boxstyle="round,pad=0.10", facecolor="white", edgecolor="none", alpha=0.88), zorder=4)

        axc.errorbar(xc[i] - 0.18, mp, yerr=[[max(0, mp - lp)], [max(0, hp - mp)]], fmt="s", ms=4.9,
                     color=PAL["terra"], mec="white", mew=0.5, ecolor=PAL["terra"], elinewidth=1.15, capsize=2.3, zorder=4,
                     label=f"Persistent mGCS ≤ 4 at 24 h (pooled mort {P5['non_awakened_mort_pct']:.1f}%)" if i == 0 else "")
        axc.errorbar(xc[i] + 0.18, ma, yerr=[[max(0, ma - la)], [max(0, ha - ma)]], fmt="D", ms=4.9,
                     color=PAL["teal"], mec="white", mew=0.5, ecolor=PAL["teal"], elinewidth=1.15, capsize=2.3, zorder=4,
                     label=f"24-h Awakeners mGCS ≥ 5 ({P5['rapid_awakeners_pct']:.1f}%, pooled mort {P5['rapid_awakeners_mort_pct']:.1f}% [4.3× lower])" if i == 0 else "")
        axc.text(xc[i] - 0.18, hp + 2.0, f"{mp:.1f}%", ha="center", va="bottom", fontsize=5.9, fontweight="bold", color=PAL["terra"], zorder=5)
        axc.text(xc[i] + 0.24, ma, f"{ma:.1f}%", ha="left", va="center", fontsize=5.9, fontweight="bold", color=PAL["teal"], zorder=5)

    axc.set_xticks(xc)
    axc.set_xticklabels([f"{nm}\nn = {ns}\n({pa:.0f}% awk)" for (nm, _), ns, pa in zip(c_specs, n_sev_l, pct_awake)],
                        fontsize=6.1, fontweight="bold", color=PAL["ink"], linespacing=1.12)
    axc.set_xlim(-0.50, len(xc) - 0.22)
    axc.set_ylim(0, 88)
    axc.set_yticks([0, 20, 40, 60, 80])
    axc.set_ylabel("Observed 28-Day Mortality (%, Wilson 95% CI)", fontweight="bold", color=PAL["ink"])
    axc.set_xlabel(f"Severe Admission TBI (GCS 3–8; N = {P5['n_severe_documented']:,} Charted Stays)", fontweight="bold", color=PAL["ink"])
    axc.legend(loc="upper center", bbox_to_anchor=(0.50, -0.255), ncol=1, frameon=False, fontsize=5.95, handlelength=1.4, labelspacing=0.22)
    axc.spines[["top", "right"]].set_visible(False)

    # =========================================================================
    # PANEL D: Clean Paired Risk-Drop Interval Plot (3-Country Sedation Audit)
    # =========================================================================
    axd = fig.add_subplot(gs_bot[0, 1], facecolor="white")
    draw_panel_header(axd, "d", "Sedation- & RASS-Decoupled Awakening (3 Countries, N = 1,443)")

    SD = r19h["sedation_decoupled_awakening"]
    d_specs = [
        ("MIMIC-IV Sed.",    SD["MIMIC_IV_All_TBI_Severe"]["sedated_or_deep_rass"]),
        ("HiRID RASS ≤ −3",  SD["HiRID_Trauma_Severe"]["sedated_or_deep_rass"]),
        ("Amsterdam Sed.",   SD["AmsterdamUMCdb_Trauma_Severe"]["sedated_or_deep_rass"]),
        ("Pooled Sedated",   SD["Pooled_3Country_Severe"]["sedated_or_deep_rass"]),
        ("Pooled Unsed.",    SD["Pooled_3Country_Severe"]["unsedated_or_light"]),
    ]
    xd = np.arange(len(d_specs))
    for g_y in [20, 40, 60, 80]:
        axd.axhline(g_y, color=PAL["grid"], lw=0.70, zorder=0)
    axd.axvline(2.5, color=PAL["border"], lw=0.90, ls="--", zorder=1)

    for i, (lbl, st) in enumerate(d_specs):
        n_tot = st["n"]; n_awk = st["n_awakeners_m56"]; n_non = n_tot - n_awk
        d_awk = int(round(n_awk * st["mort_awakeners_pct"] / 100.0))
        d_non = int(round(n_non * st["mort_nonawakeners_pct"] / 100.0))
        mp, ma = st["mort_nonawakeners_pct"], st["mort_awakeners_pct"]
        lp, hp = wilson95_pct(d_non, n_non); la, ha = wilson95_pct(d_awk, n_awk)
        fold_d = mp / max(ma, 0.1)

        axd.fill_between([xd[i] - 0.18, xd[i] + 0.18], [ma, ma], [mp, mp],
                         color=PAL["navy_bg"], alpha=0.85, lw=0, zorder=1)
        axd.annotate("", xy=(xd[i], ma + 1.4), xytext=(xd[i], mp - 1.4),
                     arrowprops=dict(arrowstyle="-|>", lw=0.95, color=PAL["muted"], mutation_scale=7.0), zorder=2)
        axd.text(xd[i], 0.5 * (mp + ma), f"{fold_d:.1f}×", ha="center", va="center",
                 fontsize=5.5, fontweight="bold", color=PAL["slate"],
                 bbox=dict(boxstyle="round,pad=0.10", facecolor="white", edgecolor="none", alpha=0.88), zorder=4)

        axd.errorbar(xd[i] - 0.18, mp, yerr=[[max(0, mp - lp)], [max(0, hp - mp)]], fmt="s", ms=4.9,
                     color=PAL["terra"], mec="white", mew=0.5, ecolor=PAL["terra"], elinewidth=1.15, capsize=2.3, zorder=4,
                     label="24-h Non-awakened (mGCS ≤ 4; sedated mort 40.1%, unsedated 79.7%)" if i == 0 else "")
        axd.errorbar(xd[i] + 0.18, ma, yerr=[[max(0, ma - la)], [max(0, ha - ma)]], fmt="D", ms=4.9,
                     color=PAL["teal"], mec="white", mew=0.5, ecolor=PAL["teal"], elinewidth=1.15, capsize=2.3, zorder=4,
                     label="24-h Awakeners (mGCS ≥ 5; sedated 10.0% [4.0×], unsedated 30.8% [2.6×])" if i == 0 else "")
        axd.text(xd[i] - 0.18, hp + 2.0, f"{mp:.1f}%", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=PAL["terra"], zorder=5)
        axd.text(xd[i] + 0.24, ma, f"{ma:.1f}%", ha="left", va="center", fontsize=5.8, fontweight="bold", color=PAL["teal"], zorder=5)

    axd.set_xticks(xd)
    axd.set_xticklabels([f"{lbl}\nn = {st['n']:,}\n({st['awakening_pct']:.0f}% awk)" for lbl, st in d_specs],
                        fontsize=5.9, fontweight="bold", color=PAL["ink"], linespacing=1.10)
    axd.set_xlim(-0.50, len(xd) - 0.18)
    axd.set_ylim(0, 94)
    axd.set_yticks([0, 20, 40, 60, 80])
    axd.set_ylabel("Observed 28-Day Mortality (%, Wilson 95% CI)", fontweight="bold", color=PAL["ink"])
    axd.set_xlabel("First-24-h IV Sedation / RASS Status in Severe TBI (GCS 3–8)", fontweight="bold", color=PAL["ink"])
    axd.legend(loc="upper center", bbox_to_anchor=(0.50, -0.255), ncol=1, frameon=False, fontsize=5.85, handlelength=1.4, labelspacing=0.22)
    axd.spines[["top", "right"]].set_visible(False)

    for ext in ("png", "pdf"):
        out_f = OUT / f"Fig2_v6_6_cc.{ext}"
        if not out_f.exists():
            fig.savefig(out_f, dpi=600 if ext == "png" else None)
    plt.close(fig)
    print("[saved] Fig2_v6_6_cc.png & .pdf")

if __name__ == "__main__":
    main()
